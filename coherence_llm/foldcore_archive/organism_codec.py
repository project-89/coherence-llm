"""Optional PLTVLT01 organism bank. Pack once in calibration coordinates.

Records are length delimited, so merge and chart changes copy the original bytes.
Only wake materializes local coordinates. The outer vault digest covers the bank.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import struct

import numpy as np

from .contracts import Float64Array, _require
from .organism import OrganismFrame, OrganismSnapshot, SensorContinuation, _axes, _name
from .path_transport import AffineGaugePacket


@dataclass(frozen=True)
class OrganismEncoding:
    """Omit components only by request. Full bonds use one triangle per matrix."""

    geometry: str = "affine"
    residual: str = "full"
    rank: int | None = None
    bonds: str = "full"

    def __post_init__(self) -> None:
        _require(self.geometry in ("offset", "rotation", "affine"), "unknown geometry")
        _require(self.residual in ("none", "full", "int8", "low_rank"), "unknown residual")
        _require(self.bonds in ("none", "full", "int8", "sparse"), "unknown bonds")
        if self.residual == "low_rank":
            _require(type(self.rank) is int and self.rank > 0, "positive rank required")
        else:
            _require(self.rank is None, "rank only applies to low_rank")
        _require(self.geometry == "affine" or self.residual == "none",
                 "a residual is relative to the complete affine action")


def _pack(header: dict, parts: list[bytes]) -> bytes:
    meta = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return b"".join([struct.pack("<I", len(meta)), meta, *parts])


class _Reader:
    def __init__(self, data: bytes):
        self.data = memoryview(data)
        self.pos = 0
        length, = struct.unpack("<I", self.take(4))
        self.header = json.loads(self.take(length).tobytes())
        _require(isinstance(self.header, dict), "invalid organism header")

    def take(self, size: int) -> memoryview:
        end = self.pos + size
        _require(size >= 0 and end <= len(self.data), "truncated organism payload")
        out = self.data[self.pos:end]
        self.pos = end
        return out

    def array(self, *shape: int, dtype: str = "<f8") -> np.ndarray:
        data = self.take(math.prod(shape) * np.dtype(dtype).itemsize)
        return np.frombuffer(data, dtype=dtype).reshape(shape)

    def finish(self) -> None:
        _require(self.pos == len(self.data), "trailing organism bytes")


def _full(x: Float64Array) -> bytes:
    return np.asarray(x, dtype="<f8").tobytes()


def _int8(x: Float64Array) -> bytes:
    peak = float(np.max(np.abs(x), initial=0.0))
    q = np.rint((x / peak) * 127) if peak else x
    return struct.pack("<d", peak) + q.astype("i1").tobytes()


def _read_int8(reader: _Reader, *shape: int) -> Float64Array:
    peak = reader.array(1)[0]
    return reader.array(*shape, dtype="i1").astype(np.float64) * (peak / 127)


def _encode(s: OrganismSnapshot, e: OrganismEncoding) -> bytes:
    parts = []
    if e.geometry != "offset":
        parts.append(_full(s.packet.R))
    if e.geometry != "rotation":
        parts.append(_full(s.packet.z))
    delta = s.delta_Z
    mode = e.residual if delta is not None else "none"
    if mode == "full":
        parts.append(_full(delta))
    elif mode == "int8":
        parts.append(_int8(delta))
    elif mode == "low_rank":
        r = e.rank
        _require(r <= min(delta.shape), "rank exceeds cloud dimensions")
        u, sigma, vt = np.linalg.svd(delta, full_matrices=False)
        parts.extend((_full(u[:, :r] * sigma[:r]), _full(vt[:r])))

    bonds = {}
    if e.bonds != "none":
        for name, matrix in (("K", s.K), ("A", s.A)):
            if matrix is None:
                continue
            x = matrix[np.triu_indices(len(matrix), k=int(name == "A"))]
            bonds[name] = e.bonds
            if e.bonds == "sparse":
                idx = np.flatnonzero(x)
                parts.extend((struct.pack("<Q", len(idx)), idx.astype("<u8").tobytes(), _full(x[idx])))
            else:
                parts.append(_int8(x) if e.bonds == "int8" else _full(x))

    meta = dict(physical_time=s.physical_time, geometry=e.geometry, residual=mode,
                rank=e.rank if mode == "low_rank" else None, bonds=bonds,
                approximate=(s.approximate or e.geometry != "affine" or mode in ("low_rank", "int8")
                             or (mode == "none" and delta is not None) or "int8" in bonds.values()
                             or (e.bonds == "none" and (s.K is not None or s.A is not None))))
    c = s.continuation
    if c is not None and mode != "none" and bonds:
        meta["continuation"] = {key: getattr(c, key) for key in
                                ("eps_anc", "ticks", "total_step_caps", "total_info_gain", "config_json")}
        parts.extend((_full(c.P_hist), _full(c.f_site), _full(c.s_site)))
    return _pack(meta, parts)


def _decode(data: bytes, frame: OrganismFrame) -> OrganismSnapshot:
    reader = _Reader(data)
    h = reader.header
    n, d = frame.Z_birth.shape
    e = OrganismEncoding(h["geometry"], h["residual"], h["rank"])
    R = reader.array(d, d) if e.geometry != "offset" else np.eye(d)
    b = reader.array(d) if e.geometry != "rotation" else np.zeros(d)
    delta = None
    if e.residual == "full":
        delta = reader.array(n, d)
    elif e.residual == "int8":
        delta = _read_int8(reader, n, d)
    elif e.residual == "low_rank":
        _require(e.rank <= min(n, d), "invalid rank")
        delta = reader.array(n, e.rank) @ reader.array(e.rank, d)

    bonds = {}
    for name in ("K", "A"):
        mode = h["bonds"].get(name)
        if mode is None:
            continue
        i, j = np.triu_indices(n, k=int(name == "A"))
        if mode == "sparse":
            count = int(reader.array(1, dtype="<u8")[0])
            index = reader.array(count, dtype="<u8")
            _require(bool(np.all(index < len(i))), "invalid sparse index")
            values = np.zeros(len(i))
            values[index] = reader.array(count)
        elif mode == "int8":
            values = _read_int8(reader, len(i))
        else:
            _require(mode == "full", "invalid bond codec")
            values = reader.array(len(i))
        matrix = np.zeros((n, n))
        matrix[i, j] = values
        matrix[j, i] = values if name == "K" else -values
        bonds[name] = matrix

    c = None
    if "continuation" in h:
        c = SensorContinuation(reader.array(d, d), reader.array(n), reader.array(n),
                               **h["continuation"])
    reader.finish()
    return OrganismSnapshot(frame, AffineGaugePacket(R, b), h["physical_time"], delta,
                            continuation=c, approximate=h["approximate"], **bonds)


@dataclass(frozen=True)
class OrganismBank:
    """A shared birth atlas, with each visit keyed separately from the KV page IDs."""

    frame: OrganismFrame  # Z_birth in calibration coordinates, axes are identity
    axes: Float64Array    # ordered calibration rows in the receiver's coordinates
    records: dict[str, bytes]

    @classmethod
    def single(cls, visit: str, snapshot: OrganismSnapshot, encoding: OrganismEncoding) -> OrganismBank:
        axes = snapshot.frame.calibration_axes
        canonical = snapshot.rebase(axes, snapshot.frame.reference_frame)
        f = canonical.frame
        frame = OrganismFrame(f.reference_frame, f.anchor_ids, f.Z_birth, np.eye(len(axes)))
        data = _encode(canonical, encoding)
        _decode(data, frame)  # validate before publication
        return cls(frame, axes, {_name(visit): data})

    def wake(self, visit: str) -> OrganismSnapshot:
        _require(visit in self.records, "unknown organism visit")
        return _decode(self.records[visit], self.frame).rebase(self.axes.T, self.frame.reference_frame)

    def merge(self, other: OrganismBank) -> OrganismBank:
        _require(self.frame.reference_frame == other.frame.reference_frame
                 and self.frame.anchor_ids == other.frame.anchor_ids
                 and np.array_equal(self.axes, other.axes)
                 and np.allclose(self.frame.Z_birth, other.frame.Z_birth, rtol=0, atol=1e-14),
                 "incompatible organism frame, ordered anchor IDs or birth sites")
        _require(self.records.keys().isdisjoint(other.records), "duplicate organism visit")
        return OrganismBank(self.frame, self.axes, {**self.records, **other.records})

    def pack(self, axes: Float64Array) -> bytes:
        _require(np.array_equal(axes, self.axes), "expected this bank's calibration axes")
        header = dict(version=1, reference_frame=self.frame.reference_frame,
                      anchor_ids=self.frame.anchor_ids,
                      visits=[[key, len(value)] for key, value in self.records.items()])
        return _pack(header, [_full(self.frame.Z_birth), *self.records.values()])

    @classmethod
    def unpack(cls, data: bytes, axes: Float64Array, reference_frame: str | None) -> OrganismBank:
        try:
            reader = _Reader(data)
            h = reader.header
            _require(h["version"] == 1 and h["visits"], "unsupported or empty organism bank")
            source = _name(h["reference_frame"])
            ids = tuple(h["anchor_ids"])
            axes = _axes(axes)
            frame = OrganismFrame(source if reference_frame is None else reference_frame,
                                  ids, reader.array(len(ids), len(axes)), np.eye(len(axes)))
            records = {}
            for key, length in h["visits"]:
                _require(_name(key) not in records, "duplicate organism visit")
                block = reader.take(length).tobytes()
                _decode(block, frame)
                records[key] = block
            reader.finish()
            return cls(frame, axes, records)
        except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            raise ValueError("malformed organism bank") from exc
