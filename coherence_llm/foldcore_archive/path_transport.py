"""Chronological, column-vector transport (Coherence Core PathArchive / PathLift).

A packet is a geometric action. Only an independently supplied PathManifest
checked against live pages establishes coverage. Neither contains a receiver,
learning rule or dwell history from which a PathClock update could be inferred.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Iterable

import numpy as np

from .contracts import Float64Array, _require
from .portable_o_d_codec import verify_orthogonal_matrix


def _real(x: Float64Array) -> Float64Array:
    a = np.asarray(x)
    _require(a.dtype.kind in "fiu", "expected real coordinates")
    a = np.asarray(a, dtype=np.float64)
    _require(bool(np.isfinite(a).all()), "non-finite coordinates")
    return a


def _vector(x: Float64Array, dim: int) -> Float64Array:
    v = _real(x)
    _require(v.shape == (dim,), f"expected vector of dimension {dim}")
    return v


def _frame(x: Float64Array) -> Float64Array:
    q = _real(x)
    verify_orthogonal_matrix(q)
    return q


def _immutable(a: Float64Array) -> Float64Array:
    # A bytes buffer also prevents re-enabling WRITEABLE on cached packets.
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


@dataclass(frozen=True, eq=False)
class AffineGaugePacket:
    """The action h ↦ R h + z. Endpoint chart changes can have either parity."""

    R: Float64Array
    z: Float64Array

    def __post_init__(self) -> None:
        r = _frame(self.R)
        object.__setattr__(self, "R", _immutable(r))
        object.__setattr__(self, "z", _immutable(_vector(self.z, len(r))))

    @classmethod
    def from_pre_injection(cls, R: Float64Array, x: Float64Array) -> AffineGaugePacket:
        """Translate the Living Mind convention R(h + x) into post-rotation coordinates."""
        r = _real(R)
        _require(r.ndim == 2, "expected matrix")
        return cls(r, r @ _vector(x, r.shape[1]))

    def apply(self, h: Float64Array) -> Float64Array:
        return _real(self.R @ _vector(h, len(self.z)) + self.z)

    def after(self, older: AffineGaugePacket) -> AffineGaugePacket:
        return AffineGaugePacket(self.R @ older.R, self.apply(older.z))

    def localize(self, Q_in: Float64Array, Q_out: Float64Array) -> AffineGaugePacket:
        src, dst = _frame(Q_in), _frame(Q_out)
        return AffineGaugePacket(dst @ self.R @ src.T, dst @ self.z)

    def rebase(self, Q: Float64Array) -> AffineGaugePacket:
        return self.localize(Q, Q)


def fold_packets(packets: Iterable[AffineGaugePacket], dim: int) -> AffineGaugePacket:
    """Replay oldest first. The empty algebraic product is the identity."""
    _require(type(dim) is int and dim >= 2, "invalid dimension")
    r, z = np.eye(dim), np.zeros(dim)
    for p in packets:
        _require(isinstance(p, AffineGaugePacket) and len(p.z) == dim, "missing or incompatible packet")
        r, z = p.R @ r, p.R @ z + p.z
    return AffineGaugePacket(r, z)


def relative_loop(p: AffineGaugePacket, q: AffineGaugePacket) -> Float64Array:
    """Linear holonomy at the source for paths with the same endpoint charts."""
    return q.R.T @ p.R


def _mirror(u: Float64Array) -> Float64Array:
    den = float(u @ u)
    _require(den > 1e-12, "near-antipodal edge requires a choice of plane")
    return np.eye(len(u)) - 2.0 * np.outer(u, u) / den


def spherical_turn(a: Float64Array, b: Float64Array) -> Float64Array:
    """Proper turn on the plane of consecutive unit observations."""
    a = _real(a)
    _require(a.ndim == 1 and a.size >= 2, "expected a direction")
    b = _vector(b, len(a))
    for v in (a, b):
        _require(abs(float(v @ v) - 1.0) <= 1e-10, "expected unit observations")
    r = _mirror(a + b) @ _mirror(a)
    verify_orthogonal_matrix(r, require_special=True)
    _require(float(np.linalg.norm(r @ a - b)) <= 1e-9, "ill-conditioned turn")
    return r


def spherical_transport(rows: Float64Array) -> AffineGaugePacket:
    """Carry a vector through ordered observations, including every intervening edge."""
    x = _real(rows)
    _require(x.ndim == 2 and len(x) >= 1 and x.shape[1] >= 2, "invalid trajectory")
    _require(abs(float(x[0] @ x[0]) - 1.0) <= 1e-10, "expected unit observations")
    r = np.eye(x.shape[1])
    for a, b in zip(x[:-1], x[1:]):
        r = spherical_turn(a, b) @ r
    return AffineGaugePacket(r, np.zeros(x.shape[1]))


def _index(value: int) -> bool:
    return type(value) is int and value >= 0


def _finite(value: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class PathBoundary:
    """An event at a step boundary. Observation IDs denote events, not topic labels."""

    stream_id: str
    revision: int
    position: int
    clock: float
    frame: str
    observation_id: str

    def __post_init__(self) -> None:
        for name in (self.stream_id, self.frame, self.observation_id):
            _require(isinstance(name, str) and bool(name.strip()), "missing boundary identity")
        _require(_index(self.revision) and _index(self.position), "invalid revision or position")
        _require(_finite(self.clock) and self.clock >= 0, "invalid clock")


@dataclass(frozen=True)
class PathSpan:
    """Independent writer evidence for one page covering [start.position, end.position).

    Count only accepted transitions, excluding padding and any shared observation.
    Use the intended boundaries even when a writer clips a span.
    """

    page_id: int
    start: PathBoundary
    end: PathBoundary
    accepted_steps: int
    support: float
    payload_sha256: str

    def __post_init__(self) -> None:
        a, b = self.start, self.end
        _require(isinstance(a, PathBoundary) and isinstance(b, PathBoundary), "missing boundary")
        _require(a.stream_id == b.stream_id and a.revision == b.revision, "mixed stream or revision")
        _require(_index(self.page_id) and _index(self.accepted_steps), "invalid page or count")
        _require(b.position - a.position == self.accepted_steps > 0, "clipped or empty span")
        _require(b.clock >= a.clock and _finite(self.support) and self.support > 0, "invalid clock or support")
        digest = self.payload_sha256
        _require(isinstance(digest, str) and len(digest) == 64 and
                 all(c in "0123456789abcdef" for c in digest), "invalid page digest")


@dataclass(frozen=True)
class PathManifest:
    """Bind the requested extent and order to every span, independently of radar order."""

    start: PathBoundary
    end: PathBoundary
    ordered_ids: tuple[int, ...]
    spans: tuple[PathSpan, ...]

    def __post_init__(self) -> None:
        _require(isinstance(self.start, PathBoundary) and isinstance(self.end, PathBoundary),
                 "expected typed path endpoints")
        ids = self.ordered_ids
        _require(isinstance(ids, tuple) and bool(ids) and all(_index(i) for i in ids), "invalid page IDs")
        _require(len(set(ids)) == len(ids), "duplicate page")
        _require(isinstance(self.spans, tuple) and len(self.spans) == len(ids), "incomplete path")
        cursor = self.start
        for pid, span in zip(ids, self.spans):
            _require(isinstance(span, PathSpan) and span.page_id == pid, "wrong page order")
            _require(span.start == cursor, "discontinuous boundary")
            cursor = span.end
        _require(cursor == self.end, "wrong endpoint")

    @property
    def elapsed_time(self) -> float:
        return self.end.clock - self.start.clock

    @property
    def sha256(self) -> str:
        """Cache key over boundaries, order, support and exact page payload digests."""
        data = json.dumps(asdict(self), separators=(",", ":"), sort_keys=True, allow_nan=False)
        return hashlib.sha256(data.encode()).hexdigest()
