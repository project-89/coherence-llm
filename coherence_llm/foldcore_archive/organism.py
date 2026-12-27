"""Site-labelled organism checkpoints. Row clouds use the column action R h + z."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
from typing import Any

import numpy as np

from .contracts import Float64Array, _require
from .path_transport import AffineGaugePacket, _immutable, _real
from .portable_o_d_codec import verify_orthogonal_matrix


def _name(value: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), "expected a nonempty name")
    return value


def _array(value: Float64Array, shape: tuple[int, ...]) -> Float64Array:
    a = _real(value)
    _require(a.shape == shape, f"expected {shape}, got {a.shape}")
    return _immutable(a)


def _axes(value: Float64Array) -> Float64Array:
    axes = _real(value)
    verify_orthogonal_matrix(axes, tol=1e-12)
    return _immutable(axes)


@dataclass(frozen=True, eq=False)
class OrganismFrame:
    """Ordered birth sites and an ordered orthonormal row basis in the local chart."""

    reference_frame: str
    anchor_ids: tuple[str, ...]
    Z_birth: Float64Array
    calibration_axes: Float64Array

    def __post_init__(self) -> None:
        _name(self.reference_frame)
        _require(not isinstance(self.anchor_ids, str), "expected site names")
        ids = tuple(_name(i) for i in self.anchor_ids)
        _require(len(ids) > 0 and len(set(ids)) == len(ids), "empty or duplicate anchor IDs")
        axes = _axes(self.calibration_axes)
        object.__setattr__(self, "anchor_ids", ids)
        object.__setattr__(self, "calibration_axes", axes)
        object.__setattr__(self, "Z_birth", _array(self.Z_birth, (len(ids), len(axes))))

    def rebase(self, Q: Float64Array, reference_frame: str) -> OrganismFrame:
        q = _axes(Q)
        return OrganismFrame(reference_frame, self.anchor_ids, self.Z_birth @ q.T,
                             self.calibration_axes @ q.T)


def fit_rigid_packet(birth: Float64Array, experienced: Float64Array) -> AffineGaugePacket:
    """Least-squares shared proper motion. The endpoint fit need not be the historical path."""
    x, y = _real(birth), _real(experienced)
    _require(x.shape == y.shape and x.ndim == 2 and len(x) > 0 and x.shape[1] >= 2,
             "expected matching nonempty row clouds")
    mx, my = x.mean(axis=0), y.mean(axis=0)
    u, _, vt = np.linalg.svd((y - my).T @ (x - mx))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    r = u @ vt
    return AffineGaugePacket(r, my - r @ mx)


@dataclass(frozen=True, eq=False)
class SensorContinuation:
    """Track A integrator state. Neither elapsed time nor the affine action determines it."""

    P_hist: Float64Array
    f_site: Float64Array
    s_site: Float64Array
    eps_anc: float
    ticks: int
    total_step_caps: int
    total_info_gain: float
    config_json: str

    def __post_init__(self) -> None:
        for name in ("P_hist", "f_site", "s_site"):
            object.__setattr__(self, name, _immutable(_real(getattr(self, name))))
        _require(math.isfinite(self.eps_anc) and self.eps_anc > 0
                 and math.isfinite(self.total_info_gain), "invalid integrator scalars")
        for counter in (self.ticks, self.total_step_caps):
            _require(type(counter) is int and counter >= 0, "invalid counter")
        _require(isinstance(json.loads(self.config_json), dict), "expected sensor configuration")

    def rebase(self, Q: Float64Array) -> SensorContinuation:
        p = Q @ self.P_hist @ Q.T
        return replace(self, P_hist=0.5 * (p + p.T))


@dataclass(frozen=True, eq=False)
class OrganismSnapshot:
    """Optional residuals and site-indexed bonds. Missing data remain explicitly absent."""

    frame: OrganismFrame
    packet: AffineGaugePacket
    physical_time: float
    delta_Z: Float64Array | None = None
    K: Float64Array | None = None
    A: Float64Array | None = None
    continuation: SensorContinuation | None = None
    approximate: bool = False

    def __post_init__(self) -> None:
        n, d = self.frame.Z_birth.shape
        _require(isinstance(self.packet, AffineGaugePacket) and len(self.packet.z) == d,
                 "incompatible cumulative packet")
        _require(math.isfinite(self.physical_time) and self.physical_time >= 0,
                 "invalid physical time")
        object.__setattr__(self, "physical_time", float(self.physical_time))
        if self.delta_Z is not None:
            object.__setattr__(self, "delta_Z", _array(self.delta_Z, (n, d)))
        for name, sign in (("K", 1), ("A", -1)):
            value = getattr(self, name)
            if value is not None:
                matrix = _array(value, (n, n))
                _require(np.array_equal(matrix.T, sign * matrix), f"wrong {name} symmetry")
                object.__setattr__(self, name, matrix)
        c = self.continuation
        if c is not None:
            _require(self.K is not None and self.A is not None and self.delta_Z is not None,
                     "sensor continuation requires residual and both bonds")
            _require(c.P_hist.shape == (d, d) and np.array_equal(c.P_hist, c.P_hist.T)
                     and c.f_site.shape == c.s_site.shape == (n,), "invalid sensor history")
            _require(bool(np.all(self.K >= 0)) and not np.any(np.diag(self.K)),
                     "sensor K must be nonnegative with zero diagonal")

    @classmethod
    def capture(cls, frame: OrganismFrame, sensor: Any,
                packet: AffineGaugePacket | None = None) -> OrganismSnapshot:
        """Copy a living perturbation sensor without importing its implementation."""
        if packet is None:
            packet = fit_rigid_packet(frame.Z_birth, sensor.Z)
        z = _array(sensor.Z, frame.Z_birth.shape)
        residual = z - (frame.Z_birth @ packet.R.T + packet.z)
        c = SensorContinuation(sensor.P_hist, sensor.f_site, sensor.s_site, sensor.eps_anc,
                               sensor.ticks, sensor.total_step_caps, sensor.total_info_gain,
                               json.dumps(asdict(sensor.config), sort_keys=True,
                                          separators=(",", ":"), allow_nan=False))
        return cls(frame, packet, sensor.sim_time, residual, sensor.K, sensor.A, c)

    def coordinates(self) -> Float64Array:
        z = self.frame.Z_birth @ self.packet.R.T + self.packet.z
        return z if self.delta_Z is None else z + self.delta_Z

    def rebase(self, Q: Float64Array, reference_frame: str) -> OrganismSnapshot:
        """Change ambient coordinates only. Site bonds and traces keep both indices."""
        return replace(self, frame=self.frame.rebase(Q, reference_frame),
                       packet=self.packet.rebase(Q),
                       delta_Z=None if self.delta_Z is None else self.delta_Z @ Q.T,
                       continuation=None if self.continuation is None else self.continuation.rebase(Q))

    def wake_sensor(self, sensor_type: type, config_type: type, *, allow_lossy: bool = False) -> Any:
        """Create a fresh Track A sensor via caller-provided constructors."""
        c = self.continuation
        _require(c is not None, "no sensor continuation in this record")
        _require(not self.approximate or allow_lossy, "lossy wake requires allow_lossy=True")
        config = config_type(**json.loads(c.config_json))
        sensor = sensor_type(self.coordinates(), self.K.copy(), config=config)
        sensor.A = self.A.copy()
        for name in ("P_hist", "f_site", "s_site"):
            setattr(sensor, name, getattr(c, name).copy())
        for name in ("eps_anc", "ticks", "total_step_caps", "total_info_gain"):
            setattr(sensor, name, getattr(c, name))
        sensor.sim_time = self.physical_time
        return sensor
