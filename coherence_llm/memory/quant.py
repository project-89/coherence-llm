"""Audited cold-shadow KIVI quantization, exact 3-bit bit-packing, contiguous arenas, and IR radar packing.

Implements:
  * Exact sub-byte bit-packing along the head dimension (e.g., 8 x 3-bit values -> 3 uint8 bytes,
    exact 3.000 bits/elem; 2 x 4-bit -> 1 byte; 4 x 2-bit -> 1 byte; 8 x 1-bit -> 1 byte),
    bringing real resident PyTorch cold archive memory down to the theoretical packed floor.
  * Group-wise KIVI (per-channel keys across ``group_size`` tokens, per-token values
    across head dims) with real bit-packed uint8 storage + float16 scales (Gate 11A-v2 / 15 / 16A).
  * Contiguous ``PackedKIVIArena`` (dim 0 = block_idx) eliminating Python per-block list stacking
    and enabling direct O(1) indexing from compiled C++17 and fused Triton CUDA kernels.
  * Clean 4-bit masked radar quantization (Gate 15 / Gate 16A): min/max computed
    strictly over active IR dims and UV dims hard-zeroed AFTER dequantization so
    ``max|UV_after_quant| == 0.0`` always holds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterator

import torch

from coherence_llm.memory.native_kivi import unpack_kivi3_arena_cpu_native


def packed_dim_size(orig_dim: int, n_bits: int) -> int:
    """Byte width of ``orig_dim`` elements bit-packed at ``n_bits`` bits/element."""
    if n_bits == 6:
        return ((orig_dim + 3) // 4) * 3
    if n_bits == 3:
        return ((orig_dim + 7) // 8) * 3
    if n_bits == 4:
        return (orig_dim + 1) // 2
    if n_bits == 2:
        return (orig_dim + 3) // 4
    if n_bits == 1:
        return (orig_dim + 7) // 8
    return orig_dim


def bitpack_last_dim(codes: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Losslessly bit-pack integer codes in ``[0, 2^n_bits - 1]`` along the last dimension into ``uint8``."""
    c = codes.to(torch.uint8)
    d = int(c.shape[-1])
    prefix = c.shape[:-1]
    if n_bits == 8:
        return c
    if n_bits == 6:
        pad = (4 - (d % 4)) % 4
        if pad > 0:
            c = torch.cat([c, torch.zeros((*prefix, pad), dtype=torch.uint8, device=c.device)], dim=-1)
        g = c.reshape(*prefix, -1, 4) & 0x3F
        b0 = g[..., 0] | ((g[..., 1] & 0x03) << 6)
        b1 = (g[..., 1] >> 2) | ((g[..., 2] & 0x0F) << 4)
        b2 = (g[..., 2] >> 4) | (g[..., 3] << 2)
        return torch.stack((b0, b1, b2), dim=-1).reshape(*prefix, -1).contiguous()
    if n_bits == 3:
        pad = (8 - (d % 8)) % 8
        if pad > 0:
            c = torch.cat([c, torch.zeros((*prefix, pad), dtype=torch.uint8, device=c.device)], dim=-1)
        g = c.reshape(*prefix, -1, 8)
        b0 = g[..., 0] | (g[..., 1] << 3) | ((g[..., 2] & 0x03) << 6)
        b1 = (g[..., 2] >> 2) | (g[..., 3] << 1) | (g[..., 4] << 4) | ((g[..., 5] & 0x01) << 7)
        b2 = (g[..., 5] >> 1) | (g[..., 6] << 2) | (g[..., 7] << 5)
        return torch.stack((b0, b1, b2), dim=-1).reshape(*prefix, -1).contiguous()
    if n_bits == 4:
        pad = d % 2
        if pad > 0:
            c = torch.cat([c, torch.zeros((*prefix, pad), dtype=torch.uint8, device=c.device)], dim=-1)
        g = c.reshape(*prefix, -1, 2)
        return ((g[..., 0] & 0x0F) | ((g[..., 1] & 0x0F) << 4)).contiguous()
    if n_bits == 2:
        pad = (4 - (d % 4)) % 4
        if pad > 0:
            c = torch.cat([c, torch.zeros((*prefix, pad), dtype=torch.uint8, device=c.device)], dim=-1)
        g = c.reshape(*prefix, -1, 4)
        return (
            (g[..., 0] & 0x03)
            | ((g[..., 1] & 0x03) << 2)
            | ((g[..., 2] & 0x03) << 4)
            | ((g[..., 3] & 0x03) << 6)
        ).contiguous()
    if n_bits == 1:
        pad = (8 - (d % 8)) % 8
        if pad > 0:
            c = torch.cat([c, torch.zeros((*prefix, pad), dtype=torch.uint8, device=c.device)], dim=-1)
        g = c.reshape(*prefix, -1, 8)
        out = g[..., 0] & 1
        for i in range(1, 8):
            out = out | ((g[..., i] & 1) << i)
        return out.contiguous()
    return c


def bitunpack_last_dim(packed: torch.Tensor, n_bits: int, orig_dim: int) -> torch.Tensor:
    """Losslessly unpack ``bitpack_last_dim`` output back to ``[..., orig_dim]`` ``uint8``."""
    p = packed.to(torch.uint8)
    prefix = p.shape[:-1]
    if n_bits == 8:
        return p[..., :orig_dim]
    if n_bits == 6:
        g = p.reshape(*prefix, -1, 3)
        b0, b1, b2 = g[..., 0], g[..., 1], g[..., 2]
        q0 = b0 & 0x3F
        q1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
        q2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
        q3 = (b2 >> 2) & 0x3F
        return torch.stack((q0, q1, q2, q3), dim=-1).reshape(*prefix, -1)[..., :orig_dim]
    if n_bits == 3:
        g = p.reshape(*prefix, -1, 3)
        b0, b1, b2 = g[..., 0], g[..., 1], g[..., 2]
        q0 = b0 & 0x07
        q1 = (b0 >> 3) & 0x07
        q2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
        q3 = (b1 >> 1) & 0x07
        q4 = (b1 >> 4) & 0x07
        q5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
        q6 = (b2 >> 2) & 0x07
        q7 = (b2 >> 5) & 0x07
        out = torch.stack((q0, q1, q2, q3, q4, q5, q6, q7), dim=-1).reshape(*prefix, -1)
        return out[..., :orig_dim]
    if n_bits == 4:
        q0 = p & 0x0F
        q1 = (p >> 4) & 0x0F
        return torch.stack((q0, q1), dim=-1).reshape(*prefix, -1)[..., :orig_dim]
    if n_bits == 2:
        q0 = p & 0x03
        q1 = (p >> 2) & 0x03
        q2 = (p >> 4) & 0x03
        q3 = (p >> 6) & 0x03
        return torch.stack((q0, q1, q2, q3), dim=-1).reshape(*prefix, -1)[..., :orig_dim]
    if n_bits == 1:
        bits = [((p >> i) & 1) for i in range(8)]
        return torch.stack(bits, dim=-1).reshape(*prefix, -1)[..., :orig_dim]
    return p[..., :orig_dim]


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def walsh_hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard transform ``H @ x`` along the last dimension (power-of-2)."""
    d = int(x.shape[-1])
    if not _is_power_of_two(d):
        raise ValueError(f"Walsh-Hadamard transform requires power-of-2 last dim, got {d}")
    y = x.float()
    if d == 1:
        return y
    orig_shape = y.shape
    h = 1
    while h < d:
        y = y.reshape(*orig_shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(orig_shape)
        h *= 2
    return y * (1.0 / math.sqrt(float(d)))


# Exact optimal Lloyd-Max centroids & decision boundaries for N(0, 1) (zero-mean unit-variance Gaussian)
_LLOYD_MAX_CENTROIDS_F32: dict[int, tuple[float, ...]] = {
    2: (-1.5104176, -0.4527800, 0.4527800, 1.5104176),
    3: (-2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457),
    4: (
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
        0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
    ),
}


def _lloyd_max_tables(n_bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if n_bits not in _LLOYD_MAX_CENTROIDS_F32:
        raise ValueError(f"hadamard_lm codec supports n_bits in (2, 3, 4), got {n_bits}")
    c = torch.tensor(_LLOYD_MAX_CENTROIDS_F32[n_bits], device=device, dtype=torch.float32)
    b = 0.5 * (c[:-1] + c[1:])
    return c, b


def _deterministic_rht_signs(n_kv: int, length: int, *, seed: int, salt: int, device: torch.device) -> torch.Tensor:
    """Device-independent deterministic +-1 RHT signs (generated on CPU for bit-exact cross-device parity)."""
    gen = torch.Generator(device="cpu").manual_seed((int(seed) * 1000003 + int(salt)) & 0x7FFFFFFF)
    s = torch.randint(0, 2, (n_kv, length), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
    return s.to(device=device)


@dataclass
class PackedKIVIBlock:
    """Compressed cold-shadow block stored in bit-packed uint8 + float16 scales (or exact fallback)."""

    n_bits: int | None
    group_size: int
    n_tokens: int
    # Exact lossless path (when n_bits is None or >= 16)
    k_exact: torch.Tensor | None = None
    v_exact: torch.Tensor | None = None
    # Quantized path (bit-packed or unpacked uint8 codes + float16 min/scale; min=None for hadamard_lm)
    k_codes: torch.Tensor | None = None   # [B_batch, n_kv, n_g, g_eff, d_packed or d_h] uint8
    k_min: torch.Tensor | None = None     # [B_batch, n_kv, n_g, 1, d_h] float16 (None for hadamard_lm)
    k_scale: torch.Tensor | None = None   # [B_batch, n_kv, n_g, 1, d_h] float16
    v_codes: torch.Tensor | None = None   # [B_batch, n_kv, n_tok, d_packed or d_h] uint8
    v_min: torch.Tensor | None = None     # [B_batch, n_kv, n_tok, 1] float16 (None for hadamard_lm)
    v_scale: torch.Tensor | None = None   # [B_batch, n_kv, n_tok, 1] float16
    k_pad: int = 0
    bit_packed: bool = False
    head_dim: int = 0
    v_head_dim: int = 0
    codec: str = "kivi"                   # "kivi" (min/scale uniform) | "hadamard_lm" (RHT_T(K)+RHT_D(V) + N(0,1) Lloyd-Max)
    rotate_seed: int = 1337

    def resolved_head_dim(self) -> int:
        if self.head_dim > 0:
            return self.head_dim
        if self.k_scale is not None:
            return int(self.k_scale.shape[-1])
        if self.k_min is not None:
            return int(self.k_min.shape[-1])
        if self.k_exact is not None:
            return int(self.k_exact.shape[-1])
        if self.v_codes is not None:
            return int(self.v_codes.shape[-1])
        return 0

    def resolved_v_head_dim(self) -> int:
        if self.v_head_dim > 0:
            return self.v_head_dim
        if self.v_exact is not None:
            return int(self.v_exact.shape[-1])
        if not self.bit_packed and self.v_codes is not None:
            return int(self.v_codes.shape[-1])
        return self.resolved_head_dim()

    @property
    def theoretical_packed_bytes(self) -> int:
        """Exact bit-packed cold archive size (n_bits payload + FP16 scale/min metadata)."""
        if self.n_bits is None or self.n_bits >= 16:
            assert self.k_exact is not None and self.v_exact is not None
            return int(
                self.k_exact.numel() * self.k_exact.element_size()
                + self.v_exact.numel() * self.v_exact.element_size()
            )
        assert self.k_codes is not None and self.v_codes is not None
        assert self.k_scale is not None and self.v_scale is not None
        b, n_kv = int(self.v_codes.shape[0]), int(self.v_codes.shape[1])
        d_k = self.resolved_head_dim()
        d_v = self.resolved_v_head_dim()
        n_elems = b * n_kv * self.n_tokens * (d_k + d_v)
        payload = math.ceil(n_elems * self.n_bits / 8.0)
        meta = sum(
            int(t.numel() * t.element_size())
            for t in (self.k_min, self.k_scale, self.v_min, self.v_scale)
            if t is not None
        )
        return int(payload + meta)

    @property
    def resident_tensor_bytes(self) -> int:
        """Actual PyTorch tensor memory currently allocated in RAM/VRAM (bit-packed when bit_packed=True)."""
        total = 0
        for t in (
            self.k_exact,
            self.v_exact,
            self.k_codes,
            self.k_min,
            self.k_scale,
            self.v_codes,
            self.v_min,
            self.v_scale,
        ):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total


def pack_kivi_groupwise(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    n_bits: int | None = 3,
    group_size: int = 64,
    offload_to_cpu: bool = True,
    bit_pack: bool = True,
    codec: str = "kivi",
    rotate_seed: int = 1337,
) -> PackedKIVIBlock:
    """Pack a cold KV chunk ``[B, n_kv, T, d_h]`` using group-wise KIVI or ``hadamard_lm``.

    In ``codec="kivi"``, keys are quantized per-channel along token groups of size
    ``min(group_size, T)`` and values per-token along ``d_h`` using uniform min/scale.
    In ``codec="hadamard_lm"`` (``n_bits in (2, 3, 4)``), keys undergo an orthogonal
    Randomized Walsh-Hadamard Transform along the token-group axis (``RHT_T``) and values
    along the head-dim axis (``RHT_D``), then quantize with optimal N(0,1) Lloyd-Max
    codebooks and a single FP16 RMS scale per group (zero extra rotation bytes, half
    the scale metadata).
    """
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, n_kv, T, d_h] tensors, got {k.shape} and {v.shape}")
    if codec not in ("kivi", "hadamard_lm"):
        raise ValueError(f"Unsupported cold codec {codec!r}; expected 'kivi' or 'hadamard_lm'")
    B_batch, n_kv, T_len, d_h = k.shape
    d_v = int(v.shape[-1])
    target_dev = torch.device("cpu") if offload_to_cpu else k.device

    if n_bits is None or n_bits >= 16:
        return PackedKIVIBlock(
            n_bits=n_bits,
            group_size=group_size,
            n_tokens=T_len,
            k_exact=k.detach().to(device=target_dev),
            v_exact=v.detach().to(device=target_dev),
            bit_packed=False,
            head_dim=d_h,
            v_head_dim=d_v,
            codec=codec,
            rotate_seed=int(rotate_seed),
        )

    if not (1 <= n_bits <= 8):
        raise ValueError(f"n_bits must be in [1, 8] or None/16, got {n_bits}")

    g_eff = min(group_size, T_len)
    pad = (g_eff - (T_len % g_eff)) % g_eff
    kf = k.detach().float()
    if pad > 0:
        kf = torch.cat([kf, kf[:, :, -1:, :].expand(B_batch, n_kv, pad, d_h)], dim=2)
    n_g = (T_len + pad) // g_eff
    kf_g = kf.reshape(B_batch, n_kv, n_g, g_eff, d_h)
    vf = v.detach().float()

    k_min_t: torch.Tensor | None
    v_min_t: torch.Tensor | None
    if codec == "hadamard_lm":
        if not (_is_power_of_two(g_eff) and _is_power_of_two(d_v)):
            raise ValueError(
                f"hadamard_lm requires power-of-2 group length and v_head_dim, got g_eff={g_eff}, d_v={d_v}"
            )
        _, bounds = _lloyd_max_tables(n_bits, kf_g.device)
        s_t = _deterministic_rht_signs(n_kv, g_eff, seed=rotate_seed, salt=11, device=kf_g.device).view(1, n_kv, 1, g_eff, 1)
        s_d = _deterministic_rht_signs(n_kv, d_v, seed=rotate_seed, salt=29, device=vf.device).view(1, n_kv, 1, d_v)
        # Rotate K along token-group dim g_eff (preserves per-channel outlier isolation!)
        k_rot = walsh_hadamard_transform((kf_g * s_t).transpose(-2, -1)).transpose(-2, -1)
        ksc_f16 = k_rot.pow(2).mean(dim=3, keepdim=True).sqrt().clamp_min(1e-6).to(torch.float16)
        ksc = ksc_f16.float()
        k_codes = torch.bucketize((k_rot / ksc).contiguous(), bounds).to(torch.uint8)
        k_min_t = None

        # Rotate V along head_dim d_v (spreads channel outliers isotropically!)
        v_rot = walsh_hadamard_transform(vf * s_d)
        vsc_f16 = v_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6).to(torch.float16)
        vsc = vsc_f16.float()
        v_codes = torch.bucketize(v_rot / vsc, bounds).to(torch.uint8)
        v_min_t = None
    else:
        qlevels = float((1 << n_bits) - 1)
        kmin = kf_g.amin(dim=3, keepdim=True)
        kmax = kf_g.amax(dim=3, keepdim=True)
        ksc = (kmax - kmin).clamp_min(1e-8) / qlevels
        k_codes = torch.round((kf_g - kmin) / ksc).clamp(0.0, qlevels).to(torch.uint8)
        k_min_t = kmin.to(device=target_dev, dtype=torch.float16)

        vmin = vf.amin(dim=-1, keepdim=True)
        vmax = vf.amax(dim=-1, keepdim=True)
        vsc = (vmax - vmin).clamp_min(1e-8) / qlevels
        v_codes = torch.round((vf - vmin) / vsc).clamp(0.0, qlevels).to(torch.uint8)
        v_min_t = vmin.to(device=target_dev, dtype=torch.float16)

    do_bp = bool(bit_pack and n_bits in (1, 2, 3, 4))
    if do_bp:
        k_codes = bitpack_last_dim(k_codes, n_bits)
        v_codes = bitpack_last_dim(v_codes, n_bits)

    return PackedKIVIBlock(
        n_bits=n_bits,
        group_size=g_eff,
        n_tokens=T_len,
        k_codes=k_codes.to(device=target_dev),
        k_min=k_min_t,
        k_scale=ksc.to(device=target_dev, dtype=torch.float16),
        v_codes=v_codes.to(device=target_dev),
        v_min=v_min_t,
        v_scale=vsc.to(device=target_dev, dtype=torch.float16),
        k_pad=pad,
        bit_packed=do_bp,
        head_dim=d_h,
        v_head_dim=d_v,
        codec=codec,
        rotate_seed=int(rotate_seed),
    )


def unpack_kivi_groupwise(
    packed: PackedKIVIBlock,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a ``PackedKIVIBlock`` back to ``[B, n_kv, T, d_h]`` on target device/dtype."""
    if packed.n_bits is None or packed.n_bits >= 16:
        assert packed.k_exact is not None and packed.v_exact is not None
        dev = torch.device(device) if device is not None else packed.k_exact.device
        return packed.k_exact.to(device=dev, dtype=dtype), packed.v_exact.to(device=dev, dtype=dtype)

    assert packed.k_codes is not None and packed.v_codes is not None
    assert packed.k_scale is not None and packed.v_scale is not None
    dev = torch.device(device) if device is not None else packed.k_codes.device
    d_h = packed.resolved_head_dim()
    d_v = packed.resolved_v_head_dim()

    kc_raw = packed.k_codes.to(device=dev)
    vc_raw = packed.v_codes.to(device=dev)
    if packed.bit_packed:
        kc_raw = bitunpack_last_dim(kc_raw, packed.n_bits, d_h)
        vc_raw = bitunpack_last_dim(vc_raw, packed.n_bits, d_v)

    ksc = packed.k_scale.to(device=dev, dtype=torch.float32)
    vsc = packed.v_scale.to(device=dev, dtype=torch.float32)
    if packed.codec == "hadamard_lm":
        cents, _ = _lloyd_max_tables(packed.n_bits, dev)
        n_kv = int(kc_raw.shape[1])
        g_eff = int(kc_raw.shape[3])
        s_t = _deterministic_rht_signs(n_kv, g_eff, seed=packed.rotate_seed, salt=11, device=dev).view(1, n_kv, 1, g_eff, 1)
        s_d = _deterministic_rht_signs(n_kv, d_v, seed=packed.rotate_seed, salt=29, device=dev).view(1, n_kv, 1, d_v)
        k_q = cents[kc_raw.long()] * ksc
        k_unrot = walsh_hadamard_transform(k_q.transpose(-2, -1)).transpose(-2, -1) * s_t
        k_rec = k_unrot.reshape(kc_raw.shape[0], n_kv, -1, d_h)
        if packed.k_pad > 0:
            k_rec = k_rec[:, :, : packed.n_tokens, :]
        v_q = cents[vc_raw.long()] * vsc
        v_rec = walsh_hadamard_transform(v_q) * s_d
        return k_rec.to(dtype=dtype), v_rec.to(dtype=dtype)

    assert packed.k_min is not None and packed.v_min is not None
    kc = kc_raw.to(dtype=torch.float32)
    kmin = packed.k_min.to(device=dev, dtype=torch.float32)
    k_rec = (kc * ksc + kmin).reshape(kc.shape[0], kc.shape[1], -1, kc.shape[-1])
    if packed.k_pad > 0:
        k_rec = k_rec[:, :, : packed.n_tokens, :]

    vc = vc_raw.to(dtype=torch.float32)
    vmin = packed.v_min.to(device=dev, dtype=torch.float32)
    v_rec = vc * vsc + vmin
    return k_rec.to(dtype=dtype), v_rec.to(dtype=dtype)


def ensure_bit_packed_block(blk: PackedKIVIBlock) -> PackedKIVIBlock:
    """Losslessly upgrade an unpacked quantized ``PackedKIVIBlock`` to bit-packed storage."""
    if (
        blk.n_bits in (1, 2, 3, 4)
        and not blk.bit_packed
        and blk.k_codes is not None
        and blk.v_codes is not None
    ):
        d_k = blk.resolved_head_dim()
        d_v = blk.resolved_v_head_dim()
        return PackedKIVIBlock(
            n_bits=blk.n_bits,
            group_size=blk.group_size,
            n_tokens=blk.n_tokens,
            k_codes=bitpack_last_dim(blk.k_codes, blk.n_bits),
            k_min=blk.k_min,
            k_scale=blk.k_scale,
            v_codes=bitpack_last_dim(blk.v_codes, blk.n_bits),
            v_min=blk.v_min,
            v_scale=blk.v_scale,
            k_pad=blk.k_pad,
            bit_packed=True,
            head_dim=d_k,
            v_head_dim=d_v,
            codec=blk.codec,
            rotate_seed=blk.rotate_seed,
        )
    return blk


class PackedKIVIArena:
    """Contiguous block-indexed slab arena for cold ``PackedKIVIBlock`` entries.

    Stores all blocks along ``dim=0`` in pre-allocated contiguous tensors (growing in
    modest +16/+64/+128 increments so allocated resident memory tracks the true bit-packed
    payload closely with bounded capacity slack). Eliminates per-block Python ``torch.stack``
    overhead and exposes raw contiguous pointers for compiled C++17 and fused Triton CUDA kernels.

    Supports sequence operations (``len``, ``bool``, ``[i]``, iteration) for drop-in
    compatibility with existing callers and tests.
    """

    def __init__(self) -> None:
        self.count: int = 0
        self.capacity: int = 0
        self.n_bits: int | None = None
        self.group_size: int = 0
        self.n_tokens: int = 0
        self.k_pad: int = 0
        self.bit_packed: bool = False
        self.head_dim: int = 0
        self.v_head_dim: int = 0
        self.codec: str = "kivi"
        self.rotate_seed: int = 1337
        self.k_exact: torch.Tensor | None = None
        self.v_exact: torch.Tensor | None = None
        self.k_codes: torch.Tensor | None = None   # [cap, B, n_kv, n_g, g_eff, d_k_packed]
        self.k_min: torch.Tensor | None = None     # [cap, B, n_kv, n_g, 1, d_k]
        self.k_scale: torch.Tensor | None = None
        self.v_codes: torch.Tensor | None = None   # [cap, B, n_kv, n_tok, d_v_packed]
        self.v_min: torch.Tensor | None = None     # [cap, B, n_kv, n_tok, 1]
        self.v_scale: torch.Tensor | None = None

    def clear(self) -> None:
        self.__init__()

    def __len__(self) -> int:
        return self.count

    def __bool__(self) -> bool:
        return self.count > 0

    def _grow(self, min_cap: int, sample: PackedKIVIBlock) -> None:
        step = 16 if min_cap <= 64 else (64 if min_cap <= 256 else 128)
        new_cap = ((min_cap + step - 1) // step) * step

        def _realloc(old: torch.Tensor | None, tmpl: torch.Tensor | None) -> torch.Tensor | None:
            if tmpl is None:
                return None
            buf = torch.empty((new_cap, *tmpl.shape), dtype=tmpl.dtype, device=tmpl.device)
            if old is not None and self.count > 0:
                buf[: self.count].copy_(old[: self.count])
            return buf

        if sample.n_bits is None or sample.n_bits >= 16:
            self.k_exact = _realloc(self.k_exact, sample.k_exact)
            self.v_exact = _realloc(self.v_exact, sample.v_exact)
        else:
            self.k_codes = _realloc(self.k_codes, sample.k_codes)
            self.k_min = _realloc(self.k_min, sample.k_min)
            self.k_scale = _realloc(self.k_scale, sample.k_scale)
            self.v_codes = _realloc(self.v_codes, sample.v_codes)
            self.v_min = _realloc(self.v_min, sample.v_min)
            self.v_scale = _realloc(self.v_scale, sample.v_scale)
        self.capacity = new_cap

    def append(self, blk: PackedKIVIBlock) -> None:
        if self.count == 0:
            self.n_bits = blk.n_bits
            self.group_size = blk.group_size
            self.n_tokens = blk.n_tokens
            self.k_pad = blk.k_pad
            self.bit_packed = blk.bit_packed
            self.head_dim = blk.resolved_head_dim()
            self.v_head_dim = blk.resolved_v_head_dim()
            self.codec = blk.codec
            self.rotate_seed = int(blk.rotate_seed)
        else:
            if blk.n_bits != self.n_bits:
                raise ValueError(f"PackedKIVIArena n_bits mismatch: arena={self.n_bits}, block={blk.n_bits}")
            if blk.codec != self.codec or (self.codec != "kivi" and int(blk.rotate_seed) != self.rotate_seed):
                raise ValueError(
                    f"PackedKIVIArena codec mismatch: arena=({self.codec}, {self.rotate_seed}), "
                    f"block=({blk.codec}, {blk.rotate_seed})"
                )
            blk_dk = blk.resolved_head_dim()
            blk_dv = blk.resolved_v_head_dim()
            if blk_dk != self.head_dim or blk_dv != self.v_head_dim:
                raise ValueError(
                    f"PackedKIVIArena head dim mismatch: arena=({self.head_dim}, {self.v_head_dim}), "
                    f"block=({blk_dk}, {blk_dv})"
                )
            if self.n_bits in (1, 2, 3, 4) and blk.bit_packed != self.bit_packed:
                if self.bit_packed and not blk.bit_packed:
                    blk = ensure_bit_packed_block(blk)
                elif not self.bit_packed and blk.bit_packed and blk.k_codes is not None and blk.v_codes is not None:
                    blk = PackedKIVIBlock(
                        n_bits=blk.n_bits,
                        group_size=blk.group_size,
                        n_tokens=blk.n_tokens,
                        k_codes=bitunpack_last_dim(blk.k_codes, self.n_bits, self.head_dim),
                        k_min=blk.k_min,
                        k_scale=blk.k_scale,
                        v_codes=bitunpack_last_dim(blk.v_codes, self.n_bits, self.v_head_dim),
                        v_min=blk.v_min,
                        v_scale=blk.v_scale,
                        k_pad=blk.k_pad,
                        bit_packed=False,
                        head_dim=self.head_dim,
                        v_head_dim=self.v_head_dim,
                        codec=blk.codec,
                        rotate_seed=blk.rotate_seed,
                    )
        if self.count >= self.capacity:
            self._grow(self.count + 1, blk)
        idx = self.count
        if self.n_bits is None or self.n_bits >= 16:
            assert self.k_exact is not None and self.v_exact is not None
            assert blk.k_exact is not None and blk.v_exact is not None
            self.k_exact[idx].copy_(blk.k_exact)
            self.v_exact[idx].copy_(blk.v_exact)
        else:
            assert self.k_codes is not None and self.k_scale is not None
            assert self.v_codes is not None and self.v_scale is not None
            assert blk.k_codes is not None and blk.k_scale is not None
            assert blk.v_codes is not None and blk.v_scale is not None
            self.k_codes[idx].copy_(blk.k_codes)
            if self.k_min is not None and blk.k_min is not None:
                self.k_min[idx].copy_(blk.k_min)
            self.k_scale[idx].copy_(blk.k_scale)
            self.v_codes[idx].copy_(blk.v_codes)
            if self.v_min is not None and blk.v_min is not None:
                self.v_min[idx].copy_(blk.v_min)
            self.v_scale[idx].copy_(blk.v_scale)
        self.count += 1

    def append_blocks_batch(
        self,
        k_blocks: torch.Tensor,
        v_blocks: torch.Tensor,
        *,
        block_size: int,
        n_bits: int | None = 3,
        group_size: int = 64,
        offload_to_cpu: bool = True,
        bit_pack: bool = True,
        codec: str = "kivi",
        rotate_seed: int = 1337,
    ) -> None:
        """Vectorized pack + append of ``N`` contiguous ``block_size``-token blocks in one GPU pass.

        Bit-exact equivalent to calling ``pack_kivi_groupwise`` + ``append`` ``N`` times, while
        eliminating ``N``x Python/CUDA dispatch overhead during bulk prefill archiving.
        """
        if k_blocks.ndim != 4 or v_blocks.ndim != 4:
            raise ValueError(f"Expected 4D [B, n_kv, N*B_blk, d_h] tensors, got {k_blocks.shape} and {v_blocks.shape}")
        if codec not in ("kivi", "hadamard_lm"):
            raise ValueError(f"Unsupported cold codec {codec!r}; expected 'kivi' or 'hadamard_lm'")
        B_batch, n_kv, T_tot, d_h = k_blocks.shape
        d_v = int(v_blocks.shape[-1])
        B_blk = int(block_size)
        if T_tot == 0:
            return
        if T_tot % B_blk != 0:
            raise ValueError(f"T_tot={T_tot} must be a multiple of block_size={B_blk}")
        n_new = T_tot // B_blk
        if n_new == 1:
            self.append(
                pack_kivi_groupwise(
                    k_blocks,
                    v_blocks,
                    n_bits=n_bits,
                    group_size=group_size,
                    offload_to_cpu=offload_to_cpu,
                    bit_pack=bit_pack,
                    codec=codec,
                    rotate_seed=rotate_seed,
                )
            )
            return

        target_dev = torch.device("cpu") if offload_to_cpu else k_blocks.device
        # [B, n_kv, N, B_blk, d] -> [N, B, n_kv, B_blk, d]
        k_nb = k_blocks.detach().reshape(B_batch, n_kv, n_new, B_blk, d_h).permute(2, 0, 1, 3, 4)
        v_nb = v_blocks.detach().reshape(B_batch, n_kv, n_new, B_blk, d_v).permute(2, 0, 1, 3, 4)

        if n_bits is None or n_bits >= 16:
            k_ex = k_nb.to(device=target_dev)
            v_ex = v_nb.to(device=target_dev)
            sample = PackedKIVIBlock(
                n_bits=n_bits,
                group_size=group_size,
                n_tokens=B_blk,
                k_exact=k_ex[0],
                v_exact=v_ex[0],
                bit_packed=False,
                head_dim=d_h,
                v_head_dim=d_v,
                codec=codec,
                rotate_seed=int(rotate_seed),
            )
            if self.count == 0:
                self.n_bits = sample.n_bits
                self.group_size = sample.group_size
                self.n_tokens = sample.n_tokens
                self.k_pad = 0
                self.bit_packed = False
                self.head_dim = d_h
                self.v_head_dim = d_v
                self.codec = codec
                self.rotate_seed = int(rotate_seed)
            else:
                if sample.n_bits != self.n_bits or d_h != self.head_dim or d_v != self.v_head_dim:
                    raise ValueError("PackedKIVIArena metadata mismatch in append_blocks_batch")
            if self.count + n_new > self.capacity:
                self._grow(self.count + n_new, sample)
            assert self.k_exact is not None and self.v_exact is not None
            self.k_exact[self.count : self.count + n_new].copy_(k_ex)
            self.v_exact[self.count : self.count + n_new].copy_(v_ex)
            self.count += n_new
            return

        if not (1 <= n_bits <= 8):
            raise ValueError(f"n_bits must be in [1, 8] or None/16, got {n_bits}")

        g_eff = min(group_size, B_blk)
        pad = (g_eff - (B_blk % g_eff)) % g_eff
        kf = k_nb.float()
        if pad > 0:
            kf = torch.cat([kf, kf[:, :, :, -1:, :].expand(n_new, B_batch, n_kv, pad, d_h)], dim=3)
        n_g = (B_blk + pad) // g_eff
        kf_g = kf.reshape(n_new, B_batch, n_kv, n_g, g_eff, d_h)
        vf = v_nb.float()

        k_min_d: torch.Tensor | None
        v_min_d: torch.Tensor | None
        if codec == "hadamard_lm":
            if not (_is_power_of_two(g_eff) and _is_power_of_two(d_v)):
                raise ValueError(
                    f"hadamard_lm requires power-of-2 group length and v_head_dim, got g_eff={g_eff}, d_v={d_v}"
                )
            _, bounds = _lloyd_max_tables(n_bits, kf_g.device)
            s_t = _deterministic_rht_signs(n_kv, g_eff, seed=rotate_seed, salt=11, device=kf_g.device).view(1, 1, n_kv, 1, g_eff, 1)
            s_d = _deterministic_rht_signs(n_kv, d_v, seed=rotate_seed, salt=29, device=vf.device).view(1, 1, n_kv, 1, d_v)
            k_rot = walsh_hadamard_transform((kf_g * s_t).transpose(-2, -1)).transpose(-2, -1)
            ksc_f16 = k_rot.pow(2).mean(dim=4, keepdim=True).sqrt().clamp_min(1e-6).to(torch.float16)
            ksc = ksc_f16.float()
            k_codes = torch.bucketize((k_rot / ksc).contiguous(), bounds).to(torch.uint8)
            k_min_d = None

            v_rot = walsh_hadamard_transform(vf * s_d)
            vsc_f16 = v_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6).to(torch.float16)
            vsc = vsc_f16.float()
            v_codes = torch.bucketize(v_rot / vsc, bounds).to(torch.uint8)
            v_min_d = None
        else:
            qlevels = float((1 << n_bits) - 1)
            kmin = kf_g.amin(dim=4, keepdim=True)
            kmax = kf_g.amax(dim=4, keepdim=True)
            ksc = (kmax - kmin).clamp_min(1e-8) / qlevels
            k_codes = torch.round((kf_g - kmin) / ksc).clamp(0.0, qlevels).to(torch.uint8)
            k_min_d = kmin.to(device=target_dev, dtype=torch.float16)

            vmin = vf.amin(dim=-1, keepdim=True)
            vmax = vf.amax(dim=-1, keepdim=True)
            vsc = (vmax - vmin).clamp_min(1e-8) / qlevels
            v_codes = torch.round((vf - vmin) / vsc).clamp(0.0, qlevels).to(torch.uint8)
            v_min_d = vmin.to(device=target_dev, dtype=torch.float16)

        do_bp = bool(bit_pack and n_bits in (1, 2, 3, 4))
        if self.count > 0 and n_bits in (1, 2, 3, 4):
            do_bp = self.bit_packed
        if do_bp:
            k_codes = bitpack_last_dim(k_codes, n_bits)
            v_codes = bitpack_last_dim(v_codes, n_bits)

        k_codes_d = k_codes.to(device=target_dev)
        k_scale_d = ksc.to(device=target_dev, dtype=torch.float16)
        v_codes_d = v_codes.to(device=target_dev)
        v_scale_d = vsc.to(device=target_dev, dtype=torch.float16)

        sample = PackedKIVIBlock(
            n_bits=n_bits,
            group_size=g_eff,
            n_tokens=B_blk,
            k_codes=k_codes_d[0],
            k_min=k_min_d[0] if k_min_d is not None else None,
            k_scale=k_scale_d[0],
            v_codes=v_codes_d[0],
            v_min=v_min_d[0] if v_min_d is not None else None,
            v_scale=v_scale_d[0],
            k_pad=pad,
            bit_packed=do_bp,
            head_dim=d_h,
            v_head_dim=d_v,
            codec=codec,
            rotate_seed=int(rotate_seed),
        )
        if self.count == 0:
            self.n_bits = n_bits
            self.group_size = g_eff
            self.n_tokens = B_blk
            self.k_pad = pad
            self.bit_packed = do_bp
            self.head_dim = d_h
            self.v_head_dim = d_v
            self.codec = codec
            self.rotate_seed = int(rotate_seed)
        else:
            if (
                n_bits != self.n_bits
                or d_h != self.head_dim
                or d_v != self.v_head_dim
                or codec != self.codec
                or (self.codec != "kivi" and int(rotate_seed) != self.rotate_seed)
            ):
                raise ValueError("PackedKIVIArena metadata mismatch in append_blocks_batch")
        if self.count + n_new > self.capacity:
            self._grow(self.count + n_new, sample)
        assert self.k_codes is not None and self.k_scale is not None
        assert self.v_codes is not None and self.v_scale is not None
        s0, s1 = self.count, self.count + n_new
        self.k_codes[s0:s1].copy_(k_codes_d)
        if self.k_min is not None and k_min_d is not None:
            self.k_min[s0:s1].copy_(k_min_d)
        self.k_scale[s0:s1].copy_(k_scale_d)
        self.v_codes[s0:s1].copy_(v_codes_d)
        if self.v_min is not None and v_min_d is not None:
            self.v_min[s0:s1].copy_(v_min_d)
        self.v_scale[s0:s1].copy_(v_scale_d)
        self.count += n_new

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Repeat all archived blocks along the batch axis (``dim=1``)."""
        if repeats == 1 or self.count == 0:
            return
        for attr in ("k_exact", "v_exact", "k_codes", "k_min", "k_scale", "v_codes", "v_min", "v_scale"):
            t = getattr(self, attr)
            if t is not None:
                setattr(self, attr, t.repeat_interleave(repeats, dim=1).contiguous())

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Select batch rows across all archived blocks along the batch axis (``dim=1``)."""
        if self.count == 0:
            return
        for attr in ("k_exact", "v_exact", "k_codes", "k_min", "k_scale", "v_codes", "v_min", "v_scale"):
            t = getattr(self, attr)
            if t is not None:
                idx = indices.to(device=t.device, dtype=torch.long)
                setattr(self, attr, t.index_select(1, idx).contiguous())

    def __getitem__(self, idx: int) -> PackedKIVIBlock:
        if idx < 0:
            idx += self.count
        if idx < 0 or idx >= self.count:
            raise IndexError(idx)
        if self.n_bits is None or self.n_bits >= 16:
            assert self.k_exact is not None and self.v_exact is not None
            return PackedKIVIBlock(
                n_bits=self.n_bits,
                group_size=self.group_size,
                n_tokens=self.n_tokens,
                k_exact=self.k_exact[idx],
                v_exact=self.v_exact[idx],
                k_pad=self.k_pad,
                bit_packed=False,
                head_dim=self.head_dim,
                v_head_dim=self.v_head_dim,
                codec=self.codec,
                rotate_seed=self.rotate_seed,
            )
        assert self.k_codes is not None and self.k_scale is not None
        assert self.v_codes is not None and self.v_scale is not None
        return PackedKIVIBlock(
            n_bits=self.n_bits,
            group_size=self.group_size,
            n_tokens=self.n_tokens,
            k_codes=self.k_codes[idx],
            k_min=self.k_min[idx] if self.k_min is not None else None,
            k_scale=self.k_scale[idx],
            v_codes=self.v_codes[idx],
            v_min=self.v_min[idx] if self.v_min is not None else None,
            v_scale=self.v_scale[idx],
            k_pad=self.k_pad,
            bit_packed=self.bit_packed,
            head_dim=self.head_dim,
            v_head_dim=self.v_head_dim,
            codec=self.codec,
            rotate_seed=self.rotate_seed,
        )

    def __iter__(self) -> Iterator[PackedKIVIBlock]:
        for i in range(self.count):
            yield self[i]

    def theoretical_packed_bytes(self) -> int:
        if self.count == 0:
            return 0
        return self.count * self[0].theoretical_packed_bytes

    def occupied_tensor_bytes(self) -> int:
        """Logical active payload bytes across occupied slices ``[:count]`` (excludes unused slab slack)."""
        if self.count == 0:
            return 0
        total = 0
        for t in (
            self.k_exact,
            self.v_exact,
            self.k_codes,
            self.k_min,
            self.k_scale,
            self.v_codes,
            self.v_min,
            self.v_scale,
        ):
            if t is not None:
                total += int(t[: self.count].numel() * t.element_size())
        return total

    def allocated_tensor_bytes(self) -> int:
        """True allocated backing-tensor bytes in RAM/VRAM across full capacity ``[capacity]``."""
        total = 0
        for t in (
            self.k_exact,
            self.v_exact,
            self.k_codes,
            self.k_min,
            self.k_scale,
            self.v_codes,
            self.v_min,
            self.v_scale,
        ):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total

    def resident_tensor_bytes(self) -> int:
        """True allocated resident backing-tensor bytes in RAM/VRAM (includes slab growth slack)."""
        return self.allocated_tensor_bytes()

    def unpack_unique(
        self,
        uniq_t: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast contiguous gather + dequant of unique block IDs -> ``([B, n_kv, U_uniq, n_tok, d_k], [..., d_v])``."""
        if self.n_bits is None or self.n_bits >= 16:
            assert self.k_exact is not None and self.v_exact is not None
            idx = uniq_t.to(device=self.k_exact.device, dtype=torch.long)
            # [U_u, B, n_kv, T, d] -> [B, n_kv, U_u, T, d]
            k_s = self.k_exact.index_select(0, idx).permute(1, 2, 0, 3, 4).to(device=device, dtype=dtype)
            v_s = self.v_exact.index_select(0, idx).permute(1, 2, 0, 3, 4).to(device=device, dtype=dtype)
            return k_s, v_s

        assert self.k_codes is not None and self.k_scale is not None
        assert self.v_codes is not None and self.v_scale is not None

        # Fast path: C++17 native fused 3-bit CPU unpack (symmetric head_dim == v_head_dim, kivi codec only)
        if (
            self.codec == "kivi"
            and self.k_min is not None
            and self.v_min is not None
            and self.bit_packed
            and self.n_bits == 3
            and self.k_codes.device.type == "cpu"
            and self.v_head_dim == self.head_dim
            and int(self.v_codes.shape[-1]) == int(self.k_codes.shape[-1])
        ):
            native_res = unpack_kivi3_arena_cpu_native(
                self.k_codes,
                self.k_min,
                self.k_scale,
                self.v_codes,
                self.v_min,
                self.v_scale,
                uniq_t,
                n_tok=self.n_tokens,
                d_h=self.head_dim,
            )
            if native_res is not None:
                return native_res[0].to(device=device, dtype=dtype), native_res[1].to(device=device, dtype=dtype)

        idx = uniq_t.to(device=self.k_codes.device, dtype=torch.long)
        kc_raw = self.k_codes.index_select(0, idx).to(device=device)
        ksc = self.k_scale.index_select(0, idx).to(device=device, dtype=torch.float32)
        vc_raw = self.v_codes.index_select(0, idx).to(device=device)
        vsc = self.v_scale.index_select(0, idx).to(device=device, dtype=torch.float32)

        if self.bit_packed:
            kc_raw = bitunpack_last_dim(kc_raw, self.n_bits, self.head_dim)
            vc_raw = bitunpack_last_dim(vc_raw, self.n_bits, self.v_head_dim)

        if self.codec == "hadamard_lm":
            cents, _ = _lloyd_max_tables(self.n_bits, device)
            U_u, B_b, n_kv, n_g, g_eff, d_h = kc_raw.shape
            s_t = _deterministic_rht_signs(n_kv, g_eff, seed=self.rotate_seed, salt=11, device=device).view(
                1, 1, n_kv, 1, g_eff, 1
            )
            s_d = _deterministic_rht_signs(n_kv, self.v_head_dim, seed=self.rotate_seed, salt=29, device=device).view(
                1, 1, n_kv, 1, self.v_head_dim
            )
            k_q = cents[kc_raw.long()] * ksc
            k_unrot = walsh_hadamard_transform(k_q.transpose(-2, -1)).transpose(-2, -1) * s_t
            k_rec = k_unrot.permute(1, 2, 0, 3, 4, 5).reshape(B_b, n_kv, U_u, n_g * g_eff, d_h)
            if self.k_pad > 0:
                k_rec = k_rec[:, :, :, : self.n_tokens, :]
            v_q = cents[vc_raw.long()] * vsc
            v_rec = (walsh_hadamard_transform(v_q) * s_d).permute(1, 2, 0, 3, 4)
            return k_rec.to(dtype=dtype), v_rec.to(dtype=dtype)

        assert self.k_min is not None and self.v_min is not None
        kmin = self.k_min.index_select(0, idx).to(device=device, dtype=torch.float32)
        vmin = self.v_min.index_select(0, idx).to(device=device, dtype=torch.float32)

        kc = kc_raw.to(dtype=torch.float32)
        # [U_u, B, n_kv, n_g, g_eff, d_h] -> [B, n_kv, U_u, n_g * g_eff, d_h]
        U_u, B_b, n_kv, n_g, g_eff, d_h = kc.shape
        k_rec = (kc * ksc + kmin).permute(1, 2, 0, 3, 4, 5).reshape(B_b, n_kv, U_u, n_g * g_eff, d_h)
        if self.k_pad > 0:
            k_rec = k_rec[:, :, :, : self.n_tokens, :]

        vc = vc_raw.to(dtype=torch.float32)
        v_rec = (vc * vsc + vmin).permute(1, 2, 0, 3, 4)
        return k_rec.to(dtype=dtype), v_rec.to(dtype=dtype)

    def unpack_keys_unique(
        self,
        uniq_t: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Fast K-only gather + dequant of unique block IDs -> ``[B, n_kv, U_uniq, n_tok, d_k]`` (skips V!)."""
        if self.n_bits is None or self.n_bits >= 16:
            assert self.k_exact is not None
            idx = uniq_t.to(device=self.k_exact.device, dtype=torch.long)
            return self.k_exact.index_select(0, idx).permute(1, 2, 0, 3, 4).to(device=device, dtype=dtype)

        assert self.k_codes is not None and self.k_scale is not None
        idx = uniq_t.to(device=self.k_codes.device, dtype=torch.long)
        kc_raw = self.k_codes.index_select(0, idx).to(device=device)
        ksc = self.k_scale.index_select(0, idx).to(device=device, dtype=torch.float32)
        if self.bit_packed:
            kc_raw = bitunpack_last_dim(kc_raw, self.n_bits, self.head_dim)

        if self.codec == "hadamard_lm":
            cents, _ = _lloyd_max_tables(self.n_bits, device)
            U_u, B_b, n_kv, n_g, g_eff, d_h = kc_raw.shape
            s_t = _deterministic_rht_signs(n_kv, g_eff, seed=self.rotate_seed, salt=11, device=device).view(
                1, 1, n_kv, 1, g_eff, 1
            )
            k_q = cents[kc_raw.long()] * ksc
            k_unrot = walsh_hadamard_transform(k_q.transpose(-2, -1)).transpose(-2, -1) * s_t
            k_rec = k_unrot.permute(1, 2, 0, 3, 4, 5).reshape(B_b, n_kv, U_u, n_g * g_eff, d_h)
            if self.k_pad > 0:
                k_rec = k_rec[:, :, :, : self.n_tokens, :]
            return k_rec.to(dtype=dtype)

        assert self.k_min is not None
        kmin = self.k_min.index_select(0, idx).to(device=device, dtype=torch.float32)
        kc = kc_raw.to(dtype=torch.float32)
        U_u, B_b, n_kv, n_g, g_eff, d_h = kc.shape
        k_rec = (kc * ksc + kmin).permute(1, 2, 0, 3, 4, 5).reshape(B_b, n_kv, U_u, n_g * g_eff, d_h)
        if self.k_pad > 0:
            k_rec = k_rec[:, :, :, : self.n_tokens, :]
        return k_rec.to(dtype=dtype)


def quantize_nbit_clean(
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    n_bits: int = 4,
    mode: str = "nearest",
) -> torch.Tensor:
    """Clean post-quantization masked ``n_bits`` radar quantization.

    Computes min/max strictly over active ``mask`` dimensions and hard-zeros
    inactive (UV) dimensions AFTER dequantization so ``max|UV_after_quant| == 0.0``.
    """
    if not (1 <= n_bits <= 8):
        raise ValueError(f"n_bits must be in [1, 8], got {n_bits}")
    qmax = float((1 << n_bits) - 1)
    xf = x.float()
    if mask is not None:
        m = mask.to(device=xf.device, dtype=torch.bool).view(*([1] * (xf.ndim - 1)), -1).expand_as(xf)
        xmin = xf.masked_fill(~m, float("inf")).amin(dim=-1, keepdim=True)
        xmax = xf.masked_fill(~m, float("-inf")).amax(dim=-1, keepdim=True)
    else:
        m = None
        xmin = xf.amin(dim=-1, keepdim=True)
        xmax = xf.amax(dim=-1, keepdim=True)

    denom = (xmax - xmin).clamp_min(1e-8)
    sc = denom / qmax
    q = (xf - xmin) * (qmax / denom)
    if mode == "floor":
        # Preserve exact endpoint xf == xmax -> qmax and enforce strict out <= xf (0-ULP conservative lower bound)
        q = torch.where(xf >= xmax, torch.full_like(q, qmax), torch.floor(q))
        out = torch.minimum(torch.where(xf >= xmax, xmax, q.clamp(0.0, qmax) * sc + xmin), xf)
    elif mode == "ceil":
        # Preserve exact endpoint xf == xmin -> 0 and enforce strict out >= xf (0-ULP conservative upper bound)
        q = torch.where(xf <= xmin, torch.zeros_like(q), torch.ceil(q))
        out = torch.maximum(torch.where(xf <= xmin, xmin, q.clamp(0.0, qmax) * sc + xmin), xf)
    elif mode == "nearest":
        q = torch.round(q)
        out = q.clamp(0.0, qmax) * sc + xmin
    else:
        raise ValueError(f"Unknown rounding mode {mode!r}; expected 'nearest', 'floor', or 'ceil'.")

    if m is not None:
        out = torch.where(m, out, torch.zeros_like(out))
    return out.to(dtype=x.dtype)


def quantize_4bit_clean(
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    mode: str = "nearest",
) -> torch.Tensor:
    """Gate 15/16A clean post-quantization masked 4-bit radar quantization."""
    return quantize_nbit_clean(x, mask=mask, n_bits=4, mode=mode)
