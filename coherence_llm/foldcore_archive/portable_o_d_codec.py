"""
Gate 18 Rigid `O(D)` Portable Memory Vault Codec (`platonic-vault-v1`).

Deterministic zero-`pickle` binary framing (`<8sII` magic/version/hdr_len + canonical JSON
header + contiguous little-endian IEEE-754 `<f8` buffers + trailing 32-byte `SHA-256`) and
closed-form orthogonal Procrustes alignment `Q in O(D)` (`||Q^T Q - I||_F < 1e-13`).

Pure stdlib + NumPy only: zero `torch`, zero `scipy`, zero `pickle`, zero `argmax`/`sort`,
zero bare `assert`.
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import Float64Array, PortableVaultHeader, _require

VAULT_MAGIC: bytes = b"PLTVLT01"
VAULT_VERSION: int = 1
VAULT_FORMAT_VERSION: str = "platonic-vault-v1"


def verify_orthogonal_matrix(
    Q: Float64Array,
    *,
    require_special: bool = False,
    tol: float = 1e-10,
) -> tuple[float, float]:
    """Return `(orth_err, det_err)` and fail closed if outside `tol`."""
    M = np.asarray(Q, dtype=np.float64)
    _require(M.ndim == 2 and M.shape[0] == M.shape[1] and M.shape[0] >= 2, f"Expected square matrix, got {M.shape}")
    D = int(M.shape[0])
    eye = np.eye(D, dtype=np.float64)
    orth_err = float(np.linalg.norm(M.T @ M - eye, ord="fro"))
    det_val = float(np.linalg.det(M))
    det_err = abs(det_val - 1.0) if require_special else abs(abs(det_val) - 1.0)
    _require(np.isfinite(orth_err) and orth_err <= tol, f"Orthogonality violation: ||Q^T Q - I||_F = {orth_err:.3e} > {tol:.3e}")
    _require(np.isfinite(det_err) and det_err <= tol, f"Determinant violation: det(Q) = {det_val:.6f}, err = {det_err:.3e}")
    return orth_err, det_err


def compute_anchor_gram_sha256(anchor_states: Float64Array) -> str:
    """Compute canonical `SHA-256` digest of the `O(D)`-invariant anchor Gram matrix `A A^T`."""
    A = np.asarray(anchor_states, dtype=np.float64)
    _require(A.ndim == 2 and A.shape[0] >= 1 and A.shape[1] >= 2, f"Invalid anchor_states shape: {A.shape}")
    G = np.ascontiguousarray(A @ A.T, dtype="<f8")
    return hashlib.sha256(G.tobytes()).hexdigest()


def compute_anchor_rank_and_cond(
    anchor_states: Float64Array,
    *,
    rank_tol: float = 1e-6,
) -> tuple[int, float]:
    """
    Compute numerical rank and smallest-to-largest singular value ratio `s_D / s_1`
    for an `(M, D)` anchor matrix (zero `sort`/`argmax`: `np.linalg.svd` returns singular
    values in descending order). Returns `(rank, cond_ratio)` where `cond_ratio = 0.0`
    whenever `M < D` or `s_1 <= 1e-12`.
    """
    A = np.asarray(anchor_states, dtype=np.float64)
    _require(A.ndim == 2 and A.shape[0] >= 1 and A.shape[1] >= 2, f"Invalid anchor_states shape: {A.shape}")
    _require(bool(np.all(np.isfinite(A))), "anchor_states contains non-finite entries")
    M, D = int(A.shape[0]), int(A.shape[1])
    svals = np.linalg.svd(A, compute_uv=False)
    s_max = float(svals[0]) if svals.size > 0 else 0.0
    if s_max <= 1e-12:
        return 0, 0.0
    rank = int(np.sum(svals > float(rank_tol) * s_max))
    if M < D or svals.size < D:
        return rank, 0.0
    s_min = float(svals[D - 1])
    return rank, float(s_min / s_max)


def fit_orthogonal_procrustes(
    source_anchors: Float64Array,
    target_anchors: Float64Array,
    *,
    proper_rotation_only: bool = False,
    allow_rank_deficient: bool = False,
    min_anchor_cond_ratio: float = 1e-3,
    max_anchor_rel_err: float | None = None,
) -> tuple[Float64Array, float, float]:
    """
    Closed-form orthogonal Procrustes mapping `source -> target`:
      `Q = argmin_{Q in O(D)} ||source @ Q^T - target||_F^2`
    so column vectors map as `x_target ~= Q @ x_source` and row matrices as `X_target ~= X_source @ Q^T`.

    Fail-closed by default (`allow_rank_deficient=False`): rejects underdetermined (`M < D`)
    or ill-conditioned anchor frames (`s_min / s_max < min_anchor_cond_ratio`), closing the
    rank-deficient `anchor_rel_err ~= 0` blind spot.

    Returns `(Q, orth_err, rel_anchor_err)`.
    """
    A = np.asarray(source_anchors, dtype=np.float64)
    B = np.asarray(target_anchors, dtype=np.float64)
    _require(A.ndim == 2 and B.ndim == 2, f"Anchors must be 2D, got {A.shape} and {B.shape}")
    _require(A.shape == B.shape, f"Anchor shape mismatch: source {A.shape} vs target {B.shape}")
    _require(A.shape[0] >= 1 and A.shape[1] >= 2, f"Invalid anchor dimensions: {A.shape}")
    _require(bool(np.all(np.isfinite(A))) and bool(np.all(np.isfinite(B))), "Anchors contain non-finite values")

    M, D = int(A.shape[0]), int(A.shape[1])
    if not allow_rank_deficient:
        _require(
            M >= D,
            f"Underdetermined Procrustes anchors: M_anc={M} < ambient_dim={D} (pass allow_rank_deficient=True only for diagnostics)",
        )
        src_rank, src_cond = compute_anchor_rank_and_cond(A)
        tgt_rank, tgt_cond = compute_anchor_rank_and_cond(B)
        min_cond = float(min_anchor_cond_ratio)
        _require(
            src_rank >= D and src_cond >= min_cond,
            f"Rank-deficient source anchors: rank={src_rank}/{D}, s_min/s_max={src_cond:.3e} < {min_cond:.3e}",
        )
        _require(
            tgt_rank >= D and tgt_cond >= min_cond,
            f"Rank-deficient target anchors: rank={tgt_rank}/{D}, s_min/s_max={tgt_cond:.3e} < {min_cond:.3e}",
        )

    cross = B.T @ A
    U, _, Vt = np.linalg.svd(cross, full_matrices=True)
    Q = U @ Vt
    if proper_rotation_only and float(np.linalg.det(Q)) < 0.0:
        U_fix = U.copy()
        U_fix[:, -1] *= -1.0
        Q = U_fix @ Vt

    orth_err, _ = verify_orthogonal_matrix(Q, require_special=proper_rotation_only, tol=1e-12)
    mapped = A @ Q.T
    denom = float(np.linalg.norm(B, ord="fro"))
    rel_err = float(np.linalg.norm(mapped - B, ord="fro")) / (denom if denom > 1e-12 else 1.0)
    if max_anchor_rel_err is not None:
        _require(
            rel_err <= float(max_anchor_rel_err),
            f"Procrustes anchor misalignment exceeds gate: anchor_rel_err={rel_err:.4f} > {float(max_anchor_rel_err):.4f}",
        )
    return np.ascontiguousarray(Q, dtype=np.float64), orth_err, rel_err


def encode_portable_vault_bytes(
    *,
    ambient_dim: int,
    anchor_states: Float64Array,
    page_records: Sequence[Mapping[str, Any]],
    archive_meta: Mapping[str, Any],
    organism_payload: bytes | None = None,
) -> tuple[PortableVaultHeader, bytes]:
    """
    Serialize an archive + source anchor frame into a deterministic, integrity-checked
    `platonic-vault-v1` byte payload (zero `pickle`, IEEE-754 `<f8` + unkeyed `SHA-256`
    corruption detection).
    """
    D = int(ambient_dim)
    _require(D >= 2, f"ambient_dim must be >= 2, got {D}")
    A = np.ascontiguousarray(np.asarray(anchor_states, dtype=np.float64), dtype="<f8")
    _require(A.ndim == 2 and int(A.shape[1]) == D and int(A.shape[0]) >= 1, f"anchor_states shape {A.shape} incompatible with D={D}")

    anchor_gram_sha = compute_anchor_gram_sha256(A)
    page_headers: list[dict[str, Any]] = []
    array_blobs: list[bytes] = [A.tobytes()]

    for rec in page_records:
        keys = np.ascontiguousarray(np.asarray(rec["keys"], dtype=np.float64), dtype="<f8")
        values = np.ascontiguousarray(np.asarray(rec["values"], dtype=np.float64), dtype="<f8")
        centroid = np.ascontiguousarray(np.asarray(rec["centroid_cold"], dtype=np.float64), dtype="<f8")
        raw_mean = np.ascontiguousarray(np.asarray(rec["raw_mean"], dtype=np.float64), dtype="<f8")
        gauge_op = np.ascontiguousarray(np.asarray(rec["gauge_fold_op"], dtype=np.float64), dtype="<f8")
        sketch = rec.get("nematic_sketch")
        has_sketch = sketch is not None
        sketch_rank = 0
        sketch_dim = D
        _require(keys.ndim == 2 and values.ndim == 2 and keys.shape == values.shape and int(keys.shape[1]) == D,
                 f"Page keys/values shape mismatch: {keys.shape}, {values.shape} vs D={D}")
        _require(centroid.shape == (D,) and raw_mean.shape == (D,), f"Page centroid/raw_mean shape mismatch for D={D}")
        _require(gauge_op.shape == (D, D), f"Page gauge_fold_op shape mismatch: {gauge_op.shape} vs ({D},{D})")
        n_tok = int(keys.shape[0])

        array_blobs.append(keys.tobytes())
        array_blobs.append(values.tobytes())
        array_blobs.append(centroid.tobytes())
        array_blobs.append(raw_mean.tobytes())
        array_blobs.append(gauge_op.tobytes())
        offset = rec.get("gauge_fold_offset")
        if offset is not None:
            z = np.asarray(offset)
            _require(z.dtype.kind in "fiu" and z.shape == (D,), "invalid gauge_fold_offset")
            z = np.ascontiguousarray(z, dtype="<f8")
            _require(bool(np.isfinite(z).all()), "non-finite gauge_fold_offset")
            array_blobs.append(z.tobytes())
        if has_sketch:
            sk_arr = np.ascontiguousarray(np.asarray(sketch, dtype=np.float64), dtype="<f8")
            _require(
                sk_arr.ndim == 2 and int(sk_arr.shape[0]) >= 1 and int(sk_arr.shape[1]) in (D, D + 1),
                f"Invalid sketch shape: {sk_arr.shape}",
            )
            sketch_rank = int(sk_arr.shape[0])
            sketch_dim = int(sk_arr.shape[1])
            array_blobs.append(sk_arr.tobytes())

        page_headers.append(
            {
                "page_id": int(rec["page_id"]),
                "n_tokens": n_tok,
                "content_frame_pos": int(rec["content_frame_pos"]),
                "folded_state_sha256": str(rec["folded_state_sha256"]),
                "has_sketch": bool(has_sketch),
                "sketch_rank": int(sketch_rank),
                "sketch_dim": int(sketch_dim),
            }
        )

        # No new metadata or payload bytes on legacy pages.
        if offset is not None:
            page_headers[-1]["has_gauge_fold_offset"] = True

    header_dict: dict[str, Any] = {
        "format_version": VAULT_FORMAT_VERSION,
        "ambient_dim": D,
        "n_anchors": int(A.shape[0]),
        "n_pages": len(page_headers),
        "anchor_gram_sha256": anchor_gram_sha,
        "archive_meta": dict(archive_meta),
        "pages": page_headers,
    }
    if organism_payload is not None:
        _require(isinstance(organism_payload, bytes) and bool(organism_payload), "invalid organism data")
        header_dict["organism_nbytes"] = len(organism_payload)
        array_blobs.append(organism_payload)
    hdr_bytes = json.dumps(header_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload = b"".join(
        [
            struct.pack("<8sII", VAULT_MAGIC, VAULT_VERSION, len(hdr_bytes)),
            hdr_bytes,
            *array_blobs,
        ]
    )
    digest = hashlib.sha256(payload).digest()
    header = PortableVaultHeader(
        format_version=VAULT_FORMAT_VERSION,
        ambient_dim=D,
        n_pages=len(page_headers),
        anchor_gram_sha256=anchor_gram_sha,
        procrustes_residual=0.0,
    )
    return header, payload + digest


def decode_portable_vault_bytes(vault_bytes: bytes) -> dict[str, Any]:
    """
    Fail-closed decoder for `platonic-vault-v1` payloads.
    Verifies magic, version, trailing `SHA-256` digest, and exact byte length.
    """
    _require(isinstance(vault_bytes, (bytes, bytearray)), "vault_bytes must be bytes")
    raw = bytes(vault_bytes)
    _require(len(raw) >= 16 + 32, f"Corrupt vault payload: too short ({len(raw)} bytes)")

    payload = raw[:-32]
    digest_stored = raw[-32:]
    digest_calc = hashlib.sha256(payload).digest()
    _require(digest_calc == digest_stored, "Portable vault SHA-256 integrity mismatch!")

    try:
        magic, ver, hdr_len = struct.unpack("<8sII", payload[:16])
    except struct.error as exc:
        raise ValueError(f"Malformed vault binary header: {exc}") from exc
    _require(magic == VAULT_MAGIC and ver == VAULT_VERSION, f"Invalid vault header: magic={magic!r}, ver={ver}")
    hdr_end = 16 + int(hdr_len)
    _require(hdr_end <= len(payload), "Truncated portable vault JSON header!")
    try:
        hdr = json.loads(payload[16:hdr_end].decode("utf-8"))
        _require(isinstance(hdr, dict), "Portable vault JSON header must be an object")
        _require(hdr.get("format_version") == VAULT_FORMAT_VERSION, f"Unsupported format_version: {hdr.get('format_version')}")
        D = int(hdr["ambient_dim"])
        n_anc = int(hdr["n_anchors"])
        n_pages = int(hdr["n_pages"])
        anchor_gram_sha_hdr = str(hdr["anchor_gram_sha256"])
        page_metas = hdr["pages"]
        _require(isinstance(page_metas, list), "Portable vault header 'pages' must be a list")
        raw_meta = hdr.get("archive_meta", {})
        _require(isinstance(raw_meta, dict), "Portable vault header 'archive_meta' must be an object")
        archive_meta = dict(raw_meta)
    except (KeyError, TypeError, ValueError, OverflowError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed portable vault JSON header: {exc}") from exc
    _require(D >= 2, f"Invalid vault ambient_dim: {D}")
    _require(n_anc >= 1, f"Invalid vault n_anchors: {n_anc}")
    _require(n_pages >= 0, f"Invalid vault n_pages: {n_pages}")
    pos = hdr_end

    def _take(shape: tuple[int, ...]) -> Float64Array:
        nonlocal pos
        n_el = 1
        for s in shape:
            s_i = int(s)
            _require(s_i >= 0, f"Invalid negative array dimension in shape {shape}")
            n_el *= s_i
        n_bytes = n_el * 8
        _require(pos + n_bytes <= len(payload), f"Truncated portable vault array for shape {shape}")
        arr = np.frombuffer(payload[pos : pos + n_bytes], dtype="<f8").reshape(shape).astype(np.float64, copy=True)
        pos += n_bytes
        return arr

    anchor_states = _take((n_anc, D))
    recomputed_gram_sha = compute_anchor_gram_sha256(anchor_states)
    _require(
        recomputed_gram_sha == anchor_gram_sha_hdr,
        "Portable vault anchor Gram SHA-256 mismatch!",
    )

    pages: list[dict[str, Any]] = []
    _require(len(page_metas) == n_pages, f"Header page count mismatch: {len(page_metas)} vs {n_pages}")
    for pm in page_metas:
        try:
            _require(isinstance(pm, dict), "Page metadata entry must be an object")
            n_tok = int(pm["n_tokens"])
            pid_pm = int(pm["page_id"])
            pos_pm = int(pm["content_frame_pos"])
            sha_pm = str(pm["folded_state_sha256"])
            raw_hs = pm.get("has_sketch", False)
            _require(isinstance(raw_hs, bool), f"Page metadata 'has_sketch' must be boolean, got {type(raw_hs).__name__}")
            has_sk = raw_hs
            sk_r = int(pm["sketch_rank"]) if has_sk else 0
            sk_d = int(pm.get("sketch_dim", D)) if has_sk else D
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Malformed portable vault page metadata: {exc}") from exc
        _require(n_tok >= 1, f"Invalid page n_tokens: {n_tok}")
        keys = _take((n_tok, D))
        values = _take((n_tok, D))
        centroid = _take((D,))
        raw_mean = _take((D,))
        gauge_op = _take((D, D))
        has_offset = pm.get("has_gauge_fold_offset", False)
        _require(isinstance(has_offset, bool), "has_gauge_fold_offset must be boolean")
        offset = _take((D,)) if has_offset else None
        if offset is not None:
            _require(bool(np.isfinite(offset).all()), "non-finite gauge_fold_offset")
        sketch = None
        if has_sk:
            _require(sk_r >= 1 and sk_d in (D, D + 1), f"Invalid sketch shape: ({sk_r}, {sk_d})")
            sketch = _take((sk_r, sk_d))
        pages.append(
            {
                "page_id": pid_pm,
                "n_tokens": n_tok,
                "content_frame_pos": pos_pm,
                "folded_state_sha256": sha_pm,
                "keys": keys,
                "values": values,
                "centroid_cold": centroid,
                "raw_mean": raw_mean,
                "gauge_fold_op": gauge_op,
                "gauge_fold_offset": offset,
                "nematic_sketch": sketch,
            }
        )

    extras = {}
    if "organism_nbytes" in hdr:
        size = hdr["organism_nbytes"]
        _require(type(size) is int and size > 0 and pos + size == len(payload),
                 "invalid organism payload length")
        extras["organism_payload"] = payload[pos:]
        pos += size
    _require(pos == len(payload), f"Unexpected trailing vault bytes: pos={pos}, len={len(payload)}")
    return {
        "format_version": str(hdr["format_version"]),
        "ambient_dim": D,
        "n_pages": n_pages,
        "anchor_gram_sha256": str(hdr["anchor_gram_sha256"]),
        "archive_meta": archive_meta,
        "anchor_states": anchor_states,
        "pages": pages,
        **extras,
    }
