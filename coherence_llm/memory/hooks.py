"""Plug-and-play HuggingFace CausalLM runtime hook for M7+M8 FoldKVCache.

Attaches reversible virtual-memory attention (streaming prefill + decode unfold,
clean post-quant pre-RoPE IR radar, Semantic IVF, Gate 17D 64K window-anchored
content-frame position re-basing, optional ``dense_first_layers``, fused Triton CUDA
3-bit gather-dequant-rebase kernel, and micro-tiled PyTorch fallback) to any standard
RoPE HuggingFace CausalLM via a reversible context manager or explicit attach/detach handle.

When ``k_unfold >= num_archived_blocks``, ``cold_bits=None``, and
``rebase_positions=False``, reproduces stock unpatched HuggingFace attention
to floating-point precision.
"""

from __future__ import annotations

import inspect
import math
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from coherence_llm.memory.fold_cache import FoldKVCache, FoldKVConfig, FoldKVLayer
from coherence_llm.memory.rope import apply_rope, rope_cos_sin, slow_clamp_rope_cos_sin

def _probe_sdpa_enable_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 1, 2), dtype=torch.float32)
        k = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except (TypeError, RuntimeError):
        return False


_SDPA_HAS_ENABLE_GQA: bool = _probe_sdpa_enable_gqa()
from coherence_llm.memory.triton_fold_attn import (
    can_use_triton_fold_kivi3,
    triton_unfolded_kivi3_attention,
)
from coherence_llm.model_adapter import (
    get_attention_module,
    get_transformer_layers,
)


def _apply_norm_tensor(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply either per-head QK-Norm (Qwen3/Gemma4: dim=d_h) or full-width QK-Norm (OLMo-2: dim=n_h*d_h)."""
    w = getattr(norm, "weight", None)
    if w is not None and w.ndim >= 1 and int(w.shape[-1]) != int(x.shape[-1]):
        B_sz, n_h, L_c, d_h = x.shape
        if int(w.shape[-1]) == n_h * d_h:
            return norm(x.transpose(1, 2).reshape(B_sz, L_c, n_h * d_h)).reshape(B_sz, L_c, n_h, d_h).transpose(1, 2)
    return norm(x)


def _apply_optional_qk_norm(attn: nn.Module, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(attn, "q_norm") and attn.q_norm is not None:
        q = _apply_norm_tensor(attn.q_norm, q)
    elif hasattr(attn, "q_layernorm") and attn.q_layernorm is not None:
        q = _apply_norm_tensor(attn.q_layernorm, q)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        k = _apply_norm_tensor(attn.k_norm, k)
    elif hasattr(attn, "k_layernorm") and attn.k_layernorm is not None:
        k = _apply_norm_tensor(attn.k_layernorm, k)
    return q, k


def _merge_local_and_unfolded_lse(
    sc_loc: torch.Tensor,     # [B, n_q, L_c, L_loc] fp32
    v_loc_e: torch.Tensor,    # [B, n_q, L_loc, d_h]
    out_unf: torch.Tensor,    # [B, n_q, L_c, d_h] fp32
    lse_unf: torch.Tensor,    # [B, n_q, L_c] fp32
    *,
    work_dt: torch.dtype,
    out_dt: torch.dtype,
) -> torch.Tensor:
    """Exact log-sum-exp online-softmax merge of local ``[sink|window|chunk]`` and unfolded attention."""
    lse_loc = torch.logsumexp(sc_loc, dim=-1)  # [B, n_q, L_c] fp32
    probs_loc = torch.exp(sc_loc - lse_loc.unsqueeze(-1))
    out_loc = torch.matmul(probs_loc.to(dtype=work_dt), v_loc_e.to(dtype=work_dt)).float()

    m_both = torch.maximum(lse_loc, lse_unf)
    w_loc = torch.exp(lse_loc - m_both)
    w_unf = torch.exp(lse_unf - m_both)
    denom = (w_loc + w_unf).clamp_min(1e-30)
    return ((w_loc / denom).unsqueeze(-1) * out_loc + (w_unf / denom).unsqueeze(-1) * out_unf).to(dtype=out_dt)


def _zero_copy_dense_ro_attention(
    q_dense: torch.Tensor,   # [B, n_q, L_q, d_h]
    k_past: torch.Tensor,    # [B, n_kv, L_past, d_h]
    v_past: torch.Tensor,    # [B, n_kv, L_past, d_v]
    k_cur: torch.Tensor,     # [B, n_kv, L_q, d_h]
    v_cur: torch.Tensor,     # [B, n_kv, L_q, d_v]
    *,
    n_groups: int,
    scaling: float,
    k_tile: int = 4096,
) -> torch.Tensor:
    """Zero-copy K-tiled online-LSE causal attention over ``[k_past | k_cur]`` without concatenating ``k_past``.

    Eliminates 128-512 MiB full-history ``torch.cat([k_window, k_dense])`` allocations during
    ``cache.read_only_probe()`` on dense early layers at 65K-262K while preserving exact FP32
    online-softmax parity across CPU, MPS, and CUDA.
    """
    B_batch, n_q, L_q, d_h = q_dense.shape
    n_kv = int(k_cur.shape[1])
    d_v = int(v_cur.shape[-1])
    L_past = int(k_past.shape[2])
    dev, dt = q_dense.device, q_dense.dtype

    # Always accumulate scores and online-softmax value tiles in FP32 to prevent FP16 overflow
    # on large-magnitude early-layer projections (e.g., Qwen2.5 layer 0 where unscaled |q·k| > 65,504).
    q_g = q_dense.float().reshape(B_batch, n_kv, n_groups * L_q, d_h)
    m = torch.full((B_batch, n_kv, n_groups * L_q, 1), float("-inf"), dtype=torch.float32, device=dev)
    l = torch.zeros((B_batch, n_kv, n_groups * L_q, 1), dtype=torch.float32, device=dev)
    acc = torch.zeros((B_batch, n_kv, n_groups * L_q, d_v), dtype=torch.float32, device=dev)

    # Stream zero-copy views across archived dense history (all past tokens causally visible to every probe token)
    for t0 in range(0, L_past, k_tile):
        t1 = min(L_past, t0 + k_tile)
        kt = k_past[:, :, t0:t1, :]
        vt = v_past[:, :, t0:t1, :]
        sc = torch.matmul(q_g, kt.to(device=dev, dtype=torch.float32).transpose(-2, -1)) * scaling
        m_t = sc.amax(dim=-1, keepdim=True)
        m_new = torch.maximum(m, m_t)
        alpha = torch.exp(m - m_new)
        p_t = torch.exp(sc - m_new)
        l = l * alpha + p_t.sum(dim=-1, keepdim=True)
        acc = acc * alpha + torch.matmul(p_t, vt.to(device=dev, dtype=torch.float32))
        m = m_new

    # Final causal tile over the probe chunk [k_cur, v_cur]
    sc_c = torch.matmul(q_g, k_cur.to(device=dev, dtype=torch.float32).transpose(-2, -1)) * scaling
    if L_q > 1:
        causal_triu = torch.triu(
            torch.full((L_q, L_q), float("-inf"), device=dev, dtype=torch.float32), diagonal=1
        )
        sc_c = (sc_c.view(B_batch, n_kv, n_groups, L_q, L_q) + causal_triu).reshape(
            B_batch, n_kv, n_groups * L_q, L_q
        )
    m_c = sc_c.amax(dim=-1, keepdim=True)
    m_new = torch.maximum(m, m_c)
    alpha = torch.exp(m - m_new)
    p_c = torch.exp(sc_c - m_new)
    l = l * alpha + p_c.sum(dim=-1, keepdim=True)
    acc = acc * alpha + torch.matmul(p_c, v_cur.to(device=dev, dtype=torch.float32))

    return (acc / l.clamp_min(1e-30)).reshape(B_batch, n_q, L_q, d_v).to(dtype=dt)


def _validate_attention_mask(attention_mask: torch.Tensor | dict[str, Any] | None) -> None:
    """Fail-closed guard rejecting padded or non-causal attention masks on global FoldKVCache layers."""
    if attention_mask is None:
        return
    if isinstance(attention_mask, dict):
        for v in attention_mask.values():
            _validate_attention_mask(v)
        return
    if attention_mask.ndim == 2:
        if attention_mask.dtype == torch.bool:
            has_masked = not bool(attention_mask.all().item())
        else:
            has_masked = bool((attention_mask <= 0).any().item())
        if has_masked:
            raise ValueError(
                "FoldKVCache global attention does not support padded attention_mask batches; "
                "pass unpadded inputs or run variable-length sequences separately with batch_size=1."
            )
        return
    if attention_mask.ndim == 4:
        L_qm = int(attention_mask.shape[-2])
        L_kvm = int(attention_mask.shape[-1])
        if L_kvm < L_qm:
            raise ValueError(
                f"FoldKVCache global attention received invalid 4D attention_mask shape {tuple(attention_mask.shape)}."
            )
        past_len = L_kvm - L_qm
        dev = attention_mask.device
        q_idx = torch.arange(L_qm, device=dev).unsqueeze(1) + past_len
        k_idx = torch.arange(L_kvm, device=dev).unsqueeze(0)
        causal_valid = (k_idx <= q_idx).view(1, 1, L_qm, L_kvm)
        if attention_mask.dtype == torch.bool:
            has_masked = bool((causal_valid & (~attention_mask)).any().item())
        else:
            has_masked = bool((causal_valid & (attention_mask < -1e-4)).any().item())
        if has_masked:
            raise ValueError(
                "FoldKVCache global attention does not support padded or non-causal 4D attention_mask batches; "
                "pass unpadded inputs or run variable-length sequences separately with batch_size=1."
            )
        return
    raise ValueError(
        f"FoldKVCache global attention received unsupported attention_mask rank {attention_mask.ndim} "
        f"(shape {tuple(attention_mask.shape)})."
    )


def _make_fold_attention_forward(
    orig_forward: Any,
    layer_idx: int,
    bound_cache: FoldKVCache | None,
):
    """Create a drop-in attention forward that activates whenever past_key_values is a FoldKVCache."""

    def fold_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        past_key_value: Any = None,
        cache: Any = None,
        cache_position: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        pkv = cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)
        if pkv is None:
            pkv = bound_cache
        if not isinstance(pkv, FoldKVCache) or getattr(pkv, "_bypass_active", False):
            fwd_kwargs = dict(
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache_position=cache_position,
                **kwargs,
            )
            if cache is not None and not isinstance(cache, FoldKVCache):
                fwd_kwargs["cache"] = cache
            if past_key_values is not None and not isinstance(past_key_values, FoldKVCache):
                fwd_kwargs["past_key_values"] = past_key_values
            if past_key_value is not None and not isinstance(past_key_value, FoldKVCache):
                fwd_kwargs["past_key_value"] = past_key_value
            return orig_forward(hidden_states, **fwd_kwargs)

        layer_cache: FoldKVLayer = pkv.get_layer(layer_idx)
        ro_flag = bool(getattr(pkv, "_read_only_probe_active", False))
        if not layer_cache.is_global:
            fwd_kwargs = dict(
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache_position=cache_position,
                **kwargs,
            )
            if cache is not None:
                fwd_kwargs["cache"] = cache
            if past_key_values is not None:
                fwd_kwargs["past_key_values"] = past_key_values
            prev_toks = layer_cache.total_tokens if ro_flag else -1
            res_ng = orig_forward(hidden_states, **fwd_kwargs)
            if ro_flag and layer_cache.total_tokens != prev_toks:
                layer_cache.crop(prev_toks)
            return res_ng

        _validate_attention_mask(attention_mask)

        B_batch, L_q, _ = hidden_states.shape
        dev, dt = hidden_states.device, hidden_states.dtype
        d_h = int(getattr(self, "head_dim", pkv.head_dim))
        scaling = float(getattr(self, "scaling", 1.0 / math.sqrt(d_h)))

        # Project Q, K, V in pre-RoPE content frame
        q_pre = self.q_proj(hidden_states).view(B_batch, L_q, -1, d_h).transpose(1, 2)  # [B, n_q, L_q, d_h]
        k_pre = self.k_proj(hidden_states).view(B_batch, L_q, -1, d_h).transpose(1, 2)  # [B, n_kv, L_q, d_h]
        v_raw = self.v_proj(hidden_states).view(B_batch, L_q, -1, d_h).transpose(1, 2)  # [B, n_kv, L_q, d_h]
        q_pre, k_pre = _apply_optional_qk_norm(self, q_pre, k_pre)
        n_q = int(q_pre.shape[1])
        n_kv = int(k_pre.shape[1])
        n_groups = max(1, n_q // n_kv)

        # Compute RoPE (cos, sin) for this chunk
        if position_embeddings is not None:
            cos, sin = position_embeddings
            cos_4 = cos.unsqueeze(1) if cos.ndim == 3 else cos
            sin_4 = sin.unsqueeze(1) if sin.ndim == 3 else sin
        elif layer_cache.inv_freq is not None:
            pos = (
                cache_position.to(device=dev, dtype=torch.float32)
                if cache_position is not None
                else torch.arange(layer_cache.total_tokens, layer_cache.total_tokens + L_q, device=dev, dtype=torch.float32)
            )
            c, s = rope_cos_sin(layer_cache.inv_freq.to(device=dev), pos)
            rot_d = int(c.shape[-1])
            cos_4 = c.view(1, 1, L_q, rot_d).to(dtype=dt)
            sin_4 = s.view(1, 1, L_q, rot_d).to(dtype=dt)
        else:
            cos_4 = sin_4 = None

        if cos_4 is not None and sin_4 is not None:
            q_lab = apply_rope(q_pre, cos_4, sin_4)
            k_lab = apply_rope(k_pre, cos_4, sin_4)
        else:
            q_lab, k_lab = q_pre, k_pre

        # Dense early-layer override: use fast native Flash/SDPA exact cached attention directly!
        if layer_cache.is_dense_override:
            if (
                layer_cache.config.dense_rope_mode == "slow_clamp"
                and layer_cache.inv_freq is not None
                and layer_cache.config.dense_native_max_pos > 0
            ):
                pos_d = (
                    cache_position.to(device=dev, dtype=torch.float32).reshape(-1)
                    if (cache_position is not None and cache_position.numel() == L_q)
                    else torch.arange(layer_cache.total_tokens, layer_cache.total_tokens + L_q, device=dev, dtype=torch.float32)
                )
                cs_d, sn_d = slow_clamp_rope_cos_sin(
                    layer_cache.inv_freq.to(device=dev),
                    pos_d,
                    native_max_pos=layer_cache.config.dense_native_max_pos,
                )
                rot_dd = int(cs_d.shape[-1])
                cs_d4 = cs_d.view(1, 1, L_q, rot_dd).to(dtype=dt)
                sn_d4 = sn_d.view(1, 1, L_q, rot_dd).to(dtype=dt)
                q_dense = apply_rope(q_pre, cs_d4, sn_d4)
                k_dense = apply_rope(k_pre, cs_d4, sn_d4)
            else:
                q_dense, k_dense = q_lab, k_lab

            if ro_flag:
                if (
                    layer_cache.k_window is not None
                    and layer_cache.v_window is not None
                    and int(layer_cache.k_window.shape[2]) > 0
                ):
                    attn_out = _zero_copy_dense_ro_attention(
                        q_dense,
                        layer_cache.k_window,
                        layer_cache.v_window,
                        k_dense,
                        v_raw,
                        n_groups=n_groups,
                        scaling=scaling,
                    )
                    attn_out = attn_out.transpose(1, 2).reshape(B_batch, L_q, -1).contiguous()
                    return self.o_proj(attn_out), None
                k_d_use = k_dense
                v_d_use = v_raw
            else:
                layer_cache.append_tokens(k_dense, v_raw)
                assert layer_cache.k_window is not None and layer_cache.v_window is not None
                k_d_use = layer_cache.k_window
                v_d_use = layer_cache.v_window
            L_kv = int(k_d_use.shape[2])
            sdpa_kw: dict[str, Any] = {"scale": scaling}
            if L_q == 1:
                if _SDPA_HAS_ENABLE_GQA and n_groups > 1:
                    attn_out = F.scaled_dot_product_attention(
                        q_dense, k_d_use, v_d_use, is_causal=False, enable_gqa=True, **sdpa_kw
                    )
                elif n_groups > 1:
                    attn_out = torch.empty_like(q_dense)
                    for g in range(n_groups):
                        attn_out[:, g::n_groups] = F.scaled_dot_product_attention(
                            q_dense[:, g::n_groups].contiguous(),
                            k_d_use,
                            v_d_use,
                            is_causal=False,
                            **sdpa_kw,
                        )
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q_dense, k_d_use, v_d_use, is_causal=False, **sdpa_kw
                    )
            elif L_kv == L_q:
                if _SDPA_HAS_ENABLE_GQA and n_groups > 1:
                    attn_out = F.scaled_dot_product_attention(
                        q_dense, k_d_use, v_d_use, is_causal=True, enable_gqa=True, **sdpa_kw
                    )
                elif n_groups > 1:
                    attn_out = torch.empty_like(q_dense)
                    for g in range(n_groups):
                        attn_out[:, g::n_groups] = F.scaled_dot_product_attention(
                            q_dense[:, g::n_groups].contiguous(),
                            k_d_use,
                            v_d_use,
                            is_causal=True,
                            **sdpa_kw,
                        )
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q_dense, k_d_use, v_d_use, is_causal=True, **sdpa_kw
                    )
            else:
                # Causal chunked prefill against prior dense history + causal current chunk.
                # Group-slice q_dense instead of materializing k_window/v_window.repeat_interleave(n_groups)
                # (eliminates 2.0+ GiB peak VRAM & allocator fragmentation at 131K!).
                past_len = L_kv - L_q
                q_pos = torch.arange(L_q, device=dev).unsqueeze(1) + past_len
                k_pos = torch.arange(L_kv, device=dev).unsqueeze(0)
                mask = k_pos <= q_pos  # [L_q, L_kv] bool
                if n_groups > 1:
                    attn_out = torch.empty_like(q_dense)
                    for g in range(n_groups):
                        attn_out[:, g::n_groups] = F.scaled_dot_product_attention(
                            q_dense[:, g::n_groups].contiguous(),
                            k_d_use,
                            v_d_use,
                            attn_mask=mask,
                            **sdpa_kw,
                        )
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q_dense, k_d_use, v_d_use, attn_mask=mask, **sdpa_kw
                    )
            attn_out = attn_out.transpose(1, 2).reshape(B_batch, L_q, -1).contiguous()
            return self.o_proj(attn_out), None

        if ro_flag:
            start_pos = layer_cache.total_tokens
            pos_full = (
                cache_position.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
                if (cache_position is not None and cache_position.numel() == L_q)
                else torch.arange(start_pos, start_pos + L_q, device="cpu", dtype=torch.float32)
            )
            saved_telemetry = (
                layer_cache._last_ivf_scanned_val,
                layer_cache._last_unique_unfolded_val,
                layer_cache._last_radar_pr_val,
                layer_cache._last_adaptive_k_val,
                layer_cache.last_adaptive_k_max,
            )
            try:
                attn_out = _step_chunk_attention(
                    layer_cache=layer_cache,
                    q_lab_c=q_lab,
                    q_pre_c=q_pre,
                    k_lab_c=k_lab,
                    k_pre_c=k_pre,
                    v_c=v_raw,
                    pos_c=pos_full,
                    n_q=n_q,
                    n_kv=n_kv,
                    n_groups=n_groups,
                    d_h=d_h,
                    scaling=scaling,
                    allow_adaptive=False,
                    k_unfold_override=None,
                    is_decode_step=False,
                    read_only=True,
                )
            finally:
                (
                    layer_cache._last_ivf_scanned_val,
                    layer_cache._last_unique_unfolded_val,
                    layer_cache._last_radar_pr_val,
                    layer_cache._last_adaptive_k_val,
                    layer_cache.last_adaptive_k_max,
                ) = saved_telemetry
            attn_out = attn_out.transpose(1, 2).reshape(B_batch, L_q, -1).contiguous()
            return self.o_proj(attn_out), None

        # Split strictly at exact sink-fill / block-eviction boundaries so chunked execution
        # matches token-by-token execution across all chunk sizes (zero schedule drift).
        S_cfg = layer_cache.config.sink_tokens
        W_cfg = layer_cache.config.window_size
        B_cfg = layer_cache.config.block_size
        W_chunk = max(B_cfg, W_cfg)
        bulk_flag = bool(getattr(pkv, "_bulk_prefill_active", False))
        has_bulk_opt = (
            layer_cache.config.prefill_k_unfold is not None
            or (
                int(layer_cache.config.adaptive_k_max) > layer_cache.base_k_unfold
                and not bool(layer_cache.config.adaptive_k_prefill)
            )
        )
        # Preserve full cold retrieval + adaptive-k on the trailing W_cfg tokens of a single-call
        # long prompt (and on standalone query prompts L_q <= W_cfg) unless bulk_prefill() is active.
        bulk_tail_start = (L_q - W_cfg) if ((not bulk_flag) and has_bulk_opt and L_q > W_cfg) else 0
        if L_q > 1:
            layer_cache.clear_decode_lock()
        start_pos = layer_cache.total_tokens
        pos_full = (
            cache_position.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            if (cache_position is not None and cache_position.numel() == L_q)
            else torch.arange(start_pos, start_pos + L_q, device="cpu", dtype=torch.float32)
        )

        out_parts: list[torch.Tensor] = []
        c0 = 0
        while c0 < L_q:
            cur_s = 0 if layer_cache.k_sink is None else int(layer_cache.k_sink.shape[2])
            cur_w = 0 if layer_cache.k_window is None else int(layer_cache.k_window.shape[2])
            sink_rem = max(0, S_cfg - cur_s)
            win_rem = max(1, (W_cfg + B_cfg) - cur_w)
            # Fast un-chopped bulk path: when sinks are full and either bulk k_unfold==0 OR explicitly inside
            # bulk_prefill() with prefill_k_unfold > 0 under stateless per-block radar (radar_center_bath=="none",
            # index_mode=="flat"), pre-archive evicted blocks and apply exact per-query causal eligibility
            # (preserving exact chunk-size invariance while eliminating 8x subchunk chopping!).
            stride_cfg = int(layer_cache.config.prefill_unfold_stride)
            W_stride = max(1, W_cfg)
            k_pre_raw = layer_cache.config.prefill_k_unfold
            can_unchop_unfold = (
                layer_cache.config.radar_center_bath == "none"
                and layer_cache.config.index_mode == "flat"
                and layer_cache.radar_mode != "exact_oracle"
            )
            stride_rem = W_chunk
            if bulk_flag and k_pre_raw is not None and int(k_pre_raw) > 0 and stride_cfg > 1:
                pos0 = int(pos_full[c0].item())
                step_slot = pos0 // W_stride
                next_boundary = (step_slot + 1) * W_stride
                stride_rem = max(1, next_boundary - pos0)
                eff_k_pre: int | None = int(k_pre_raw) if ((step_slot % stride_cfg) == 0) else 0
            else:
                eff_k_pre = int(k_pre_raw) if k_pre_raw is not None else None

            fast_bulk_k0 = (
                (bulk_flag or (bulk_tail_start > 0 and c0 < bulk_tail_start))
                and eff_k_pre == 0
                and cur_s >= S_cfg
            )
            fast_bulk_unfold = (
                bulk_flag
                and eff_k_pre is not None
                and eff_k_pre > 0
                and cur_s >= S_cfg
                and can_unchop_unfold
            )
            if fast_bulk_k0 or fast_bulk_unfold:
                max_step = min(W_chunk, stride_rem)
            else:
                max_step = min(W_chunk, sink_rem + win_rem, stride_rem)
            c1 = min(L_q, c0 + max_step)
            if bulk_tail_start > 0 and c0 < bulk_tail_start < c1:
                c1 = bulk_tail_start
            is_bulk_sub = bulk_flag or (bulk_tail_start > 0 and c1 <= bulk_tail_start)
            k_unfold_sub: int | None = eff_k_pre if (is_bulk_sub and eff_k_pre is not None) else None
            allow_adapt_sub = (
                k_unfold_sub is None
                and int(layer_cache.config.adaptive_k_max) > layer_cache.base_k_unfold
                and (bool(layer_cache.config.adaptive_k_prefill) or (not is_bulk_sub))
            )
            if is_bulk_sub or k_unfold_sub is not None:
                layer_cache.clear_decode_lock()
            out_c = _step_chunk_attention(
                layer_cache=layer_cache,
                q_lab_c=q_lab[:, :, c0:c1, :],
                q_pre_c=q_pre[:, :, c0:c1, :],
                k_lab_c=k_lab[:, :, c0:c1, :],
                k_pre_c=k_pre[:, :, c0:c1, :],
                v_c=v_raw[:, :, c0:c1, :],
                pos_c=pos_full[c0:c1],
                n_q=n_q,
                n_kv=n_kv,
                n_groups=n_groups,
                d_h=d_h,
                scaling=scaling,
                allow_adaptive=allow_adapt_sub,
                k_unfold_override=k_unfold_sub,
                is_decode_step=(L_q == 1 and not is_bulk_sub),
            )
            out_parts.append(out_c)
            c0 = c1
        attn_out = out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=2)

        attn_out = attn_out.transpose(1, 2).reshape(B_batch, L_q, -1).contiguous()
        return self.o_proj(attn_out), None

    return fold_forward


def _micro_tiled_unfolded_fallback(
    *,
    layer_cache: FoldKVLayer,
    arena_content_frame: bool,
    q_g_all: torch.Tensor,      # [B, n_kv, L_c, n_groups, d_h] in work_dt
    blk_ids: torch.Tensor,      # [B, n_kv, L_c, U] long
    in_blk: torch.Tensor,       # [B, n_kv, L_c, U] long
    keep_m: torch.Tensor,       # [B, n_kv, L_c, U] bool
    scaling: float,
    work_dt: torch.dtype,
    pos_u_i: torch.Tensor | None = None,
    cs_tbl: torch.Tensor | None = None,
    sn_tbl: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Micro-tiled PyTorch fallback (zero giant 400 MiB [B, n_kv, 256, U, d_h] HBM peak!).

    Unpacks all unique cold blocks for the chunk ONCE, then streams query tiles of width
    ``Q_TILE = 32`` so temporary gather + RoPE buffers stay tiny on CPU, MPS, and CUDA.
    Returns ``(out_unf [B, n_q, L_c, d_h] fp32, lse_unf [B, n_q, L_c] fp32)``.
    """
    B_batch, n_kv, L_c, n_groups, d_h = q_g_all.shape
    n_q = n_kv * n_groups
    dev = q_g_all.device
    arena = layer_cache.active_cold_arena(content_frame=arena_content_frame)

    uniq_t = torch.unique(blk_ids)
    k_stack, v_stack = arena.unpack_unique(uniq_t, device=dev, dtype=work_dt)

    lut = torch.empty(len(arena), dtype=torch.long, device=dev)
    lut[uniq_t] = torch.arange(int(uniq_t.numel()), dtype=torch.long, device=dev)
    remapped_blk = lut[blk_ids]

    b_idx = torch.arange(B_batch, device=dev).view(B_batch, 1, 1, 1)
    h_idx = torch.arange(n_kv, device=dev).view(1, n_kv, 1, 1)

    q_tile = 32 if L_c > 32 else L_c
    out_chunks: list[torch.Tensor] = []
    lse_chunks: list[torch.Tensor] = []

    for q0 in range(0, L_c, q_tile):
        q1 = min(L_c, q0 + q_tile)
        rb_t = remapped_blk[:, :, q0:q1, :]
        ib_t = in_blk[:, :, q0:q1, :]
        km_t = keep_m[:, :, q0:q1, :]
        q_t = q_g_all[:, :, q0:q1, :, :]  # [B, n_kv, tL, n_groups, d_h]

        k_u = k_stack[b_idx, h_idx, rb_t, ib_t]  # [B, n_kv, tL, U, d_h]
        v_u = v_stack[b_idx, h_idx, rb_t, ib_t]
        if pos_u_i is not None and cs_tbl is not None and sn_tbl is not None:
            pu_t = pos_u_i[:, :, q0:q1, :]
            k_u = apply_rope(k_u, cs_tbl[pu_t], sn_tbl[pu_t])

        # [B, n_kv, tL, n_groups, d_h] @ [B, n_kv, tL, d_h, U] -> [B, n_kv, tL, n_groups, U]
        sc_t = torch.matmul(q_t, k_u.transpose(-2, -1)).float() * scaling
        sc_t = sc_t.masked_fill(~km_t.unsqueeze(3), float("-inf"))

        # Exact per-tile normalized output + LSE
        has_any = km_t.any(dim=-1, keepdim=True)  # [B, n_kv, tL, 1]
        lse_t = torch.logsumexp(sc_t, dim=-1)     # [B, n_kv, tL, n_groups]
        safe_lse = torch.where(has_any, lse_t, torch.zeros_like(lse_t))
        probs_t = torch.where(
            km_t.unsqueeze(3),
            torch.exp(sc_t - safe_lse.unsqueeze(-1)),
            torch.zeros_like(sc_t),
        )
        out_t = torch.matmul(probs_t.to(dtype=work_dt), v_u).float()  # [B, n_kv, tL, n_groups, d_h]
        lse_t = torch.where(has_any, lse_t, torch.full_like(lse_t, float("-inf")))

        # Reshape [B, n_kv, tL, n_groups, ...] -> [B, n_q, tL, ...]
        out_chunks.append(out_t.transpose(2, 3).reshape(B_batch, n_q, q1 - q0, d_h))
        lse_chunks.append(lse_t.transpose(2, 3).reshape(B_batch, n_q, q1 - q0))

    if len(out_chunks) == 1:
        return out_chunks[0], lse_chunks[0]
    return torch.cat(out_chunks, dim=2), torch.cat(lse_chunks, dim=2)


def _step_chunk_attention(
    *,
    layer_cache: FoldKVLayer,
    q_lab_c: torch.Tensor,
    q_pre_c: torch.Tensor,
    k_lab_c: torch.Tensor,
    k_pre_c: torch.Tensor,
    v_c: torch.Tensor,
    pos_c: torch.Tensor,
    n_q: int,
    n_kv: int,
    n_groups: int,
    d_h: int,
    scaling: float,
    allow_adaptive: bool | None = None,
    k_unfold_override: int | None = None,
    is_decode_step: bool = False,
    read_only: bool = False,
) -> torch.Tensor:
    """Execute one causal chunk/decode step against FoldKVLayer (standard or Gate 17D re-based)."""
    B_batch, _, L_c, _ = q_lab_c.shape
    dev, dt = q_lab_c.device, q_lab_c.dtype
    work_dt = dt if dev.type == "cuda" else torch.float32

    n_b = layer_cache.num_archived_blocks
    k_base = layer_cache.base_k_unfold if k_unfold_override is None else int(k_unfold_override)

    def _select_with_optional_lock(
        q_s: torch.Tensor,
        *,
        max_blocks_per_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        can_lock = (
            (not read_only)
            and is_decode_step
            and L_c == 1
            and k_unfold_override is None
            and max_blocks_per_q is None
            and layer_cache.config.decode_lock_chart
        )
        if (
            can_lock
            and layer_cache._locked_top_blk is not None
            and layer_cache._locked_remaining > 0
            and layer_cache._locked_n_b == n_b
            and int(layer_cache._locked_top_blk.shape[0]) == B_batch
        ):
            layer_cache._locked_remaining -= 1
            return layer_cache._locked_top_blk, layer_cache._locked_blk_valid
        tb, bv = layer_cache.select_blocks_adaptive(
            q_s,
            q_pre=q_pre_c,
            scaling=scaling,
            k_unfold=k_unfold_override,
            allow_adaptive=allow_adaptive,
            max_blocks_per_q=max_blocks_per_q,
        )
        if can_lock:
            layer_cache._locked_top_blk = tb
            layer_cache._locked_blk_valid = bv
            layer_cache._locked_remaining = max(0, int(layer_cache.config.decode_lock_steps) - 1)
            layer_cache._locked_n_b = n_b
        return tb, bv

    already_appended = False
    if not layer_cache.config.rebase_positions or layer_cache.inv_freq is None:
        # --- Standard M7+M8 reversible virtual memory ---
        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []
        if layer_cache.k_sink is not None and layer_cache.v_sink is not None:
            parts_k.append(layer_cache.k_sink)
            parts_v.append(layer_cache.v_sink)
        if layer_cache.k_window is not None and layer_cache.v_window is not None:
            parts_k.append(layer_cache.k_window)
            parts_v.append(layer_cache.v_window)
        parts_k.append(k_lab_c)
        parts_v.append(v_c)

        k_sw = torch.cat(parts_k, dim=2)
        v_sw = torch.cat(parts_v, dim=2)
        L_sw = int(k_sw.shape[2])
        k_sw_e = k_sw.repeat_interleave(n_groups, dim=1)
        v_sw_e = v_sw.repeat_interleave(n_groups, dim=1)

        S_cur = 0 if layer_cache.k_sink is None else int(layer_cache.k_sink.shape[2])
        W_prev_s = 0 if layer_cache.k_window is None else int(layer_cache.k_window.shape[2])
        W_cfg_s = layer_cache.config.window_size
        B_cfg_s = layer_cache.config.block_size
        is_unchopped_std = (not read_only) and ((W_prev_s + L_c) > (W_cfg_s + B_cfg_s))
        max_blk_std: torch.Tensor | None = None
        if is_unchopped_std:
            q_i = torch.arange(L_c, device=dev)
            evict_off = torch.div(W_prev_s + q_i - W_cfg_s, B_cfg_s, rounding_mode="floor").clamp_min(0) * B_cfg_s
            k_j = torch.arange(L_sw, device=dev).unsqueeze(0)
            blk_mask = (k_j <= (S_cur + W_prev_s + q_i.unsqueeze(1))) & (
                (k_j < S_cur) | (k_j >= (S_cur + evict_off.unsqueeze(1)))
            )
            if k_base > 0:
                # Pre-archive newly evicted blocks & enforce exact per-query causal eligibility (chunk-invariant!)
                max_blk_std = n_b + torch.div(evict_off, B_cfg_s, rounding_mode="floor")
                layer_cache.append_tokens(k_lab_c, v_c, k_pre=k_pre_c, positions=pos_c)
                already_appended = True
                n_b = layer_cache.num_archived_blocks
        else:
            blk_mask = None

        has_cold_std = (n_b > 0 and k_base > 0) and (
            max_blk_std is None or int(max_blk_std.max().item()) > 0
        )
        if (not has_cold_std) and is_unchopped_std:
            # Un-chopped fast bulk k=0 SDPA with exact block-sliding causal window mask!
            out = F.scaled_dot_product_attention(
                q_lab_c.to(dtype=work_dt),
                k_sw_e.to(dtype=work_dt),
                v_sw_e.to(dtype=work_dt),
                attn_mask=blk_mask,
                scale=scaling,
            ).to(dtype=dt)
        else:
            sc_sw = torch.matmul(q_lab_c.float(), k_sw_e.float().transpose(-2, -1)) * scaling
            if is_unchopped_std and blk_mask is not None:
                sc_sw = sc_sw.masked_fill(~blk_mask.view(1, 1, L_c, L_sw), float("-inf"))
            elif L_c > 1:
                tail_start = L_sw - L_c
                causal_triu = torch.triu(
                    torch.full((L_c, L_c), float("-inf"), device=dev, dtype=torch.float32), diagonal=1
                )
                sc_sw[:, :, :, tail_start:] = sc_sw[:, :, :, tail_start:] + causal_triu

            if not has_cold_std:
                probs = F.softmax(sc_sw, dim=-1)
                out = torch.matmul(probs, v_sw_e.float()).to(dtype=dt)
            else:
                top_blk, blk_valid = _select_with_optional_lock(q_lab_c, max_blocks_per_q=max_blk_std)
                halo = int(getattr(layer_cache.config, "seam_halo", 0))
                blk_ids, in_blk, keep_m = layer_cache.build_token_gather_indices(
                    top_blk, halo=halo, blk_valid=blk_valid, blocks_sorted=False, max_blocks_per_q=max_blk_std
                )
                q_g_all = q_lab_c.to(dtype=work_dt).reshape(B_batch, n_kv, n_groups, L_c, d_h).transpose(2, 3)

                arena = layer_cache.active_cold_arena(content_frame=False)
                if can_use_triton_fold_kivi3(arena, dev, d_h, rebase=False):
                    out_u_g, lse_u_g = triton_unfolded_kivi3_attention(
                        q_g=q_g_all,
                        arena=arena,
                        blk_ids=blk_ids,
                        in_blk=in_blk,
                        keep_mask=keep_m,
                        scaling=scaling,
                    )
                    out_unf = out_u_g.transpose(2, 3).reshape(B_batch, n_q, L_c, d_h)
                    lse_unf = lse_u_g.transpose(2, 3).reshape(B_batch, n_q, L_c)
                else:
                    out_unf, lse_unf = _micro_tiled_unfolded_fallback(
                        layer_cache=layer_cache,
                        arena_content_frame=False,
                        q_g_all=q_g_all,
                        blk_ids=blk_ids,
                        in_blk=in_blk,
                        keep_m=keep_m,
                        scaling=scaling,
                        work_dt=work_dt,
                    )

                out = _merge_local_and_unfolded_lse(
                    sc_sw, v_sw_e, out_unf, lse_unf, work_dt=work_dt, out_dt=dt
                )

        if (not already_appended) and (not read_only):
            layer_cache.append_tokens(k_lab_c, v_c, k_pre=k_pre_c, positions=pos_c)
        return out

    # --- Gate 17D / Lean Module 22: Window-Anchored Content-Frame Position Re-Basing ---
    inv_f = layer_cache.inv_freq.to(device=dev)
    rot_d = int(inv_f.numel() * 2)
    S_len = 0 if layer_cache.k_sink_pre is None else int(layer_cache.k_sink_pre.shape[2])
    W_prev = 0 if layer_cache.k_window_pre is None else int(layer_cache.k_window_pre.shape[2])
    W_cfg_r = layer_cache.config.window_size
    B_cfg_r = layer_cache.config.block_size
    is_unchopped_r = (not read_only) and ((W_prev + L_c) > (W_cfg_r + B_cfg_r))

    k_loc_parts: list[torch.Tensor] = []
    v_loc_parts: list[torch.Tensor] = []
    if S_len > 0 and layer_cache.k_sink_pre is not None and layer_cache.v_sink is not None:
        pos_s = torch.arange(0, S_len, device=dev, dtype=torch.float32)
        cs_s, sn_s = rope_cos_sin(inv_f, pos_s)
        k_loc_parts.append(
            apply_rope(
                layer_cache.k_sink_pre.float(),
                cs_s.view(1, 1, S_len, rot_d),
                sn_s.view(1, 1, S_len, rot_d),
            )
        )
        v_loc_parts.append(layer_cache.v_sink)

    w_pre_parts: list[torch.Tensor] = []
    if W_prev > 0 and layer_cache.k_window_pre is not None and layer_cache.v_window is not None:
        w_pre_parts.append(layer_cache.k_window_pre)
        v_loc_parts.append(layer_cache.v_window)
    w_pre_parts.append(k_pre_c)
    v_loc_parts.append(v_c)

    evict_off_r: torch.Tensor | None = None
    max_blk_r: torch.Tensor | None = None
    if is_unchopped_r:
        q_i = torch.arange(L_c, device=dev)
        evict_off_r = torch.div(W_prev + q_i - W_cfg_r, B_cfg_r, rounding_mode="floor").clamp_min(0) * B_cfg_r
        if k_base > 0:
            # Pre-archive newly evicted blocks & enforce exact per-query causal eligibility (chunk-invariant!)
            max_blk_r = n_b + torch.div(evict_off_r, B_cfg_r, rounding_mode="floor")
            layer_cache.append_tokens(k_lab_c, v_c, k_pre=k_pre_c, positions=pos_c)
            already_appended = True
            n_b = layer_cache.num_archived_blocks

    k_eff = min(k_base, n_b)
    if max_blk_r is not None and int(max_blk_r.max().item()) == 0:
        k_eff = 0
    U_len = k_eff * layer_cache.config.block_size

    k_w_all_pre = torch.cat(w_pre_parts, dim=2)
    W_total = int(k_w_all_pre.shape[2])
    pos_w = torch.arange(S_len + U_len, S_len + U_len + W_total, device=dev, dtype=torch.float32)
    cs_w, sn_w = rope_cos_sin(inv_f, pos_w)
    k_loc_parts.append(
        apply_rope(k_w_all_pre.float(), cs_w.view(1, 1, W_total, rot_d), sn_w.view(1, 1, W_total, rot_d))
    )

    q_re = apply_rope(
        q_pre_c.float(),
        cs_w[-L_c:].view(1, 1, L_c, rot_d),
        sn_w[-L_c:].view(1, 1, L_c, rot_d),
    )

    k_loc = torch.cat(k_loc_parts, dim=2)
    v_loc = torch.cat(v_loc_parts, dim=2)
    L_loc = int(k_loc.shape[2])
    k_loc_e = k_loc.repeat_interleave(n_groups, dim=1)
    v_loc_e = v_loc.float().repeat_interleave(n_groups, dim=1)

    if U_len == 0 and is_unchopped_r:
        assert evict_off_r is not None
        # Un-chopped fast bulk k=0 rebased attention with EXACT eviction-adjusted sink RoPE phase!
        # Window/chunk pairs depend only on translation-invariant relative distance (W_prev + i - j),
        # while stationary sinks [0..S_len) use exact per-query rebased position (S_len + W_prev + i - evict_off[i]).
        q_i = torch.arange(L_c, device=dev)
        k_w_j = torch.arange(W_total, device=dev).unsqueeze(0)
        win_mask = (k_w_j <= (W_prev + q_i.unsqueeze(1))) & (k_w_j >= evict_off_r.unsqueeze(1))

        # Window/chunk scores [B, n_q, L_c, W_total]
        k_win_e = k_loc_parts[-1].repeat_interleave(n_groups, dim=1)
        sc_win = torch.matmul(q_re.to(dtype=work_dt), k_win_e.to(dtype=work_dt).transpose(-2, -1)).float() * scaling
        sc_win = sc_win.masked_fill(~win_mask.view(1, 1, L_c, W_total), float("-inf"))

        if S_len > 0:
            pos_q_sink = (S_len + W_prev + q_i - evict_off_r).to(dtype=torch.float32)
            cs_qs, sn_qs = rope_cos_sin(inv_f, pos_q_sink)
            q_re_sink = apply_rope(
                q_pre_c.float(),
                cs_qs.view(1, 1, L_c, rot_d),
                sn_qs.view(1, 1, L_c, rot_d),
            )
            k_sink_e = k_loc_parts[0].repeat_interleave(n_groups, dim=1)
            sc_sink = torch.matmul(
                q_re_sink.to(dtype=work_dt), k_sink_e.to(dtype=work_dt).transpose(-2, -1)
            ).float() * scaling
            sc_all = torch.cat((sc_sink, sc_win), dim=-1)
        else:
            sc_all = sc_win

        probs = F.softmax(sc_all, dim=-1).to(dtype=work_dt)
        out = torch.matmul(probs, v_loc_e.to(dtype=work_dt)).to(dtype=dt)
    else:
        if is_unchopped_r:
            assert evict_off_r is not None
            q_i = torch.arange(L_c, device=dev)
            k_w_j = torch.arange(W_total, device=dev).unsqueeze(0)
            win_mask_r = (k_w_j <= (W_prev + q_i.unsqueeze(1))) & (k_w_j >= evict_off_r.unsqueeze(1))
            k_win_e = k_loc_parts[-1].repeat_interleave(n_groups, dim=1)
            sc_win_r = torch.matmul(q_re.to(dtype=work_dt), k_win_e.to(dtype=work_dt).transpose(-2, -1)).float() * scaling
            sc_win_r = sc_win_r.masked_fill(~win_mask_r.view(1, 1, L_c, W_total), float("-inf"))
            sc_loc = sc_win_r  # sinks scored below with exact per-(b, h, q_i) pos_q
        else:
            sc_loc = torch.matmul(q_re, k_loc_e.transpose(-2, -1)) * scaling
            if L_c > 1:
                tail_start = L_loc - L_c
                causal_triu = torch.triu(
                    torch.full((L_c, L_c), float("-inf"), device=dev, dtype=torch.float32), diagonal=1
                )
                sc_loc[:, :, :, tail_start:] = sc_loc[:, :, :, tail_start:] + causal_triu

        if U_len == 0:
            probs = F.softmax(sc_loc, dim=-1)
            out = torch.matmul(probs, v_loc_e).to(dtype=dt)
        else:
            top_blk, blk_valid = _select_with_optional_lock(q_re, max_blocks_per_q=max_blk_r)
            halo = int(getattr(layer_cache.config, "seam_halo", 0))
            blk_ids, in_blk, keep_m = layer_cache.build_token_gather_indices(
                top_blk, halo=halo, blk_valid=blk_valid, blocks_sorted=True, max_blocks_per_q=max_blk_r
            )
            U_actual = int(blk_ids.shape[-1])

            if halo > 0 or blk_valid is not None or is_unchopped_r:
                # Exact gap-free chronological positions per (b, h, q): only unique valid tokens advance position,
                # and un-chopped bulk chunks shift pos_q by exact -evict_off_r relative to sinks & unfolded cold!
                pos_u_i = S_len + (keep_m.long().cumsum(dim=-1) - 1).clamp_min(0)
                n_unique = keep_m.sum(dim=-1).to(torch.float32)
                pos_tbl = torch.arange(S_len + U_actual + 1, device=dev, dtype=torch.float32)
                cs_tbl_f32, sn_tbl_f32 = rope_cos_sin(inv_f, pos_tbl)

                q_idx = torch.arange(L_c, device=dev, dtype=torch.float32).view(1, 1, L_c)
                if evict_off_r is not None:
                    pos_q = S_len + n_unique + float(W_prev) + q_idx - evict_off_r.to(dtype=torch.float32).view(1, 1, L_c)
                else:
                    pos_q = S_len + n_unique + float(W_prev) + q_idx
                cs_q, sn_q = rope_cos_sin(inv_f, pos_q)
                q_pre_g = q_pre_c.float().reshape(B_batch, n_kv, n_groups, L_c, d_h)
                q_re_g = apply_rope(q_pre_g, cs_q.unsqueeze(2), sn_q.unsqueeze(2))

                # Sinks (fixed at 0..S_len-1) use the exact per-(b, h, q_i) rotated query q_re_g.
                sc_loc_parts: list[torch.Tensor] = []
                if S_len > 0:
                    sc_sink_g = torch.matmul(
                        q_re_g.reshape(B_batch, n_kv, n_groups * L_c, d_h),
                        k_loc_parts[0].transpose(-2, -1),
                    ).reshape(B_batch, n_kv, n_groups, L_c, S_len) * scaling
                    sc_loc_parts.append(sc_sink_g.reshape(B_batch, n_q, L_c, S_len))
                sc_win_part = sc_loc if is_unchopped_r else sc_loc[:, :, :, S_len:]
                sc_loc_parts.append(sc_win_part)
                sc_loc = torch.cat(sc_loc_parts, dim=-1) if len(sc_loc_parts) > 1 else sc_loc_parts[0]
                q_g_all = q_re_g.to(dtype=work_dt).transpose(2, 3)  # [B, n_kv, L_c, n_groups, d_h]
            else:
                pos_u_1d = torch.arange(S_len, S_len + U_actual, device=dev, dtype=torch.long)
                pos_u_i = pos_u_1d.view(1, 1, 1, U_actual).expand(B_batch, n_kv, L_c, U_actual)
                pos_tbl = torch.arange(S_len + U_actual + 1, device=dev, dtype=torch.float32)
                cs_tbl_f32, sn_tbl_f32 = rope_cos_sin(inv_f, pos_tbl)
                q_g_all = q_re.to(dtype=work_dt).reshape(B_batch, n_kv, n_groups, L_c, d_h).transpose(2, 3)

            arena = layer_cache.active_cold_arena(content_frame=True)
            if can_use_triton_fold_kivi3(arena, dev, d_h, rot_d=rot_d, rebase=True):
                out_u_g, lse_u_g = triton_unfolded_kivi3_attention(
                    q_g=q_g_all,
                    arena=arena,
                    blk_ids=blk_ids,
                    in_blk=in_blk,
                    keep_mask=keep_m,
                    scaling=scaling,
                    pos_u=pos_u_i,
                    cos_tbl=cs_tbl_f32,
                    sin_tbl=sn_tbl_f32,
                )
                out_unf = out_u_g.transpose(2, 3).reshape(B_batch, n_q, L_c, d_h)
                lse_unf = lse_u_g.transpose(2, 3).reshape(B_batch, n_q, L_c)
            else:
                out_unf, lse_unf = _micro_tiled_unfolded_fallback(
                    layer_cache=layer_cache,
                    arena_content_frame=True,
                    q_g_all=q_g_all,
                    blk_ids=blk_ids,
                    in_blk=in_blk,
                    keep_m=keep_m,
                    scaling=scaling,
                    work_dt=work_dt,
                    pos_u_i=pos_u_i,
                    cs_tbl=cs_tbl_f32.to(dtype=work_dt),
                    sn_tbl=sn_tbl_f32.to(dtype=work_dt),
                )

            out = _merge_local_and_unfolded_lse(
                sc_loc, v_loc_e, out_unf, lse_unf, work_dt=work_dt, out_dt=dt
            )

    if (not already_appended) and (not read_only):
        layer_cache.append_tokens(k_lab_c, v_c, k_pre=k_pre_c, positions=pos_c)
    return out


class FoldMemoryHandle:
    """Reversible handle / context manager attaching M7+M8 FoldKVCache to a HuggingFace model."""

    def __init__(self, model: nn.Module, cache: FoldKVCache) -> None:
        self.model = model
        self.cache = cache
        self._originals: list[tuple[nn.Module, Any]] = []
        self._pre_hooks: list[Any] = []
        self._attached = False

    def _register_mask_preflight(self, mod: nn.Module) -> None:
        """Validate raw model-level attention_mask BEFORE mask slicing or any layer mutates cache."""
        try:
            params = list(inspect.signature(mod.forward).parameters.keys())
        except (TypeError, ValueError):
            params = []
        am_pos = params.index("attention_mask") if "attention_mask" in params else None
        pkv_pos = params.index("past_key_values") if "past_key_values" in params else None
        cache_pos = params.index("cache") if "cache" in params else None

        def _pre_hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            pkv = kwargs.get("cache")
            if pkv is None and cache_pos is not None and cache_pos < len(args):
                pkv = args[cache_pos]
            if pkv is None:
                pkv = kwargs.get("past_key_values")
            if pkv is None and pkv_pos is not None and pkv_pos < len(args):
                pkv = args[pkv_pos]
            if pkv is None:
                pkv = kwargs.get("past_key_value")
            if pkv is None:
                pkv = self.cache
            if not isinstance(pkv, FoldKVCache):
                return
            if not any(isinstance(ly, FoldKVLayer) and ly.is_global for ly in pkv.layers):
                return

            am = kwargs.get("attention_mask")
            if am is None and am_pos is not None and am_pos < len(args):
                am = args[am_pos]
            _validate_attention_mask(am)

        self._pre_hooks.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))

    def attach(self) -> "FoldMemoryHandle":
        if self._attached:
            return self
        self._register_mask_preflight(self.model)
        for sub_attr in ("model", "transformer"):
            sub = getattr(self.model, sub_attr, None)
            if isinstance(sub, nn.Module) and sub is not self.model:
                self._register_mask_preflight(sub)
        layers = get_transformer_layers(self.model)
        for li, layer in enumerate(layers):
            attn = get_attention_module(layer)
            orig_fwd = attn.forward
            self._originals.append((attn, orig_fwd))
            wrapped = _make_fold_attention_forward(orig_fwd, li, self.cache)
            attn.forward = types.MethodType(wrapped, attn)  # type: ignore[method-assign]
        self._attached = True
        return self

    def detach(self) -> None:
        if not self._attached:
            return
        for h in self._pre_hooks:
            h.remove()
        self._pre_hooks.clear()
        for attn, orig_fwd in self._originals:
            attn.forward = orig_fwd  # type: ignore[method-assign]
        self._originals.clear()
        self._attached = False

    def __enter__(self) -> FoldKVCache:
        self.attach()
        return self.cache

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()


def attach_fold_memory(
    model: nn.Module,
    cache_or_config: FoldKVCache | FoldKVConfig | None = None,
    *,
    cache: FoldKVCache | None = None,
    config: FoldKVConfig | None = None,
    **kwargs: Any,
) -> FoldMemoryHandle:
    """Attach M7+M8 reversible virtual memory to any standard HuggingFace RoPE CausalLM."""
    if cache is not None:
        resolved_cache = cache
    elif isinstance(cache_or_config, FoldKVCache):
        resolved_cache = cache_or_config
    else:
        cfg = config if config is not None else cache_or_config
        resolved_cache = FoldKVCache.from_model(model, config=cfg, **kwargs)
    return FoldMemoryHandle(model, resolved_cache)
