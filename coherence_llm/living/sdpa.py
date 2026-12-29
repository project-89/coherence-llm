"""Block-aware GQA-native SDPA hook (`coherence_living_sdpa`) for HuggingFace CausalLMs.

Supports single-pass whole-prompt suffix radar (`Q_len == T` with `radar_q_offset == pre_cut`),
vectorized block-suffix biased replay (`Q_len == L_q`), 4D causal prefill isolation (`F`),
and decode-time `Q_len == 1` K-only radar + living confinement bias (`dK/dt != 0`).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


@dataclass
class LivingSDPAState:
    active: bool = False
    radar_layers: set[int] = field(default_factory=set)
    kv_pre_len: int = 0
    num_blocks: int = 0
    tok_to_block: torch.Tensor | None = None    # [B, kv_pre_len] int64 in 0..num_blocks
    radar_q_offset: int = 0                     # Start row inside `query` for suffix radar (0 or pre_cut)
    bias_tensor: torch.Tensor | None = None     # [B, 1, 1, kv_pre_len] additive log-confinement bias
    prefill_4d_mask: torch.Tensor | None = None # [B, 1, pre_cut, pre_cut] additive isolation mask
    mask_radar_with_bias: bool = False          # Apply bias_tensor before softmax inside radar (for Wavefront exclusion)
    capture_tok_peak: bool = False              # Optional per-token max radar probability [B, kv_pre_len] for focused bridge probing
    radar_obs: dict[int, torch.Tensor] = field(default_factory=dict)  # layer -> [B, H_q, L_q, nb] float32
    tok_radar_obs: dict[int, torch.Tensor] = field(default_factory=dict)  # layer -> [B, kv_pre_len] float32

    def reset(self) -> None:
        self.active = False
        self.radar_layers = set()
        self.kv_pre_len = 0
        self.num_blocks = 0
        self.tok_to_block = None
        self.radar_q_offset = 0
        self.bias_tensor = None
        self.prefill_4d_mask = None
        self.mask_radar_with_bias = False
        self.capture_tok_peak = False
        self.radar_obs = {}
        self.tok_radar_obs = {}


LIVING_SDPA_STATE = LivingSDPAState()
LIVING_ATTN_IMPL_NAME = "coherence_living_sdpa"


def reset_living_sdpa_state() -> None:
    LIVING_SDPA_STATE.reset()


def _to_additive_mask(mask: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return torch.where(
            mask.to(device),
            torch.zeros((), dtype=dtype, device=device),
            torch.full((), float("-inf"), dtype=dtype, device=device),
        )
    return mask.to(device=device, dtype=dtype)


def build_rect_causal_mask(
    pre_len: int, q_len: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Build exact [1, 1, q_len, pre_len + q_len] additive causal mask: M_{ij} = 0 iff j <= pre_len + i."""
    t_k = pre_len + q_len
    i_idx = torch.arange(q_len, device=device).unsqueeze(1)
    j_idx = torch.arange(t_k, device=device).unsqueeze(0)
    allowed = j_idx <= (pre_len + i_idx)
    return torch.where(
        allowed,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), float("-inf"), dtype=dtype, device=device),
    ).view(1, 1, q_len, t_k)


def build_prefill_isolation_4d_mask(
    shifted_spans_batch: list[list[tuple[int, int]]],
    retained_blocks_batch: list[set[int]],
    pre_cut: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Build exact [B, 1, pre_cut, pre_cut] additive 4D isolation mask:
    -inf strictly where query is retained, key is evicted, and key < query."""
    B = len(shifted_spans_batch)
    p4 = torch.zeros((B, 1, pre_cut, pre_cut), dtype=torch.float32, device=device)
    q_idx = torch.arange(pre_cut, device=device).unsqueeze(1)
    k_idx = torch.arange(pre_cut, device=device).unsqueeze(0)
    strict_causal = k_idx < q_idx
    for b in range(B):
        hot = retained_blocks_batch[b]
        ev_mask = torch.zeros(pre_cut, dtype=torch.bool, device=device)
        for bi, (s, e) in enumerate(shifted_spans_batch[b]):
            if bi not in hot:
                ev_mask[s:e] = True
        ret_mask = ~ev_mask
        p4[b, 0][ret_mask.unsqueeze(1) & ev_mask.unsqueeze(0) & strict_causal] = float("-inf")
    return p4


def coherence_living_sdpa(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Unified vectorized GQA-native SDPA supporting arbitrary Q_len >= 1.

    - Single-pass whole-prompt suffix radar: extracts exact block-max probabilities
      for query slice `[radar_q_offset : Q_len]` against `key[:, :, :T_k]` in one
      batched kernel call (`[B, H_q, L_radar, nb]`).
    - Vectorized block-suffix bias (`bias_tensor` broadcast across all `Q_len` rows).
    - Exact 4D causal prefill isolation (`prefill_4d_mask`).
    """
    st = LIVING_SDPA_STATE
    lidx = getattr(module, "layer_idx", -1)
    B, H_q, Q_len, D = query.shape
    H_kv = key.shape[1]
    ng = getattr(module, "num_key_value_groups", max(1, H_q // max(H_kv, 1)))
    T_k = int(key.shape[2])

    # 1. Vectorized GQA-native K-only radar (works for Q_len == 1, L_q, or full T!)
    if (
        st.active
        and lidx in st.radar_layers
        and st.tok_to_block is not None
        and st.num_blocks > 0
        and T_k >= st.kv_pre_len
    ):
        q_off = int(st.radar_q_offset)
        if 0 <= q_off < Q_len:
            q_sub = query[:, :, q_off:, :]
            L_r = int(q_sub.shape[2])
            # Exact GQA matmul: [B*H_kv, ng*L_r, D] x [B*H_kv, D, T_k] -> [B, H_q, L_r, T_k]
            q_g = q_sub.reshape(B * H_kv, ng * L_r, D)
            k_g = key.reshape(B * H_kv, T_k, D)
            aw = torch.bmm(q_g, k_g.transpose(1, 2)).reshape(B, H_q, L_r, T_k) * scaling
            if attention_mask is not None:
                am_sub = attention_mask[:, :, q_off : q_off + L_r, :T_k]
                aw = aw + _to_additive_mask(am_sub, aw.dtype, aw.device)
            elif L_r > 1:
                aw = aw + build_rect_causal_mask(T_k - L_r, L_r, aw.dtype, aw.device)
            aw_f = aw.float()
            if st.mask_radar_with_bias and st.bias_tensor is not None:
                aw_f = aw_f.clone()
                aw_f[:, :, :, : st.kv_pre_len] = aw_f[:, :, :, : st.kv_pre_len] + st.bias_tensor.to(
                    device=aw_f.device, dtype=torch.float32
                )
            lse = torch.logsumexp(aw_f, dim=-1, keepdim=True)
            aw_pre = aw_f[:, :, :, : st.kv_pre_len]
            obs_full = torch.full(
                (B, H_q, L_r, st.num_blocks + 1), -1e9, dtype=torch.float32, device=aw.device
            )
            idx = st.tok_to_block.view(B, 1, 1, st.kv_pre_len).expand(B, H_q, L_r, st.kv_pre_len)
            obs_full.scatter_reduce_(3, idx, aw_pre, reduce="amax", include_self=True)
            probs = torch.exp(obs_full[:, :, :, 1:] - lse)
            st.radar_obs[lidx] = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).detach()
            if st.capture_tok_peak:
                # Per-token max softmax probability across heads & probe tokens [B, kv_pre_len] (zero extra matmul!)
                tok_p = torch.exp(aw_pre - lse).amax(dim=(1, 2))
                st.tok_radar_obs[lidx] = torch.nan_to_num(tok_p, nan=0.0, posinf=0.0, neginf=0.0).detach()

    # 2. Additive mask composition (4D prefill isolation OR living confinement bias OR stock SDPA)
    em = attention_mask[:, :, :, :T_k] if attention_mask is not None else None
    if st.active and Q_len > 1 and st.prefill_4d_mask is not None:
        if em is None:
            causal = torch.triu(
                torch.full((1, 1, Q_len, T_k), float("-inf"), dtype=query.dtype, device=query.device),
                diagonal=1,
            )
            em = causal.expand(B, 1, Q_len, T_k) + st.prefill_4d_mask.to(device=query.device, dtype=query.dtype)
        else:
            em = _to_additive_mask(em, query.dtype, query.device) + st.prefill_4d_mask.to(
                device=query.device, dtype=query.dtype
            )
    elif st.active and st.bias_tensor is not None and T_k >= st.kv_pre_len:
        if em is None:
            if Q_len > 1:
                em = build_rect_causal_mask(T_k - Q_len, Q_len, query.dtype, query.device).expand(
                    B, 1, Q_len, T_k
                ).clone()
            else:
                em = torch.zeros((B, 1, 1, T_k), dtype=query.dtype, device=query.device)
        else:
            em = _to_additive_mask(em, query.dtype, query.device).clone()
        bt = st.bias_tensor.to(device=query.device, dtype=em.dtype)
        em[:, :, :, : st.kv_pre_len] = em[:, :, :, : st.kv_pre_len] + bt

    out = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=em,
        dropout_p=0.0,
        scale=scaling,
        is_causal=(em is None and Q_len > 1),
        enable_gqa=(ng > 1),
    )
    return out.transpose(1, 2).contiguous(), None


def ensure_living_sdpa_registered() -> str:
    """Idempotently register `coherence_living_sdpa` in HuggingFace attention dispatchers."""
    if LIVING_ATTN_IMPL_NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(LIVING_ATTN_IMPL_NAME, coherence_living_sdpa)
    if LIVING_ATTN_IMPL_NAME not in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS.register(LIVING_ATTN_IMPL_NAME, ALL_MASK_ATTENTION_FUNCTIONS["eager"])
    return LIVING_ATTN_IMPL_NAME


@contextmanager
def attach_living_reasoning(model: nn.Module) -> Iterator[nn.Module]:
    """Reversibly attach `coherence_living_sdpa` to any HuggingFace CausalLM."""
    ensure_living_sdpa_registered()
    prev_impl = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = LIVING_ATTN_IMPL_NAME
    reset_living_sdpa_state()
    try:
        yield model
    finally:
        reset_living_sdpa_state()
        if prev_impl is not None:
            model.config._attn_implementation = prev_impl
