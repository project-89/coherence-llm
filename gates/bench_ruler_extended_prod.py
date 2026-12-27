"""Extended-Context, Matched-Budget, Direct Production-Hook RULER-Inspired Benchmark Suite.

Addresses every scientific rigor gate for extended-context (16K -> 32K -> 64K) and genuinely
beyond-native evaluation (e.g., Qwen/Qwen3-8B-Base with max_position_embeddings=32,768 at 64K = 2.0x native):

  1. Direct Production Hooks: All FoldKV arms invoke `attach_fold_memory(...)` end-to-end
     (streaming block-by-block eviction, KIVI-3 cold archive, production `depth_adaptive_ir`
     with `ceil(L/3)` early Pre-RoPE IR envelopes, `±8` gap-free deduplicated seam halo,
     optional beyond-native `rebase_positions=True`, and optional `SphericalIVFIndex`).
  2. Fair Published & Matched-Budget Quest Baselines (ZERO KIVI-3 handicap):
     - `quest_fp16_published_k16`: Unquantized FP16 Quest min/max (`512 B/head/blk`), keeps
       layers `0–1` dense per Quest §§3.4 & 4.1, uncompressed BF16 cold KV, `k=16` (`512` slots).
     - `quest_fp16_matched_k24`: Same published Quest with **`k=24` (`768` archived slots)**,
       matching/exceeding the maximum gathered tensor width of `adaptive_k16 + halo=8` (`768`).
  3. Full Provenance & Telemetry per Trial:
     - Exact realized `hist_len` assertion across all 6 RULER-inspired tasks (incl. dynamic CWE).
     - Balanced target depths across trials (not restricted to early slots).
     - Per-trial `generated_text`, `generated_ids`, `targets`, `recall`, `exact_match`,
       `mean_unique_unfolded_tokens`, `prefill_sec`, `ttft_ms`, `decode_tok_s`, `peak_vram_mib`,
       and complete `cache.memory_stats()` separating theoretical packed vs. actual resident bytes.
     - Corpus SHA-256 digest, model HF commit revision, `max_position_embeddings`, `rope_theta`,
       and hardware/library versions.

Usage:
  # Local tiny CPU parity & beyond-native smoke check (<5s, zero downloads):
  PYTHONPATH=. python gates/bench_ruler_extended_prod.py --dry-run-tiny

  # Extended-context Blackwell G4 / CUDA / MPS run (16K -> 32K -> 64K):
  PYTHONPATH=. python gates/bench_ruler_extended_prod.py \
      --model Qwen/Qwen3-8B-Base --corpus /content/pg19_val_1m.txt \
      --lengths 16384,32768,65536 --n-trials 4 \
      --output results/ruler_extended_prod_qwen3_8b_base.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, Qwen3Config, Qwen3ForCausalLM

from coherence_llm.memory import FoldKVCache, FoldKVConfig, attach_fold_memory
from coherence_llm.memory.hooks import _apply_optional_qk_norm
from coherence_llm.memory.rope import apply_rope, rope_cos_sin
from coherence_llm.model_adapter import get_attention_module, get_transformer_layers
from gates.bench_ruler_honest import (
    _QA_DOCS,
    _WORD_POOL,
    _fallback_filler_text,
    _inject_spans_into_haystack,
    _pick_device,
    _score_recall,
)


# ---------------------------------------------------------------------------
# Fair Published Streaming FP16 Quest Cache (BF16 Cold KV, Layers 0-1 Dense!)
# ---------------------------------------------------------------------------
class PublishedQuestLayer:
    """Streaming published FP16 Quest layer (uncompressed BF16 cold KV, layers 0-1 dense per §§3.4/4.1)."""

    def __init__(
        self,
        *,
        layer_idx: int,
        block_size: int = 32,
        sink_tokens: int = 4,
        window_size: int = 256,
        k_unfold: int = 16,
        dense_first_layers: int = 2,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.block_size = int(block_size)
        self.sink_tokens = int(sink_tokens)
        self.window_size = int(window_size)
        self.k_unfold = int(k_unfold)
        self.is_dense = self.layer_idx < int(dense_first_layers)
        self.total_tokens = 0
        self.archived_tokens = 0
        self.k_dense: torch.Tensor | None = None
        self.v_dense: torch.Tensor | None = None
        self.k_sink: torch.Tensor | None = None
        self.v_sink: torch.Tensor | None = None
        self.k_win: torch.Tensor | None = None
        self.v_win: torch.Tensor | None = None
        self.k_cold_blks: list[torch.Tensor] = []   # each [B, n_kv, B_blk, d_h] BF16
        self.v_cold_blks: list[torch.Tensor] = []
        self.q_min_blks: list[torch.Tensor] = []    # each [B, n_kv, 1, d_h] FP16 -> FP32
        self.q_max_blks: list[torch.Tensor] = []
        self._k_cold_cat: torch.Tensor | None = None
        self._v_cold_cat: torch.Tensor | None = None
        self._q_min_cat: torch.Tensor | None = None
        self._q_max_cat: torch.Tensor | None = None
        self._cat_n = 0
        self.last_unique_unfolded_tokens = 0.0

    @property
    def num_archived_blocks(self) -> int:
        return len(self.k_cold_blks)

    def _sync_cats(self, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(self.k_cold_blks)
        if self._cat_n == n and self._k_cold_cat is not None and self._k_cold_cat.device == dev:
            assert self._v_cold_cat is not None and self._q_min_cat is not None and self._q_max_cat is not None
            return self._k_cold_cat, self._v_cold_cat, self._q_min_cat, self._q_max_cat
        if self._cat_n > 0 and self._cat_n < n and self._k_cold_cat is not None and self._k_cold_cat.device == dev:
            assert self._v_cold_cat is not None and self._q_min_cat is not None and self._q_max_cat is not None
            self._k_cold_cat = torch.cat([self._k_cold_cat, torch.stack(self.k_cold_blks[self._cat_n :], dim=2)], dim=2)
            self._v_cold_cat = torch.cat([self._v_cold_cat, torch.stack(self.v_cold_blks[self._cat_n :], dim=2)], dim=2)
            self._q_min_cat = torch.cat([self._q_min_cat, torch.cat(self.q_min_blks[self._cat_n :], dim=2)], dim=2)
            self._q_max_cat = torch.cat([self._q_max_cat, torch.cat(self.q_max_blks[self._cat_n :], dim=2)], dim=2)
        else:
            self._k_cold_cat = torch.stack(self.k_cold_blks, dim=2).to(device=dev)
            self._v_cold_cat = torch.stack(self.v_cold_blks, dim=2).to(device=dev)
            self._q_min_cat = torch.cat(self.q_min_blks, dim=2).to(device=dev)
            self._q_max_cat = torch.cat(self.q_max_blks, dim=2).to(device=dev)
        self._cat_n = n
        return self._k_cold_cat, self._v_cold_cat, self._q_min_cat, self._q_max_cat

    def append_tokens(self, k_lab: torch.Tensor, v_raw: torch.Tensor) -> None:
        L_new = int(k_lab.shape[2])
        if self.is_dense:
            if self.k_dense is None:
                self.k_dense = k_lab.contiguous().clone()
                self.v_dense = v_raw.contiguous().clone()
            else:
                assert self.v_dense is not None
                self.k_dense = torch.cat([self.k_dense, k_lab], dim=2)
                self.v_dense = torch.cat([self.v_dense, v_raw], dim=2)
            self.total_tokens += L_new
            return

        S = self.sink_tokens
        cur_s = 0 if self.k_sink is None else int(self.k_sink.shape[2])
        rem = 0
        if cur_s < S:
            take = min(S - cur_s, L_new)
            ks = k_lab[:, :, :take, :].contiguous().clone()
            vs = v_raw[:, :, :take, :].contiguous().clone()
            if self.k_sink is None:
                self.k_sink, self.v_sink = ks, vs
            else:
                assert self.v_sink is not None
                self.k_sink = torch.cat([self.k_sink, ks], dim=2)
                self.v_sink = torch.cat([self.v_sink, vs], dim=2)
            rem = take

        if rem < L_new:
            kw, vw = k_lab[:, :, rem:, :], v_raw[:, :, rem:, :]
            if self.k_win is None:
                self.k_win = kw.contiguous().clone()
                self.v_win = vw.contiguous().clone()
            else:
                assert self.v_win is not None
                self.k_win = torch.cat([self.k_win, kw], dim=2)
                self.v_win = torch.cat([self.v_win, vw], dim=2)

        self.total_tokens += L_new
        if self.k_win is not None and int(self.k_win.shape[2]) >= self.window_size + self.block_size:
            assert self.v_win is not None
            n_ev = (int(self.k_win.shape[2]) - self.window_size) // self.block_size
            ev_toks = n_ev * self.block_size
            for bi in range(n_ev):
                s0, s1 = bi * self.block_size, (bi + 1) * self.block_size
                kb = self.k_win[:, :, s0:s1, :].contiguous().clone()
                vb = self.v_win[:, :, s0:s1, :].contiguous().clone()
                self.k_cold_blks.append(kb)
                self.v_cold_blks.append(vb)
                kf = kb.float()
                self.q_min_blks.append(kf.amin(dim=2, keepdim=True).to(torch.float16).float())
                self.q_max_blks.append(kf.amax(dim=2, keepdim=True).to(torch.float16).float())
                self.archived_tokens += self.block_size
            self.k_win = self.k_win[:, :, ev_toks:, :].contiguous().clone()
            self.v_win = self.v_win[:, :, ev_toks:, :].contiguous().clone()

    def step_chunk(
        self,
        q_lab: torch.Tensor,
        k_lab: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        n_q: int,
        n_kv: int,
        n_groups: int,
        d_h: int,
        scaling: float,
    ) -> torch.Tensor:
        B_b, _, L_c, _ = q_lab.shape
        dev, dt = q_lab.device, q_lab.dtype

        if self.is_dense:
            k_cat = torch.cat([self.k_dense, k_lab], dim=2) if self.k_dense is not None else k_lab
            v_cat = torch.cat([self.v_dense, v_raw], dim=2) if self.v_dense is not None else v_raw
            k_e = k_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_cat
            v_e = v_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_cat
            if L_c > 1 and self.k_dense is None:
                out = F.scaled_dot_product_attention(q_lab, k_e, v_e, is_causal=True, scale=scaling)
            elif L_c == 1:
                out = F.scaled_dot_product_attention(q_lab, k_e, v_e, is_causal=False, scale=scaling)
            else:
                # Exact causal attention for chunk appended to prior dense KV
                L_tot = int(k_cat.shape[2])
                n_pre = L_tot - L_c
                mask = torch.zeros((1, 1, L_c, L_tot), device=dev, dtype=q_lab.dtype)
                triu = torch.triu(torch.full((L_c, L_c), float("-inf"), device=dev, dtype=q_lab.dtype), diagonal=1)
                mask[:, :, :, n_pre:] = triu
                out = F.scaled_dot_product_attention(q_lab, k_e, v_e, attn_mask=mask, scale=scaling)
            self.last_unique_unfolded_tokens = float(max(0, int(k_cat.shape[2]) - self.sink_tokens - self.window_size - L_c))
            self.append_tokens(k_lab, v_raw)
            return out.to(dtype=dt)

        parts_k, parts_v = [], []
        if self.k_sink is not None and self.v_sink is not None:
            parts_k.append(self.k_sink)
            parts_v.append(self.v_sink)
        if self.k_win is not None and self.v_win is not None:
            parts_k.append(self.k_win)
            parts_v.append(self.v_win)
        parts_k.append(k_lab)
        parts_v.append(v_raw)
        k_sw = torch.cat(parts_k, dim=2)
        v_sw = torch.cat(parts_v, dim=2)
        L_sw = int(k_sw.shape[2])
        k_sw_e = k_sw.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_sw
        v_sw_e = v_sw.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_sw

        sc_sw = torch.matmul(q_lab.float(), k_sw_e.float().transpose(-2, -1)) * scaling
        if L_c > 1:
            tail_start = L_sw - L_c
            causal_triu = torch.triu(torch.full((L_c, L_c), float("-inf"), device=dev, dtype=torch.float32), diagonal=1)
            sc_sw[:, :, :, tail_start:] = sc_sw[:, :, :, tail_start:] + causal_triu

        n_b = self.num_archived_blocks
        if n_b == 0 or self.k_unfold == 0:
            self.last_unique_unfolded_tokens = 0.0
            probs = F.softmax(sc_sw, dim=-1)
            out = torch.matmul(probs, v_sw_e.float()).to(dtype=dt)
        else:
            work_dt = dt if dev.type == "cuda" else torch.float32
            k_eff = min(self.k_unfold, n_b)
            k_cold_cat, v_cold_cat, q_min_cat, q_max_cat = self._sync_cats(dev)
            q_g = q_lab.float().reshape(B_b, n_kv, n_groups, L_c, d_h)
            qp = F.relu(q_g).reshape(B_b, n_kv, n_groups * L_c, d_h)
            qn = q_g.reshape(B_b, n_kv, n_groups * L_c, d_h) - qp
            sc_blk = (
                (torch.matmul(qp, q_max_cat.transpose(-2, -1)) + torch.matmul(qn, q_min_cat.transpose(-2, -1)))
                .reshape(B_b, n_kv, n_groups, L_c, n_b)
                * scaling
            ).amax(dim=2)
            top_blk = torch.topk(sc_blk, k=k_eff, dim=-1).indices  # [B, n_kv, L_c, k_eff]
            b_idx = torch.arange(B_b, device=dev).view(B_b, 1, 1, 1)
            h_idx = torch.arange(n_kv, device=dev).view(1, n_kv, 1, 1)
            U_len = k_eff * self.block_size
            k_u = k_cold_cat[b_idx, h_idx, top_blk].reshape(B_b, n_kv, L_c, U_len, d_h).to(dtype=work_dt)
            v_u = v_cold_cat[b_idx, h_idx, top_blk].reshape(B_b, n_kv, L_c, U_len, d_h).to(dtype=work_dt)
            sc_u = (torch.matmul(q_g.to(dtype=work_dt).transpose(2, 3), k_u.transpose(-2, -1)).float().transpose(2, 3) * scaling).reshape(B_b, n_q, L_c, U_len)
            probs = F.softmax(torch.cat([sc_sw, sc_u], dim=-1), dim=-1)
            out_sw = torch.matmul(probs[:, :, :, :L_sw].to(dtype=work_dt), v_sw_e.to(dtype=work_dt)).float()
            probs_u = probs[:, :, :, L_sw:].to(dtype=work_dt).reshape(B_b, n_kv, n_groups, L_c, U_len)
            out_u = torch.matmul(probs_u.transpose(2, 3), v_u).float().transpose(2, 3).reshape(B_b, n_q, L_c, d_h)
            out = (out_sw + out_u).to(dtype=dt)
            self.last_unique_unfolded_tokens = float(U_len)

        self.append_tokens(k_lab, v_raw)
        return out

    def memory_bytes(self, d_h: int) -> dict[str, int]:
        hot = 0
        for t in (self.k_dense, self.v_dense, self.k_sink, self.v_sink, self.k_win, self.v_win):
            if t is not None:
                hot += int(t.numel() * t.element_size())
        cold = sum(int(t.numel() * t.element_size()) for t in self.k_cold_blks) + sum(
            int(t.numel() * t.element_size()) for t in self.v_cold_blks
        )
        n_b = len(self.k_cold_blks)
        n_kv = int(self.k_sink.shape[1]) if self.k_sink is not None else (int(self.k_dense.shape[1]) if self.k_dense is not None else 0)
        radar_fp16 = 0 if self.is_dense else n_kv * n_b * (2 * d_h * 2)  # min + max in FP16 (512 B @ d_h=128)
        radar_res = sum(int(t.numel() * t.element_size()) for t in self.q_min_blks) + sum(
            int(t.numel() * t.element_size()) for t in self.q_max_blks
        )
        native_bf16 = n_kv * self.total_tokens * d_h * 2 * 2
        return {
            "hot_kv_bytes": hot,
            "radar_bytes": radar_fp16,
            "radar_resident_bytes": radar_res,
            "cold_packed_bytes": cold,
            "cold_resident_bytes": cold,
            "native_bf16_bytes": native_bf16,
        }


class PublishedQuestHandle:
    """Attach streaming published FP16 Quest (BF16 cold KV + layers 0-1 dense) to any HF CausalLM."""

    def __init__(
        self,
        model: nn.Module,
        *,
        block_size: int = 32,
        sink_tokens: int = 4,
        window_size: int = 256,
        k_unfold: int = 16,
        dense_first_layers: int = 2,
    ) -> None:
        self.model = model
        self.layers = get_transformer_layers(model)
        cfg = getattr(model, "config", None)
        n_q = int(getattr(cfg, "num_attention_heads", 1))
        self.head_dim = int(getattr(cfg, "head_dim", int(getattr(cfg, "hidden_size", n_q)) // n_q))
        self.q_layers = [
            PublishedQuestLayer(
                layer_idx=li,
                block_size=block_size,
                sink_tokens=sink_tokens,
                window_size=window_size,
                k_unfold=k_unfold,
                dense_first_layers=dense_first_layers,
            )
            for li in range(len(self.layers))
        ]
        self._originals: list[tuple[nn.Module, Any]] = []
        self.block_size = block_size
        self.window_size = window_size

    def __enter__(self) -> "PublishedQuestHandle":
        for li, layer in enumerate(self.layers):
            attn = get_attention_module(layer)
            self._originals.append((attn, attn.forward))
            ql = self.q_layers[li]
            d_h_default = self.head_dim
            W_chunk = max(self.block_size, self.window_size)

            def _make_fwd(q_layer: PublishedQuestLayer):
                def quest_forward(
                    self_attn: nn.Module,
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                    attention_mask: torch.Tensor | None = None,
                    past_key_values: Any = None,
                    cache: Any = None,
                    cache_position: torch.Tensor | None = None,
                    **kwargs: Any,
                ):
                    B_b, L_q, _ = hidden_states.shape
                    d_h = int(getattr(self_attn, "head_dim", d_h_default))
                    scaling = float(getattr(self_attn, "scaling", 1.0 / math.sqrt(d_h)))
                    q = self_attn.q_proj(hidden_states).view(B_b, L_q, -1, d_h).transpose(1, 2)
                    k = self_attn.k_proj(hidden_states).view(B_b, L_q, -1, d_h).transpose(1, 2)
                    v = self_attn.v_proj(hidden_states).view(B_b, L_q, -1, d_h).transpose(1, 2)
                    q, k = _apply_optional_qk_norm(self_attn, q, k)
                    n_q = int(q.shape[1])
                    n_kv = int(k.shape[1])
                    n_groups = max(1, n_q // n_kv)

                    if position_embeddings is not None:
                        cos, sin = position_embeddings
                        cos_4 = cos.unsqueeze(1) if cos.ndim == 3 else cos
                        sin_4 = sin.unsqueeze(1) if sin.ndim == 3 else sin
                        q_lab = apply_rope(q, cos_4, sin_4)
                        k_lab = apply_rope(k, cos_4, sin_4)
                    else:
                        q_lab, k_lab = q, k

                    if L_q > W_chunk and not q_layer.is_dense:
                        outs = []
                        for c0 in range(0, L_q, W_chunk):
                            c1 = min(L_q, c0 + W_chunk)
                            outs.append(
                                q_layer.step_chunk(
                                    q_lab[:, :, c0:c1, :], k_lab[:, :, c0:c1, :], v[:, :, c0:c1, :],
                                    n_q=n_q, n_kv=n_kv, n_groups=n_groups, d_h=d_h, scaling=scaling,
                                )
                            )
                        attn_out = torch.cat(outs, dim=2)
                    else:
                        attn_out = q_layer.step_chunk(
                            q_lab, k_lab, v,
                            n_q=n_q, n_kv=n_kv, n_groups=n_groups, d_h=d_h, scaling=scaling,
                        )
                    attn_out = attn_out.transpose(1, 2).reshape(B_b, L_q, -1).contiguous()
                    return self_attn.o_proj(attn_out), None

                return quest_forward

            attn.forward = types.MethodType(_make_fwd(ql), attn)  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for attn, orig in self._originals:
            attn.forward = orig
        self._originals.clear()
        self.q_layers.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def mean_sparse_unique_unfolded(self) -> float:
        vals = [ql.last_unique_unfolded_tokens for ql in self.q_layers if not ql.is_dense]
        return sum(vals) / max(1, len(vals))

    def memory_stats(self) -> dict[str, Any]:
        agg = {k: 0 for k in ("hot_kv_bytes", "radar_bytes", "radar_resident_bytes", "cold_packed_bytes", "cold_resident_bytes", "native_bf16_bytes")}
        for ql in self.q_layers:
            m = ql.memory_bytes(self.head_dim)
            for k in agg:
                agg[k] += m[k]
        hot_total = agg["hot_kv_bytes"] + agg["radar_bytes"]
        whole = hot_total + agg["cold_packed_bytes"]
        total_res = agg["hot_kv_bytes"] + agg["radar_resident_bytes"] + agg["cold_resident_bytes"]
        native = max(agg["native_bf16_bytes"], 1)
        return {
            "seq_len": self.q_layers[0].total_tokens if self.q_layers else 0,
            "archived_blocks_per_layer": max((ql.num_archived_blocks for ql in self.q_layers), default=0),
            "native_bf16_mib": agg["native_bf16_bytes"] / (1024.0**2),
            "hot_total_mib": hot_total / (1024.0**2),
            "radar_index_mib": agg["radar_bytes"] / (1024.0**2),
            "radar_resident_mib": agg["radar_resident_bytes"] / (1024.0**2),
            "cold_packed_mib": agg["cold_packed_bytes"] / (1024.0**2),
            "cold_resident_mib": agg["cold_resident_bytes"] / (1024.0**2),
            "total_resident_mib": total_res / (1024.0**2),
            "hot_compression_ratio": float(native) / max(float(hot_total), 1.0),
            "whole_cache_compression_ratio": float(native) / max(float(whole), 1.0),
        }


# ---------------------------------------------------------------------------
# Balanced-Depth, Length-Verified Extended-Context Task Builder
# ---------------------------------------------------------------------------
def build_extended_ruler_tasks(
    tok: Any,
    corpus_text: str,
    *,
    hist_len: int,
    window_size: int,
    sink_tokens: int,
    n_per_task: int,
    seed: int = 2027,
) -> dict[str, list[dict[str, Any]]]:
    """Build 6 RULER-inspired tasks with exact `len(hist_ids) == hist_len` and balanced depth coverage."""
    rng = random.Random(seed + hist_len)
    # Encode enough real PG-19 prose to span hist_len + multi-trial offsets without early wrap
    char_budget = min(len(corpus_text), max(450_000, hist_len * 18))
    filler_ids = tok.encode(corpus_text[:char_budget], add_special_tokens=False)
    if len(filler_ids) < hist_len + 4096:
        filler_ids = filler_ids * ((hist_len + 4096) // max(1, len(filler_ids)) + 2)

    tasks: dict[str, list[dict[str, Any]]] = {
        "niah_single": [],
        "niah_multikey": [],
        "niah_multivalue": [],
        "vt_multihop": [],
        "cwe_aggregation": [],
        "qa_multidoc": [],
    }

    # Stratified target depth slots across [0..7] so small n tests early, middle, AND late archive positions!
    mk_slots = [1, 3, 5, 7, 0, 2, 4, 6]
    qa_slots = [0, 2, 5, 7, 1, 3, 4, 6]

    for i in range(n_per_task):
        offset = (i * 19457 + 313 + hist_len) % max(1, len(filler_ids) - hist_len - 512)

        # 1a. NIAH-Single (S2)
        key_w = _WORD_POOL[(i * 7 + 5) % len(_WORD_POOL)]
        val_s = f"{rng.randint(1000000, 9999999)}"
        hist = _inject_spans_into_haystack(
            tok, filler_ids,
            [f"\nOne of the special magic numbers for {key_w} is: {val_s}.\n"],
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset,
        )
        assert len(hist) == hist_len
        q_s = f"\nQuestion: What is the special magic number for {key_w} mentioned in the provided text?\nAnswer: The special magic number for {key_w} mentioned in the provided text is "
        tasks["niah_single"].append({
            "idx": i, "hist_ids": hist, "q_ids": tok.encode(q_s, add_special_tokens=False),
            "targets": [val_s], "max_new_tokens": 12, "target_slot": 0,
        })

        # 1b. NIAH-MultiKey (8 keys / 7 distractors, balanced archive depth slot)
        keys_mk = rng.sample(_WORD_POOL, 8)
        vals_mk = [f"{rng.randint(1000000, 9999999)}" for _ in range(8)]
        target_slot = mk_slots[i % len(mk_slots)]
        spans_mk = [f"\nOne of the special magic numbers for {k} is: {v}.\n" for k, v in zip(keys_mk, vals_mk)]
        hist_mk = _inject_spans_into_haystack(
            tok, filler_ids, spans_mk,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 311,
        )
        assert len(hist_mk) == hist_len
        tk, tv = keys_mk[target_slot], vals_mk[target_slot]
        q_mk = f"\nQuestion: What is the special magic number for {tk} mentioned in the provided text?\nAnswer: The special magic number for {tk} mentioned in the provided text is "
        tasks["niah_multikey"].append({
            "idx": i, "hist_ids": hist_mk, "q_ids": tok.encode(q_mk, add_special_tokens=False),
            "targets": [tv], "max_new_tokens": 12, "target_slot": target_slot,
        })

        # 1c. NIAH-MultiValue (4 scattered values for same key)
        key_mv = _WORD_POOL[(i * 11 + 23) % len(_WORD_POOL)]
        vals_mv = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        spans_mv = [f"\nOne of the special magic numbers for {key_mv} is: {v}.\n" for v in vals_mv]
        hist_mv = _inject_spans_into_haystack(
            tok, filler_ids, spans_mv,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 617,
        )
        assert len(hist_mv) == hist_len
        q_mv = f"\nQuestion: What are all the special magic numbers for {key_mv} mentioned in the provided text?\nAnswer: The special magic numbers for {key_mv} mentioned in the provided text are: "
        tasks["niah_multivalue"].append({
            "idx": i, "hist_ids": hist_mv, "q_ids": tok.encode(q_mv, add_special_tokens=False),
            "targets": vals_mv, "max_new_tokens": 40, "target_slot": -1,
        })

        # 2. Variable Tracking (4-hop chain, 48 output tokens so verbose equations are not prematurely clipped)
        vnames = rng.sample(
            ["ALPHA", "BRAVO", "CINDER", "DELTA", "ECHO", "FLINT", "GRANITE", "HARBOR", "IVORY", "JASPER", "KELP", "LOTUS"],
            4,
        )
        vnum = f"{rng.randint(10000, 99999)}"
        spans_vt = [
            f"\nVAR {vnames[0]} = {vnum}\n",
            f"\nVAR {vnames[1]} = {vnames[0]}\n",
            f"\nVAR {vnames[2]} = {vnames[1]}\n",
            f"\nVAR {vnames[3]} = {vnames[2]}\n",
        ]
        hist_vt = _inject_spans_into_haystack(
            tok, filler_ids, spans_vt,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 911,
        )
        assert len(hist_vt) == hist_len
        q_vt = (
            f"\nExample: If VAR A = 111, VAR B = A, VAR C = B, the variables assigned 111 are: A, B, C.\n"
            f"Question: Find all 4 variables in the text above that are assigned the value {vnum}.\n"
            f"Answer: The 4 variables assigned the value {vnum} are: "
        )
        tasks["vt_multihop"].append({
            "idx": i, "hist_ids": hist_vt, "q_ids": tok.encode(q_vt, add_special_tokens=False),
            "targets": vnames, "max_new_tokens": 48, "target_slot": -1,
        })

        # 3. Common Words Extraction (dynamically scaled to EXACT hist_len + recomputed realized top-10!)
        chosen = rng.sample(_WORD_POOL, 180)
        common_words = chosen[:10]
        uncommon_words = chosen[10:]
        bag: list[str] = []
        for w in common_words:
            bag.extend([w] * 15)
        for w in uncommon_words:
            bag.extend([w] * rng.choice([1, 2]))
        rng.shuffle(bag)
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        header_ids = tok.encode(
            "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n",
            add_special_tokens=False,
        )
        cwe_ids: list[int] = list(bos) + list(header_ids)
        realized_counts: dict[str, int] = {}
        idx_num = 1
        while len(cwe_ids) < hist_len:
            for w in bag:
                piece_ids = tok.encode(f"{idx_num}. {w} ", add_special_tokens=False)
                if len(cwe_ids) + len(piece_ids) > hist_len:
                    cwe_ids.extend(piece_ids[: hist_len - len(cwe_ids)])
                    break
                cwe_ids.extend(piece_ids)
                realized_counts[w] = realized_counts.get(w, 0) + 1
                idx_num += 1
                if len(cwe_ids) >= hist_len:
                    break
        hist_cwe = cwe_ids[:hist_len]
        assert len(hist_cwe) == hist_len, f"CWE hist_len mismatch: {len(hist_cwe)} != {hist_len}"
        top10_realized = [w for w, _ in sorted(realized_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
        q_cwe = (
            "\nQuestion: List the 10 most common words that appear most frequently in the numbered list above, separated by commas.\n"
            "Answer: The 10 most common words are: "
        )
        tasks["cwe_aggregation"].append({
            "idx": i, "hist_ids": hist_cwe, "q_ids": tok.encode(q_cwe, add_special_tokens=False),
            "targets": top10_realized, "max_new_tokens": 40, "target_slot": -1,
        })

        # 4. Multi-Doc QA (8 factual docs, balanced target depth slot)
        docs = rng.sample(_QA_DOCS, 8)
        qa_slot = qa_slots[i % len(qa_slots)]
        tgt_doc = docs[qa_slot]
        spans_qa = [
            f"\nDocument [{org}]: Founded in {yr} in {city}, {org} is directed by {lead} and operates a specialized {inst}.\n"
            for (org, lead, city, yr, inst) in docs
        ]
        hist_qa = _inject_spans_into_haystack(
            tok, filler_ids, spans_qa,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 1231,
        )
        assert len(hist_qa) == hist_len
        org, lead, city, yr, inst = tgt_doc
        q_qa = f"\nQuestion: Based on the documents above, who directs {org} and in which city is it located?\nAnswer: {org} is directed by "
        tasks["qa_multidoc"].append({
            "idx": i, "hist_ids": hist_qa, "q_ids": tok.encode(q_qa, add_special_tokens=False),
            "targets": [lead, city], "max_new_tokens": 24, "target_slot": qa_slot,
        })

    return tasks


# ---------------------------------------------------------------------------
# Unified Streaming Prefill + Greedy Decode Runner (Direct Production Hooks!)
# ---------------------------------------------------------------------------
def _model_fwd_logits_last(model: nn.Module, **kw: Any) -> Any:
    """Invoke model(..., logits_to_keep=1) when supported by Transformers 5.x to avoid O(T*V) logit blowup."""
    try:
        return model(**kw, logits_to_keep=1)
    except TypeError:
        return model(**kw)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _reset_peak_mem(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps":
        torch.mps.empty_cache()


def _peak_mem_mib(device: torch.device) -> float:
    if device.type == "cuda":
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2)
    return 0.0


@torch.inference_mode()
def run_arm_trial(
    model: nn.Module,
    tok: Any,
    item: dict[str, Any],
    *,
    arm_name: str,
    device: torch.device,
    window_size: int,
    block_size: int,
    sink_tokens: int,
    prefill_chunk: int,
    band_report: Any = None,
) -> dict[str, Any]:
    hist_ids = item["hist_ids"]
    q_ids = item["q_ids"]
    targets = item["targets"]
    max_new = int(item["max_new_tokens"])
    L_hist = len(hist_ids)
    L_q = len(q_ids)
    eos_id = getattr(tok, "eos_token_id", None)

    hist_t = torch.tensor([hist_ids], device=device, dtype=torch.long)
    q_t = torch.tensor([q_ids], device=device, dtype=torch.long)

    _reset_peak_mem(device)
    _sync_device(device)
    t_start = time.perf_counter()

    def _stream_and_decode(cache_obj: Any, use_cache_flag: bool, get_unique_fn: Any, get_mem_fn: Any) -> dict[str, Any]:
        # 1. Chunked streaming history prefill
        for c0 in range(0, L_hist, prefill_chunk):
            c1 = min(L_hist, c0 + prefill_chunk)
            pos_c = torch.arange(c0, c1, device=device, dtype=torch.long)
            kw: dict[str, Any] = {
                "input_ids": hist_t[:, c0:c1],
                "position_ids": pos_c.unsqueeze(0),
                "cache_position": pos_c,
                "use_cache": use_cache_flag,
            }
            if cache_obj is not None:
                kw["past_key_values"] = cache_obj
            _model_fwd_logits_last(model, **kw)

        _sync_device(device)
        t_prefill_done = time.perf_counter()

        # 2. Question prefill -> first token (TTFT)
        q_pos = torch.arange(L_hist, L_hist + L_q, device=device, dtype=torch.long)
        q_kw: dict[str, Any] = {
            "input_ids": q_t,
            "position_ids": q_pos.unsqueeze(0),
            "cache_position": q_pos,
            "use_cache": use_cache_flag,
        }
        if cache_obj is not None:
            q_kw["past_key_values"] = cache_obj
        out_q = _model_fwd_logits_last(model, **q_kw)
        nxt = int(out_q.logits[0, -1].argmax().item())
        _sync_device(device)
        t_first_tok = time.perf_counter()

        # 3. Greedy decode
        gen_ids = [nxt]
        cur_pos = L_hist + L_q
        unique_samples: list[float] = [float(get_unique_fn())]
        for step_i in range(max_new - 1):
            if eos_id is not None and nxt == eos_id:
                break
            if step_i >= 4 and "\n" in tok.decode([nxt], skip_special_tokens=True):
                break
            inp = torch.tensor([[nxt]], device=device, dtype=torch.long)
            p_t = torch.tensor([cur_pos], device=device, dtype=torch.long)
            g_kw: dict[str, Any] = {
                "input_ids": inp,
                "position_ids": p_t.unsqueeze(0),
                "cache_position": p_t,
                "use_cache": use_cache_flag,
            }
            if cache_obj is not None:
                g_kw["past_key_values"] = cache_obj
            out_g = _model_fwd_logits_last(model, **g_kw)
            nxt = int(out_g.logits[0, -1].argmax().item())
            gen_ids.append(nxt)
            cur_pos += 1
            unique_samples.append(float(get_unique_fn()))

        _sync_device(device)
        t_end = time.perf_counter()
        txt = tok.decode(gen_ids, skip_special_tokens=True)
        rec = _score_recall(txt, targets)
        n_dec = max(1, len(gen_ids) - 1)
        dec_s = max(1e-6, t_end - t_first_tok)
        return {
            "trial_idx": item["idx"],
            "target_slot": item.get("target_slot", -1),
            "hist_len": L_hist,
            "q_len": L_q,
            "targets": targets,
            "generated_text": txt,
            "generated_ids": gen_ids,
            "recall": rec,
            "exact_match": rec >= 0.9999,
            "mean_unique_unfolded_tokens": round(sum(unique_samples) / max(1, len(unique_samples)), 2),
            "prefill_sec": round(t_prefill_done - t_start, 3),
            "ttft_ms": round((t_first_tok - t_prefill_done) * 1000.0, 2),
            "decode_tok_s": round(n_dec / dec_s, 2),
            "peak_vram_mib": _peak_mem_mib(device),
            "memory_stats": get_mem_fn(),
        }

    offload_cpu = device.type == "cpu"

    if arm_name == "exact_full_kv":
        dc = DynamicCache()
        res = _stream_and_decode(
            dc,
            True,
            lambda: float(max(0, L_hist - sink_tokens - window_size)),
            lambda: {"seq_len": dc.get_seq_length(), "mode": "uncompressed_dynamic_cache"},
        )
        del dc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    if arm_name in ("quest_fp16_published_k16", "quest_fp16_matched_k24"):
        k_q = 16 if arm_name == "quest_fp16_published_k16" else 24
        with PublishedQuestHandle(
            model,
            block_size=block_size,
            sink_tokens=sink_tokens,
            window_size=window_size,
            k_unfold=k_q,
            dense_first_layers=2,
        ) as qh:
            return _stream_and_decode(None, False, qh.mean_sparse_unique_unfolded, qh.memory_stats)

    # Direct production `attach_fold_memory` arms!
    if arm_name == "window_only_k0":
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=0, cold_bits=3, radar_mode="ir_centroid_clean",
            seam_halo=0, rebase_positions=False, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v04_lab_k16":
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            rebase_positions=False, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v04_rebased_k16":
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            rebase_positions=True, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v05_dense2_lab_k16":
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            dense_first_layers=2, rebase_positions=False, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v05_dense2_rebased_k16":
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            dense_first_layers=2, rebase_positions=True, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v05_autodense2_rebased_k16":
        from coherence_llm.memory import select_dense_layers_from_bands

        auto_dl = select_dense_layers_from_bands(band_report, max_dense_layers=2, strategy="anchor0_top_q2") if band_report is not None else (0, 1)
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            dense_layers=auto_dl, rebase_positions=True, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v05_dense2_rebased_adapt48":
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, adaptive_k_max=48, adaptive_k_pr_gain=1.5, adaptive_k_temp=1.0,
            adaptive_k_prefill=True, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            dense_first_layers=2, rebase_positions=True, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v05_autodense2_rebased_adapt48":
        from coherence_llm.memory import select_dense_layers_from_bands

        auto_dl = select_dense_layers_from_bands(band_report, max_dense_layers=2, strategy="anchor0_top_q2") if band_report is not None else (0, 1)
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, adaptive_k_max=48, adaptive_k_pr_gain=1.5, adaptive_k_temp=1.0,
            adaptive_k_prefill=True, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            dense_layers=auto_dl, rebase_positions=True, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v05_allfold_rebased_adapt48":
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, adaptive_k_max=48, adaptive_k_pr_gain=1.5, adaptive_k_temp=1.0,
            adaptive_k_prefill=True, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            dense_first_layers=0, rebase_positions=True, offload_cold_to_cpu=offload_cpu,
        )
    elif arm_name == "foldkv_prod_v04_rebased_ivf_k16":
        fcfg = FoldKVConfig(
            block_size=block_size, sink_tokens=sink_tokens, window_size=window_size,
            k_unfold=16, cold_bits=3, radar_mode="depth_adaptive_ir",
            envelope_layer_frac=1.0 / 3.0, envelope_bits=4, seam_halo=8,
            index_mode="ivf", ivf_clusters=32, ivf_nprobe=8,
            rebase_positions=True, offload_cold_to_cpu=offload_cpu,
        )
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    def _get_res_and_cleanup():
        with attach_fold_memory(model, config=fcfg) as cache:
            def _mean_uniq() -> float:
                vals = [
                    float(cache.get_layer(li).last_unique_unfolded_tokens)
                    for li in range(len(cache.layers))
                    if not cache.get_layer(li).is_dense_override
                ]
                return sum(vals) / max(1, len(vals))

            res = _stream_and_decode(cache, True, _mean_uniq, cache.memory_stats)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    return _get_res_and_cleanup()


# ---------------------------------------------------------------------------
# Local Tiny CPU Parity + Beyond-Native Smoke Test (`--dry-run-tiny`)
# ---------------------------------------------------------------------------
def _run_dry_run_tiny() -> int:
    print("=== Dry-Run Tiny CPU Verification (Exact Quest Parity + Production Hooks + 2x Beyond-Native) ===", flush=True)
    torch.manual_seed(77)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=384,  # 384 native -> test at 384 (1x) and 768 (2x beyond-native!)
    )
    model = Qwen3ForCausalLM(cfg).eval()
    dev = torch.device("cpu")

    class _TinyTok:
        bos_token_id = 1
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [3 + (abs(hash(w)) % 240) for w in text.split()] or [3]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(str(i) for i in ids)

    tok = _TinyTok()

    # 1. Parity check: PublishedQuestHandle with k_unfold=999 must reproduce exact DynamicCache to FP32 roundoff!
    prompt_p = torch.randint(3, 240, (1, 96))
    q_p = torch.randint(3, 240, (1, 5))
    with torch.inference_mode():
        dc = DynamicCache()
        model(input_ids=prompt_p, past_key_values=dc, use_cache=True)
        ref_logits = model(input_ids=q_p, past_key_values=dc, use_cache=True).logits
        with PublishedQuestHandle(model, block_size=8, sink_tokens=4, window_size=16, k_unfold=999, dense_first_layers=2) as qh:
            pos_h = torch.arange(0, 96, dtype=torch.long)
            model(input_ids=prompt_p, position_ids=pos_h.unsqueeze(0), cache_position=pos_h, use_cache=False)
            pos_q = torch.arange(96, 101, dtype=torch.long)
            q_logits = model(input_ids=q_p, position_ids=pos_q.unsqueeze(0), cache_position=pos_q, use_cache=False).logits
    q_diff = float((ref_logits - q_logits).abs().max().item())
    assert q_diff < 1e-4, f"PublishedQuestHandle exact parity failed: {q_diff}"
    print(f"  [PASS] PublishedQuestHandle (k=all, dense layers 0-1) vs DynamicCache max logit diff = {q_diff:.2e}", flush=True)

    # 2. Full 8-arm x 6-task smoke run at 384 (1.0x native) and 768 (2.0x beyond-native!)
    from coherence_llm.living.anatomy_bands import BandDiscoveryReport

    tiny_band_rep = BandDiscoveryReport(
        num_layers=6, q2_layers=(1, 3), q3_layers=(4, 5),
        q2_hits=(4, 4), q2_scores=(1.2, 2.7), q3_scores=(0.9, 1.1),
        head_agg="top2", discover_sec=0.01,
    )
    arms = [
        "exact_full_kv",
        "window_only_k0",
        "quest_fp16_published_k16",
        "quest_fp16_matched_k24",
        "foldkv_prod_v04_lab_k16",
        "foldkv_prod_v04_rebased_k16",
        "foldkv_prod_v04_rebased_ivf_k16",
        "foldkv_prod_v05_autodense2_rebased_adapt48",
    ]
    for L_h in (384, 768):
        tasks = build_extended_ruler_tasks(
            tok, _fallback_filler_text(), hist_len=L_h, window_size=32, sink_tokens=4, n_per_task=1, seed=2027
        )
        for tname, items in tasks.items():
            assert len(items[0]["hist_ids"]) == L_h
            for arm in arms:
                out = run_arm_trial(
                    model, tok, items[0], arm_name=arm, device=dev,
                    window_size=32, block_size=16, sink_tokens=4, prefill_chunk=128,
                    band_report=tiny_band_rep,
                )
                assert out["hist_len"] == L_h
                assert len(out["generated_ids"]) >= 1
                assert "memory_stats" in out
        print(f"  [PASS] All {len(arms)} arms x 6 tasks verified cleanly at hist_len={L_h} ({L_h/384:.1f}x native)", flush=True)

    print("=== DRY-RUN TINY PASSED 100% ===", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Extended-Context Matched-Budget Direct Production-Hook RULER Suite")
    p.add_argument("--dry-run-tiny", action="store_true", help="Run fast local CPU parity + beyond-native smoke check")
    p.add_argument("--model", default="Qwen/Qwen3-8B-Base")
    p.add_argument("--corpus", default="", help="Path to real PG-19 validation corpus text file")
    p.add_argument("--lengths", default="16384,32768,65536", help="Comma-separated history lengths")
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--sink-tokens", type=int, default=4)
    p.add_argument("--prefill-chunk", type=int, default=2048)
    p.add_argument("--n-trials", type=int, default=4)
    p.add_argument("--tasks", default="niah_single,niah_multikey,niah_multivalue,vt_multihop,cwe_aggregation,qa_multidoc")
    p.add_argument(
        "--arms",
        default="exact_full_kv,window_only_k0,quest_fp16_published_k16,quest_fp16_matched_k24,foldkv_prod_v04_lab_k16,foldkv_prod_v04_rebased_k16,foldkv_prod_v04_rebased_ivf_k16",
    )
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--output", default="results/ruler_extended_prod_qwen3_8b_base.json")
    args = p.parse_args()

    if args.dry_run_tiny:
        return _run_dry_run_tiny()

    device = _pick_device("auto")
    if device.type == "cuda":
        # Require Ampere+ (sm_80+) for hardware BF16; Turing (sm_75, e.g. T4) runs 5-8x faster in hardware FP16!
        cc_major = torch.cuda.get_device_capability(device)[0]
        dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    elif device.type == "mps":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)

    corpus_path = Path(args.corpus) if args.corpus else None
    if corpus_path is not None and corpus_path.exists():
        corpus_bytes = corpus_path.read_bytes()
        corpus_text = corpus_bytes.decode("utf-8", errors="ignore")
        corpus_source = "real_file"
    else:
        corpus_text = _fallback_filler_text() * 40
        corpus_bytes = corpus_text.encode("utf-8")
        corpus_source = "synthetic_fallback"
    corpus_sha256 = hashlib.sha256(corpus_bytes).hexdigest()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    task_names = [x.strip() for x in args.tasks.split(",") if x.strip()]
    arm_names = [x.strip() for x in args.arms.split(",") if x.strip()]

    t0 = time.perf_counter()
    print(f"=== Extended-Context Matched-Budget Direct Production-Hook RULER Suite ===", flush=True)
    print(f"  Model={args.model} | Device={gpu_name} ({dtype}) | Lengths={lengths} | n={args.n_trials}/task", flush=True)
    print(f"  Corpus={corpus_source} (sha256={corpus_sha256[:16]}...) | Arms={arm_names}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tf_major = int(transformers.__version__.split(".")[0])
    kw_load = {"dtype": dtype} if tf_major >= 5 else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw_load).to(device).eval()

    cfg = model.config
    native_ctx = int(getattr(cfg, "max_position_embeddings", 0))
    payload: dict[str, Any] = {
        "benchmark": "ruler_inspired_extended_matched_budget_direct_production",
        "model": args.model,
        "model_revision": str(getattr(cfg, "_commit_hash", "")),
        "max_position_embeddings": native_ctx,
        "rope_theta": getattr(cfg, "rope_theta", None),
        "num_layers": int(getattr(cfg, "num_hidden_layers", 0)),
        "num_q_heads": int(getattr(cfg, "num_attention_heads", 0)),
        "num_kv_heads": int(getattr(cfg, "num_key_value_heads", 0)),
        "head_dim": int(getattr(cfg, "head_dim", int(getattr(cfg, "hidden_size", 0)) // max(1, int(getattr(cfg, "num_attention_heads", 1))))),
        "device": gpu_name,
        "dtype": str(dtype),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "corpus_source": corpus_source,
        "corpus_sha256": corpus_sha256,
        "window_size": args.window_size,
        "block_size": args.block_size,
        "sink_tokens": args.sink_tokens,
        "prefill_chunk": args.prefill_chunk,
        "n_trials_per_task": args.n_trials,
        "seed": args.seed,
        "arms_order": arm_names,
        "tasks_order": task_names,
        "by_length": {},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Optional 1-time task-disjoint geometric band discovery if any auto-dense arm is requested
    band_report = None
    if any("autodense" in a for a in arm_names):
        from coherence_llm.living.anatomy_bands import discover_living_bands
        from coherence_llm.memory import select_dense_layers_from_bands

        print("  Running 1-time task-disjoint discover_living_bands(model, tok)...", flush=True)
        band_report = discover_living_bands(model, tok)
        auto_dl2 = select_dense_layers_from_bands(band_report, max_dense_layers=2, strategy="anchor0_top_q2")
        payload["band_discovery"] = {
            "q2_layers": list(band_report.q2_layers),
            "q2_scores": [round(float(s), 4) for s in band_report.q2_scores],
            "q3_layers": list(band_report.q3_layers),
            "q3_scores": [round(float(s), 4) for s in band_report.q3_scores],
            "discover_sec": round(float(band_report.discover_sec), 3),
            "selected_dense_layers_anchor0_top_q2": list(auto_dl2),
        }
        print(
            f"  [Band Discovery] Q2={list(band_report.q2_layers)} scores={[round(float(s), 2) for s in band_report.q2_scores]} "
            f"-> auto dense_layers={list(auto_dl2)} ({band_report.discover_sec:.2f}s)",
            flush=True,
        )

    for L_hist in lengths:
        ratio_native = round(L_hist / max(1, native_ctx), 2)
        print(f"\n--- Context Length L={L_hist:,} ({ratio_native}x native {native_ctx:,}) ---", flush=True)
        tasks_all = build_extended_ruler_tasks(
            tok, corpus_text,
            hist_len=L_hist, window_size=args.window_size, sink_tokens=args.sink_tokens,
            n_per_task=args.n_trials, seed=args.seed,
        )
        len_entry: dict[str, Any] = {
            "hist_len": L_hist,
            "native_ratio": ratio_native,
            "beyond_native": bool(native_ctx > 0 and L_hist > native_ctx),
            "tasks": {},
            "macro_summary": {},
        }

        for tname in task_names:
            items = tasks_all[tname]
            t_res: dict[str, Any] = {}
            print(f"  [Task: {tname} @ L={L_hist:,}]", flush=True)
            for arm in arm_names:
                trial_rows = []
                oom_hit = False
                for item in items:
                    try:
                        row = run_arm_trial(
                            model, tok, item, arm_name=arm, device=device,
                            window_size=args.window_size, block_size=args.block_size,
                            sink_tokens=args.sink_tokens, prefill_chunk=args.prefill_chunk,
                            band_report=band_report,
                        )
                    except torch.cuda.OutOfMemoryError as exc:
                        oom_hit = True
                        gc.collect()
                        torch.cuda.empty_cache()
                        row = {
                            "trial_idx": item["idx"],
                            "target_slot": item.get("target_slot", -1),
                            "hist_len": L_hist,
                            "q_len": len(item["q_ids"]),
                            "targets": item["targets"],
                            "generated_text": "",
                            "generated_ids": [],
                            "recall": 0.0,
                            "exact_match": False,
                            "oom": True,
                            "error": str(exc)[:180],
                            "mean_unique_unfolded_tokens": 0.0,
                            "prefill_sec": 0.0,
                            "ttft_ms": 0.0,
                            "decode_tok_s": 0.0,
                            "peak_vram_mib": _peak_mem_mib(device),
                            "memory_stats": {},
                        }
                        trial_rows.append(row)
                        break
                    trial_rows.append(row)
                mean_r = sum(r["recall"] for r in trial_rows) / max(1, len(trial_rows))
                exact_n = sum(1 for r in trial_rows if r["exact_match"])
                mean_uniq = sum(r["mean_unique_unfolded_tokens"] for r in trial_rows) / max(1, len(trial_rows))
                mean_pref = sum(r["prefill_sec"] for r in trial_rows) / max(1, len(trial_rows))
                mean_ttft = sum(r["ttft_ms"] for r in trial_rows) / max(1, len(trial_rows))
                mean_dec = sum(r["decode_tok_s"] for r in trial_rows) / max(1, len(trial_rows))
                max_vram = max((r["peak_vram_mib"] for r in trial_rows), default=0.0)
                t_res[arm] = {
                    "mean_recall": round(mean_r, 4),
                    "exact_trials": exact_n,
                    "n_trials": len(trial_rows),
                    "oom": oom_hit,
                    "mean_unique_unfolded_tokens": round(mean_uniq, 1),
                    "mean_prefill_sec": round(mean_pref, 2),
                    "mean_ttft_ms": round(mean_ttft, 1),
                    "mean_decode_tok_s": round(mean_dec, 1),
                    "peak_vram_mib": round(max_vram, 1),
                    "last_memory_stats": trial_rows[-1]["memory_stats"],
                    "trials": trial_rows,
                }
                oom_tag = " [OOM]" if oom_hit else ""
                print(
                    f"    {arm:32s}: recall={mean_r*100:5.1f}% (exact {exact_n}/{len(trial_rows)}){oom_tag} "
                    f"| uniq_unf={mean_uniq:6.1f} | prefill={mean_pref:5.2f}s | ttft={mean_ttft:6.1f}ms "
                    f"| dec={mean_dec:5.1f} t/s | vram={max_vram:7.1f} MiB",
                    flush=True,
                )
            len_entry["tasks"][tname] = t_res
            payload["by_length"][str(L_hist)] = len_entry
            payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
            out_path.write_text(json.dumps(payload, indent=2))

        # Compute length macro summary across all tasks
        print(f"  [Macro Summary @ L={L_hist:,} ({ratio_native}x native)]:", flush=True)
        for arm in arm_names:
            t_means = [len_entry["tasks"][t][arm]["mean_recall"] for t in task_names]
            m_all = sum(t_means) / max(1, len(t_means))
            ret_tasks = [t for t in ("niah_single", "niah_multikey", "niah_multivalue", "qa_multidoc") if t in task_names]
            m_ret = sum(len_entry["tasks"][t][arm]["mean_recall"] for t in ret_tasks) / max(1, len(ret_tasks))
            mean_u = sum(len_entry["tasks"][t][arm]["mean_unique_unfolded_tokens"] for t in task_names) / max(1, len(task_names))
            max_v = max((len_entry["tasks"][t][arm]["peak_vram_mib"] for t in task_names), default=0.0)
            len_entry["macro_summary"][arm] = {
                "macro_all_tasks": round(m_all, 4),
                "macro_retrieval_qa": round(m_ret, 4),
                "mean_unique_unfolded_tokens": round(mean_u, 1),
                "peak_vram_mib": round(max_v, 1),
            }
            print(
                f"    {arm:32s}: macro_6={m_all*100:5.1f}% | ret+qa={m_ret*100:5.1f}% "
                f"| uniq_unf={mean_u:6.1f} | peak_vram={max_v:7.1f} MiB",
                flush=True,
            )

        payload["by_length"][str(L_hist)] = len_entry
        payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
        out_path.write_text(json.dumps(payload, indent=2))

    print(f"\nDONE in {payload['elapsed_s']}s -> {out_path}", flush=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
