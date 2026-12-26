# Multi-Model RULER-lite & System-Prompt Evaluation (`project-89/coherence-llm`)

Independent, leak-free evaluation of `project-89/coherence-llm` (`HEAD` `c6b8aacddd860182e4a3596f68cace793c55ec6a`, `dirty=false`) on six benchmark categories absent from the repository's existing test suite: single-needle (`s_niah`), multi-needle (`mk_niah`), same-template state updates (`vt_updates`), 10-entry decoy tracking (`sdec_10`), global frequent-word aggregation (`fwe_agg`), and long system-prompt multi-turn chat compliance (`sys_chat`).

> **Scope note:** All JSON logs were produced on **unpruned native BF16** weights with **real greedy autoregressive generation** (no teacher forcing) and **unique non-repeating synthetic filler**. All `eval_qwen25_3b_*.json` and `eval_qwen3_4b_*.json` receipts use provenance schema `v1.0` against 100% unmodified upstream `coherence-llm` (`dirty=false`).

---

## 1. Fair Clarifications on Existing Repository Receipts

1. **`results/full_stack_7b_apple_silicon.json`:** The 4K passkey miss (`847362 → 847321596`) occurred in `stacked_compressed_plus_fold_rows` (after pruning 25% of mid-layer KV heads and 25% of Q/K weights). Unpruned `pristine_kv_rows` hit `2/2` at 2K and 4K.
2. **`results/llamacpp_fold_1m_apple_silicon.json`:** In addition to the 1M-token speed/memory sweep, `needle_sweep` records a 3-point single-needle check (`BLUE-7391`) up to 128K (`fold_lossy` = `0/3`; `fold_unfold` = `3/3` verbatim). At 128K, `fold_unfold` increased peak RSS from `14,839 MiB` (`fold_lossy`) to `24,763 MiB` (`+9.7 GiB`) and prefill time from `288s` to `1,646s` (`5.7×`).

---

## 2. Environment & Provenance

- **Repository:** `https://github.com/project-89/coherence-llm` @ `c6b8aacddd860182e4a3596f68cace793c55ec6a` (`v0.3.0`, `dirty=false`)
- **Hardware:** Apple M1 Max, 64.0 GiB Unified RAM (`MPS`)
- **Software:** Python 3.12.16, PyTorch 2.16.0, Transformers 5.27.1
- **Models (all unpruned native `torch.bfloat16`):**
  1. `unsloth/Llama-3.2-1B-Instruct` — 16 global layers, `n_kv=8`, `head_dim=64`, `has_qk_norm=False`, `rope_theta=500000`, `ir_dim_count=48/64`, `recommended_radar=content_ir_box`
  2. `Qwen/Qwen2.5-3B-Instruct` — 36 global layers, `n_kv=2`, `head_dim=128`, `has_qk_norm=False`, `rope_theta=1e6`, `ir_dim_count=100/128`, `recommended_radar=content_ir_box`
  3. `Qwen/Qwen3-4B` — 36 global layers, `n_kv=8`, `head_dim=128`, `has_qk_norm=True`, `rope_theta=1e6`, `ir_dim_count=100/128`, `recommended_radar=ir_centroid_clean`

---

## 3. Methodology

- **Filler:** Unique non-repeating paragraphs generated from 24 domain templates × 20 regions × randomized dates, instruments, and readings. Zero verbatim repetition; zero collisions with needle keywords, tags, or forbidden words.
- **Decoding:** Chunked prefill (`chunk_size=512`, matching `examples/demo_5min_fold_kv.py`) followed by deterministic greedy autoregressive decode (stopping at EOS or task `max_new_tokens`). For `Qwen3-4B`, `enable_thinking=False` was passed to `apply_chat_template`.
- **KV cache arms:**
  - `native_bf16`: Uncompressed HF `DynamicCache` (BF16 ceiling).
  - `monoid_floor`: `MonoidFoldCache`, **unfold OFF** (`sink=4, exact_window=256, rung="floor", retain_evicted=False, auto_unfold_k=0`).
  - `monoid_c3l_gated` *(Llama-1B only)*: Same as above with `rung="c3l-gated"` ($\Delta_b$ ON).
  - `fold_kv_auto`: `FoldKVCache`, **unfold ON** (`sink=4, window=256, block=32, k_unfold=8, cold_bits=3, kivi_group_size=64, radar_mode="auto", index_mode="flat"`). Resolves to `content_ir_box` on non-QK-Norm models and `ir_centroid_clean` on `Qwen3-4B`.
  - `fold_kv_ir_centroid`: Same as `fold_kv_auto`, forcing `radar_mode="ir_centroid_clean"` (deduplicated on `Qwen3-4B` where `auto` already resolves to `ir_centroid_clean`).
  - `kivi3_full`: `FoldKVCache` with `k_unfold=100000` (all archived blocks unfolded at 3-bit KIVI, no eviction; unused radar metadata excluded from reported whole-cache MiB).
  - `fold_kv_pinned_sys` *(`sys_chat` only)*: `FoldKVCache` pinning the exact system-prompt token span as `sink_tokens`.
- **Note on `index_mode="flat"` and `offload_cold_to_cpu=False`:** `index_mode="flat"` avoids IVF k-means cluster misses (strictly generous to `FoldKV`). `offload_cold_to_cpu=False` keeps math bit-identical on Apple Unified Memory while avoiding redundant copies. Both hot MiB and whole-cache MiB (including 3-bit cold archive + radar index) are reported.
- **Tasks:**
  1. `s_niah`: Single 6-digit passkey at 20% depth (`max_new=12`). Exact substring match.
  2. `mk_niah`: 4 distinct labeled 4-digit codes (`ALPHA`, `BRAVO`, `CHARLIE`, `DELTA`) at 15/35/55/75% (`max_new=36`). Fraction recovered; exact pass = 4/4.
  3. `vt_updates`: 4 same-template entries (`CONFIG_V1..V4: TARGET_KEY = <color>`); asks for V4 (`max_new=10`). Exact first-word match.
  4. `sdec_10`: 10 same-template entries (`ARCHIVE ENTRY #1..#10: active authorization code is <5-digit>`); asks for final `#10` (`max_new=12`). Exact 5-digit match (`picked_entry_num` logged).
  5. `fwe_agg`: 3 tags (`quorix, veltra, zandor`) inserted 12× each vs 10 decoys inserted 1–2× each across 5–88% (`max_new=20`). Fraction of top-3 identified; exact pass = 3/3.
  6. `sys_chat`: ~650–809-token system prompt with 5 strict rules (raw JSON, exact 4 keys, `tag="AUDIT-89-DELTA"`, `checksum="CK-4419"`, `summary>=20` chars without `"error"`), followed by 6 plain-text user/assistant turns containing **zero JSON, tag, or checksum hints** (`max_new=120`; `75` on initial Llama-1B run).

---

## 4. Blocking Error Observed: `MonoidFoldLayer._auto_unfold_for_query`

- **File/line:** `coherence_llm/memory/monoid_fold.py:563, 568` (logged verbatim in `smoke_qwen25_3b.json`).
- **Observed error:** Running `MonoidFoldCache` with `auto_unfold_k=8` on unmodified `c6b8aac` (MPS) exited immediately with:
  ```text
  RuntimeError: indices should be either on cpu or on the same device as the indexed tensor (cpu)
  ```
- Because this PR records runs strictly against unmodified `c6b8aac` (`dirty=false`), `monoid_unfold` was excluded from the full sweeps.

---

## 5. Summary Tables

### A. Core 4K Results (`sys_chat` at `T≈2.4–2.8K`)

Values show `mean_score` (`exact_passes/n`). Memory is `hot / whole` MiB at 4K (at 2.4–2.8K for `sys_chat` pinned).

#### `Qwen/Qwen3-4B` (QK-Norm, `head_dim=128`, `rope_theta=1e6`, `eval_qwen3_4b_4k.json`)
| Arm | `s_niah` | `mk_niah` | `vt_updates` | `sdec_10` | `fwe_agg` | `sys_chat` (2.5K) | 4K Hot / Whole MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `native_bf16` | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | 578 / 578 |
| `kivi3_full` *(no eviction)* | **1.00** (1/1) | **1.00** (1/1) | **1.00** (1/1) | **1.00** (1/1) | **1.00** (1/1) | **1.00** (1/1) | 160 / **160** |
| `monoid_floor` *(unfold OFF)* | 0.00 (0/1) | 0.00 (0/1) | 0.00 (0/1) | 0.00 (0/1) | 0.00 (0/1) | 0.00 (0/1) | 38 / 38 |
| `fold_kv_auto` (`ir_centroid_clean`) | **1.00** (2/2) | 0.75 (0/2) | **1.00** (2/2) | **0.00** (0/2) | 0.33 (0/2) | **1.00** (2/2) | 40 / 162 |
| `fold_kv_pinned_sys` | — | — | — | — | — | **1.00** (2/2) | 151 / 199 *(2.5K)* |

#### `Qwen/Qwen2.5-3B-Instruct` (non-QK-Norm, `head_dim=128`, `rope_theta=1e6`, `eval_qwen25_3b_4k.json`)
| Arm | `s_niah` | `mk_niah` | `vt_updates` | `sdec_10` | `fwe_agg` | `sys_chat` (2.5K) | 4K Hot / Whole MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `native_bf16` | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | 145 / 145 |
| `kivi3_full` *(no eviction)* | **1.00** (1/1) | **1.00** (1/1) | **1.00** (1/1) | **1.00** (1/1) | **1.00** (1/1) | **1.00** (1/1) | 40 / **40** |
| `monoid_floor` *(unfold OFF)* | 0.00 (0/1) | 0.00 (0/1) | 0.00 (0/1) | 0.00 (0/1) | 0.00 (0/1) | 0.00 (0/1) | 9.4 / 9.4 |
| `fold_kv_auto` (`content_ir_box`) | **1.00** (2/2) | 0.50 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 0.33 (0/2) | 0.70 (0/2) | 10.5 / 41.1 |
| `fold_kv_ir_centroid` | **1.00** (2/2) | 0.38 (0/2) | **1.00** (2/2) | 0.00 (0/2) | 0.33 (0/2) | 0.90 (1/2) | 10.1 / 40.6 |
| `fold_kv_pinned_sys` | — | — | — | — | — | **1.00** (2/2) | 38.4 / 50.2 *(2.5K)* |

#### `unsloth/Llama-3.2-1B-Instruct` (non-QK-Norm, `head_dim=64`, `rope_theta=5e5`, `eval_core_4k.json` + `eval_pinned_sys_4k.json`)
| Arm | `s_niah` | `mk_niah` | `vt_updates` | `fwe_agg`* | `sys_chat` (2.8K) | 4K Hot / Whole MiB |
|---|---:|---:|---:|---:|---:|---:|
| `native_bf16` | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | 0.50 (0/2) | **1.00** (2/2) | 128 / 128 |
| `kivi3_full` *(no eviction)* | **1.00** (2/2) | **1.00** (2/2) | **1.00** (2/2) | 0.67 (1/2) | **1.00** (2/2) | 36.8 / **36.8** |
| `monoid_floor` *(unfold OFF)* | 0.00 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 8.3 / 8.3 |
| `monoid_c3l_gated` ($\Delta_b$ ON) | 0.00 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 8.3 / 8.3 |
| `fold_kv_auto` (`content_ir_box`) | 0.50 (1/2) | 0.00 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 0.00 (0/2) | 9.4 / 37.5 |
| `fold_kv_ir_centroid` | **1.00** (2/2) | 0.50 (0/2) | **1.00** (2/2) | 0.50 (0/2) | 0.60 (0/2) | 8.9 / 37.0 |
| `fold_kv_pinned_sys` (`sink=809`) | — | — | — | — | **1.00** (2/2) | 33.9 / 43.7 *(2.4K)* |

*\*Llama-3.2-1B `native_bf16` ceiling on `fwe_agg` was 0.56 across 3 seeds (1B capacity limit). `sdec_10` was added after the initial Llama-1B run.*

### B. 8K Scaling Check (`sys_chat` at `T≈6.9–7.2K`; 1 seed/task)

| Model | Arm | `mk_niah` | `sdec_10` | `fwe_agg` | `sys_chat` | 8K Hot / Whole MiB |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3-4B** | `native_bf16` | **1.00** | **1.00** | **1.00** | **1.00** | 1155 / 1155 |
| **Qwen3-4B** | `monoid_floor` | 0.00 | 0.00 | 0.00 | 0.00 | 37.8 / 37.8 |
| **Qwen3-4B** | `fold_kv_auto` (`ir_centroid_clean`) | **1.00** | **1.00** | 0.33 | **1.00** | 42.7 / 296 |
| **Qwen3-4B** | `fold_kv_pinned_sys` | — | — | — | **1.00** | 154 / 350 *(7.2K)* |
| **Qwen2.5-3B** | `native_bf16` | **1.00** | **1.00†** | **1.00** | **1.00** | 289 / 289 |
| **Qwen2.5-3B** | `kivi3_full` | **1.00** | **1.00†** | **1.00** | **1.00** | 73.0 / **73.0** |
| **Qwen2.5-3B** | `monoid_floor` | 0.00 | 0.00 | 0.00 | 0.00 | 9.5 / 9.5 |
| **Qwen2.5-3B** | `fold_kv_auto` (`content_ir_box`) | 0.00 | 0.00 | 0.00 | 0.60 | 11.6 / 74.8 |
| **Qwen2.5-3B** | `fold_kv_ir_centroid` | 0.50 | 0.00 | 0.00 | 0.80 | 10.7 / 73.9 |
| **Qwen2.5-3B** | `fold_kv_pinned_sys` | — | — | — | **1.00** | 39.4 / 88.3 *(7.2K)* |
| **Llama-1B** | `native_bf16` | **1.00** | — | — | 0.00‡ | 257 / 257 |
| **Llama-1B** | `kivi3_full` | 0.50 | — | — | 0.00‡ | 66.7 / **66.7** |
| **Llama-1B** | `monoid_floor` | 0.00 | — | — | 0.00 | 8.4 / 8.4 |
| **Llama-1B** | `fold_kv_auto` | 0.00 | — | — | 0.00 | 10.2 / 68.3 |
| **Llama-1B** | `fold_kv_ir_centroid` | 0.25 | — | — | 0.00 | 9.3 / 67.5 |
| **Llama-1B** | `fold_kv_pinned_sys` | — | — | — | **1.00** | 34.6 / 78.0 *(6.9K)* |

*†Scoring-regex note on `eval_qwen25_3b_8k.json` `sdec_10`: `native_bf16` and `kivi3_full` emitted `'69354Human:...'`, matching ground truth `69354`; the initial `\b(\d{5})\b` regex missed `4H` (fixed to `(?<!\d)(\d{5})(?!\d)` before running Qwen3-4B). Raw JSON logs `0.00`; manual verified exact match is `1.00` for both. All compressed/evicting arms (`96140`, `12345`, `607108`) were genuinely wrong.*
*‡At `T=6940` on Llama-1B (`max_new_tokens=75`), `native_bf16` and `kivi3_full` emitted exact JSON, `tag="AUDIT-89-DELTA"`, and `checksum="CK-4419"`, but added extra keys and hit the 75-token cap before `}`. All unpinned `monoid_floor` / `fold_kv_*` arms abandoned JSON entirely for markdown headers.*

---

## 6. Reproduction Commands

> **Note:** The commands below run against unmodified `c6b8aac` with `monoid_unfold` omitted. Running `monoid_unfold` (`auto_unfold_k > 0`) on MPS/CUDA requires first patching the `RuntimeError` in `coherence_llm/memory/monoid_fold.py` noted in Section 4.

```bash
python run_eval.py --model Qwen/Qwen2.5-3B-Instruct --mode sweep --lengths 4096 --sys-length 2400 --seeds 2 --slow-arm-seeds 1 --output eval_qwen25_3b_4k.json
python run_eval.py --model Qwen/Qwen2.5-3B-Instruct --mode sweep --tasks mk_niah,sdec_10,fwe_agg,sys_chat --lengths 8192 --sys-length 8192 --seeds 1 --slow-arm-seeds 1 --output eval_qwen25_3b_8k.json
python run_eval.py --model Qwen/Qwen3-4B --mode sweep --lengths 4096 --sys-length 2400 --seeds 2 --slow-arm-seeds 1 --output eval_qwen3_4b_4k.json
python run_eval.py --model Qwen/Qwen3-4B --mode sweep --tasks mk_niah,sdec_10,fwe_agg,sys_chat --arms native_bf16,monoid_floor,fold_kv_auto --lengths 8192 --sys-length 8192 --seeds 1 --slow-arm-seeds 1 --output eval_qwen3_4b_8k.json
```
