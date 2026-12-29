# Coherence LLM (`project-89/coherence-llm`)

**Reversible long-context virtual-memory KV caching (`FoldKVCache` & `MonoidFoldCache`), optional zero-training head/Q-K compression + closed-form repair, cross-model portable memory, and attention diagnostics for standard HuggingFace LLMs.**

> **Plain-ML Overview & Provenance:** New to the repository? Read [`docs/METHODS_AND_BENCHMARKS.md`](docs/METHODS_AND_BENCHMARKS.md) for a zero-jargon guide to every method, pruning procedure, exact model version, weight quantization, eval setup, and hardware spec. Every claim maps in [`CLAIM_THEOREM_MAP.yaml`](CLAIM_THEOREM_MAP.yaml) to frozen benchmark scripts (`gates/`), raw multi-family JSON receipts (`results/`), published negative/retracted results (`papers/knife_edge/`, Gates 16B/17B), verbatim independent Claude Opus audits (`audits/OPUS_PASS*.md`), automated pytest checks (`tests/`), and machine-checked Lean 4 algebraic proofs in [`project-89/Foundation`](https://github.com/project-89/Foundation) (**3,637 proven theorems**, `0 sorry`, standard axioms only).

---

## What Is in This Repository (4 Independent Tracks)

These four tracks are **modular and independent** — using long-context KV caching modifies **zero** model weights and does not invoke pruning.

| Track | What It Does (Plain ML) | Modifies Weights? | Primary Modules / Companion Repo |
|---|---|---:|---|
| **1. Long-Context KV Memory** *(Primary)* | Keeps active accelerator KV small while preserving exact long-range retrieval via reversible block unfolding (`FoldKVCache`, 3-bit KIVI cold + 4-bit slow-RoPE index) or flat $W + O(\log T)$ binary-counter folding (`MonoidFoldCache` + compiled C++/Metal `llama.cpp-fold`) | **No (`0` weights changed)** | `coherence_llm.memory`, [`project-89/llama.cpp-fold`](https://github.com/project-89/llama.cpp-fold) |
| **2. Optional Zero-Training Compression & Repair** | Opt-in GQA KV-group mean-bias folding + physical compaction, fast-RoPE-only low-rank Q/K SVD (`SplitUV`), and zero-backprop closed-form ridge healing (`Tuning Fork`) | Yes *(opt-in only)* | `coherence_llm.optimize`, `coherence_llm.heal` |
| **3. Cross-Model Portable Memory & Ordered Archive** | Transfers archived KV block indices across models (Base→Chat MLA latent transport; cross-tokenizer whitened orthogonal Procrustes alignment) plus pure-NumPy `FoldCoreArchive` (`O(D)` portable codec) & chronological `AffineGaugePacket` / `PathManifest` path transport | **No** | `coherence_llm.portable`, `coherence_llm.foldcore_archive` |
| **4. Attention Diagnostics ("Lohe Anatomy")** | Measures per-head relative residual update `||w_h|| / ||x||`, spectral participation ratio, and key-persistence phase regimes (+ optional Video DiT exact dead-write pruning) | **No** | `coherence_llm.anatomy`, `modalities/video_dit/` |

<details>
<summary><strong>Plain-ML Translation Glossary (Click to expand — zero physics jargon needed)</strong></summary>

- **UV / IR RoPE bands:** High-frequency (fast-rotating, local-position) vs. low-frequency (slow-rotating, content-carrying) RoPE coordinate pairs (`compute_rope_ir_mask`).
- **Clean Pre-RoPE IR Centroid Radar:** Block mean (`B=32`) of **pre-RoPE** slow-band keys quantized to 4-bit with fast-band coordinates zeroed *after* quantization (`~53 B/head/block` vs. `512 B/head/block` for FP16 Quest).
- **Depth-Adaptive Pre-RoPE IR Envelope + Zero-Cost Seam Halo (`v0.4`):** Uses a 4-bit Clean Pre-RoPE IR min/max bounding envelope in ONLY the early lexical layers (`l < ceil(L/3)`) to mitigate single-keyword dilution, keeps the `54 B` 4-bit centroid in upper layers (`l >= ceil(L/3)`), and fetches `±8` boundary neighbor tokens at unfold time for `0` extra packed index bytes (`73.3 B/head/block` packed routing-index average — `6.99×` smaller than `512 B` FP16 Quest; current PyTorch prototype holds dequantized FP32 metadata tensors in RAM, reported separately via `cache.memory_stats()`).
- **Blind Sink-Free Wavefront Relay + Clean-Desk (`coherence_llm.living`):** Pure-geometry multi-hop retrieval over uniform blind fixed blocks (zero oracle spans, zero training): discovers entity-lock layers once via synthetic probes (`discover_living_bands`), walks hop-by-hop over a full-document KV cache using each retrieved block as the next sink-free radar query, then compacts the context to only the selected blocks (`±8` seam halo) for clean-desk re-prefill and generation.
- **Mean-Bias Fold:** Replacing pruned heads/KV groups with their calibration mean vector folded into `o_proj.bias` (Pythagorean minimum-MSE static replacement) before physically slicing out dropped rows/columns.
- **SplitUV Factoring:** Zero-training low-rank SVD applied strictly to fast-rotating Q/K rows, leaving slow-rotating content rows exact.
- **Tuning Fork:** Zero-backprop closed-form ridge regression solve $\Delta W = (X^\top X + \lambda I)^{-1} X^\top (Y_{\text{pristine}} - Y_{\text{pruned}})$ on `o_proj` / `down_proj`.
- **Lohe Anatomy:** Per-head relative residual update norm `||w_h|| / ||x||` (corrects for pre-LN depth norm growth; top-10% head-impact `AUC = 0.75–0.90`).

</details>

---

## Track 1: Two Separate KV Memory Engines (Never Conflate Them)

We explicitly separate our two KV cache implementations because they use **different cold storage and different unfold math**:

| Property | **Engine A: `FoldKVCache` (`coherence_llm.memory`, `M7+M8`)** | **Engine B: `MonoidFoldCache` & `llama.cpp-fold`** |
|---|---|---|
| **Hot Active KV** | Exact sinks $S$ + sliding window $W$ + top-$k$ unfolded blocks (`S + W + k·B`) | Exact sinks $S$ + sliding window $W$ + $\le \lfloor \log_2 M \rfloor + 1$ binary-counter summary bins (`W + O(log T)`) |
| **Monoid Bins / Moment Subtraction?** | **No.** Pure paged virtual memory (blocks are either cold or unfolded). | **Yes.** Power-of-two carry bins with exact $+\log(\text{mass})$; unfolding subtracts exact FP16 moments and sets `bin_log_mass[b] = -inf`. |
| **Cold Storage Format** | **3-bit KIVI** group-64 packed blocks in host RAM (`~3.5–5×` whole-cache compression) | **FP16** host cold mirror (`--fold-unfold` in C++, `retain_evicted=True` in Python) |
| **Routing Index** | **4-bit clean pre-RoPE IR centroid** (`~53 B/head/blk`) or **`v0.4` Depth-Adaptive Pre-RoPE IR Envelope + Centroid + Zero-Cost Seam Halo** (`~73 B/head/blk`, `~7×` smaller than FP16 Quest) + optional `SphericalIVFIndex` | Cosine scan over retained keys (`--fold-unfold-tau`, `--fold-unfold-span`); `O(log N)` vectorized chunk folding (`~170×` faster on MPS/CUDA) |
| **Beyond-Native Context (`> n_ctx_train`)** | **Content-frame position re-basing** (`rebase_positions=True`, `12/12` @ `64K` on `40K`-native Qwen3-8B) | Raw positions today (porting 3-bit KIVI + IVF + re-basing into C++ is next) |

### Why We Never Claim an "$O(1)$ General KV Cache"

Lossy KV summaries alone **cannot** recover arbitrary buried exact facts (passkeys, UUIDs, single-character flags) once evicted — we proved and published that boundary in [`papers/knife_edge/`](papers/knife_edge/) (`0/6` clean decision flips recovered across 7 lossy repair actuators on Gemma 4 26B). We therefore **always report both** Hot Active KV (flat on accelerator) and Whole-Cache Host Memory (`O(T)` cold archive).

### 1. Five-Minute Local Reproduction (`examples/demo_5min_fold_kv.py`)

```bash
pip install -e ".[dev]"
python examples/demo_5min_fold_kv.py --model Qwen/Qwen2.5-3B-Instruct --lengths 1024,2048,4096
# <1 min on NVIDIA CUDA, ~9 min on Apple Silicon MPS (--lengths 1024,2048 for ~3 min, or --dry-run-tiny <2s CPU)
```

Measured locally on `Qwen/Qwen2.5-3B-Instruct` (`BF16`, Apple M1 Max MPS, `S=4, W=256, B=32, k=8, cold_bits=3`; receipt: [`results/demo_5min_local_qwen25_3b.json`](results/demo_5min_local_qwen25_3b.json)):

| Prompt Length $T$ | Native Full BF16 KV | Engine B Lossy-Only (`W + O(log T)`) | Engine A Hot KV + 4-bit IR Index | Engine A **Whole-Cache** (Hot + 3-bit KIVI Cold) | Buried 6-Digit Passkey (`Native` / `Lossy` / `FoldKV`) |
|---:|---:|---:|---:|---:|:---:|
| **1,024** | `36.32 MiB` | `264` slots (`4` bins, `3.91×`) | **`9.49 MiB`** (`3.83×` hot) | **`15.61 MiB`** (`2.33×` whole) | `HIT` / `MISS` / **`HIT`** |
| **2,048** | `72.32 MiB` | `265` slots (`5` bins, `7.76×`) | **`9.73 MiB`** (`7.43×` hot) | **`24.01 MiB`** (`3.01×` whole) | `HIT` / `MISS` / **`HIT`** |
| **4,096** | `144.32 MiB` | `266` slots (`6` bins, `15.43×`) | **`10.21 MiB`** (`14.14×` hot) | **`40.79 MiB`** (`3.54×` whole) | `HIT` / `MISS` / **`HIT`** |

### 2. Fair Head-to-Head Baseline Audit: Unquantized FP16 Quest vs. 4-Bit Quest vs. Clean IR Centroid

In our earlier NVIDIA L4 gates (Gates 16A/16B/17A), the Quest baseline quantized Quest's min/max bounds to **4-bit floor/ceil** to roughly match index byte budgets — which severely handicaps Quest on outlier-heavy checkpoints. To isolate where the gain actually comes from, we ran [`gates/bench_fair_quest_fp16_stress.py`](gates/bench_fair_quest_fp16_stress.py) comparing **unquantized published FP16 Quest** (`512 B/head/blk`) head-to-head against 4-bit Quest and Clean Pre-RoPE IR Centroid (`53–54 B/head/blk`) on identical real PG-19 validation book haystacks (`BF16`, Apple M1 Max MPS, `T=4096, S=4, W=256, B=32, k=4, cold_bits=3, n=16` per model; receipt: [`results/fair_fp16_quest_vs_ir_apple_silicon.json`](results/fair_fp16_quest_vs_ir_apple_silicon.json)):

| Model (`Architecture`) | Ceiling (`Exact`) / Floor (`Window k=0`) | **Published FP16 Quest** (`512 B/blk`) | 4-Bit Quest (`136 B/blk`) | **4-Bit Clean IR Centroid** (`53–54 B/blk`) | Unquantized FP16 IR (`196–200 B/blk`) |
|---|:---:|---:|---:|---:|---:|
| **`allenai/OLMo-2-1124-7B`** *(QK-Norm, MHA)* | `16/16` / `0/16` | `9/16 (56.2%)` · blk `48.0%` | `8/16 (50.0%)` · blk `45.5%` | **`12/16 (75.0%)` · blk `61.1%`** (`9.66×` smaller) | `11/16 (68.8%)` · blk `61.3%` |
| **`Qwen/Qwen2.5-7B`** *(No QK-Norm, GQA-4)* | `16/16` / `0/16` | **`16/16 (100.0%)`** · blk `59.2%` | `12/16 (75.0%)` · blk `49.3%` | **`15/16 (93.8%)`** · blk `56.2%` (`9.48×` smaller, `p=1.0`) | `15/16 (93.8%)` · blk **`61.4%`** |
| **Pooled (`n = 32` PG-19 trials)** | **`32/32` / `0/32`** | `25/32 (78.1%)` · blk `53.6%` | `20/32 (62.5%)` · blk `47.4%` | **`27/32 (84.4%)` · blk `58.7%`** (**`~9.6×` smaller index**) | `26/32 (81.2%)` · blk **`61.4%`** |

- **Key finding (radical honesty):** Unquantized FP16 Quest **does** recover sharply on non-QK-Norm outlier models (`12/16 → 16/16` on `Qwen2.5-7B`), confirming that 4-bit floor/ceil quantization hurt Quest in earlier Gates 16A/16B/17A. Even against **unquantized FP16 Quest**, our **4-bit Clean Pre-RoPE IR Centroid matches or outperforms overall (`27/32` vs. `25/32`, winning `+18.8 pp` on QK-Norm `OLMo-2-7B` and tying `15/16` vs `16/16` on `Qwen2.5-7B`) while using `9.5–9.7×` less index memory (`53–54 B` vs `512 B` per head-block).**

### 2B. Exploratory 4-Category RULER-Inspired Stress Suite (`Flags OFF` vs. `ON` & `v0.3` → `v0.4`)

To stress-test beyond single-needle retrieval across custom tasks modeled on all four NVIDIA RULER categories (retrieval, multi-key/multi-value, multi-hop variable tracking, word-frequency aggregation, and multi-doc QA), we ran [`gates/bench_ruler_honest.py`](gates/bench_ruler_honest.py) (full-prefill archive simulation with KIVI-3 group-64 cold KV; `Qwen/Qwen2.5-7B`, `BF16`, Apple M1 Max MPS, `hist=4096, W=256, B=32, cold_bits=3, envelope_bits=4, halo=8, n=3/task`, real PG-19 books; raw receipt: [`results/honest_ruler_qwen25_7b_v04_before_after_apple_silicon.json`](results/honest_ruler_qwen25_7b_v04_before_after_apple_silicon.json)):

| RULER-Inspired Task | `exact_full_kv` (Ceiling) | `window_only_k0` / `monoid_lossy_off` *(Flags OFF)* | `monoid_unfold_on` *(Flags ON)* | `quest_fp16_k8` *(Quest sel + KIVI-3, 256 slots)* | `v0.3` `centroid_k8` *(54 B packed, 256 slots)* | `v0.4` `adaptive_k8` *(73.3 B packed, ≤384 slots)* | **`v0.4` `adaptive_k16`** *(73.3 B packed, ≤768 slots)* |
|---|---:|:---:|---:|---:|---:|---:|---:|
| **`niah_single`** | `100.0%` | `0.0%` / `0.0%` | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** |
| **`niah_multikey`** *(8 keys / 7 distractors)* | `100.0%` | `0.0%` / `0.0%` | `66.7%` | `100.0%` | `66.7%` | `66.7%` | **`100.0%`** |
| **`niah_multivalue`** *(4 scattered vals)* | `100.0%` | `0.0%` / `0.0%` | `33.3%` | `100.0%` | `50.0%` | **`75.0%`** | **`100.0%`** |
| **`vt_multihop`** *(4-hop chain)* | `33.3%` | `0.0%` / `0.0%` | `0.0%` | **`41.7%`** | `0.0%` | `0.0%` | `16.7%` |
| **`cwe_aggregation`** *(10 common words)* | `56.7%` | `0.0%` / `0.0%` | `13.3%` | `50.0%` | `43.3%` | `46.7%` | **`60.0%`** |
| **`qa_multidoc`** *(8 factual docs)* | `100.0%` | `0.0%` / `0.0%` | `0.0%` | `66.7%` | `100.0%` | `83.3%` | **`100.0%`** |
| **Macro Mean (`6` Tasks, `n=3` exploratory)** | **`81.7%`** | **`0.0%` / `0.0%`** | **`35.6%`** | **`76.4%`** | **`60.0%`** | **`61.9%`** | **`79.4%`** (`97.2%` of ceiling) |

- **Diagnostic insight (`v0.3 → v0.4`):** Root-cause ablation ([`diag_multikey_seam_qwen25_7b.json`](results/diag_multikey_seam_qwen25_7b.json), [`diag_adaptive_envelope_apple_silicon.json`](results/diag_adaptive_envelope_apple_silicon.json)) found strong early-layer retrieval loss (`L02–L08`) while upper layers (`L10–L27`) already achieved `82.9%` mean joint hit (`86/144` final-query joint ranks `1–2`, worst rank `26`) — supporting an early-layer centroid-dilution hypothesis. Switching only the lower `1/3` layers (`ceil(L/3)`) to a 4-bit Clean Pre-RoPE IR Envelope + `±8` zero-index-cost seam halo (`radar_mode="depth_adaptive_ir", seam_halo=8`) lifted `n=8` `niah_multikey` `+25 pp` (`4/8 → 6/8` at `k=8`) and `niah_multivalue` `+25 pp` (`50% → 75%` at `k=8`), reaching `79.4%` macro across all 6 tasks at `k=16` (`73.3 B/head/blk` packed routing-index bytes, `6.99×` smaller than `512 B` FP16 Quest).

#### Improving Multi-Hop `vt_multihop` Partial Recall: Blind Sink-Free Wavefront Relay vs. Single-Pass KV

Single-pass top-$k$ retrieval stalls on 4-hop variable chains (`VAR X1 = N; VAR X2 = X1; VAR X3 = X2; VAR X4 = X3`) because downstream variable names are unknown until Hop 1 is opened. Running our standalone `discover_living_bands` (`Q2=[2,4,8,15]`, `10.7 s` 1-time 10-forward calibration, zero domain overlap) + `run_wavefront_clean_desk` on **100% blind uniform fixed blocks** (zero oracle paragraph/span boundaries; [`gates/bench_ruler_wavefront_vt.py`](gates/bench_ruler_wavefront_vt.py), receipt: [`results/ruler_vt_wavefront_qwen25_7b_apple_silicon.json`](results/ruler_vt_wavefront_qwen25_7b_apple_silicon.json), `Qwen/Qwen2.5-7B`, `BF16`, `T=4096`, `n=8`, `seed=2026`):

| Arm | 4-Hop Mean Recall (`n=8`) | Exact `4/4` Generated | Hops Covered (`of 4`) | All `4/4` Covered | Desk / Compute & Index Profile |
|---|---:|---:|---:|---:|---|
| `exact_full_kv` *(Uncompressed Ceiling)* | `40.6%` | `1/8` | — | — | `4,096` tok (`1.0×`, single prefill) |
| **`wavefront_clean_desk_b32`** *(100% blind `B=32`, `seam=±8`)* | **`37.5%`** (`92.3%` of ceiling) | `0/8` | **`2.88 / 4`** | **`4/8`** | `313` doc / `317` hist tok (`12.9×` desk; 1 full prefill + 6 probes + 1 compact re-prefill) |
| `wavefront_clean_desk_b64` *(100% blind `B=64`, `seam=±8`)* | `25.0%` | `0/8` | `1.88 / 4` | `1/8` | `512` doc / `516` hist tok (`7.9×` desk; 8 forwards before decode) |
| `quest_fp16_k8` *(Quest sel + KIVI-3)* | `21.9%` | `0/8` | — | — | `512 B/head/blk` packed (single-pass) |
| `foldkv_v04_adaptive_k16` *(Single-pass `v0.4`)* | `15.6%` | `0/8` | — | — | `73.3 B/head/blk` packed (single-pass) |
| `window_only_k0` *(Zero-Leakage Floor)* | `0.0%` | `0/8` | — | — | Sinks + `W=256` only |

- **Honest limits & disclosures (audited):**
  1. **Unmatched active-token & Quest baseline caveats (`n=3` exploratory):** In the 6-task suite, `quest_fp16_k8` applies sparse selection to all layers with KIVI-3 cold KV (`256` archived slots; published Quest keeps layers `0–1` dense), whereas `adaptive_k16` gathers up to `768` slots (`k=16` + `±8` halo); thus `+3.0 pp` is descriptive, not matched-budget superiority. `bench_ruler_honest.py` also runs a full-prefill KIVI-3 `group-64` simulation rather than streaming `attach_fold_memory` (`group-32`), and `73.3 B/blk` counts theoretical packed index bytes (the Python prototype stores FP32 metadata tensors in RAM).
  2. **Flags OFF = total collapse:** `monoid_lossy_off` scored `0.0%` across all 6 tasks without unfold.
  3. **Wavefront compute/memory & recall caveats:** Wavefront requires a full-document KV prefill plus 6 relay probes and 1 compact re-prefill (`8` forwards before token 1); covering all `4/4` hop positions (`4/8` trials) is distinct from generating all 4 answers (`0/8` exact `4/4` vs `1/8` for full KV, with base `Qwen2.5-7B` writing verbose equations that hit the `28`-token cap mid-word on sampled trials as an observed contributor), and blind cuts still dropped chains to `1/4` hops on `2/8` trials.
  4. **Other open frontiers:** `OLMo-2-7B` 32-head MHA 8-key multi-key (`0/8` vs Quest `3/8`) remains open; and `cwe_aggregation` holds at `4K` under high coverage, whereas a fixed `1,056`-token historical budget covers only `~3.2%` at `32K` and `<2%` at `64K–128K`, where global frequency counting is expected to degrade for all top-$k$ sparse caches.

### 2C. Extended-Context & Beyond-Native Matched-Budget Direct Production Suite (`16K → 65K`, `Tesla T4`)

To eliminate both the `4K` full-prefill simulation gap and the unmatched active-token/KIVI-3 Quest caveat above, we ran [`gates/bench_ruler_extended_prod.py`](gates/bench_ruler_extended_prod.py) calling **production `attach_fold_memory(...)` end-to-end** against **uncompressed published FP16 Quest** (layers `0–1` dense per Quest §§3.4/4.1, uncompressed FP16 cold KV, **zero** KIVI-3 handicap, plus matched `k=24 = 768` slots exceeding FoldKV's `707–757` mean unique unfolded tokens) on real PG-19 validation books (`Qwen/Qwen3-1.7B-Base`, `max_position_embeddings=32,768`, `float16`, `NVIDIA Tesla T4 15 GiB`, `S=4, W=256, B=32, cold_bits=3`, `n=2/task`; receipts: [`ruler_extended_prod_qwen3_1p7b_base_16k_t4.json`](results/ruler_extended_prod_qwen3_1p7b_base_16k_t4.json) & [`ruler_beyond_native_niah_32k_64k_qwen3_1p7b_t4.json`](results/ruler_beyond_native_niah_32k_64k_qwen3_1p7b_t4.json)):

#### Part A — Matched-Budget 4-Task Suite at `L = 16,384` (`0.5×` Native, `chunk=128`)

| Arm | `niah_single` | `niah_multikey` | `qa_multidoc` | `cwe_aggregation` | Macro All-4 | Mean Uniq Unfolded | Packed Whole-Cache Comp. | Peak T4 VRAM | Mean Prefill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exact_full_kv` *(Uncompressed Ceiling)* | `100.0%` | `100.0%` | `75.0%` | `25.0%` | `75.0%` | `16,124.0` | `1.00×` | `5,219.7 MiB` | `13.1 s` |
| `window_only_k0` *(Zero-Leakage Floor)* | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0` | `4.13×` | `4,415.6 MiB` | `28.0 s` |
| `quest_fp16_published_k16` *(Dense L0–1, FP16)* | `100.0%` | `0.0%` | `25.0%` | `30.0%` | `38.8%` | `512.0` | `0.97×` *(> full)* | `7,204.9 MiB` | `34.9 s` |
| `quest_fp16_matched_k24` *(Dense L0–1, FP16)* | `50.0%` | `0.0%` | **`75.0%`** | `30.0%` | `38.8%` | `768.0` | `0.97×` *(> full)* | `7,337.5 MiB` | `47.5 s` |
| **`foldkv_prod_v04_lab_k16`** *(All 28L, 3-bit)* | **`100.0%`** | **`50.0%`** | `0.0%` | `25.0%` | **`43.8%`** | `707.2` | **`4.11×`** | **`5,077.1 MiB`** | `108.8 s` |
| **`foldkv_prod_v04_rebased_k16`** *(Re-based, 3-bit)* | **`100.0%`** | `0.0%` | `25.0%` | `25.0%` | `37.5%` | `737.5` | **`4.11×`** | `5,922.1 MiB` | `161.2 s` |

#### Part B — Scaling Across & Beyond the `32,768` Native Limit (`niah_single`, `chunk=256` @ `32K–65K`)

| Arm | `16,384 (0.5×)` Recall / VRAM | `32,768 (1.0×)` Recall / VRAM | `49,152 (1.5× Beyond Native)` Recall / VRAM | `65,536 (2.0× Beyond Native)` Recall / VRAM | Active Sparsity @ `65K` |
|---|---:|---:|---:|---:|---:|
| `exact_full_kv` | `100.0%` / `5.10 GiB` | `100.0%` / `6.99 GiB` | `100.0%` / `8.88 GiB` | `100.0%` / `10.77 GiB` *(40+ alloc retries)* | `1.0×` (`65,276` tok) |
| `window_only_k0` | `0.0%` / `4.31 GiB` | `0.0%` / `5.38 GiB` | `0.0%` / `6.44 GiB` | `0.0%` / `7.49 GiB` | `0` unfolded |
| `quest_fp16_published_k16` | `100.0%` / `7.04 GiB` | `50.0%` / `10.89 GiB` | **`[OOM]`** (`12.74 GiB`) | **`[OOM]`** (`12.74 GiB`) | Crashed OOM |
| `quest_fp16_matched_k24` | `50.0%` / `7.17 GiB` | `100.0%` / `11.15 GiB` | **`[OOM]`** (`12.44 GiB`) | **`[OOM]`** (`12.44 GiB`) | Crashed OOM |
| `foldkv_prod_v04_lab_k16` *(No Re-Basing)* | `100.0%` / **`4.96 GiB`** | `0.0%` / **`6.68 GiB`** | `0.0%` / **`7.93 GiB`** | `0.0%` / **`9.32 GiB`** *(Zero OOM)* | `91.1×` (`717` tok) |
| **`foldkv_prod_v04_rebased_k16`** *(Re-Based)* | **`100.0%`** / `5.78 GiB` | `50.0%` / `8.32 GiB` | **`50.0%`** / `9.52 GiB` *(Zero OOM)* | **`100.0% (2/2)`** / **`10.74 GiB`** *(Zero OOM)* | **`86.6×`** (`756.6` tok, `4.27×` packed cold) |

- **Honest takeaways & disclosures:**
  1. **Memory & beyond-native win:** Published FP16 Quest uses *more* total cache memory than native KV (`0.97×` whole-cache ratio) and crashes **`[OOM]`** on a `15 GiB` GPU at `49K` and `65K`. Both production FoldKV arms stay under `11 GiB` at `65K` (`4.27×` packed compression, `1,618 MiB` packed cold vs `7,172 MiB` native FP16), and **content-frame position re-basing (`rebase_positions=True`) is the only sparse method to survive and retrieve exact passkeys past the `32K` native limit** (`50%` at `49K` with `5/7` digits on the miss; **`100% (2/2 exact)` at `65,536 = 2.0×` native** while un-rebased `lab_k16` dropped to `0%`).
  2. **Honest trade-offs:** (a) Sample size is exploratory (`n=2` per task/length on `Qwen3-1.7B-Base`); (b) at `16K`, matched uncompressed FP16 Quest (`k=24`, dense `L0–1`) won `qa_multidoc` (`75%` vs `0%` `lab` / `25%` `rebased`), showing that keeping early layers dense + FP16 cold values preserves multi-entity QA precision at the cost of `+2.26 GiB` VRAM and OOM at `49K`; (c) in pure Python, FoldKV prefill/decode is markedly slower than full attention (`108.8 s` vs `13.1 s` at `16K`; `745 s` / `2.4 t/s` vs `120 s` / `5.0 t/s` at `65K`), and PyTorch resident cold storage (`4,659 MiB` at `65K`) is `2.88×` above the bit-packed `1,618 MiB` floor — motivating compiled CUDA/Triton/C++ kernels; (d) `exact_full_kv` still scored `100%` at `65K` because `Qwen3-1.7B-Base` uses `rope_theta = 1,000,000` (testing `128K–256K` on larger VRAM cards is next).

### 2D. `v0.5` Bit-Packed Arena + Compiled Kernels (C++17 & Fused Triton CUDA) + `dense_first_layers=2` (`16K → 131K [4.0× Native]`)

To directly close all three `v0.4` limits above — (1) occupied cold-archive payload matching the bit-packed theoretical floor, (2) fused GPU gather-dequant-rebase latency/VRAM, and (3) `qa_multidoc` entity fidelity — we implemented **exact sub-byte 3-bit bit-packing** (`8×3b → 3×uint8`, logical occupied payload `cold_occupied == cold_packed` to `1.000×`, with small bounded slab capacity slack reported separately via `cold_resident_mib`), a **contiguous `PackedKIVIArena` + JIT C++17 native host unpacker** (exact parity verified across arbitrary head dims in tests), a **fused Triton CUDA gather + 3-bit unpack + in-register RoPE re-basing kernel** (`triton_fold_attn.py`; live T4 microbenchmark parity/workspace checks are exploratory and not stored as tracked receipt rows), and an **opt-in `dense_first_layers` knob** (`dense_first_layers=2`, keeping only `2/28` layers dense). Measured on the exact same `Tesla T4 (15 GiB)` & PG-19 books (`Qwen/Qwen3-1.7B-Base`, `float16`, `chunk=256`, `n=2/task`; TTFT measures question-prompt-to-first-token latency excluding historical prefill; receipts: [`ruler_v05_triton_dense2_16k_qwen3_1p7b.json`](results/ruler_v05_triton_dense2_16k_qwen3_1p7b.json) & [`ruler_v05_triton_beyond_native_32k_131k_qwen3_1p7b.json`](results/ruler_v05_triton_beyond_native_32k_131k_qwen3_1p7b.json)):

#### `16K` 4-Task Recovery (`dense_first_layers=2`) + `32K → 131K (4.0× Native)` Scaling Past the Full-KV OOM Cliff

| Regime / Length | `exact_full_kv` | `quest_fp16_matched_k24` *(prior T4)* | `foldkv_prod_v04_rebased_k16` *(`v0.5` Triton)* | **`foldkv_prod_v05_dense2_rebased_k16`** *(`v0.5` Triton + `dense2`)* |
|---|---:|---:|---:|---:|
| **`16K` 4-Task Macro** | `75.0%` (`5.10 GiB`) | `38.8%` (`7.17 GiB`) | `43.8%` (**`3.88 GiB`**, `7.4 t/s`) | **`50.0%`** (**`3.98 GiB`**, `qa_multidoc = 75%` [4/4 semantic], `7.9 t/s`) |
| **`32,768 (1.0×)` `niah_single`** | `100.0%` (`6.99 GiB`, `8.8 t/s`) | `100.0%` (`11.15 GiB`) | `50.0%` (**`4.39 GiB`**, `5.9 t/s`) | **`100.0% (2/2)`** (**`4.72 GiB`**, `283 ms` TTFT, `7.1 t/s`) |
| **`65,536 (2.0×)` `niah_single`** | `100.0%` (`10.77 GiB`, `546 ms` TTFT, `5.1 t/s`) | **`[OOM]`** *(dead @ `49K`)* | **`100.0% (2/2)`** (**`5.35 GiB`**, **`306 ms` TTFT**, **`6.9 t/s`**) | **`100.0% (2/2)`** (**`6.14 GiB`**, **`281 ms` TTFT**, **`6.7 t/s`**) |
| **`98,304 (3.0×)` `niah_single`** | **`[OOM]`** (`11.04 GiB`) | **`[OOM]`** | `0.0%` (**`6.35 GiB`**, `'426824.'` [6/7], `7.2 t/s`) | **`100.0% (2/2)`** (**`7.58 GiB`**, `320 ms` TTFT, `6.2 t/s`, `130×` sparse) |
| **`131,072 (4.0×)` `niah_single`** | **`[OOM]`** (`11.24 GiB`) | **`[OOM]`** | `0.0%` (**`7.34 GiB`**, **`300 ms` TTFT**, `6.1 t/s`, `'258.'`) | `0.0%` (**`9.01 GiB`**, `396 ms` TTFT, `4.6 t/s`, `'258.'`) |

- **Key `v0.5` breakthroughs & honest limits:**
  1. **Faster decode, faster question-TTFT, and ~half the VRAM of `exact_full_kv` at `65K (2.0×)`:** Both `v0.5` Triton arms hit `100% (2/2)` at `65,536` while slashing peak VRAM from `10.74 → 5.35 GiB` (all-folded, `49.7%` of `exact_full_kv`'s `10.77 GiB`; `dense2` uses `6.14 GiB` = `57.0%`), cutting question-prompt TTFT from `1,419 → 281–306 ms` (`1.79–1.94×` faster than full KV's `546 ms`), and accelerating live decode to `6.7–6.9 t/s` (`1.31–1.35×` faster than full KV's `5.1 t/s`).
  2. **Survives & retrieves `100%` at `98,304 (3.0×)` after BOTH Quest and `exact_full_kv` OOM:** `foldkv_prod_v05_dense2_rebased_k16` held `100.0% (8/8)` verbatim passkey recall across `16K → 32K → 65K → 98K`, recovered `16K` `qa_multidoc` to `75.0%` (`4/4` semantic entities; `Tromsø` vs ASCII `Tromso`), and kept occupied cold payload exact at `2,256.85 MiB` (allocated arena backing capacity `~2,262 MiB`, `+0.2%` slab slack).
  3. **Honest `131K (4.0×)` precision boundary & prefill note:** At `131,072` (`4,089` archived blocks; raw block coverage `16/4,089 = 0.391%`, halo-expanded unfolded token coverage `0.58%`), both arms survived comfortably (`7.34 GiB` / `299.7 ms` question-TTFT all-folded; `9.01 GiB` / `396.2 ms` question-TTFT `dense2`) while `exact_full_kv` crashed `[OOM]`, and both emitted `'258.'` (matching the 3-digit prefix of `'2588046'`), but exact recall dropped to `0/2` — marking the `k=16` single-pass precision frontier at `4×` native. Streaming prefill in `v0.5` (`343–363 s` at `65K`, `2.05×` faster than `v0.4`'s `745 s`) is still slower than `exact_full_kv` (`121 s`) up to `65K` before full KV OOMs at `98K`.

#### `v0.5.1` Follow-Up: Strictly Causal Participation-Ratio Adaptive-K (`adaptive_k_max=48`) & Auto-Dense Bands (`dense_layers`)

We wired two pure-geometry upgrades into `FoldKVCache` — (1) arbitrary non-contiguous `dense_layers` + automatic task-disjoint selection (`select_dense_layers_from_bands` via `discover_living_bands`), and (2) strictly causal Participation-Ratio adaptive page widening (`k_eff = clip(ceil(1.5 * PR(p)), k_unfold, adaptive_k_max)`, verified `< 1e-5` chunk-vs-token & batch-row invariance across eviction boundaries in tests). Tested on the exact same `Tesla T4 (15 GiB)`, `Qwen/Qwen3-1.7B-Base` FP16, and PG-19 books (`chunk=256`, `n=2/task`; receipts: [`ruler_v051_autodense_adapt48_16k_qwen3_1p7b.json`](results/ruler_v051_autodense_adapt48_16k_qwen3_1p7b.json) & [`ruler_v051_dense2_adapt48_131k_qwen3_1p7b.json`](results/ruler_v051_dense2_adapt48_131k_qwen3_1p7b.json)):

| Arm (`16K` 4-Task Direct Production) | `dense_layers` | `niah_single` | `niah_multikey` | `qa_multidoc` | `cwe_agg` | **Macro All-4** | **Ret+QA** | Mean `k_eff` / Uniq Tok | Peak T4 VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exact_full_kv` *(Ceiling)* | All `28` | `100.0%` | `100.0%` | `75.0%` | `25.0%` | `75.0%` | `91.7%` | `16,124` | `5.10 GiB` |
| `quest_fp16_matched_k24` *(Prior T4, `chunk=128`)* | `[0, 1]` | `50.0%` | `0.0%` | `75.0%` | `30.0%` | `38.8%` | `41.7%` | `k=24` / `768` | `7.17 GiB` |
| `v0.5` `dense2_rebased_k16` *(Fixed `k=16`)* | `[0, 1]` | `100.0%` | `0.0%` | **`75.0%`** | `25.0%` | `50.0%` | `58.3%` | `k=16` / `735.5` | **`3.98 GiB`** |
| `v0.5.1` `autodense2_rebased_k16` *(Auto `[0,11]`)* | `[0, 11]` *(2.5s)* | `100.0%` | `0.0%` | `25.0%` | `30.0%` | `38.8%` | `41.7%` | `k=16` / `737.1` | `3.99 GiB` |
| `v0.5.1` `autodense2_rebased_adapt48` | `[0, 11]` *(2.5s)* | `100.0%` | `50.0%` | `50.0%` | `20.0%` | `55.0%` | `66.7%` | `34.6` / `1,492.1` | `4.16 GiB` |
| **`v0.5.1` `dense2_rebased_adapt48`** *(PR Adaptive-K)* | **`[0, 1]`** | **`100.0%`** | **`100.0% (2/2)`** | `25.0%` | `25.0%` | **`62.5%`** | **`75.0%`** | `34.5` / `1,505.3` | **`4.16 GiB`** |

- **Honest `v0.5.1` takeaways:**
  1. **PR Adaptive-K rescues `16K` multi-key retrieval (`0% → 100%`):** On `niah_multikey` (`8` keys / `7` distractors), `dense2_rebased_adapt48` widened to two-trial mean `k_mean = 36.85` (`PR = 26.74`; trial-1 snapshot `37.0 / 26.9`) and nailed **`100.0% (2/2 exact)`** (`'9817351.'`, `'9165627.'`) — lifting `16K` macro all-4 to **`62.5%`** (`75.0%` Ret+QA; `+12.5 / +16.7 pp` over fixed `k=16` at `4.16 GiB` VRAM; descriptive vs prior `chunk=128` `k=24` Quest which used `768` archived slots vs `~1,505` adaptive unfolded tokens), with a real trade-off on `qa_multidoc` (`75% → 25%` under `dense2`, vs `50%` under `autodense2`).
  2. **Honest `[0, 1]` vs auto `[0, 11]` comparison:** `discover_living_bands` automatically selected `[0, 11]` (Layer 0 + mid-depth induction hub L11) in `2.54 s`, proving non-contiguous `dense_layers` works seamlessly, while earliest `[0, 1]` outperformed `[0, 11]` overall at matched 2-layer VRAM (`50.0%` vs `38.8%` at `k=16`; `62.5%` vs `55.0%` at `adapt48`; plausible hypothesis: protecting Layer `1` preserves early subword spelling before deeper routing) — keeping `dense_first_layers=2` as the recommended default.
  3. **Honest `131K (4.0× native)` result for `dense2_rebased_adapt48`:** At `131,072` (`4,089` blocks, where `exact_full_kv` crashed `[OOM]`), trial-mean `PR` reached `28.20` (`k_mean = 37.55`; trial-1 snapshot `28.12 / 37.3`, `1,790.8` unique tokens = `73.2×` sparsity, `9.02 GiB` peak VRAM = `+5 MiB` vs fixed `k=16`, `486.7 ms` question-TTFT, `5.04 t/s` decode, occupied cold payload `3,010.85 MiB` / allocated arena capacity `~3,016 MiB`) and improved trial-0 prefix digits from `3/7` (`'258.'`) to `4/7` (`'2588112.'`), but **still scored `0/2` exact** (trial 1 `'15,000.'`) and increased streaming prefill (`1,172.7 s` on T4). Leading hypotheses for the `4.0×` drop — slow-plane RoPE sign inversion in un-rebased dense layers `[0, 1]`, `4,089`-block radar crowding, and per-head virtual-position jitter — require oracle-inclusion and precision ablations to isolate.

#### `v0.6` Follow-Up: Prefill Speedups, `131K (4.0×)` Causal Oracle Autopsy & Pure-Geometry Unit-Sphere Routing

To resolve both the streaming prefill bottleneck and the `131K (4.0×)` precision drop without any neural training or weight edits, `v0.6` adds: (1) lazy 0D-tensor telemetry, CPU-resident `window_positions`, `O(k)` zero-sort halo deduplication for sorted rebased blocks (verified live on CUDA Triton with adaptive `False` holes: `out_max_diff = 1.97e-05`, `lse_max_diff = 4.29e-06`; [`triton_v06_parity_t4.json`](results/triton_v06_parity_t4.json)), pre-allocated capacity-grown dense KV slabs + mask-free `enable_gqa` SDPA, opt-in `keep_inactive_radars=False`, and `cache.bulk_prefill()` / `prefill_k_unfold` with automatic query-tail preservation; and (2) pure-geometry routing/calibration upgrades — scale-free `adaptive_k_calibrate="std"`, causal Rank-1 bath centering (`radar_center_bath="schur_proj" | "unit_centered"`), layer-synchronized virtual page charts (`rebase_sync_heads`), decode-step chart locking (`decode_lock_chart`), $C^1$ `slow_clamp_rope_cos_sin`, and lossless `dense_rope_mode="rebased_fp16"`. Evaluated from locked commit `89731f4` on the exact same `Tesla T4 (15 GiB)` & `Qwen/Qwen3-1.7B-Base` FP16 (`emozilla/pg19` validation `SHA-256: b925f5f8b3b7c782...`, `seed=2027`, `chunk=256`, `n=2/task`; receipts: [`diag_v06_16k_4task_qwen3_1p7b_t4.json`](results/diag_v06_16k_4task_qwen3_1p7b_t4.json), [`diag_v06_131k_oracle_qwen3_1p7b_t4.json`](results/diag_v06_131k_oracle_qwen3_1p7b_t4.json), [`diag_v06_131k_pure_geom_qwen3_1p7b_t4.json`](results/diag_v06_131k_pure_geom_qwen3_1p7b_t4.json), [`diag_v06_131k_ablation_none_qwen3_1p7b_t4.json`](results/diag_v06_131k_ablation_none_qwen3_1p7b_t4.json)):

| `131,072 (4.0× Native)` Arm (`niah_single`, `n=2`, `3-bit` Cold) | Oracle? | `t0` (`'2588046'`) | `t1` (`'5137431'`) | **Exact** | Mean Prefill (`tok/s`) | Question TTFT / Decode | Peak T4 VRAM |
|---|:---:|:---:|:---:|---:|---:|---:|---:|
| `v0.5.1` `dense2_rebased_adapt48` *(Prior T4, `c78fc9ec`)* | No | `'2588112.'` | `'15,000.'` | `0/2` | `1,172.7 s` (`111.8`) | `486.7 ms` / `5.04 t/s` | `9,232 MiB` |
| `v0.6` `1_raw_dense2_k16_fastpre0` *(Baseline + Fast Prefill)* | No | `'25.'` | `'5137.'` | `0/2` | `437.5 s` (`299.6`, `2.68×`) | `433.1 ms` / `7.27 t/s` | `12,293 MiB`* |
| **`v0.6` `2_oracle_3bit_raw_dense2`** *(Forced-Inclusion Control)* | **Yes** | **`'2588046.'`** | **`'5137431.'`** | **`2/2 (100%)`** | `438.9 s` (`298.6`) | `412.2 ms` / `7.10 t/s` | `12,289 MiB`* |
| `v0.6` `4d_raw_dense2_depth_none_sync_lock_adapt48` | No | `'100.'` | `'100.'` | `0/2` | `447.3 s` (`293.0`) | `541.1 ms` / `6.88 t/s` | `8,872 MiB` |
| `v0.6` `4c_raw_dense2_cent_none_sync_lock_adapt48` | No | `'10.'` | `'513742.'` | `0/2` | `429.9 s` (`304.9`) | `540.9 ms` / `7.31 t/s` | `8,744 MiB` |
| `v0.6` `4a_raw_dense2_cent_schur_sync_lock_adapt48` | No | `'22.'` | `'5137.'` | `0/2` | `427.1 s` (`306.9`) | `1,751.6 ms` / `6.79 t/s` | `8,744 MiB` |
| **`v0.6` `4b_raw_dense2_cent_unitcent_sync_lock_adapt48`** | **No** | **`'2588046.'`** | `'513743.'` *(6/7)* | **`1/2 (50%)`** | **`424.2 s` (`309.0`, `2.76×`)** | `602.0 ms` / `6.38 t/s` | **`8,744 MiB`** |
| `v0.6` `5_rebased_fp16_cent_unitcent_sync_lock_adapt48` *(0 dense)* | No | `'258.\n\n[Footnote 79: The'` | `'513742.\n\nQuestion: What is the'` | `0/2` | **`413.3 s` (`317.2`, `2.84×`)** | `672.4 ms` / `7.62 t/s` | **`8,651 MiB`** |

*Notes: (a) In the oracle receipt (`diag_v06_131k_oracle`), a cyclic diagnostic hook reference held the previous trial's cache across trials (`1_raw_dense2_k16_fastpre0` `t0` was `8,881 MiB`, `t1+` rose to `12,285–12,293 MiB` and triggered OOM on `3_oracle_3bit_slow_clamp_dense2` `t1` after `t0` passed `'2588046.'` `1/1`); clearing the cycle outside `_run_prefill_and_eval` in `pure_geom` and `ablation_none` kept peak VRAM flat at `8,651–8,872 MiB` (fixed in `gates/diag_beyond_native_131k.py`). (b) In those archived `89731f4` diagnostic receipts, `rank_summary` froze on the first subchunk of a boundary-split question prompt (token 4 before the archive boundary rather than the final question token; also fixed in `gates/diag_beyond_native_131k.py` while preserving the original receipts unmodified).

- **Key `v0.6` scientific takeaways & honest trade-offs:**
  1. **Forced-inclusion control at `131K (4.0×)`:** `2_oracle_3bit_raw_dense2` achieved **`2/2 (100% exact)`** (`'2588046.'`, `'5137431.'`) when the target block was forced into every folded layer/head despite 3-bit KIVI cold storage, content-frame re-basing, and raw `L0–1` dense RoPE. On these tested `n=2` examples (both at target block `1022`), forced routing coverage was sufficient to restore exact recall, though interactions with quantization noise, virtual-chart layout, distractor selection, and varied needle depths remain open.
  2. **First non-oracle exact `131K (4.0×)` retrieval on a `15 GiB` T4 (`2.76×` faster prefill):** Centered unit-hypersphere normalization (`radar_center_bath="unit_centered"`, `normalize(c_b - μ)`) paired with `rebase_sync_heads` + `decode_lock_chart` + `std`-calibrated `adapt48` (`4b`, `adaptive_k_temp=0.5`) jumped from `0/2` (`'10.'`, `'513742.'` under `none`; `'22.'`, `'5137.'` under `schur_proj`; `'100.'`, `'100.'` under `depth_adaptive_ir`) to **`1/2` exact (`'2588046.'` 7/7 + `'513743.'` 6/7 = `13/14` digits)** at **`424.2 s` (`2.76×` faster than `v0.5.1`'s `1,172.7 s`, descriptive across corpus `c78fc9ec → b925f5f8`)** and **`8,744 MiB` (`8.54 GiB`)** peak VRAM (where `exact_full_kv` crashed `[OOM]`). Full `2/2` non-oracle reliability at `4×` remains open (likely addressable by finer sub-block radar centroids to mitigate `32`-token dilution).
  3. **`16K` `std`-calibration win & honest `prefill_k_unfold=0` trade-off (`diag_v06_16k_4task`):** Switching `adapt48` to scale-free `adaptive_k_calibrate="std"` with `adaptive_k_prefill=False` cut `16K` full-unfold prefill from `127.0 s → 85.8 s` (`1.48×` faster, `4,048 MiB` VRAM), calibrated dynamic budget cleanly to `k ≈ 20.6–22.7` across all 4 tasks (`20.59` CWE, `22.11–22.65` Ret+QA), and **recovered `qa_multidoc` from `25% → 100% (2/2 exact)`** (`niah_single=100%`, `cwe=25%`, `macro4=56.2%`, `Ret+QA=66.7%`; bonus `std05 + decode_lock_chart` held `qa_multidoc=100%` and lifted `niah_multikey t0` to `6/7` digits `'9817356.'`, though exact `niah_multikey` stayed `0/2` at `k ≈ 22–27` vs `100%` when raw `adapt48` expanded to `k ≈ 37`). Opt-in `prefill_k_unfold=0` further accelerated `16K` prefill to **`46.9–50.7 s` (`2.50–2.71×` faster than `v0.5.1`)** while keeping `niah_single=100%` (and lifting `cwe` to `35%` under `unit_centered + sync`), **but degraded `qa_multidoc` (`100% → 25%` / `0%`)** because ingesting multi-document histories without cross-document cold attention blurs sibling document representations — so `prefill_k_unfold=0` remains strictly opt-in for single-needle / bulk-ingestion workloads.

#### `v0.7` Follow-Up: Sub-Block Radar (`radar_subblocks=4`), Un-Chopped Fast Bulk Prefill (`3.6–3.9×` Faster), Varied-Depth `131K` (`100%`), `196K (6×)` Frontier & Larger `Qwen3-4B-Base`

To eliminate both the `32`-token centroid dilution and the `8×` subchunk chopping overhead during bulk ingestion — without changing a single weight — `v0.7` introduces: (1) **vectorized batch KIVI archiving** (`PackedKIVIArena.append_blocks_batch`, `0` byte diff vs sequential on CUDA 3-bit); (2) **un-chopped `fast_bulk_k0` prefill** with exact block-sliding causal eviction masks and eviction-adjusted stationary-sink RoPE (`chunk=4` vs `chunk=256` on CUDA: `hist_max_diff = 2.98e-07`, `query_max_diff = 2.73e-06`, `0` argmax flips; fused Triton 3-bit `rebase=True` parity: `out_max_diff = 4.24e-04`, `lse_max_diff = 1.14e-04`; [`v07_cuda_parity_t4.json`](results/v07_cuda_parity_t4.json)); and (3) **sub-block radar indexing** (`radar_subblocks=4`, storing `4 × 8`-token sub-centroids inside each `32`-token archived block over the same 3-bit KIVI cold archive). Evaluated from Astra-R2-certified commit `1d50fc0` on the exact same `Tesla T4 (15 GiB)` & `emozilla/pg19` corpus (`SHA-256: b925f5f8b3b7c782...`, `chunk=256`; receipts: [`bench_v07_qwen3_1p7b_t4.json`](results/bench_v07_qwen3_1p7b_t4.json), [`bench_v07_frontier_196k_262k_t4.json`](results/bench_v07_frontier_196k_262k_t4.json), [`bench_v07_qwen3_4b_131k_t4.json`](results/bench_v07_qwen3_4b_131k_t4.json)):

| Model & Regime (`Tesla T4 15 GiB`, `3-bit` Cold) | Arm (`1d50fc0`) | Exact Recall (`depths`) | Mean Prefill (`tok/s`) | Question TTFT / Decode | Peak T4 VRAM | Layer Routing Hits (`top16L` / `top48L`) |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3-1.7B-Base` `16K` 4-Task** (`n=2/task`) | `fastpre0 + sub4` (`k_pre=0`) | `42.5%` macro (`s1=100%, qa=50%`) | **`11.92 s` (`1,375`, `3.93×` vs `v0.6`)** | — | `4,156 MiB` | Un-chopped `k=0` bulk |
| **`Qwen3-1.7B-Base` `16K` 4-Task** (`n=2/task`) | **`lightpre4 + sub4`** (`k_pre=4`) | **`75.0%` macro / `91.7%` Ret+QA** (`s1=100, mk=100, qa=75, cwe=25`) | `93.55 s` (`175`) | — | `4,172 MiB` | Matches `exact_full_kv` ceiling (`fullunfold` `62.5%` / `94.8 s`) |
| **`Qwen3-1.7B-Base` `131K (4.0×)`** (`0.2/0.5/0.8`) | **`sub1 + unit_centered + sync`** (`dense2`) | **`3/3 (100%)`** (`6957721`, `3999104`, `1466445`) | **`116.7 s` (`1,124`, `3.64×` vs `v0.6`)** | `876 ms` / `8.14 t/s` | **`8,772 MiB`** | `hit [0.62, 0.77, 0.58]` (`top16L 15/18/12 of 26`) |
| **`Qwen3-1.7B-Base` `131K (4.0×)`** (`0.2/0.5/0.8`) | **`sub4 + unit_centered + sync`** (`dense2`) | **`3/3 (100%)`** (`6957721`, `3999104`, `1466445`) | `123.9 s` (`1,058`, `3.42×` vs `v0.6`) | `1,138 ms` / `7.60 t/s` | `9,614 MiB` | **`hit [0.65, 0.81, 0.73]`** (`top16L 14/21/19`, **`+15 pp` @ `80%`**) |
| **`Qwen3-1.7B-Base` `131K (4.0×)`** (`0.2/0.5/0.8`) | `sub4 + none + sync` (`dense2`) | **`3/3 (100%)`** | `124.0 s` (`1,057`) | **`740 ms` / `8.19 t/s`** | `9,614 MiB` | `hit [0.73, 0.77, 0.58]` (`top16L 19/20/14 of 26`) |
| **`Qwen3-1.7B-Base` `131K (4.0×)`** (`0.2/0.5/0.8`) | `sub4 + unit_centered + nosync` (`dense2`) | **`3/3 (100%)`** | `124.3 s` (`1,054`) | `1,226 ms` / `7.34 t/s` | `9,614 MiB` | `hit [0.45, 0.54, 0.43]` (`top16L 22/25/21`, `top48L 24/26/23`) |
| **`Qwen3-1.7B-Base` `196K (6.0×)`** (`0.25/0.75`) | `sub1 + dense2_raw` *(Raw `L0–1`)* | `0/2` (`'1901.1902.19'`, `'\n\n...'`) | `204.2 s` (`963`) | `905 ms` / — | `11,469 MiB` | `top16L 0/26, 0/26` (raw `L0–1` RoPE cliff; OOM @ `262K`) |
| **`Qwen3-1.7B-Base` `196K (6.0×)`** (`0.25/0.75`) | **`sub4 + dense0_rebased_all28`** *(0 dense)* | `0/2` (`'150.'`, **`'385128.'` [6/7]**) | **`144.0 s` (`1,365`, flat `O(1)`)** | `2,679 ms` / `6.66 t/s` | **`10,094 MiB`** | **`top16L 7/28, 14/28`** (`top48L 8/28, 15/28`; `rebased_fp16` identical `'385128.'` @ `143.1 s`) |
| **`Qwen3-4B-Base` `131K (4.0×)`** (`0.2/0.5/0.8`) | **`sub1 + dense2_raw` (CPU cold)** | **`3/3 (100%)`** (`6957721`, `3999104`, `1466445`) | `210.6 s` (`622`) | `13.7 s` / `1.79 t/s` | **`11,223 MiB`** | `hit [0.68, 0.76, 0.71]` (`top16L 23/25/23 of 34`) |
| **`Qwen3-4B-Base` `131K (4.0×)`** (`0.2/0.5/0.8`) | **`sub4 + dense2_raw` (CPU cold)** | **`3/3 (100%)`** (`6957721`, `3999104`, `1466445`) | `219.2 s` (`598`) | `13.9 s` / `1.82 t/s` | `12,311 MiB` | `hit [0.59, 0.79, 0.68]` (`top48L 21/29/24 of 34`) |
| **`Qwen3-4B-Base` `131K (4.0×)`** (`0.2/0.5/0.8`) | `sub4 + dense0` *(0 dense, CPU cold)* | **`2/3`** (`'6957213.'` [5/7], `3999104`, `1466445`) | **`163.5 s` (`802`)** | `15.8 s` / `1.81 t/s` | **`10,428 MiB`** | `hit [0.58, 0.69, 0.67]` (`top16L 20/24/24 of 36`; only `+2.4 GiB` over `8.0 GiB` weights) |

- **Key `v0.7` takeaways & honest limits:**
  1. **`3.6–3.9×` wall-clock prefill speedup on identical T4 silicon + flat `O(1)` throughput to `196K`:** Un-chopped `fast_bulk_k0` + vectorized `append_blocks_batch` accelerated `16K` bulk prefill from `46.9 s → 11.92 s` (`1,375 tok/s`, `3.93×` vs `v0.6`), accelerated `131K` from `424.2 s → 116.7 s` (`1,124 tok/s`, `3.64×` vs `v0.6` and `10.0×` vs `v0.5.1`), and held flat constant throughput all the way from `16K` (`1,375 tok/s`) to **`196K (6.0×)` (`1,365–1,374 tok/s`)** when `dense_first_layers=0` or `rebased_fp16` removes the quadratic `L0–1` layers.
  2. **`100%` varied-depth `131K (4.0×)` recall on BOTH `Qwen3-1.7B-Base` (`12/12` across 4 arms) AND `Qwen3-4B-Base` (`6/6` across both `dense2` arms, plus `2/3` with `0` dense layers at `10.18 GiB` VRAM):** On a `15 GiB` Tesla T4 where `Qwen3-4B-Base` raw FP16 KV at `131K` alone would require `~18 GiB` (`26+ GiB` total), CPU-offloaded 3-bit KIVI + GPU radar fits in `10.2–12.0 GiB` VRAM and recovers all three depths (`20%`, `50%`, `80%`) verbatim. `radar_subblocks=4` boosted deep `80%` layer-head hit rate on `1.7B` by `+15 pp` (`0.58 → 0.73`, `top16L 12/26 → 19/26`) and lifted `16K` `lightpre4` to `75.0%` macro / `91.7%` Ret+QA (`s1=100%, mk=100%, qa=75%`, matching `exact_full_kv`).
  3. **Honest `196K (6.0×)` & latency boundaries:** (a) At `196,608`, `dense_rope_mode="raw"` (and `slow_clamp`) on `L0–1` collapsed (`top16L = 0/26`, gibberish output, OOM at `262K`), whereas removing raw RoPE (`dense0_rebased_all28` or `rebased_fp16`) restored `top16L = 14/28` and `6/7` digits (`'385128.'` for `'3851285'`) at `0.75` depth, while `0.25` depth still fell short (`top16L = 7/28`, `0/2` strict exact — marking the `6×` pure-geometry frontier where `24,576` sub-centroids compete); (b) `prefill_k_unfold=4` matched full-KV `16K` accuracy (`91.7%` Ret+QA) but did not speed up prefill (`93.6 s` vs `94.8 s` full unfold) because it still dispatches cold unfold every chunk; (c) CPU cold offload (`Qwen3-4B`) trades decode/TTFT latency (`13.7–15.8 s` TTFT, `1.8 t/s` decode) to fit `4B` at `131K` inside `15 GiB` VRAM.

#### `v0.8` Follow-Up: Un-Chopped Light-Prefill (`3.62×` Faster), Z-Score + Centered Sub-Block IVF (`100%` @ `262K [8.0×]`) & Unified Full-Stack Compression (`1.7B` & `4B`)

Directly addressing the three `v0.7` frontiers above without any neural training or backprop, `v0.8` adds: (1) **un-chopped `fast_bulk_unfold` (`prefill_k_unfold > 0` inside `bulk_prefill()`)** via pre-archiving + exact per-query causal block eligibility `max_blocks_per_q` (verified on CUDA `chunk=32 vs 256`: FP32 `cold_bits=16` `q_max <= 5.36e-07`, `cold_bits=3` `q_max <= 8.61e-06`, FP16 Triton vs PyTorch fallback `0.000e+00`, `0` argmax flips; [`v08_cuda_parity_t4.json`](results/v08_cuda_parity_t4.json)); (2) **dimensionless per-KV-head `z`-score fusion (`rebase_sync_mode="zscore"`)** preventing loud non-retrieval heads from drowning out quiet induction heads; (3) **bath-centered sub-block `SphericalIVFIndex`** (`center_bath=True`, `subblocks_per_block=4`, bit-exact streaming/reload parity); and (4) a **unified full-stack benchmark** composing Track 2 (Lohe Anatomy → physical GQA KV compaction → `SplitUV 0.25` Q/K factoring → disjoint WikiText-2 train full-rank `8,192`-tok zero-backprop `Tuning Fork` vs underdetermined `768`-tok negative control) with Track 1 (`v0.8` FoldKV + `LivingCache` SHA-256 `0.0`-drift round-trip) on the exact same `Tesla T4 (15 GiB)` & `emozilla/pg19` validation corpus (`SHA-256: b925f5f8b3b7c782...`, Astra-R2-certified commit `95c923a`; receipts: [`bench_v08_path_b_qwen3_1p7b_t4.json`](results/bench_v08_path_b_qwen3_1p7b_t4.json), [`bench_v08_path_a_qwen3_1p7b_t4.json`](results/bench_v08_path_a_qwen3_1p7b_t4.json), [`bench_v08_path_a_qwen3_4b_t4.json`](results/bench_v08_path_a_qwen3_4b_t4.json)):

| Track & Regime (`Tesla T4 15 GiB`, locked `95c923a`) | Arm | Quality / Exact Recall | Prefill (`tok/s`) | Peak VRAM / Memory | Key Finding |
|---|---|---|---:|---:|---|
| **Path B · `16K` 4-Task** (`Qwen3-1.7B`, `seed=2027`) | **`unchopped lightpre4 stride1`** | **`75.0%` macro / `91.7%` Ret+QA** (`s1=100, mk=100, qa=75, cwe=25`) | **`25.82 s` (`634`)** | `4,150 MiB` | **`3.62×` faster** than `v0.7` (`93.55 s`) at identical full-KV ceiling (`stride=4`: `15.78 s`, breaks `mk` → `0%`) |
| **Path B · `196K (6.0×)`** (`Qwen3-1.7B`, `dense0`, `0.25/0.75`) | **`zscore_ivf64p12`** *(`12/64` clusters)* | **`1/2`** (`'6036557.'` exact; `'385127.'` 5/7) | `149.9–155.9 s` (`1,261–1,312`) | `10,458 MiB` | `zscore` ~`2×` higher head hit (`0.50/0.54` vs `0.18/0.35` `nosync`); centered IVF beats flat (`0.50` vs `0.46`) |
| **Path B · `262K (8.0×)`** (`Qwen3-1.7B`, `dense0`, `0.25/0.75`) | **`zscore_ivf64p12`** *(`seed=2036`)* | **`2/2 (100% exact)`** (`'1936266.'`, `'7920450.'`) | **`196.3–198.3 s` (`1,322–1,335`)** | **`12,756 MiB`** | **Flat `O(1)` throughput (`1,335` vs `1,375 t/s` @ `16K`)**, `hit=0.57/0.50`, `0` dense layers inside `15 GiB` T4 |
| **Path A · Unified Full-Stack** (`Qwen3-1.7B`, `-3.20%` params, `-3.57%` KV, `25.05%` `SplitUV`) | `Pristine` → `Unhealed` → `Tiny 768` → **`Full-Rank 8K`** | PG-19 PPL `29.68 → 33.62 → 35.68 (worse) →` **`32.46`**; ARC `71% → 68% → 62% →` **`67%`**; `131K` **`3/3 (100%)`** | `136.2 s` (`963`) @ `131K` | **`9,360 MiB`** (`-233 MiB` vs pristine) | `LivingCache` `0.0` drift (`23` blks); honest trade-off: `16K` multi-hop drops (`75%→50%` macro, `s1=100%`) |
| **Path A · Unified Full-Stack** (`Qwen3-4B`, `-3.65%` params, `-3.47%` KV, `25.03%` `SplitUV`, CPU cold) | `Pristine` → `Unhealed` → `Tiny 768` → **`Full-Rank 8K`** | PG-19 PPL `25.79 → 30.52 → 30.54 (worse) →` **`29.85`**; **ARC `72% → 73% → 72% → 72% (0.0 pp loss)`**; `131K` **`3/3 (100%)`** | `242.9 s` (`540`) @ `131K` | **`12,054 MiB`** (`-315 MiB` vs pristine) | **`LivingCache` `0.0` drift** (`94.7 MiB`); `131K` `top16L` `25/34, 29/34, 19/34` matches/beats pristine (`24/27/23`) |

- **Key `v0.8` takeaways & honest limits:**
  1. **First `100% (2/2)` non-oracle `262,144 (8.0× native)` exact recall inside a `15 GiB` Tesla T4 with flat `O(1)` throughput (`1,322–1,335 tok/s`):** Combining `dense_first_layers=0`, `rebase_sync_mode="zscore"`, `radar_subblocks=4`, and bath-centered `SphericalIVFIndex` (`12/64` clusters) solved `2/2` buried 7-digit passkeys at `25%` and `75%` depths (`12.46 GiB` VRAM), while `196K d=0.75` still showed an honest `5/7`-digit near-miss (`'385127.'` for `'3851285'`, `1/2` exact across all three `196K` arms).
  2. **`3.62×` faster full-accuracy `16K` light-prefill + causal `stride=4` lesson:** Eliminating subchunk chopping cut `16K` `lightpre4` prefill from `93.55 s → 25.82 s` (`634 tok/s`) with zero loss (`75.0%` macro / `91.7%` Ret+QA), while striding (`stride=4`, `15.78 s`) kept `niah_single=100%` but broke `niah_multikey` (`100% → 0%`), proving continuous per-window unfolding is required for multi-key linking.
  3. **Unified full-stack zero-backprop compression scales cleanly to `4B`:** Both `1.7B` and `4B` causally proved that tiny underdetermined `768`-tok `Tuning Fork` (`N << d_in`) overfits and worsens held-out PG-19 PPL (`+2.06` PPL / `-6 pp` ARC on `1.7B`), whereas disjoint WikiText-2 full-rank `8,192`-tok `o_proj` healing improves PPL over unhealed (`-1.15` on `1.7B`, `-0.66` on `4B`), preserves `3/3 (100%)` `131K` exact recall at `-233 to -315 MiB` lower peak VRAM, and passes `LivingCache` SHA-256 round-trip with `0.0` drift. Honest scaling boundary: compact `1.7B` (`8` KV heads/layer) lost `16K` multi-hop margin (`75% → 50%` macro) under middle-layer KV compaction, whereas `4B` absorbed `-3.65%` params (`146.8M` removed) + `10` compacted KV layers + `25%` `SplitUV` with **`0.0 pp` ARC-Easy drop (`72%`)** and **`25–29/34` `131K` top-16 layer hits**.

#### `v0.9` Whole-System Unified Evaluation: Zero-Backprop Weight Quantization (`CLR TQ4`) + Structural Compaction + Matched-Byte Healing + Cold KV Codec A/B (`1.7B` & `4B`)

To evaluate the **entire system end-to-end** (weight quantization + physical GQA compaction + `SplitUV 0.25` + zero-backprop closed-form `Tuning Fork` honestly re-quantized at identical precision + `FoldKVCache` + `LivingCache`), `v0.9` adds GPU-accelerated zero-backprop weight quantization (`coherence_llm/optimize/tq_quant.py`: fair external control `quantize_model_stock_uniform_w4` vs. Randomized Walsh-Hadamard + optimal $N(0,1)$ Lloyd-Max `quantize_model_clr_tq`) and an experimental rotated cold KV codec (`cold_codec="hadamard_lm"`, `cold_bits=2/3`), audited pre-run by Astra R2 (`0 P0 / 0 P1`, locked commit `16be1a3`) with exact `0 B` parity between `1_stock_w4_baseline` and `2a_clr_tq4_matched` and exact `0 B` parity between unhealed Arm `3` and healed Arm `4`. Live CUDA parity (`results/v09_cuda_parity_t4.json`) confirmed WHT involution `4.77e-7`, `0.0` single-vs-batch/arena drift, `0.0` GPU-vs-CPU `TQ4` drift, and `0.0` CUDA `LivingCache` drift. Evaluated on `Tesla T4 (15 GiB)` with strictly disjoint WikiText-2 train (`8,192` tok cal), PG-19 val (`SHA-256: b15c97fa...`, `4K` PPL + `16K` + `131K [4.0×]` `[0.20, 0.50, 0.80]`), `ARC-Easy` (`n=100`), and `BoolQ` (`n=100`; receipts: [`bench_v09_unified_qwen3_1p7b_t4.json`](results/bench_v09_unified_qwen3_1p7b_t4.json) & [`bench_v09_unified_qwen3_4b_t4.json`](results/bench_v09_unified_qwen3_4b_t4.json)):

| Arm (`Qwen/Qwen3-4B-Base` FP16 `7,672 MiB`, `Tesla T4`, `16be1a3`) | Packed Weights (`Lin` / `Tot`) | Ratio (`Tot` / `Lin`) | PG-19 PPL | ARC-Easy | BoolQ | `131K (4.0×)` NIAH (`Cold Occ`) | `LivingCache` Drift |
|---|---:|---:|---:|---:|---:|---|---:|
| `0_pristine_fp16` + **`v0.8` 3-bit KIVI** | `7,672.3 MiB` (FP16) | `1.00×` / `1.00×` | `25.79` | `72.0%` | `78.0%` | **`3/3 (100%)`** (`3,937 MiB`, `12.08 GiB` VRAM) | — |
| `0_pristine_fp16` + `v0.9` 2/3b `hadamard_lm` *(A/B)* | `7,672.3 MiB` (FP16) | `1.00×` / `1.00×` | `25.79` | `72.0%` | `78.0%` | **`0/3 (0%)`** *(falsified; `2,639 MiB` cold)* | — |
| `1_stock_w4_baseline` *(External Uniform W4/G128)* | `1,786.6` / `2,528.9 MiB` | `3.03×` / `3.88×` | `29.08` | `69.0%` | `76.0%` | — | — |
| **`2a_clr_tq4_matched`** *(Exact `0 B` delta, `4.125 b/w`)* | `1,786.6` / **`2,528.9 MiB`** | **`3.03×` / `3.88×`** | **`28.09`** (`-0.99`) | **`71.0%`** (`+2 pp`) | **`78.0%`** (`+2 pp`) | — | — |
| **`2b_clr_tq4_role`** *(Lohe Role: 4b/3b/6b/8b)* | `2,249.8` / `2,992.0 MiB` | `2.56×` / `3.08×` | **`27.15`** | **`71.0%`** | **`80.0%`** | — | — |
| `3_unified_stack_unhealed` *(`-3.65%` GQA+`SplitUV`+Role)* | `2,214.5` / `2,956.8 MiB` | `2.60×` / `3.00×` | `32.56` | `74.0%` | `75.0%` | — | — |
| **`4_unified_healed_kivi3`** *(Exact `0 B` heal + KIVI-3)* | `2,214.5` / **`2,956.8 MiB`** | **`2.60×` / `3.00×`** | **`31.93`** (`-0.63`) | **`74.0%`** (`+2 pp` FP16) | **`77.0%`** (`+2 pp`) | **`3/3 (100%)`** (`3,793 MiB`, `11.73 GiB`, `2.16 t/s`) | **`0.0`** (`94.7 MiB`) |
| `5_unified_healed_hadamard2` *(Arm 4 + 2/3b `hadamard_lm`)* | `2,214.5` / `2,956.8 MiB` | `2.60×` / `3.00×` | `31.93` | `74.0%` | `77.0%` | **`0/3 (0%)`** *(falsified; `2,547 MiB` cold)* | `0.0` (`87.3 MiB`) |

- **Key `v0.9` whole-system findings & radical-honesty negatives:**
  1. **Zero-extra-byte `CLR TQ4` beats Stock Uniform `W4/G128` across every metric on `Qwen3-4B-Base` (with honest scale dependence on `1.7B`):** At exact `0 B` delta (`4.125 b/w`, `1,873,428,480 B` linear, `3.03×` total / `3.88×` linear), `2a_clr_tq4_matched` beat `1_stock_w4_baseline` on PG-19 PPL (`28.09` vs `29.08`, cutting PPL damage `30.1%`), ARC-Easy (`71.0%` vs `69.0%`), and BoolQ (`78.0%` vs `76.0%`, matching pristine FP16!). On narrower `Qwen3-1.7B-Base`, flat `2a` beat Stock W4 on PPL (`39.45` vs `39.80`) but lost on ARC/BoolQ (`59%/61%` vs `64%/75%`), while Lohe tensor-role protection (`2b_clr_tq4_role`) rescued `1.7B` sharply (`PPL 39.80 → 32.34`, `ARC 64% → 70%`) and lifted `4B` to `PPL 27.15 / ARC 71% / BoolQ 80%`.
  2. **Zero-backprop `Tuning Fork` survives 6-bit RHT re-quantization intact at exact `0 B` delta (`Arm 3 → Arm 4`):** On `1.7B`, `o_proj` error fell `0.4169 → 0.2143` (pre-rq) → `0.2162` (post-rq, `99.1%` retained), recovering PPL `37.78 → 34.98`, ARC `55% → 60%`, BoolQ `52% → 71%` (`+19 pp` back to FP16!), and **`131K` `3/3 (100%)`** at `-247 MiB` VRAM (honest `1.7B` trade-off: `16K` 4-task macro fell `75.0% → 38.8%` under stacked compaction + quantization). On `4B`, `o_proj` error fell `0.3278 → 0.1636 → 0.1660` (`98.5%` retained), delivering **`2.60×` whole-model weight compression (`7.49 → 2.89 GiB`) + `4.86×` cold KV compression (`~18 → 3.70 GiB`) = `~3.77×` combined `131K` system footprint (`~6.77` vs `~25.5 GiB` FP16)** with **`3/3 (100%)` `131K` recall, `74%` ARC-Easy, `77%` BoolQ, faster `131K` decode (`2.16` vs `2.04 t/s`), and `0.0`-drift `LivingCache`**.
  3. **Honest falsification of cross-token 2/3-bit `hadamard_lm` (`RHT_T`) cold KV on real long-context novels:** Despite beating 3-bit KIVI on synthetic Gaussian L2 error and cutting cold bytes `~1.48×`, rotating `K` across all `32` tokens before coarse 2-bit quantization smears sparse 7-digit passkeys with neighboring prose tokens — dropping `131K` recall from **`6/6 (100%)` (`kivi3`) to `1/6 (16.7%)` (`hadamard_lm`) on pristine FP16** and **`6/6 (100%) → 0/6 (0%)` on unified healed weights** (plus `16K` `38.8% → 2.5%` on `1.7B`). **`cold_codec="kivi", cold_bits=3` + fused Triton CUDA remains the sole recommended production cold KV codec** (`hadamard_lm` stays opt-in/experimental only).

#### `v1.0` Real Bit-Packed Runtime (Zero FP16 Weight Residency + Fused Triton Kernels + Local CLI Server — `4B` & `8B` `100%` GPU-Resident `131K` on `15 GiB` T4)

Converting `v0.9`'s audited fake-quant compression into a **real bit-packed production runtime** (`coherence_llm/runtime/`), `v1.0` permanently bit-packs weights (`3/4/6`-bit sub-byte `uint8` or `8`-bit `int8` + FP16 block scales, zero rotation matrices) using exact online activation-side Walsh-Hadamard orthogonality $(Q(W D H)\, H D)\, x = Q(W D H)\,(H (D x))$ via a single L1-cached orthonormal Hadamard GEMM (`8–32 KiB`), pure-register Triton `W3/W4` Lloyd-Max & `W4/W6/W8` coalesced kernels (`triton_tq_gemv.py`: `27/27 PASS`, `fp32 <= 1.3e-6`, `W4/G128` up to **`2.08×` faster than FP16 cuBLAS** on large FFN `M=1` decode; [`v10_cuda_kernel_parity_t4.json`](results/v10_cuda_kernel_parity_t4.json)), streaming one-tensor-at-a-time checkpoint packing (`pack_hf_checkpoint_streaming`), zero-duplication `meta` + `assign=True` SHA-256 loading (`1.000×` CUDA peak during load), zero-copy dense-layer GQA slicing (`hooks.py`), and a stdlib OpenAI-compatible server (`coherence-llm pack` / `coherence-llm serve`). Verified live on `Tesla T4 (14.56 GiB VRAM, 12 GiB host RAM)` with `emozilla/pg19` val (`SHA-256: b925f5f8...`, `ARC-Easy n=100`, `BoolQ n=100`, `131K [4.0× native]` `[0.20, 0.50, 0.80]`, **zero `--offload-cold`**, locked commit `429f9f2`; receipts: [`bench_v10_packed_qwen3_4b_role_t4.json`](results/bench_v10_packed_qwen3_4b_role_t4.json) & [`bench_v10_packed_qwen3_8b_matched_t4.json`](results/bench_v10_packed_qwen3_8b_matched_t4.json)):

| Model & Preset (`Tesla T4 14.56 GiB`, `429f9f2`, **100% GPU-Resident `131K`**) | FP16 Weights → **Real CUDA Weight Alloc (`Peak Load`)** | Disk (`Ratio Tot / Lin`) | PG-19 PPL / ARC / BoolQ | Short Decode (`Backend`) | **`131K (4.0×)` NIAH** (`Peak VRAM` / `Mean TTFT` / `Decode`) | `LivingCache` Drift |
|---|---:|---:|---|---:|---|---:|
| **`Qwen/Qwen3-4B-Base`** (`FP16` Ref + Matched Fake-Quant Control) | `7,672.3 MiB` (`OOM` @ `131K` GPU) | `7,672 MiB` (`1.00×`) | Fake-Quant: `26.56` / `71.0%` / `79.0%` | `21.85 t/s` (`cuBLAS`) | `v0.9` CPU-offload: `3/3` (`12.08 GiB`, `13.5 s` TTFT, `2.16 t/s`) | — |
| **`Qwen/Qwen3-4B-Base` `v1.0` Packed (`role`, `5.30 b/w`)** | **`3,047.7 MiB` (`3,047.7 MiB`, `1.000×`)** | `3,039.6 MiB` (`2.52×` / `3.02×`) | **`26.56` / `72.0%` / `79.0%`** *(exact match)* | `10.84 t/s` (`['triton_gemv']`) | **`3/3 (100%)`** · **`9,986.7 MiB` (`9.75 GiB`)** · **`3.06 s`** (`1.60–1.64 s` warm, **`8.3×` faster**) · **`4.45 t/s`** (`2.06×`) | **`0.0`** (`97.9 MiB`) |
| **`Qwen/Qwen3-8B-Base` `v1.0` Packed (`matched`, `4.125 b/w`)** | **`5,790.1 MiB` (`5,790.1 MiB`, `1.000×`)** *(FP16 `15.26 GiB` OOMs T4!)* | `5,790.2 MiB` (`2.70×` / `3.88×`) | **`25.33` / `78.0%` / `79.0%`** | `9.48 t/s` (`['triton_gemv']`) | **`3/3 (100%)`** · **`12,738.6 MiB` (`12.44 GiB`)** · **`1.60 s` mean TTFT** (`1.52–1.74 s`) · **`4.43 t/s`** | **`0.0`** (`97.9 MiB`) |

- **Key `v1.0` breakthroughs & honest speed trade-offs:**
  1. **True zero-FP16-residency & `1.000×` load peak:** Direct `assign=True` onto `meta` skeletons loaded `Qwen3-4B` in **`3,047.7 MiB`** (`-4,625 MiB` real VRAM vs FP16) and `Qwen3-8B` — whose `15.26 GiB` FP16 weights alone cannot even fit on a `14.56 GiB` T4 — in **`5,790.1 MiB`** (stream-packed cleanly inside `12 GiB` host RAM), with **literally `0.0 MiB` extra load spike** on both models and **identical quality** to matched fake-quant (`PPL 26.5599 vs 26.5593`, `ARC 72% vs 71%`, `BoolQ 79% vs 79%`).
  2. **Both `4B` AND `8B` run `131K (4.0× native)` `100%` GPU-resident on a `14.56 GiB` T4 (zero CPU offload):** Eliminating the `2.0 GiB` dense-layer `repeat_interleave` copy (`hooks.py`) + real packed weights kept **both** `Qwen3-4B` (`9.75 GiB` vs `~25.5 GiB` FP16 = **`2.62×` real whole-system VRAM**) and `Qwen3-8B` (`12.44 GiB` vs `~33.3 GiB` FP16 = **`2.67×` real whole-system VRAM**) 100% inside a single T4 at **`6/6 (100%)` exact varied-depth `131K` recall**, **`1.52–1.74 s` warm question TTFT (`8.3×` faster than `v0.9` CPU-offload)**, **`4.43–4.45 t/s` `131K` decode (`2.06×` faster)**, and **`0.0`-drift `LivingCache`**.
  3. **Honest `v1.0` speed disclosures:** At short context (`32` tok), end-to-end Python+Triton decode (`10.84 t/s` on `4B`, `9.48 t/s` on `8B`) is still `~2×` slower than cuBLAS FP16 (`21.85 t/s` on `4B`) despite single-layer `W4/G128` uniform GEMV beating FP16 up to `2.08×`, because each `PackedTQLinear` launched separate Python-dispatched online Hadamard GEMM + Triton GEMV kernels and `W3/W6` unaligned sub-byte unpacks — directly addressed in `v1.1` below.

#### `v1.1` Native Compiled Fused Kernels (CUDA C++ Warp-Shuffle + Apple Metal MSL + C++17 CPU + `llama.cpp-fold` KIVI-3/IR-Radar Port)

Closing `v1.0`'s Python+Triton dispatch gap with **zero external runtime dependencies**, `v1.1` compiles single-launch fused Walsh-Hadamard + vectorized bit-packed `W3/W4/W6/W8` kernels across all three compute substrates (`coherence_llm/runtime/_native/packed_tq_cuda.cu` via `nvcc` + `ctypes`, `coherence_llm/runtime/metal_tq.py` via built-in `torch.mps.compile_shader`, and `coherence_llm/runtime/_native/packed_tq_cpu.cpp` via `clang++`/`g++ -O3 -pthread`), using an **exact odd-symmetric ALU select tree** for $N(0,1)$ Lloyd-Max centroids (eliminating Turing constant-cache & `SHFL` serialization), `128`-byte coalesced `uint32_t` loads, and fused bias addition (`cuda_native -> metal -> triton -> cpu_native -> pytorch_fallback`), while porting opt-in **3-bit KIVI group-64 cold retention (`~4.6×` smaller host RAM)**, **per-block `B=32` 4-bit Clean Pre-RoPE IR Block Radar (`>40×` smaller index RAM + Stage-2 exact within-block token pinpoint)**, and **global collision-free multi-fire RoPE position re-basing** into [`project-89/llama.cpp-fold`](https://github.com/project-89/llama.cpp-fold) (`be5e02ed4`; full Linux CMake build + `ctest -R test-fold`: `2/2 PASS`, ASan/UBSan clean). Independently audited pre-run by Claude Opus 5.6 R2 (`AUDIT_PASS_WITH_CAVEATS`, `0 P0 / 0 P1`, locked `962bd28`; receipts: [`v11_cuda_native_kernel_parity_t4.json`](results/v11_cuda_native_kernel_parity_t4.json), [`v11_metal_kernel_parity_m1max.json`](results/v11_metal_kernel_parity_m1max.json), [`bench_v11_native_qwen3_4b_role_t4.json`](results/bench_v11_native_qwen3_4b_role_t4.json), [`bench_v11_native_qwen3_8b_matched_t4.json`](results/bench_v11_native_qwen3_8b_matched_t4.json)):

| Platform & Benchmark (`962bd28`, `--require-native`, **Zero Fallback**) | `v1.0` Triton / Baseline | **`v1.1` Native Compiled** | Speedup / Parity | Memory & Quality / Recall |
|---|---:|---:|---|---|
| **Tesla T4 · Per-Layer `M=1` Kernels** (`27/27 PASS`, `fp32 <= 1.0e-6`) | `W3/W6`: `0.21–1.11 ms`; `W4 RHT`: `0.21–0.29 ms` | **`W3/W6`: `0.06–0.41 ms`; `W4 RHT`: `0.08–0.20 ms`** | **`2.55–3.46×` vs `v1.0` (`W3/W6`)**; **beats FP16 cuBLAS up to `1.45×` (`RHT`) / `1.75×` (`Unif`)** | `100%` exact byte match; `8/8` portable BF16 `sm_75` PASS |
| **Tesla T4 · `Qwen3-4B-Base` (`role`, `5.30 b/w`)** | `10.84 t/s` (`v1.0`); `17.80 t/s` (same-VM FP16) | **`17.09 t/s` short** (`['cuda_native_gemv']`) · **`5.48 t/s` @ `131K`** (`1.42–1.46 s` warm TTFT) | **`+57.7%` (`1.58×`) vs `v1.0`**, **`96.0%` of native FP16 speed**; `+23.1%` @ `131K` decode | **`3,071 MiB` (`2.50×` smaller vs `7,672 MiB` FP16)**; PPL `26.5581 vs 26.5586`, ARC `71%`, BoolQ `79%`, **`3/3 (100%)` `131K`**, `0.0` `LivingCache` |
| **Tesla T4 · `Qwen3-8B-Base` (`matched`, `4.125 b/w`)** | `9.48 t/s` (`v1.0`; FP16 `15.26 GiB` OOMs T4!) | **`12.79 t/s` short** (`13.60` peak) · **`4.82 t/s` @ `131K`** (`5.05–5.16 t/s` warm) | **`+34.9%` (`1.35×`, peak `1.43×`) vs `v1.0`**; `+14%` warm `131K` decode | **`5,792 MiB` (`1.000×` peak load)**; PPL `25.3331`, ARC `78%`, BoolQ `79%`, **`3/3 (100%)` `131K` in `12.47 GiB`**, `0.0` `LivingCache` |
| **Apple M1 Max · Native Metal MSL** (`27/27 PASS`, `fp32 <= 1.1e-6`) | Apple MPS FP16 `F.linear` (`0.249` / `0.426 ms`) | **`0.170 ms` (`2560×9728 W4-RHT`) · `0.364 ms` (`12288×4096`)** | **Up to `1.47×` (`RHT`) / `1.65×` (`Unif`) faster than Apple MPS FP16**; `M=256` `91%` of FP16 | `100%` exact byte match; `FP32`/`FP16`/`BF16` via built-in `torch.mps.compile_shader` |
| **CPU · C++17 Multi-Threaded Kernel** (`2560×9728 W4-RHT M=1`) | PyTorch tiled fallback (`96.76 ms`) | **`4.80 ms`** (`cpu_native_gemv`) | **`20.2×` faster than PyTorch fallback** (`max_diff = 8.34e-7`) | Zero full-weight materialization |

- **Honest `v1.1` trade-offs:** While `M=1` decode jumped `+58%` (`4B`, now `96.0%` of same-VM FP16) and `+35%` (`8B`), `v1.1`'s `cuda_native_tile` prefill unpack (`1`-byte unpack stores) ran `~2%` (`4B`: `523.5` vs `532.1 t/s`) to `~10%` (`8B`: `369.8` vs `413.6 t/s`) slower than `v1.0` Triton during `131K` bulk prefill — easily vectorized in future work. In `llama.cpp-fold`, the three opt-in `v1.1` flags (`LLAMA_FOLD_RETAIN_KIVI3=1`, `LLAMA_FOLD_IR_BLOCK_INDEX=1`, `LLAMA_FOLD_REBASE_POS=1`) are verified by unit/hazard `ctest` (`2/2 PASS`) and ASan/UBSan, while live `128K` GGUF A/B timings remain a follow-up benchmark.

#### `v1.2` Pure-Geometry Reasoning Amplification Directly Over `FoldKVCache` (`FoldReasoningEngine` — Phases B1 + B2 + B3)

Fusing our pure-geometry reasoning primitives directly onto `FoldKVCache`'s already-indexed Pre-RoPE IR sub-block radar & 3-bit KIVI cold archive (`coherence_llm/living/fold_reasoning.py`, zero full-document `DynamicCache` re-prefill, bit-exact zero cache mutation via `cache.read_only_probe()` and `cache.bypass()`, zero training, zero oracle spans, and zero text/regex routing), `v1.2` implements: (1) **Phase B1 Two-Stage Wavefront Relay** — a read-only `Q·K + K·K` Boltzmann/robust-MAD Pre-RoPE IR radar scan (`score_probe_blocks` + `score_probe_keys`) pulling Top-20 candidates into a bounded `O(1)` exact-token `Q2` induction mini-desk with `Q2` attention-peak focused bridge probing; (2) **Phase B2 Uncertainty-Driven Test-Time Compute** — skipping silent `Q3` deliberation on sharp single-basin locks (`M_coh >= 0.35`) and escalating multi-basin conflicts / adversarial negation into Mirror-Symmetric Silent `Q3` Deliberation (`deliberate_mirror_clean_desk`) while halting Wavefront Relay at terminal leaves; and (3) **Phase B3 Causal Coherence-Boundary Segmentation & Snapping** (`compute_coherence_boundaries` + `snap_block_to_coherence_boundaries`). Independently pre-run audited across 2 bounded rounds by Claude Opus 5.6 (`AUDIT_PASS_WITH_CAVEATS`, `0 P0 / 0 P1`, locked commit `3f9e36c`), and evaluated live on `NVIDIA Tesla T4 (14.56 GiB)` using `Qwen/Qwen2.5-3B-Instruct` across `5.3 MB` of real non-repeating public-domain novels (`SHA-256: e87b3c93...`) on 5 decoy-hardened tasks (3 parallel complete chains on `vt_multihop_4`, `qa_multihop_3`, `prose_seam_3hop`; 2 decoy logs on `niah_single`; 12 identical-entity contradictions on `adv_negation_12`) with matched `seam_halo=4, probe_seam=0` across all ablations (`0` multi-guess false positives verified across all `99` exact hits; receipts: [`bench_v12_fold_reasoning_qwen25_3b_16k_fp16_t4.json`](results/bench_v12_fold_reasoning_qwen25_3b_16k_fp16_t4.json), [`bench_v12_fold_reasoning_qwen25_3b_16k_packed_role_t4.json`](results/bench_v12_fold_reasoning_qwen25_3b_16k_packed_role_t4.json), [`bench_v12_fold_reasoning_qwen25_3b_65k_packed_role_t4.json`](results/bench_v12_fold_reasoning_qwen25_3b_65k_packed_role_t4.json)):

| Regime (`Qwen/Qwen2.5-3B-Instruct`, `Tesla T4`, locked `3f9e36c`) | `window_k0` / `yoked_rand` | `foldkv_single_pass` | `exact_full_kv` *(Peak VRAM)* | `fold_reasoning_b1_only` | `fold_reasoning_b1_b2` | **`fold_reasoning_unified`** *(Peak VRAM / Compaction)* | Exact Two-Sided McNemar |
|---|:---:|---:|---:|---:|---:|---:|---|
| **`16,384` · FP16 (`n=20`)** | `0%` / `0%` | `25.0%` (`5/20`) | `50.0%` (`10/20`, `6.73 GiB`) | `45.0%` (`9/20`) | `35.0%` (`7/20`) | **`60.0%` (`12/20`)** · `6.42 GiB` · `38–135×` | `uni` vs `sp`: **`8–1, p=0.0391`**; vs `full`: **`2–0`** |
| **`16,384` · `v1.1` Packed `role` (`n=20`)** | `0%` / `0%` | `20.0%` (`4/20`) | `45.0%` (`9/20`, `3.21 GiB`) | `50.0%` (`10/20`) | **`60.0%` (`12/20`, `2.82 GiB`)** | `45.0%` (`9/20`) · `2.90 GiB` · `41–214×` | `b1_b2` vs `sp`: **`10–2, p=0.0386`**; vs `full`: **`6–3`** |
| **`65,536 (2.0×)` · `v1.1` Packed `role` (`n=10`)** | `0%` / `0%` | **`0.0%` (`0/10`)** | `50.0%` (`5/10`, `5.21 GiB`) | **`30.0%` (`3/10`)** | `20.0%` (`2/10`) | `20.0%` (`2/10`) · **`3.47 GiB`** · **`164–295×`** | Rescues `65K` 4-hop `vt` (`b1/b1_b2`) & 3-hop `qa` (`uni`) |
| **Pooled All 3 Runs (`n=50` paired)** | **`0/50` / `0/50`** | **`9/50` (`18.0%`)** | `24/50` (`48.0%`) | `22/50` (`44.0%`) | `21/50` (`42.0%`) | **`23/50` (`46.0%`)** | **`uni` vs `sp`: `16–2, p=0.00131`** (`2.56×`); vs `full`: `6–7, p=1.0` |

- **Key `v1.2` breakthroughs & radically honest limits:**
  1. **Statistically significant `2.56×` reasoning lift over single-pass `FoldKVCache` & head-to-head wins over uncompressed `exact_full_kv` at `16K`:** Across all `50` paired problems (`0/50` leakage floor, `0/50` random control), `fold_reasoning_unified` beat `foldkv_single_pass` `16–2` (`46%` vs `18%`, `p = 0.00131`). At `16K` FP16, `fold_reasoning_unified` scored **`60.0%` (`12/20`) vs uncompressed `exact_full_kv` `50.0%` (`10/20`, `2–0` with zero losses)**, hitting `4/4` on `niah_single` with **`0%` deliberation overhead**, `4/4` on `adv_negation_12` vs `0/4` single-pass, and `2/4` on 3-parallel-chain `qa_multihop_3` (`135×` compaction, double full-KV). With `v1.1` bit-packed `role` weights at **`2.82 GiB` total GPU VRAM (`2.39×` less than FP16 full-KV's `6.73 GiB`)**, `fold_reasoning_b1_b2` scored **`60.0%` (`12/20`)**, including **`4/4 (100%)` on 3-parallel-chain 4-hop `vt_multihop_4` where uncompressed full-KV scored `0/4 (0%)`** and `4/4` on `adv_negation_12`.
  2. **Honest mixed B3 snapping ablation & `65K` scaling frontier (`v1.2`):** Unbundling B2 and B3 with identical `seam_halo=4` exposed a clean physical trade-off: B3 outward boundary snapping (`max_snap=12`) delivered a large gain on FP16 `16K` (`b1_b2` `35% → unified 60%`) and lifted `65K` `qa_multihop_3` (`0% → 50%`), **but degraded `vt_multihop_4` and `adv_negation_12` under 4/6-bit packed weights** because quantized IR troughs expanded short clauses into surrounding prose. At `65,536 (2.0× native)`, `v1.2` rescued `20%–30%` from single-pass collapse (`0/10`) but trailed `exact_full_kv` (`50%`) due to Stage-1 dilution across `2,048` blocks and CPU NumPy radar scoring latency.

#### `v1.3` GPU-Tensorized Radar, Zero-Copy Dense Probe, Stage-1.5 Cold-Token Refinement & Significance-Gated B3 (`16K → 131K [4.0× Native]`)

Closing all three `v1.2` frontiers on the exact same `NVIDIA Tesla T4 (14.56 GiB)`, `Qwen/Qwen2.5-3B-Instruct` model, and `5.3 MB` public-domain novel corpus (`SHA-256: e87b3c93...`), `v1.3` (independently audited across 2 bounded rounds by Claude Opus 5.6: R1 `f1140c6` caught an FP16 overflow in Layer-0 zero-copy dense probing → closed with FP32 accumulation & fail-fast finiteness guard in locked commit `ffbe768`, R2 `AUDIT_PASS_WITH_CAVEATS`, `0 P0 / 0 P1`, verified live `34/34` finite layers on CUDA FP16 and `0/111` suspect positive predictions) delivers:
- **CUDA-native vectorized Boltzmann radar (`_fold_probe_layer_energies_torch`) + batched K-only B3 snapping (`_snap_blocks_batch`) + zero-copy K-tiled FP32 dense probing (`_zero_copy_dense_ro_attention`):** **`16.6×` (`16K`), `23.4×` (`65K`), and `26.6×` (`131K`, `12.62` vs `335.7 ms`, `max_diff <= 9.90e-7`)** faster radar kernel scoring, cutting end-to-end `unified` query latency **`1.89×` (`11.2 → 5.9 s` @ `16K` FP16), `1.43×` (`11.0 → 7.7 s` @ `16K` Packed), and `2.78×` (`21.7 → 7.8 s` @ `65K` Packed)** while staying nearly flat at **`9.6 s` at `131K (8×` context length)**!
- **Stage-1.5 `O(1)` exact single-token Pre-RoPE IR refinement (`score_cold_blocks_tokens`) + order-statistics significance-gated B3 snapping (`snap_z_thresh=1.5, snap_min_drop=0.08`, peak-proximity guard):** Receipts: [`bench_v13_fold_reasoning_qwen25_3b_16k_fp16_t4.json`](results/bench_v13_fold_reasoning_qwen25_3b_16k_fp16_t4.json), [`bench_v13_fold_reasoning_qwen25_3b_16k_packed_role_t4.json`](results/bench_v13_fold_reasoning_qwen25_3b_16k_packed_role_t4.json), [`bench_v13_fold_reasoning_qwen25_3b_65k_packed_role_t4.json`](results/bench_v13_fold_reasoning_qwen25_3b_65k_packed_role_t4.json), [`bench_v13_fold_reasoning_qwen25_3b_131k_packed_role_t4.json`](results/bench_v13_fold_reasoning_qwen25_3b_131k_packed_role_t4.json):

| Regime (`Qwen/Qwen2.5-3B-Instruct`, `Tesla T4`, locked `ffbe768`) | `window_k0` / `yoked_rand` | `foldkv_single_pass` | `exact_full_kv` *(Peak VRAM)* | `fold_reasoning_b1_only` | `fold_reasoning_b1_b2` | **`fold_reasoning_unified`** *(Mean Latency / Peak VRAM / Compaction)* | Exact Two-Sided McNemar |
|---|:---:|---:|---:|---:|---:|---:|---|
| **`16,384` · FP16 (`n=20`)** | `0%` / `0%` | `25.0%` (`5/20`) | `50.0%` (`10/20`, `6.73 GiB`) | `45.0%` (`9/20`) | `45.0%` (`9/20`) | **`50.0%` (`10/20`)** · **`5.9 s`** (`1.89×`) · `6.38 GiB` · `48–372×` | `uni` vs `sp`: `5–0, p=0.0625`; vs `full`: `3–3, p=1.0` |
| **`16,384` · `v1.1` Packed `role` (`n=20`)** | `0%` / `0%` | `20.0%` (`4/20`) | `45.0%` (`9/20`, `3.21 GiB`) | `40.0%` (`8/20`) | `40.0%` (`8/20`) | **`50.0%` (`10/20`)** · **`7.7 s`** (`1.43×`) · **`2.85 GiB`** · `45–372×` | `uni` vs `sp`: `7–1, p=0.0703`; vs `full`: `3–2` |
| **`65,536 (2.0×)` · `v1.1` Packed `role` (`n=10`)** | `0%` / `0%` | **`0.0%` (`0/10`)** | `50.0%` (`5/10`, `5.21 GiB`) | `40.0%` (`4/10`) | `40.0%` (`4/10`) | **`50.0%` (`5/10`)** · **`7.8 s`** (`2.78×`) · **`3.40 GiB`** · **`191–1,365×`** | **`+30 pp` vs `v1.2`!** Matches `full` (`1–1`); `100%` `niah` & `adv_neg` |
| **`131,072 (4.0×)` · `v1.1` Packed `role` (`n=10`)** | `0%` / `0%` | `10.0%` (`1/10`) | `[SKIPPED_OOM_GUARD]` | `30.0%` (`3/10`) | **`40.0%` (`4/10`)** · `8.0 s` | `30.0%` (`3/10`) · **`9.6 s`** · **`4.19 GiB`** · **`384–1,040×`** | `100%` `niah` & `100%` `adv_neg` (`b1_b2`) at `4×` native! |
| **Pooled Matched (`n=50`, `16K–65K`)** | **`0/50` / `0/50`** | **`9/50` (`18.0%`)** | `24/50` (`48.0%`) | `21/50` (`42.0%`) | `21/50` (`42.0%`) | **`25/50` (`50.0%`)** (`+4 pp` vs `v1.2`) | **`uni` vs `sp`: `17–1, p=0.000145`** (`2.78×`); vs `full`: **`7–6`** |
| **Pooled All (`n=60`, `16K–131K`)** | **`0/60` / `0/60`** | **`10/60` (`16.7%`)** | `24/50` (`48.0%`) | `24/60` (`40.0%`) | `25/60` (`41.7%`) | **`28/60` (`46.7%`)** | **`uni` vs `sp`: `19–1, p=0.000040`** (`2.80×`) |

- **Key `v1.3` wins & honest trade-off disclosure:**
  1. **`65K (2.0×)` breakthrough + `131K (4.0×)` survival & monotonic B3:** `fold_reasoning_unified` jumped **`+30 pp` at `65K` (`20% → 50%`)**, matching uncompressed `exact_full_kv` (`5/10` vs `5/10`) at `3.40 GiB` VRAM (`1.53×` smaller) and `2.78×` lower latency (`21.7 → 7.8 s`), hitting **`100% (2/2)` on both `niah_single` and 12-record `adv_negation_12`** (beating `50%` full-KV on `adv_negation_12`). At **`131,072 (4.0× native)`** where uncompressed full-KV cannot run on T4, `v1.3` stayed 100% GPU-resident in `4.19 GiB` VRAM with flat `7.3–9.6 s` query latency, hitting `40%` (`b1_b2`: `100%` `niah_single` + `100%` `adv_negation_12`) vs `10%` single-pass. Significance-gated B3 eliminated prose bloat (`mean_desk_tokens` `278–317` vs `~450` in `v1.2`) and restored monotonic `unified >= b1_b2` lift across all three matched `16K–65K` runs (`+5/+10/+10 pp`, pooled `25/50 = 50.0%` vs `24/50` full-KV and `17–1` vs single-pass, `p = 0.000145`).
  2. **Honest Stage-1.5 trade-off on short shared-template chains (`vt_multihop_4`):** While Stage-1.5 single-token max scoring lifted `niah_single` to `100%` across `16K`, `65K`, and `131K` and drove `adv_negation_12` target-block coverage to **`100%` across all `12/12` trials (`16K–131K`)**, it degraded short shared-template `vt_multihop_4` (`VAR A4 = A3.`) under packed weights (`16K` `b1_b2` `4/4 → 0/4`, `65K` `1/2 → 0/2`) and `16K` FP16 `unified` (`60% → 50%`): in 3-parallel-chain `VAR` tasks, shared boilerplate tokens (`"VAR"`, `"="`) appear in all 12 clauses and produce high single-token `K·K` maxima that dilute the 8-token phrase-level specificity of `"A4"` when blended at `0.65`. Addressing shared-template token collisions via cross-candidate token-IDF / temporal-`q75` weighting inside Stage 1.5 is the direct `v1.4` follow-up.

### 2E. Standalone Pure-LLM Adaptive Tools (`coherence_llm.living` — 5-Model Receipts, Zero External Core)

The six standalone modules covered in this section (`anatomy_bands.py`, `controller.py`, `kernels.py` + `_native/living_scan.cpp`, `sdpa.py`, `deliberation.py`, and `readwrite_archive.py` in offline metadata mode) run purely on standard HuggingFace transformers with **zero external organism binary** and **zero weight updates** (when bound to a compiled `coherence-core` `U12` handle, `readwrite_archive.py` switches to single-owner compiled-mirror mode; see §2F):

| Standalone Capability | Models Evaluated | Key Measured Result *(with Honest Limits)* | Raw Receipt |
|---|---|---|---|
| **C++17 Native Scan Kernel (`phase1_scan`)** | `Qwen2.5-0.5B-Instruct` (MPS) | **`8.83×` faster** than legacy Python (`220.9` vs `1,949.7 ms` median e2e; **`12/12`** exact token parity; `11/12` routing hits vs `0/12` dense) | [`living_reasoning_speedup_qwen05_mps.json`](results/living_reasoning_speedup_qwen05_mps.json) |
| **Auto-Anatomy Band Discovery + Sink-Free Wavefront Relay** | `Qwen2.5-{0.5B,3B,7B}`, `SmolLM2-1.7B`, `OLMo-2-7B` | Zero-overlap band discovery (`1.3–16.2 s`); prose 3-hop relay (`HiddenHS`) jumps from `0%–33%` dense → **`50%–100%`** (`100%` `Qwen2.5-7B`, `83.3%` `OLMo-2-7B`; yoked random `0%–16.7%`) | [`living_scale_v2_auto_anatomy_sinkfree_5models.json`](results/living_scale_v2_auto_anatomy_sinkfree_5models.json) |
| **Mirror-Symmetric Silent Deliberation (`deliberate_mirror_clean_desk`)** | `Qwen2.5-{0.5B,3B,7B}`, `SmolLM2-1.7B`, `OLMo-2-7B` | On 18-distractor adversarial negation (`adv_negation_18`), dense hits `0%` on `4/5` models (`50%` on `3B`); mirror deliberation reaches **`66.7%–100.0%`** (`100%` `Qwen2.5-7B`, `91.7%` `OLMo-2-7B` & `SmolLM2-1.7B`; random `8.3%`) | [`living_deliberation_mirror_v2_5models.json`](results/living_deliberation_mirror_v2_5models.json) |
| **`LivingReadWriteFoldCore` Sleep Consolidation & In-Place Patching** | `Qwen2.5-{0.5B,3B,7B}`, `SmolLM2-1.7B`, `OLMo-2-7B` | Sleep consolidation achieves `80%–100%` write precision (`37.5%–87.5%` 5-hop sleep shortcut on `0.5B/1.7B/7B` — `87.5%`, `37.5%`, `50.0%` — vs `0%` read-only 3-hop); on live contradictions, `Qwen2.5-7B` hits **`75%`** 1-hop patched recall & **`62.5%`** post-patch 5-hop composition (`0%` dense/read-only, `100%` cold audit preserved) while smaller/OLMo models show honest `0%–12.5%` 5-hop composition limits | [`living_readwrite_sessions_5models.json`](results/living_readwrite_sessions_5models.json), [`living_inplace_patch_5models.json`](results/living_inplace_patch_5models.json) |
| **Continuous Prose Seam Overlap Diagnostic** | `Qwen2.5-0.5B-Instruct` (`n=24`) | `±5/±8` seam overlap lifts blind fixed-cut headered prose `0% → 25.0%` (`HiddenHS`/`HSDist` `58.3%`); header-free continuous prose remains hard (`8.3%–16.7%`, honest open frontier) | [`trackb_prose_seam_sinkfree.json`](results/trackb_prose_seam_sinkfree.json) |

### 2F. Single-Owner Living Voice & Organism Archive (Stage 3B `MouthBPlugin`)

Alongside the six standalone modules in §2E, four optional Stage 3B modules under `coherence_llm.living` (`mouth_b_plugin.py`, `detachable_shell.py`, `geometric_coupler.py`, and `codebase_mind.py`) plus `readwrite_archive.py` in compiled-mirror mode provide the Apache-2.0 detachable voice & archive bridge for a compiled `coherence-core` organism (strictly zero `living_mind` imports and zero duplicate Python `clr_step` plasticity loops):

- **`MouthBPlugin` (`coherence_llm.living.mouth_b_plugin`):** Stateless verbalization plugin implementing `coherence_core.ports.MouthPort` over compiled `ReadoutPacket` outputs (supporting hot-swapping across frozen LLM shells while preserving organism state; receipt: [`stage3b_mouth_b_llama_qwen_receipt.json`](results/stage3b_mouth_b_llama_qwen_receipt.json)).
- **`DetachableLivingMindSession` & `PurePhysicsU12Bridge` (`coherence_llm.living.detachable_shell`):** Connects compiled `U9`–`U12` organism handles to stateless language shells (`FrozenHFLanguageShell`, `UnpluggedSymbolicShell`) with single-owner compiled `LivingReadWriteFoldCore` visibility mirroring (`readwrite_archive.py`).
- **`ContinuousGeometricCoupler` (`coherence_llm.living.geometric_coupler`):** Pure-geometry continuous steering interface (`docs/PURE_GEOMETRY_TRANSFER_SPEC_U10.md`).
- **`LivingCodebaseMind` (`coherence_llm.living.codebase_mind`):** Anti-echo codebase debugging & call-graph episode controller built over the compiled organism bridge.
- **Organism Preservation (`coherence_llm.foldcore_archive`):** Calibrated site snapshots (`OrganismFrame`, `OrganismSnapshot`, `SensorContinuation`, `OrganismEncoding`) and reflected-chart vault transport ([`docs/organism_archive.md`](docs/organism_archive.md), [`docs/organism_results.md`](docs/organism_results.md)).

### 3. Companion Compiled C++/Metal/CUDA Runtime ([`project-89/llama.cpp-fold`](https://github.com/project-89/llama.cpp-fold)) — Verified Live to `1,048,576` (`1M`) Tokens

Measured live on an **Apple M1 Max (`64 GB` Unified RAM, Metal)** running official `ggml-org/gemma-4-26B-A4B-it-GGUF` (`Q4_0`, `13.61 GiB`, `n_ctx_train=262,144`, `5/30` global + `25/30` native SWA layers, `W=256, -b 2048`; receipts: [`llamacpp_fold_1m_apple_silicon.json`](results/llamacpp_fold_1m_apple_silicon.json) & [`llamacpp_fold_pg19_ppl_1m_apple_silicon.json`](results/llamacpp_fold_pg19_ppl_1m_apple_silicon.json)):

| Prompt Length $T$ | Stock `llama.cpp` Prefill / Decode (`RSS`) | **Fold-KV (`--fold-kv`) Prefill / Decode (`RSS`, `Bins`)** | Real PG-19 Book TF-NLL (`256` tok, Finite) | Buried Passkey (`--fold-kv` vs `--fold-unfold`) |
|---:|---:|---:|---:|:---:|
| **2,048** | `1,130.1` / `25.82 t/s` (`14.41 GiB`) | `553.5` / **`32.73 t/s`** (`14.24 GiB`, `3`) | Stock `7.58` / Fold `6.78` (`256/256`) | — |
| **16,384** | `410.2` / `26.00 t/s` (`14.76 GiB`) | **`471.9`** / **`41.35 t/s`** (`14.46 GiB`, `6`) | Stock `8.70` / Fold `8.27` (`256/256`) | `MISS` / **`EXACT HIT`** (`15.60 GiB`) |
| **65,536** | `231.2` / `15.14 t/s` (`15.89 GiB`) | **`454.2`** / **`41.69 t/s`** (`14.50 GiB`, `8`) | Stock `6.36` / Fold `6.71` (`256/256`) | `MISS` / **`EXACT HIT`** (`20.16 GiB`) |
| **131,072 (`128K`)** | — | — | — | `MISS` / **`EXACT HIT`** (`24.18 GiB`) |
| **262,144 (`256K`)** | — | **`445.2`** / **`40.10 t/s`** (`14.47 GiB`, `10`) | Fold `8.82` (`256/256`, `54.7 t/s`) | — |
| **524,288 (`512K`)** | — | **`421.3`** / **`45.64 t/s`** (`14.47 GiB`, `11`) | Fold `7.72` (`256/256`, `49.2 t/s`) | — |
| **1,048,576 (`1M`)** | — | **`422.0`** / **`40.07 t/s`** (`14.50 GiB`, `12`, `popcount_ok`) | Fold `9.06` (`256/256`, `0` NaN/Inf, `45.7 t/s`) | — |

- **Explicit disclosures:** (1) Gemma 4 26B-A4B has `5/30` global layers folded by `--fold-kv` and `25/30` native SWA layers; (2) flat `14.50 GiB` RSS at `1M` is lossy `--fold-kv` (`0/3` passkeys); `--fold-unfold` nails `3/3 (100%)` to `128K` via an `O(T)` FP16 host mirror (`15.6 → 24.2 GiB`); (3) the PG-19 `1M` audit confirms **zero NaN/Inf blowup** to `4×` native context, while raw untemplated novels on an instruction-tuned (`-it`) checkpoint trigger `<|channel>thought` repetition loops even in Stock `llama.cpp` at `16K` (`NLL 8.70`) — measuring clean generative PPL past `256K` requires a non-IT base GGUF + porting `rebase_positions=True` into C++.

---

## Multi-Family Benchmark & Eval Provenance Summary (Gates 15–18, Opus Audited)

Full model versions, weight quantizations, eval params, and hardware details live in [`docs/METHODS_AND_BENCHMARKS.md`](docs/METHODS_AND_BENCHMARKS.md#5-complete-benchmark--eval-provenance-matrix).

| Track / Gate | Model ID(s) & Weight Precision | Hardware & Eval Params | Key Audited Result *(incl. Baseline Disclosures)* | Receipt |
|---|---|---|---|---|
| **Dense + Streaming + IVF (`Gate 16A`)** | `Qwen/Qwen3-8B` (**BF16**) | NVIDIA L4 (`24 GB`), `16K/32K`, `S=4, W=256, B=32, cold_bits=3` | `16K` `k=4`: IR `45/50` (`17/30` 10-decoy) vs 4-bit Quest `7/50` (`k=8`: `48/50` vs `45/50`); true streaming `k=16`: `20/20` S1N, `17/20` decoy, `WT dNLL +0.034`; `32K` `SphericalIVFIndex`: `20/20` scanning `4.74×` fewer nodes (`p=0.0020`) | [`gate16a_*.json`](results/gate16a_opus_closure_streaming_and_semantic_tree_20261125.json) |
| **26B & 30B MoE (`Gate 16B`)** | `google/gemma-4-26B-A4B`, `Qwen/Qwen3-30B-A3B` (**BF16 attn + INT4-g64 experts**) | NVIDIA L4 (`24 GB`), `16K`, `S=4, W=256, B=32, cold_bits=3` | Gemma 4 `k=4`: IR `50/50` vs 4-bit Quest `3/50` (`p=1.4e-14`); Qwen3-30B `k=4`: IR `27/30` vs 4-bit Quest `28/30` *(tie; `k=8` IR `28/30`, `15/20` decoy)* | [`gate16b_*.json`](results/gate16b_gemma4_and_qwen30b_opus_closure_20261125.json) |
| **DeepSeek MLA + `64K` Re-Basing (`Gate 17A/D`)** | `deepseek-ai/DeepSeek-V2-Lite` (**BF16 attn + W4 experts**); `Qwen/Qwen3-8B` (**BF16**, `40K`-native) | NVIDIA L4 (`24 GB`), `16K` MLA (`554/576` IR dims); `65,540` tok re-basing (`n=12, k=8`) | MLA `k=4→16`: IR `23/30→28/30` (`dNLL +0.076`) vs 4-bit Quest `1/30→2/30`; **`64K` re-basing**: `12/12 (100%)` attending to `0.39%` of history (`pos < 2K`) vs `0/12` window-only (`p=4.9e-4`) | [`gate17_*.json`](results/gate17_frontier_mla_dense_and_spectroscopy_20261125.json) |
| **Portable Cross-Model Memory (`Gate 18`)** | `DeepSeek-V2-Lite` Base→Chat; `Qwen3-8B` ↔ `DeepSeek-R1-Distill-Llama-8B` (**BF16**) | NVIDIA L4 (`24 GB`), `n=20` Base→Chat; `500` anchor / `200` held-out cross-tokenizer | Base→Chat MLA transfer `20/20` (incl. 3-bit KIVI, `R²=0.874`); Cross-tokenizer `Qwen3 ↔ Llama3`: **`198/200 (99.0%)` Top-1 (`100%` Top-4)** *(asymmetric Q→Chunk mean-pool null `0/30` disclosed)* | [`gate18_*.json`](results/gate18_platonic_portable_memory_20261125.json) |
| **Pure-NumPy `FoldCoreArchive` & Ordered Path Transport** | Pure-NumPy Zone-1 (`0` torch/transformers cold imports) + `MonoidFoldLayer` / `PortableVault` | Protocol 5 differential parity (`EXP33`/`EXP33B`) + `PathManifest` / `AffineGaugePacket` checks | Exact `0.0` unfold drift, `100%` `O(64)` vault equivariance, chronological non-commuting path transport & float64 integrity ([`docs/foldcore_archive.md`](docs/foldcore_archive.md); *oblivious Byzantine only; neutral reference null disclosed*) | [`foldcore_parity.json`](results/foldcore_parity.json), [`foldcore_path_check.json`](results/foldcore_path_check.json) |

---

## Track 2: Optional Zero-Training Pruning & Closed-Form Healing (Separate from Track 1)

None of the Track 1 KV cache benchmarks above modify model weights. If you explicitly opt in to **structural weight/head compression**, `coherence-llm` provides three audited zero-training steps (detailed step-by-step in [`docs/METHODS_AND_BENCHMARKS.md#3-exact-methodology-of-track-2-optional-zero-training-pruning--healing`](docs/METHODS_AND_BENCHMARKS.md#3-exact-methodology-of-track-2-optional-zero-training-pruning--healing)):

1. **Sensitivity Scan (`anatomy.scan`):** Ranks attention heads by relative residual kick `||w_h|| / ||x||` (`AUC = 0.75–0.90` on WikiText/ARC/GSM8K, replacing our demoted `tau = 0.96/sqrt(d)` screen).
2. **Mean-Bias Fold + Physical GQA Compaction (`optimize.fold_kv_groups_mean_bias(..., compact=True)`) + Fast-Band-Only Q/K SVD (`optimize.apply_split_uv_factoring`):** Folds pruned KV groups' calibration mean into `o_proj.bias` (`2.3–18.5×` less damage than zero-ablation in Gate 7), physically slices out dropped heads, and applies zero-calibration SVD strictly to fast-rotating Q/K planes (`+15pp` BoolQ & `+10pp` GSM8K over equal-param uniform SVD in Gate 16A Part 4).
3. **Zero-Backprop Closed-Form Repair (`heal.heal_closed_form_tuning_fork`):** Solves a single layer-wise ridge linear system on `o_proj` / `down_proj` (`o_proj` error `38.7% → 11.9%`, exact `ΔW = 0` on pristine models), optionally followed by validation-gated `heal_chord_kl_microtx`.

- **Honest Pruning Boundary Receipt ([`results/full_stack_7b_apple_silicon.json`](results/full_stack_7b_apple_silicon.json), `Qwen/Qwen2.5-7B-Instruct`, Apple M1 Max MPS):** Pristine `FoldKV` (Track 1 alone) hit **`2/2 (100%)`** buried passkeys at `2K` & `4K`. Stacking aggressive structural pruning (`-25%` GQA KV heads in layers `12–15` + `-25%` `SplitUV` Q/K across all `28` layers, `128.5M` weights removed) with only a tiny `768`-token `Tuning Fork` repair (`o_proj` err `0.2482 → 0.0150`) further shrank KV (`63.45 → 61.19 MiB` @ `4K`), passed `LivingCache` SHA-256 round-trip, nailed the `2K` passkey (`518293`), and hit `4/6` prefix digits (`847362 → 847321596`) at `4K` — deliberately marking the aggressive-pruning/tiny-calibration boundary (not a KV-cache bug).

---

## Explicit Retractions & Scoped Negatives (Published Openly)

- **Knife-Edge Lossy-Only KV Compression ([`papers/knife_edge/`](papers/knife_edge/)):** `0/6` clean decision flips recovered across 7 lossy repair actuators on Gemma 4 26B; compressed-side probe `G4` `AUC = 0.6167 < 0.75`. This is why we require reversible cold-shadow unfolding rather than lossy-only summaries.
- **Static Calibration-Ranked Dense MLP & MoE Pruning (`Gates 16B / 17B`):** Specializes to calibration domains at the direct expense of OOD Code/ARC, and dropped routing mass does not predict downstream damage (`p ≈ 1e-6`). Excluded from defaults.
- **Legacy `tau = 0.96 / sqrt(d)` BKT Head Screen (DEMOTED):** Scored `AUC = 0.44–0.64` on pre-LN transformers due to depth norm growth; replaced by `||w_h|| / ||x||` (preserved under `legacy/`).
- **Other Withheld / Falsified Paths:** Anderson-IPR "fact crystals" (falsified under energy-matched controls in Gates 2–3); `Gate 17C` $\chi(\omega, l)$ spectroscopy (withheld due to double final norm + Nyquist artifact); `Gate 16A Part 5` OV antisymmetry depth trend after `diag(γ)` (`ρ = -0.208, p = 0.224`); contiguous time-averaged 2-level trees (dilute needles in Gate 13/14A); `Gate 18A Test 2` asymmetric Question→Chunk mean-pooled retrieval (`0/30`); pre-LN formal scope (`XFER-OSCILLATOR-IDENTIFICATION` remains `FRONTIER` in `Foundation`).

---

## Plug-and-Play Quickstart & Verification

```python
from coherence_llm import (
    anatomy, attach_monoid_fold, attach_fold_memory,
    discover_living_bands, run_wavefront_clean_desk,
    LivingCache, PortableVault, optimize, heal,
)

# Track 1A: Paged Virtual-Memory KV (v0.5 bit-packed 3-bit arena + Triton/C++17 kernels + dense_first_layers + PR adaptive_k_max + ±8 seam halo + IVF/re-basing)
with attach_fold_memory(
    model, block_size=32, k_unfold=16, adaptive_k_max=48, cold_bits=3, dense_first_layers=2,
    radar_mode="depth_adaptive_ir", seam_halo=8, index_mode="ivf", rebase_positions=True,
) as cache:
    out = model.generate(**inputs, past_key_values=cache, max_new_tokens=64)
    LivingCache.save(cache, "session.lcache")   # fail-closed SHA-256 zero-prefill session resume

# Track 1B: Streaming Binary-Counter Monoid Folding (W + O(log T) vectorized chunk folding + optional FP16 unfold & path packets)
with attach_monoid_fold(model, exact_window=256, rung="c3l-gated", retain_evicted=True, auto_unfold_k=2) as mcache:
    out = model.generate(**inputs, past_key_values=mcache, max_new_tokens=64)

# Track 1C: Blind Multi-Hop Sink-Free Wavefront Relay + Clean-Desk Compaction (zero oracle spans)
bands = discover_living_bands(model, tokenizer)
spans = [(s, min(s + 32, doc_len)) for s in range(4, doc_len, 32)]
res = run_wavefront_clean_desk(model, tokenizer, full_ids, spans, doc_start=4, pre_cut=doc_len, q2_layers=bands.q2_layers, n_hops=4, seam_overlap=8)

# Track 3: Cross-Model Portable Memory (Gate 18) & Ordered Path Archive (`foldcore_archive`)
vault = PortableVault.from_cache(cache, source_model="Qwen/Qwen3-8B")
vault.save("session_memory.npz")
from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig, spherical_transport

# Track 2 & 4 (Optional, opt-in): Attention Anatomy + Zero-Training Compression + Closed-Form Ridge Repair
report = anatomy.scan(model, calib_texts, tokenizer=tokenizer)
pristine = heal.capture_pristine_targets(model, calib_ids)
optimize.apply_split_uv_factoring(model, cut_ratio=0.30)
optimize.fold_kv_groups_mean_bias(model, report, groups_per_layer=1, compact=True)
tf_report = heal.heal_closed_form_tuning_fork(model, calib_ids, pristine)
```

```bash
pip install -e ".[dev]"
coherence-llm verify                         # Built-in math & invariant self-check (<1s, CPU, zero downloads)
coherence-llm info Qwen/Qwen3-8B             # Inspect RoPE UV/IR bands & virtual-memory projections
coherence-llm pack Qwen/Qwen3-8B-Base --out ./qwen3-8b-packed --preset matched  # Zero-FP16-peak streaming bit-pack
coherence-llm serve ./qwen3-8b-packed --port 8000 --session-dir ./sessions      # OpenAI-compatible local server + FoldKV + LivingCache
pytest tests                                 # Full CPU unit, HF parity, claim, Lean-link, demo, and zero-leak suite
python examples/quickstart.py                # Self-contained synthetic CPU quickstart (<2s)
python examples/demo_5min_fold_kv.py --model Qwen/Qwen2.5-3B-Instruct --lengths 1024,2048,4096
python examples/bench_living_reasoning.py    # Benchmark C++17 native scan kernel vs legacy Python
cargo test --manifest-path clr_runtime_rs/Cargo.toml --no-default-features --features cpu-only
```

---

## Repository Layout & Ecosystem (`project-89/`)

```text
coherence-llm/
├── README.md                  # Crisp 4-track engineering front door (this file)
├── docs/
│   ├── METHODS_AND_BENCHMARKS.md  # Zero-jargon plain-ML guide, pruning methodology & full eval provenance matrix
│   ├── ROADMAP_RUNTIME_AND_REASONING.md  # Forward roadmap: Goal A (v1.0 real packed runtime) & Goal B (pure-geometry reasoning amplification)
│   ├── foldcore_archive.md        # Pure-NumPy FoldCoreArchive & ordered affine path transport guide
│   ├── organism_archive.md        # Calibrated organism site snapshots & reflected-chart vault continuation
│   ├── PURE_GEOMETRY_TRANSFER_SPEC_U10.md  # Continuous pure-geometry steering specification
│   ├── LOHE_SOURCE_OF_TRUTH.md    # Archival single source of truth across Gates 1–19
│   └── anatomy/                   # Deep technical attention/MLP anatomy notes
├── coherence_llm/             # Audited plug-and-play Python library & CLI (lazy Zone-1 cold imports)
│   ├── runtime/               # v1.0 true bit-packed runtime: PackedTQLinear/SplitUV/Factored, fused Triton W3/W4/W6/W8 kernels, streaming pack/load & OpenAI-compatible serve CLI
│   ├── memory/                # Engine A (v0.5–v1.0 bit-packed FoldKVCache + Triton CUDA / C++17 kernels + dense_first_layers + IVF + re-basing, MLA, LivingCache) & Engine B (vectorized MonoidFoldCache w/ path_packets)
│   ├── foldcore_archive/      # Zone-1 pure-NumPy FoldCoreArchive v0.2.2, O(D) portable vault codec, ordered AffineGaugePacket / PathManifest transport & OrganismSnapshot bank
│   ├── living/                # Adaptive LLM tools (C++17 native scan kernel, band discovery, wavefront relay, silent deliberation) + Stage 3B MouthBPlugin, DetachableLivingMindSession, ContinuousGeometricCoupler & single-owner LivingReadWriteFoldCore mirror
│   ├── optimize/              # Optional SplitUV, mean-bias fold, physical GQA compact, imatrix, Casimir ASVD, RR-KV
│   ├── heal/                  # Optional zero-backprop Tuning Fork & validation-gated Chord-KL Micro-TX
│   ├── portable/              # Cross-model OutOfSampleCRTChart, CrossModelAligner & SHA-256 PortableVault
│   └── anatomy/               # Per-head ||w_h||/||x|| kick, PR, UV/IR bands & chart_phase diagnostics
├── CLAIM_THEOREM_MAP.yaml     # Machine-verified claim <-> Lean 4 theorem <-> Gate JSON <-> pytest map
├── tests/                     # End-to-end CPU unit, HF parity, QK-Norm, claim, Lean-link, receipt & zero-leak tests
├── examples/                  # Synthetic quickstart & real-model 5-minute Fold-KV vs MonoidFold demo
├── gates/                     # Frozen benchmark & stress-test harnesses (Gates 1–18, Fair FP16 Quest, PG-19 1M, Honest RULER)
├── results/                   # Raw multi-family JSON receipts (Gates 1–18 + Apple Silicon 3B/7B/1M/PG-19/Fair-Quest)
├── audits/                    # Verbatim independent Claude Opus audits (Passes 1–3C)
├── papers/knife_edge/         # Pre-registered lossy-KV falsification study
├── modalities/video_dit/      # Optional Video DiT exact dead-write pruning (MiniMax-H3)
├── clr_runtime_rs/            # Optional native Rust/Metal kernels (TQ3 / Q4 / RR-KV)
└── legacy/                    # Preserved archival clr_optimize & clr_runtime prototypes
```

- **License:** Apache-2.0 ([`LICENSE`](LICENSE)) for code; CC-BY-4.0 for prose, papers, and audits. **Stewardship:** [`STEWARDSHIP.md`](STEWARDSHIP.md). **Citation:** [`CITATION.cff`](CITATION.cff).
- **Companion Repos:** [`project-89/llama.cpp-fold`](https://github.com/project-89/llama.cpp-fold) (C++/Metal/CUDA GGUF runtime) · [`project-89/Foundation`](https://github.com/project-89/Foundation) (Lean 4 proofs, `3,637` proven, `0 sorry`) · [`project-89/coherence-lattice`](https://github.com/project-89/coherence-lattice) (meta-repo & portal) · [`project-89/platonic-manifolds`](https://github.com/project-89/platonic-manifolds) · [`project-89/geometry-of-consciousness`](https://github.com/project-89/geometry-of-consciousness).
