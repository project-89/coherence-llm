# Coherence LLM Roadmap: High-Compression Runtime (Goal A) & Pure-Geometry Reasoning Amplification (Goal B)

*Authoritative forward roadmap grounded in audited `v0.8`–`v0.9` receipts (`16be1a3`, `f2614a2`). Every track follows the standing Coherence Lattice principle: pure physics, mathematics, and geometry — zero neural training, zero backpropagation, and falsifiable empirical gates.*

---

## Goal A — High-Compression, High-Precision Daily-Driver Runtime *(COMPLETED: `v1.0` + `v1.1` Verified Live)*

### Motivation & Gap Closed
In `v0.9` ([`bench_v09_unified_qwen3_4b_t4.json`](../results/bench_v09_unified_qwen3_4b_t4.json)), `CLR TQ4` (Randomized Walsh-Hadamard Transform + optimal $N(0,1)$ Lloyd-Max quantization) beat fair external Stock Uniform `W4/G128` across **every metric at exact `0 B` delta** on `Qwen/Qwen3-4B-Base` (`PPL 28.09 vs 29.08`, `ARC 71% vs 69%`, `BoolQ 78% vs 76%`), while the full unified stack (`2.60×` weights + `4.86×` 3-bit KIVI cold KV) held `3/3 (100%)` exact `131K (4.0× native)` recall and `0.0`-drift `LivingCache` resume. However, `v0.9` used fake-quant weight evaluation (unpacking back to FP16 in VRAM), which prevented realizing the `2.6–3.0×` weight VRAM reduction and forced `Qwen3-4B` `131K` to offload cold KV to CPU (`13.5 s` TTFT / `2.16 t/s`).

### Phase A1 — Real Packed Weight Runtime + Fused Kernels in `coherence-llm` (`v1.0` — **COMPLETED & VERIFIED LIVE ON T4**)
1. **True Bit-Packed `PackedTQLinear` & `PackedSplitUVLinear` (Zero FP16 Weight Residency):**
   - Exploit exact WHT orthogonality ($H^\top = H$, $H^2 = I$, $D = \mathrm{diag}(s)$):
     $$(Q(W D H)\, H D)\, x = Q(W D H)\, \bigl(H (D x)\bigr)$$
   - Keep weights permanently bit-packed in GPU/host memory (`3`-bit = `8→3 B`, `4`-bit = `2→1 B`, `6`-bit = `4→3 B`, `8`-bit = `int8`) with `FP16` block scales and zero rotation storage. Rotate only the small incoming activation vector $x$ online via a single L1-cached orthonormal Hadamard GEMM (`8–32 KiB`).
2. **Fused Triton CUDA Kernels (`coherence_llm/runtime/triton_tq_gemv.py`):**
   - Direct bit-packed `W3`/`W4` register-LUT Lloyd-Max and `W4`/`W6`/`W8` symmetric uniform dequant-GEMV (`M <= 4`) and tiled unpack + cuBLAS GEMM (`M > 4`, `TILE_N=2048`, `<= 48 MiB` peak FP16 tile at `K=12,288`) reading packed `uint8`/`int8` bytes directly into registers — never materializing full FP16 weight matrices in VRAM.
   - Tiled CPU/MPS fallback so non-CUDA devices also avoid full-matrix memory spikes.
3. **Zero-FP16-Peak Serialization & Local Runtime CLI (`coherence_llm/runtime/`):**
   - `pack_model_clr_tq(...)`, `pack_model_stock_uniform_w4(...)`, `pack_hf_checkpoint_streaming(...)`, `save_packed_model(...)`, and `load_packed_model(...)` with fail-closed streaming SHA-256 manifests (`packed_weights.safetensors` + `clr_pack_manifest.json`) assigning loaded tensors directly onto a `meta` skeleton (`assign=True`, verified **`1.000×` CUDA peak during load**).
   - `coherence-llm pack` and `coherence-llm serve` (OpenAI-compatible `/v1/chat/completions` server wired directly to `FoldKVCache` + `LivingCache` persistent sessions with prefix-verified multi-turn suffix appending and exact `0.0`-drift live-session continuity).
4. **Falsifiable Phase A1 Gates (Cloud GPU — ALL CLEARED, commit `f132ea0` / `429f9f2`):**
   - **Kernel Parity & Speed ([`v10_cuda_kernel_parity_t4.json`](../results/v10_cuda_kernel_parity_t4.json)):** `27/27 PASS`, `100%` exact byte match, FP32 `<= 1.3e-6`, FP16 `rel1 <= 4.8e-4`, `W4/G128` `M=1` GEMV up to `2.08×` faster than FP16 cuBLAS.
   - **`Qwen/Qwen3-4B-Base` `role` ([`bench_v10_packed_qwen3_4b_role_t4.json`](../results/bench_v10_packed_qwen3_4b_role_t4.json)):** `3,047.7 MiB` real CUDA alloc (`1.000×` peak load vs `7,672.3 MiB` FP16), exact matched fake-quant quality (`PPL 26.5599 vs 26.5593`, `ARC 72% vs 71%`, `BoolQ 79% vs 79%`), **`3/3 (100%)` 100% GPU-resident `131K (4.0×)` in `9.75 GiB` VRAM** (`1.60–1.64 s` warm TTFT = `8.3×` faster than `v0.9`, `4.45 t/s`, `0.0` `LivingCache` drift).
   - **`Qwen/Qwen3-8B-Base` `matched` ([`bench_v10_packed_qwen3_8b_matched_t4.json`](../results/bench_v10_packed_qwen3_8b_matched_t4.json)):** FP16 (`15.26 GiB`) cannot even load on a `14.56 GiB` T4; stream-packed on `12 GiB` host RAM, loaded at **`5,790.1 MiB` (`1.000×` peak load)**, `PPL 25.33`, `ARC 78%`, `BoolQ 79%`, **`3/3 (100%)` 100% GPU-resident `131K (4.0×)` in `12.44 GiB` VRAM** (`1.60 s` mean TTFT, `4.43 t/s`, `0.0` `LivingCache` drift).

### Phase A2 — Native Compiled Speed (CUDA C++, Apple Metal MSL, C++17 CPU & `llama.cpp-fold`) (`v1.1` — **COMPLETED & VERIFIED LIVE**)
1. **Single-Launch Native Compiled Fused Kernels (`coherence_llm/runtime/` — locked `962bd28`):**
   - **CUDA C++ (`_native/packed_tq_cuda.cu` + `native_tq.py`):** Fused `__shfl_xor_sync` Walsh-Hadamard + `128`-byte coalesced `uint32_t` loads + exact odd-symmetric ALU select-tree Lloyd-Max LUT (eliminating Turing constant-cache & `SHFL` serialization) + fused bias, compiled via `nvcc` and dispatched via `ctypes` (`< 2 us` overhead, `CUDAGraph`-ready). Verified live on Tesla T4 (`--require-native`, `27/27 PASS`, `fp32 <= 1.0e-6`, `8/8` portable BF16 `sm_75` PASS; [`v11_cuda_native_kernel_parity_t4.json`](../results/v11_cuda_native_kernel_parity_t4.json)): `W3/W6` `M=1` `2.55–3.46×` faster than `v1.0` Triton, beating FP16 cuBLAS up to `1.45×` (`RHT`) / `1.75×` (`Unif`).
   - **Live End-to-End T4 Model Speedups:** `Qwen3-4B-Base` `role` jumped from `10.84 → 17.09 t/s` (**`+57.7%`, `96.0%` of same-VM FP16 `17.80 t/s`** at `2.50×` smaller VRAM, `131K` decode `4.45 → 5.48 t/s` [`+23%`], `3/3` recall, `0.0` `LivingCache`; [`bench_v11_native_qwen3_4b_role_t4.json`](../results/bench_v11_native_qwen3_4b_role_t4.json)); `Qwen3-8B-Base` `matched` jumped from `9.48 → 12.79 t/s` (`13.60` peak, **`+34.9%`**) with `3/3` 100% GPU-resident `131K` in `12.47 GiB` (`5.05–5.16 t/s` warm decode; [`bench_v11_native_qwen3_8b_matched_t4.json`](../results/bench_v11_native_qwen3_8b_matched_t4.json)).
   - **Apple Silicon Native Metal MSL (`metal_tq.py` via `torch.mps.compile_shader`) & C++17 CPU (`_native/packed_tq_cpu.cpp`):** `27/27 PASS` on Apple M1 Max (`fp32 <= 1.1e-6`, up to **`1.47×` (`RHT`) / `1.65×` (`Unif`) faster than Apple MPS FP16** and `91%` of FP16 prefill speed; [`v11_metal_kernel_parity_m1max.json`](../results/v11_metal_kernel_parity_m1max.json)); C++17 CPU `20.2×` faster than PyTorch fallback (`4.80` vs `96.76 ms`).
2. **Ported Audited `v0.8` Cold Archive & Routing to `project-89/llama.cpp-fold` (`fold-kv` @ `be5e02ed4`):**
   - Added opt-in **3-bit KIVI group-64 bit-packed host retention** (`LLAMA_FOLD_RETAIN_KIVI3=1`, `~4.6×` smaller host cold RAM), **per-block `B=32` 4-bit Clean Pre-RoPE IR Centroid Block Radar** (`LLAMA_FOLD_IR_BLOCK_INDEX=1`, `>40×` smaller index RAM + Stage-2 exact within-block token refinement), and **global collision-free multi-fire RoPE position re-basing** (`LLAMA_FOLD_REBASE_POS=1`), plus fixed empty-bin refold and overlapping-hit deduplication — verified via ASan/UBSan (`-Werror`) and full Linux CMake `ctest -R test-fold` (`2/2 PASS`). *(Optional future polish: vectorize `tq_unpack_tile_kernel` stores for `+10%` bulk prefill speed + live `128K` GGUF A/B timings with the new `llama.cpp-fold` flags.)*

---

## Goal B — Pure-Geometry Reasoning Amplification *(ACTIVE NEXT CHAPTER)*

### Core Thesis
A frozen language model's primary bottleneck on hard reasoning is rarely missing knowledge — it is **distractor interference in attention, single-pass failure on multi-hop chains, and premature token commitment without self-verification**. We already validated the core pure-geometry reasoning primitives in `coherence_llm/living/` (jumping 3-hop prose relay from `0–33% → 50–100%` and 18-distractor adversarial negation from `0% → 67–100%`, [`living_scale_v2_auto_anatomy_sinkfree_5models.json`](../results/living_scale_v2_auto_anatomy_sinkfree_5models.json), [`living_deliberation_mirror_v2_5models.json`](../results/living_deliberation_mirror_v2_5models.json)). Goal B fuses those primitives directly into our `v0.8`/`v1.0` long-context engine and advances toward adaptive living plasticity (`dK/dt ≠ 0`).

### Phase B1 — Unified Long-Context Wavefront Relay over `FoldKVCache` (`16K → 262K`)
- **Architecture:** Wire [`anatomy_bands.py`](../coherence_llm/living/anatomy_bands.py) (Sink-Free Wavefront Relay), [`deliberation.py`](../coherence_llm/living/deliberation.py) (Mirror-Symmetric Silent Deliberation), and [`controller.py`](../coherence_llm/living/controller.py) directly onto `FoldKVCache`'s already-indexed `radar_sub_pre` + `SphericalIVFIndex` + 3-bit KIVI cold archive.
- **Payoff:** Eliminates the expensive full-document re-prefill required by the standalone `4K` prototype; enables multi-hop traversal over `16K–262K` books and repositories, pulling only the causal evidence blocks (`±8` seam halo) onto a distractor-free Clean Desk before generation.
- **Target Gates:** `RULER vt_multihop` and `qa_multidoc` at `16K–64K`, `MuSiQue` / `HotpotQA` long-context multi-hop synthesis, and multi-file bug localization via [`codebase_mind.py`](../coherence_llm/living/codebase_mind.py) — beating uncompressed full-KV models at the same parameter count.

### Phase B2 — Uncertainty-Driven Test-Time Compute via Participation Ratio (`PR`) & Coherence Capital
- **Architecture:** Generalize our strictly causal `last_radar_pr_mean` (`adaptive_k_calibrate="std"`) signal from page-width control into a **physical deliberation-depth controller**:
  - Low `PR` / high Coherence Capital lock → emit immediately (zero wasted compute on easy queries).
  - High `PR` / multi-basin uncertainty → automatically trigger additional Wavefront Relay hops and Mirror-Symmetric Silent Deliberation rounds to test competing hypotheses and suppress distractors before committing output tokens.
- **Target Gates:** Measurable accuracy-vs-compute Pareto frontier on multi-hop reasoning, adversarial negation, and `GSM8K`/`MATH` consistency checks with zero RL or fine-tuning.

### Phase B3 — Coherence-Boundary (Phase-Shift) Segmentation
- **Problem:** Fixed `B=32` block cuts still lose logical links on header-free continuous prose (`8.3%–16.7%` in [`trackb_prose_seam_sinkfree.json`](../results/trackb_prose_seam_sinkfree.json)).
- **Architecture:** Trigger archived block boundaries causally when sliding pre-RoPE IR key cosine similarity drops below a local adaptive threshold (natural semantic phase-shift boundaries, bounded `B_min <= B <= B_max`), keeping logical premises intact inside single archived blocks.
- **Target Gates:** Significant recall lift on `HeaderFree_Prose` and `5`-hop composition on `1.7B–4B` models without hurting streaming throughput.

### Phase B4 — Persistent Read-Write Working Memory & Live `dK/dt ≠ 0` Plasticity
- **Rung 1 (Pure-LLM Persistent Working Memory):** Integrate [`readwrite_archive.py`](../coherence_llm/living/readwrite_archive.py) (sleep consolidation + in-place contradiction patching with immutable cold audit trail) directly into `LivingCache` so verified multi-hop facts consolidate across sessions and stale knowledge updates cleanly without catastrophic forgetting.
- **Rung 2 (Full Living Lattice Coupling — `dK/dt ≠ 0`):** Advance [`detachable_shell.py`](../coherence_llm/living/detachable_shell.py), [`geometric_coupler.py`](../coherence_llm/living/geometric_coupler.py), and [`mouth_b_plugin.py`](../coherence_llm/living/mouth_b_plugin.py) so a live `coherence-core` `CLR` oscillator lattice continuously steers attention charts, deliberation depth, and persistent memory writes across multi-session tasks.
