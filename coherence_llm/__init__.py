"""Coherence LLM — Plug-and-play Lohe Anatomy, Reversible Virtual-Memory KV,
Platonic Portable Memory, and Audited Zero-Training Geometric Optimizations
for standard HuggingFace CausalLMs.

Quick start::

    from coherence_llm import anatomy, attach_fold_memory, FoldKVCache, PortableVault, optimize

    # 1. Lohe Dynamical Anatomy scan (||w_h||/||x|| kick, RoPE UV/IR bands, PR)
    report = anatomy.scan(model, ["Your calibration text..."], tokenizer=tokenizer)

    # 2. Drop-in M7+M8 Reversible Virtual Memory (3-bit KIVI cold + clean IR radar + IVF/re-basing)
    with attach_fold_memory(model, block_size=32, k_unfold=8, cold_bits=3) as cache:
        out = model.generate(**inputs, past_key_values=cache, max_new_tokens=64)
        print(cache.memory_stats())

    # 3. Gate 18 Portable Memory Vault
    vault = PortableVault.from_cache(cache, source_model="Qwen3-8B")

    # 4. Zero-training structural optimizations
    optimize.apply_split_uv_factoring(model, cut_ratio=0.30)
    optimize.fold_heads_mean_bias(model, report, k_total=32)
"""

from importlib import import_module

__version__ = "0.5.0"

# Keep eager torch/transformers/numpy imports out of cold top-level imports
# (Zone-1 purity: `import coherence_llm` and `coherence_llm.foldcore_archive`
# stay completely lightweight until heavy submodules are actually accessed).
_EXPORTS = {
    "anatomy": "anatomy",
    "foldcore_archive": "foldcore_archive",
    "heal": "heal",
    "living": "living",
    "memory": "memory",
    "optimize": "optimize",
    "portable": "portable",
    "runtime": "runtime",
    # Real bit-packed high-compression runtime (`coherence_llm.runtime`)
    "PackedTQLinear": "runtime",
    "PackedSplitUVLinear": "runtime",
    "pack_model_clr_tq": "runtime",
    "pack_model_stock_uniform_w4": "runtime",
    "save_packed_model": "runtime",
    "load_packed_model": "runtime",
    "measure_model_resident_bytes": "runtime",
    # Living coherence adaptive tools & Stage 3B single-owner voice (`coherence_llm.living`)
    "BandDiscoveryReport": "living",
    "ContinuousGeometricCoupler": "living",
    "DetachableLivingMindSession": "living",
    "LivingFoldPage": "living",
    "LivingGenerationResult": "living",
    "LivingReadWriteFoldCore": "living",
    "LivingReasoningConfig": "living",
    "LivingReasoningController": "living",
    "MirrorDeliberationResult": "living",
    "MouthBPlugin": "living",
    "MouthBUtterance": "living",
    "PurePhysicsCore": "living",
    "PurePhysicsU12Bridge": "living",
    "attach_living_reasoning": "living",
    "build_retained_indices_with_seam": "living",
    "deliberate_mirror_clean_desk": "living",
    "discover_living_bands": "living",
    "run_clean_desk_decontam": "living",
    "run_wavefront_clean_desk": "living",
    # Reversible virtual-memory KV & monoid folding (`coherence_llm.memory`)
    "FoldKVConfig": "memory",
    "FoldKVCache": "memory",
    "select_dense_layers_from_bands": "memory",
    "attach_fold_memory": "memory",
    "MonoidFoldConfig": "memory",
    "MonoidFoldCache": "memory",
    "attach_monoid_fold": "memory",
    "MLAFoldConfig": "memory",
    "MLAFoldLayer": "memory",
    "LivingCache": "memory",
    # Portable memory & charts (`coherence_llm.portable`)
    "OutOfSampleCRTChart": "portable",
    "CrossModelAligner": "portable",
    "PortableVault": "portable",
    # Model geometry adapter (`coherence_llm.model_adapter`)
    "ModelGeometrySpec": "model_adapter",
    "inspect_config": "model_adapter",
    "inspect_model": "model_adapter",
}
__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{_EXPORTS[name]}", __name__)
    value = module if name == _EXPORTS[name] else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(dict.fromkeys([*globals(), *__all__]))
