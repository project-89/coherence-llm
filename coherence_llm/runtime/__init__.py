"""High-compression bit-packed runtime for ``coherence-llm`` (``v1.0``).

Combines permanently bit-packed ``PackedTQLinear`` / ``PackedSplitUVLinear`` weights (online
activation-side Walsh-Hadamard transform + fused Triton CUDA W3/W4/W6/W8 kernels), zero-FP16-peak
SHA-256 model serialization, and OpenAI-compatible local serving backed by ``FoldKVCache`` +
``LivingCache``.
"""

from coherence_llm.runtime.metal_tq import can_use_metal_tq, has_metal_tq, metal_tq_linear
from coherence_llm.runtime.native_tq import (
    can_use_native_tq_cuda,
    load_native_tq_cpu_lib,
    load_native_tq_cuda_lib,
    native_tq_cpu_linear,
    native_tq_cuda_linear,
)
from coherence_llm.runtime.packed_tq import (
    PACKED_MODEL_SCHEMA,
    PackedFactoredLinear,
    PackedSplitUVLinear,
    PackedTQLinear,
    load_packed_model,
    measure_model_resident_bytes,
    pack_hf_checkpoint_streaming,
    pack_model_clr_tq,
    pack_model_stock_uniform_w4,
    pack_o_proj_in_place,
    save_packed_model,
)
from coherence_llm.runtime.server import CoherenceRuntimeEngine, build_http_server
from coherence_llm.runtime.triton_tq_gemv import HAS_TRITON, can_use_triton_tq, triton_tq_linear

__all__ = [
    "CoherenceRuntimeEngine",
    "HAS_TRITON",
    "PACKED_MODEL_SCHEMA",
    "PackedFactoredLinear",
    "PackedSplitUVLinear",
    "PackedTQLinear",
    "build_http_server",
    "can_use_metal_tq",
    "can_use_native_tq_cuda",
    "can_use_triton_tq",
    "has_metal_tq",
    "load_native_tq_cpu_lib",
    "load_native_tq_cuda_lib",
    "load_packed_model",
    "measure_model_resident_bytes",
    "metal_tq_linear",
    "native_tq_cpu_linear",
    "native_tq_cuda_linear",
    "pack_hf_checkpoint_streaming",
    "pack_model_clr_tq",
    "pack_model_stock_uniform_w4",
    "pack_o_proj_in_place",
    "save_packed_model",
    "triton_tq_linear",
]
