"""Audited zero-training geometric optimizations for standard LLMs.

Default optimizations (Gates 2, 7, 13B, 16A, M4, M5, M6) require zero training and
preserve general OOD capability. Static calibration-ranked MLP pruning is available
strictly behind ``specialize_mlp_channels_opt_in(..., acknowledge_ood_tradeoff=True)``.
"""

from coherence_llm.optimize.casimir_asvd import (
    CasimirASVDReport,
    FactoredLinear,
    apply_casimir_asvd,
    factor_linear_casimir,
    random_orthogonal_matrix,
    rotate_quantize_kv,
)
from coherence_llm.optimize.compact import (
    CompactionReport,
    MLPSpecializeReport,
    compact_folded_kv_groups,
    fold_kv_groups_mean_bias,
    specialize_mlp_channels_opt_in,
)
from coherence_llm.optimize.head_fold import (
    HeadFoldReport,
    fold_heads_mean_bias,
)
from coherence_llm.optimize.imatrix import (
    generate_lohe_imatrix,
    read_imatrix,
    write_imatrix,
)
from coherence_llm.optimize.split_uv import (
    SplitUVFactoredLinear,
    SplitUVReport,
    apply_split_uv_factoring,
)
from coherence_llm.optimize.tq_quant import (
    WeightQuantReport,
    quantize_model_clr_tq,
    quantize_model_stock_uniform_w4,
    quantize_tensor_group_uniform,
    quantize_tensor_rht_lloyd_max,
)

__all__ = [
    "SplitUVFactoredLinear",
    "SplitUVReport",
    "apply_split_uv_factoring",
    "WeightQuantReport",
    "quantize_model_clr_tq",
    "quantize_model_stock_uniform_w4",
    "quantize_tensor_group_uniform",
    "quantize_tensor_rht_lloyd_max",
    "HeadFoldReport",
    "fold_heads_mean_bias",
    "CompactionReport",
    "MLPSpecializeReport",
    "compact_folded_kv_groups",
    "fold_kv_groups_mean_bias",
    "specialize_mlp_channels_opt_in",
    "FactoredLinear",
    "CasimirASVDReport",
    "factor_linear_casimir",
    "apply_casimir_asvd",
    "random_orthogonal_matrix",
    "rotate_quantize_kv",
    "generate_lohe_imatrix",
    "write_imatrix",
    "read_imatrix",
]
