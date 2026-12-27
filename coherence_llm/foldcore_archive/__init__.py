"""
Pure-Physics `FoldCoreArchive` (Organ 12: `ARCHIVE`, Protocol 5 of `living-mind v0.1`).
"""

from importlib import import_module

__version__ = "0.2.2"

# Keep even NumPy initialization out of cold imports (NumPy itself loads pickle).
_EXPORTS = {
    "OrganismFrame": "organism",
    "OrganismSnapshot": "organism",
    "SensorContinuation": "organism",
    "fit_rigid_packet": "organism",
    "OrganismEncoding": "organism_codec",
    "AffineGaugePacket": "path_transport",
    "PathBoundary": "path_transport",
    "PathSpan": "path_transport",
    "PathManifest": "path_transport",
    "fold_packets": "path_transport",
    "relative_loop": "path_transport",
    "spherical_turn": "path_transport",
    "spherical_transport": "path_transport",
    "ArchivePageDescriptor": "contracts",
    "Float64Array": "contracts",
    "FoldCoreArchiveProtocol": "contracts",
    "PortableVaultHeader": "contracts",
    "VAULT_FORMAT_VERSION": "portable_o_d_codec",
    "VAULT_MAGIC": "portable_o_d_codec",
    "VAULT_VERSION": "portable_o_d_codec",
    "compute_anchor_gram_sha256": "portable_o_d_codec",
    "compute_anchor_rank_and_cond": "portable_o_d_codec",
    "decode_portable_vault_bytes": "portable_o_d_codec",
    "encode_portable_vault_bytes": "portable_o_d_codec",
    "fit_orthogonal_procrustes": "portable_o_d_codec",
    "verify_orthogonal_matrix": "portable_o_d_codec",
    "DEFAULT_SO64_SECTORS": "foldcore_vault",
    "FoldCoreArchive": "foldcore_vault",
    "FoldCoreArchiveConfig": "foldcore_vault",
    "LivingMindArchiveAdapter": "foldcore_vault",
    "compose_so_d_chain": "foldcore_vault",
    "embed_sector_operator_so_d": "foldcore_vault",
    "fit_shrunk_so_d_operator": "foldcore_vault",
    "make_rope_block_rotation": "foldcore_vault",
    "polar_hemisphere_lift": "foldcore_vault",
    "polar_hemisphere_unlift": "foldcore_vault",
    "polar_project_so_d": "foldcore_vault",
    "soft_gated_hybrid_pool": "foldcore_vault",
    "verified_hybrid_vault_pool": "foldcore_vault",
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
