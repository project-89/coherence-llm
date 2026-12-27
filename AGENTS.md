# Coherence LLM contributor guide

Start in [project-89/coherence-lattice](https://github.com/project-89/coherence-lattice).
Read the [ecosystem handbook](../AGENTS.md), [research methodology](../RESEARCH_METHODOLOGY.md),
[research board](../RESEARCH_BOARD.md) and [paper protocol](../PAPER_PUBLISHING_PROTOCOL.md).
In a standalone checkout, use the same files in the mother repository.

## Runtime boundaries

* Zone 1 consists of the lazy package entry point and `coherence_llm/foldcore_archive/`.
  Use only the standard library and NumPy. Keep the API lazy and validate with
  exceptions under both Python modes. Preserve the Living Mind dock's state
  layout and the bytes of legacy vaults. No ML imports, pickle, selection by
  sorting or extremum index, keyed extrema, variance or standard deviation.
* Zone 2 includes `memory/`, `portable/`, the CLI and transformer tools.
  It may consume Zone 1. Keep its imports outside the archive. Changing an
  additive bin invalidates ordered transport unless an exact snapshot is restored.
* Maintain FoldCore here. Treat `coherence-compression` as a frozen oracle.
  Keep experimental records, failed controls and audit logs. Use repository-relative
  paths. Never change a sibling pin as part of an archive edit.

Follow [the verification instructions](docs/foldcore_archive.md) and run
`python3 -m pytest tests` in the full development environment. Keep
`CLAIM_THEOREM_MAP.yaml` synchronized. Separate Lean algebra, measured historical
benchmarks, exploratory runtime results and negative findings.
