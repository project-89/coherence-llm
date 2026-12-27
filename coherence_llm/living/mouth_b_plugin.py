"""Layer-1 `Apache-2.0` External `Mouth-B` Continuous Transformer Steering Plugin (`mouth_b_plugin.py`).

Implements the structural `MouthPort` contract (`render(packet) -> MouthBUtterance`) accepting
ANY duck-typed `ReadoutPacket` across a `0`-bit `ReafferentCut` with:
  - **STRICT `Apache-2.0` License Firewall:** ZERO imports from `AGPL-3.0-only` `living-mind/`!
  - **Pure Analytical Coupling:** ZERO gradient updates, ZERO backpropagation, ZERO LoRA/fine-tuning.
  - **Strict Silent `HOLD` (`Astra P1-06` Defect 1):** whenever `packet.held == True` OR both
    `||packet.gated_field|| <= norm_tol` and `site_support` is empty/zero, emits explicit
    silent abstention (`held=True, text="", tokens=(), selected_symbol=None, selected_token=None`)
    with ZERO residual or KV injection!
  - **Clean `hops = 0` vs `hops > 0` Separation:** routes continuous `D`-vector `gated_field`
    through `RankCheckedSiteBridge` and routes `hops == 0` scalar `site_support` cleanly without
    conflating site-score vectors with `D`-dimensional phase fields.
  - **Honest Output Decoding:** derives `selected_token` / `selected_symbol` STRICTLY from the
    frozen transformer's own generated `text` (NEVER copying `packet.candidate_symbols[0]`!).
  - **All 5 Mandatory Ablation Modes:** `early_only`, `kv_only`, `both`, `neither`, `shuffled`.
  - **Exact `O(D)` + `det(Q) = -1` Reflection Covariance:** `apply_orthogonal_reflection(q_mat)`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

import torch

from coherence_llm.living.geometric_coupler import (
    VALID_STEERING_MODES,
    ContinuousGeometricCoupler,
)

LICENSE_BOUNDARY: str = "Apache-2.0"
IMPORTS_LIVING_MIND: bool = False


@dataclass(frozen=True)
class MouthBUtterance:
    """Structural utterance returned by `MouthBPlugin.render(packet)` (compatible with `MouthPort`)."""

    held: bool
    text: str
    tokens: tuple[str, ...]
    selected_symbol: int | None
    selected_token: str | None
    steering_mode: str
    readout_source: str
    injected_early: bool
    injected_kv: bool
    prompt_tokens: int
    active_weights: dict[str, float]
    sensed_z: tuple[float, ...] = ()
    sensed_peak_label: str | None = None
    sensed_coherence: float = 0.0
    candidate_logprobs: dict[str, float] | None = None
    model_id: str = ""


def _extract_prompt_question(context: Any) -> str:
    """Extract the `O(1)` bare prompt question from `packet.context` (zero repo dumps!)."""
    if isinstance(context, Mapping):
        q = context.get("question")
        if isinstance(q, str) and q.strip():
            return q.strip()
        cue = context.get("cue_name")
        if isinstance(cue, str) and cue.strip():
            return f"What target does {cue.strip()} route to?"
    elif isinstance(context, str) and context.strip():
        return context.strip()
    return "What is the authoritative target symbol?"


def _match_emitted_symbol(
    generated_text: str,
    sym_to_id: Mapping[str, int],
    *,
    exclude_cue: str | None = None,
) -> tuple[int | None, str | None]:
    """Match an admitted vocabulary symbol strictly from the LLM's own generated answer line.

    Inspects ONLY the first generated line (ignoring any base-model follow-up `Question:`
    continuation) and requires strict identifier/token boundaries (`(?<![A-Za-z0-9_])...(?![A-Za-z0-9_])`)
    so superstrings such as `metrics_exporter` NEVER falsely match `metrics_export`
    (`Astra P2-01` + `Carbon P2-04`). When a model answers in a full sentence echoing the
    question subject (e.g. `"compile_manifest routes to: sha256_digest."`), prefers emitted
    vocabulary symbols other than `exclude_cue` before falling back to `exclude_cue`. NEVER reads
    `packet.candidate_symbols`.
    """
    first_line = generated_text.strip().splitlines()[0].strip() if generated_text.strip() else ""
    low = first_line.lower()
    if not low:
        return None, None
    cue_low = exclude_cue.strip().lower() if isinstance(exclude_cue, str) and exclude_cue.strip() else None
    ordered = sorted(sym_to_id.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    cue_fallback: tuple[int, str] | None = None
    for tok, sid in ordered:
        pat = rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])"
        if re.search(pat, low):
            if cue_low is not None and tok == cue_low:
                if cue_fallback is None:
                    cue_fallback = (int(sid), str(tok))
                continue
            return int(sid), str(tok)
    if cue_fallback is not None:
        return cue_fallback
    return None, None


class MouthBPlugin:
    """External Layer-1 `Apache-2.0` `MouthPort` plugin coupling a frozen HF LLM to compiled `U12`.

    Can be injected directly into Stage 3A's `run_stage3_gauntlet(..., mouth_factory=...,
    swap_mouth_factory=...)` at runtime without `living-mind` ever importing `coherence-llm`
    and without `coherence-llm` ever importing `living-mind`!
    """

    def __init__(
        self,
        coupler: ContinuousGeometricCoupler,
        id_to_symbol: Mapping[int, str],
        *,
        steering_mode: str = "both",
        max_new_tokens: int = 16,
        coupling_gamma: float | None = None,
        kv_blend: float | None = None,
        field_norm_tol: float = 1e-10,
        zero_field_behavior: str = "hold",
        score_candidates: Sequence[str] | None = None,
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None = None,
    ) -> None:
        if steering_mode not in VALID_STEERING_MODES:
            raise ValueError(
                f"Invalid steering_mode={steering_mode!r}; expected one of {VALID_STEERING_MODES}"
            )
        if zero_field_behavior not in ("hold", "unsteered"):
            raise ValueError(
                f"zero_field_behavior must be 'hold' or 'unsteered', got {zero_field_behavior!r}"
            )
        self.coupler = coupler
        self.id_to_symbol: dict[int, str] = {int(k): str(v) for k, v in id_to_symbol.items()}
        self.symbol_to_id: dict[str, int] = {str(v).lower(): int(k) for k, v in id_to_symbol.items()}
        self.steering_mode = str(steering_mode)
        self.max_new_tokens = int(max_new_tokens)
        self.coupling_gamma = coupling_gamma
        self.kv_blend = kv_blend
        self.field_norm_tol = float(field_norm_tol)
        self.zero_field_behavior = str(zero_field_behavior)
        self.score_candidates = tuple(str(c) for c in score_candidates) if score_candidates else None
        self.admission_site_to_symbol = admission_site_to_symbol
        self._render_count: int = 0
        self._prompt_token_history: list[int] = []

    @property
    def model_id(self) -> str:
        return self.coupler.model_id

    @property
    def render_count(self) -> int:
        return self._render_count

    @property
    def prompt_token_history(self) -> tuple[int, ...]:
        return tuple(self._prompt_token_history)

    def apply_orthogonal_reflection(self, q_mat: Sequence[float] | torch.Tensor) -> None:
        """Rotate the analytical bridge by `Q in O(D)` (`det(Q) = +1` or `-1`) in sync with `U12`."""
        self.coupler.apply_orthogonal_reflection(q_mat)

    def snapshot_output_state(self) -> dict[str, Any]:
        """Stateless snapshot hook compatible with Stage 3A probe isolation."""
        return {"render_count": self._render_count}

    def restore_output_state(self, state: Mapping[str, Any]) -> None:
        """Stateless restore hook compatible with Stage 3A probe isolation."""
        _ = state

    def render(self, packet: Any) -> MouthBUtterance:
        """Render any duck-typed `ReadoutPacket` into a `MouthBUtterance` with ZERO core writes."""
        self._render_count += 1
        held_pkt = bool(getattr(packet, "held", False))
        gated_field = tuple(float(x) for x in (getattr(packet, "gated_field", ()) or ()))
        site_support = tuple(float(x) for x in (getattr(packet, "site_support", ()) or ()))
        context = getattr(packet, "context", None)
        question = _extract_prompt_question(context)
        cue_name = str(context.get("cue_name")) if isinstance(context, Mapping) and context.get("cue_name") else None
        eff_adm_map = (
            context.get("admission_site_to_symbol")
            if isinstance(context, Mapping) and context.get("admission_site_to_symbol") is not None
            else self.admission_site_to_symbol
        )

        # 1. Strict silent HOLD gate (`Astra P1-06` Defect 1) — ZERO injection, ZERO generation!
        if held_pkt:
            return MouthBUtterance(
                held=True,
                text="",
                tokens=(),
                selected_symbol=None,
                selected_token=None,
                steering_mode=self.steering_mode,
                readout_source="hold",
                injected_early=False,
                injected_kv=False,
                prompt_tokens=0,
                active_weights={"__HOLD__": 1.0},
                model_id=self.coupler.model_id,
            )

        # 2. Separate `hops > 0` continuous D-vector from `hops == 0` scalar site support
        field_norm = math.sqrt(sum(x * x for x in gated_field)) if gated_field else 0.0
        has_vec = bool(gated_field) and math.isfinite(field_norm) and field_norm > self.field_norm_tol
        has_sup = bool(site_support) and max(site_support) > self.field_norm_tol

        if not has_vec and not has_sup:
            if self.zero_field_behavior == "hold":
                return MouthBUtterance(
                    held=True,
                    text="",
                    tokens=(),
                    selected_symbol=None,
                    selected_token=None,
                    steering_mode=self.steering_mode,
                    readout_source="zero_field_hold",
                    injected_early=False,
                    injected_kv=False,
                    prompt_tokens=0,
                    active_weights={"__HOLD__": 1.0},
                    model_id=self.coupler.model_id,
                )
            # Explicit `"unsteered"` zero-field behavior: exact base LLM, ZERO injection!
            res_u = self.coupler.generate_from_living_field(
                question,
                None,
                held=False,
                steering_mode="neither",
                strict_silent_hold=False,
                max_new_tokens=self.max_new_tokens,
                score_candidates=self.score_candidates,
            )
            self._prompt_token_history.append(res_u.prompt_tokens)
            sel_sid, sel_tok = _match_emitted_symbol(
                res_u.response_text, self.symbol_to_id, exclude_cue=cue_name
            )
            toks = (sel_tok,) if sel_tok is not None else ()
            return MouthBUtterance(
                held=False,
                text=res_u.response_text,
                tokens=toks,
                selected_symbol=sel_sid,
                selected_token=sel_tok,
                steering_mode="neither",
                readout_source="zero_field_unsteered",
                injected_early=False,
                injected_kv=False,
                prompt_tokens=res_u.prompt_tokens,
                active_weights=res_u.active_weights,
                sensed_z=res_u.sensed_z,
                sensed_peak_label=res_u.sensed_peak_label,
                sensed_coherence=res_u.sensed_coherence,
                candidate_logprobs=res_u.candidate_logprobs,
                model_id=self.coupler.model_id,
            )

        readout_source = "hops_gt_0_vector" if has_vec else "hops_0_site_support"
        res = self.coupler.generate_from_living_field(
            question,
            gated_field if has_vec else None,
            site_support=site_support if (not has_vec) else None,
            admission_site_to_symbol=eff_adm_map if (not has_vec) else None,
            held=False,
            steering_mode=self.steering_mode,
            strict_silent_hold=True,
            max_new_tokens=self.max_new_tokens,
            coupling_gamma=self.coupling_gamma,
            kv_blend=self.kv_blend,
            score_candidates=self.score_candidates,
        )
        if res.held:
            return MouthBUtterance(
                held=True,
                text="",
                tokens=(),
                selected_symbol=None,
                selected_token=None,
                steering_mode=self.steering_mode,
                readout_source="zero_field_hold",
                injected_early=False,
                injected_kv=False,
                prompt_tokens=0,
                active_weights=res.active_weights,
                model_id=self.coupler.model_id,
            )

        self._prompt_token_history.append(res.prompt_tokens)
        # HONEST DECODING: extract symbol STRICTLY from the frozen LLM's own generated answer line!
        sel_sid, sel_tok = _match_emitted_symbol(
            res.response_text, self.symbol_to_id, exclude_cue=cue_name
        )
        toks = (sel_tok,) if sel_tok is not None else ()
        return MouthBUtterance(
            held=False,
            text=res.response_text,
            tokens=toks,
            selected_symbol=sel_sid,
            selected_token=sel_tok,
            steering_mode=self.steering_mode,
            readout_source=readout_source,
            injected_early=res.injected_early,
            injected_kv=res.injected_kv,
            prompt_tokens=res.prompt_tokens,
            active_weights=res.active_weights,
            sensed_z=res.sensed_z,
            sensed_peak_label=res.sensed_peak_label,
            sensed_coherence=res.sensed_coherence,
            candidate_logprobs=res.candidate_logprobs,
            model_id=self.coupler.model_id,
        )
