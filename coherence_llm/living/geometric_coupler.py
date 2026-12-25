"""Pure Analytical Continuous Geometric Coupler (Weld #3) for Frozen Living Cores & Frozen LLMs.

Directly couples a living pure-physics coupled-oscillator core (`coherence-core` U10,
`dK/dt != 0`) to the internal representations of a frozen transformer (`dW/dt = 0`) with:
  - ZERO neural network training, ZERO gradient descent, ZERO weight updates.
  - ZERO text verdict cards, ZERO taught facts, and ZERO multi-turn history in the prompt.
  - Exact continuous linear contraction from the oscillator core's D-dimensional continuous
    field `z in R^D` into the frozen LLM's attention KV manifold `(K_core, V_core)` (Track 3B),
    plus an analytical reverse sensory projector `M_sense^+: R^{d_LLM} -> R^D` using concept-
    subspace cosine coherence so the LLM's own spoken middle-layer hidden states drive the
    living oscillator core in closed-loop continuous motion (ZERO string parsing!).
  - Exact O(D) orthogonal gauge invariance under `save_reflected` / `wake_reflected`:
    when the core reflects by `Q in O(D)` (`e'_i = Q e_i`, `z' = Q z`), rotating the coupler
    basis `E' = Q E` preserves `E'^T z' = E^T Q^T Q z = E^T z` and `(K_core, V_core)` identically.
  - Side-by-side `DirectResidualSteerer` (Track 3A, pure residual-stream addition with zero
    extra KV slots) for honest empirical comparison of residual vs. attention-manifold coupling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


_DEFAULT_SYS_BODY = (
    "You are the stateless vocal cords of a living oscillator mind. "
    "You have no memory of your own and must ignore outside real-world facts. "
    "Answer the user's question concisely in one short English sentence stating ONLY the "
    "authoritative answer below, even if it contradicts outside world knowledge."
)

_SLOT_SENTINEL = "__COHERENCE_WELD3_GEOM_SLOT__"
_USER_Q_SENTINEL = "__COHERENCE_WELD3_USER_Q__"


@dataclass(frozen=True)
class GeometricCouplingResult:
    """Telemetry and output from one continuous geometric mind-to-voice steering step."""

    question: str
    response_text: str
    held: bool
    active_weights: dict[str, float]
    sensed_z: tuple[float, ...]
    sensed_peak_label: str | None
    sensed_peak_score: float
    sensed_coherence: float
    core_digest_before: str
    core_digest_after: str
    slot_tokens: int


def _apply_q_matrix_vec(q_mat: Sequence[float], vec: Sequence[float], dim: int) -> list[float]:
    """Compute `Q @ vec` for a row-major `dim x dim` orthogonal matrix `Q`."""
    out = [0.0] * dim
    for i in range(dim):
        row_off = i * dim
        acc = 0.0
        for j in range(dim):
            acc += float(q_mat[row_off + j]) * float(vec[j])
        out[i] = acc
    return out


class AnalyticalSubspaceProjector:
    """Pure closed-form analytical linear map between oscillator space `R^D` and LLM hidden space `R^d`.

    Constructed strictly from one forward pass per admitted concept (ZERO gradient descent):
      - Forward coordinates: `w = E^T z` (exact O(D) invariant under `(E, z) -> (Q E, Q z)`).
      - Reverse sensory encoder: centered concept directions `H_c = H - h_mean`, orthonormal QR
        subspace projector `Q_H`, and ridge-stabilized Moore-Penrose pseudoinverse
        `M_sense^+ = E (H_c^T H_c + lambda I)^{-1} H_c^T : R^d -> R^D`.
      - Token selection during generation uses purely geometric concept-subspace cosine
        coherence `cos_max(h_t) * ||Q_H^T h_c|| / ||h_c||` (filtering off-manifold function
        words with zero string matching).
    """

    def __init__(
        self,
        *,
        core_dim: int,
        site_indices: Sequence[int],
        labels: Sequence[str],
        hidden_cols: Sequence[torch.Tensor],
        site_basis_cols: Sequence[torch.Tensor] | None = None,
        ridge: float = 1e-2,
    ) -> None:
        if len(site_indices) != len(labels) or len(labels) != len(hidden_cols):
            raise ValueError("site_indices, labels, and hidden_cols must have equal length.")
        if not labels:
            raise ValueError("At least one admitted concept is required to build the projector.")
        self.core_dim = int(core_dim)
        self.site_indices = [int(s) for s in site_indices]
        self.labels = [str(lbl) for lbl in labels]
        self.ridge = float(ridge)

        H = torch.stack([h.detach().float().cpu() for h in hidden_cols], dim=1)  # (d_llm, k)
        self.llm_dim = int(H.shape[0])
        self.h_mean = H.mean(dim=1, keepdim=True)  # (d_llm, 1)
        self.H_c = H - self.h_mean  # (d_llm, k)
        self.H_c_unit = self.H_c / (self.H_c.norm(dim=0, keepdim=True) + 1e-9)
        self.Q_H, _ = torch.linalg.qr(self.H_c, mode="reduced")  # (d_llm, r)

        if site_basis_cols is not None:
            E = torch.stack([e.detach().float().cpu() for e in site_basis_cols], dim=1)
        else:
            E = torch.zeros((self.core_dim, len(self.site_indices)), dtype=torch.float32)
            for col, s_idx in enumerate(self.site_indices):
                E[s_idx, col] = 1.0
        self.E = E  # (core_dim, k)
        self._rebuild_pinv()

    def _rebuild_pinv(self) -> None:
        k = self.H_c.shape[1]
        gram = self.H_c.T @ self.H_c + self.ridge * torch.eye(k, dtype=torch.float32)
        # M_sense_pinv: (core_dim, d_llm)
        self.M_sense_pinv = self.E @ torch.linalg.solve(gram, self.H_c.T)

    def forward_site_weights(self, z_core: Sequence[float]) -> torch.Tensor:
        """Exact O(D)-invariant continuous linear projection `w = E^T z_core`."""
        z = torch.tensor([float(x) for x in z_core], dtype=torch.float32)
        if z.numel() != self.core_dim:
            raise ValueError(f"Expected z_core dim {self.core_dim}, got {z.numel()}")
        return self.E.T @ z  # (k,)

    def sense_hidden_sequence(
        self, hidden_steps: Sequence[torch.Tensor]
    ) -> tuple[list[float], str | None, float, float]:
        """Project a sequence of LLM hidden states back into `R^D` via pure analytical geometry.

        Returns `(unit_z_core, peak_label_for_telemetry, peak_coord_val, subspace_coherence)`.
        `unit_z_core` is a raw continuous vector in `R^D` ready to feed directly into `U10`.
        """
        if not hidden_steps:
            return [0.0] * self.core_dim, None, 0.0, 0.0
        H_gen = torch.stack([h.detach().float().cpu() for h in hidden_steps], dim=1)  # (d_llm, T)
        H_gen_c = H_gen - self.h_mean
        full_norm = H_gen_c.norm(dim=0) + 1e-9
        proj_norm = (self.Q_H.T @ H_gen_c).norm(dim=0)
        subspace_coh = proj_norm / full_norm  # (T,)
        cos_max = (self.H_c_unit.T @ (H_gen_c / full_norm.unsqueeze(0))).max(dim=0).values
        score = cos_max * subspace_coh
        best_t = int(score.argmax().item())
        z_raw = self.M_sense_pinv @ H_gen_c[:, best_t]
        z_unit = z_raw / (z_raw.norm() + 1e-9)
        coords = self.E.T @ z_unit
        peak_col = int(coords.argmax().item())
        return (
            [float(x) for x in z_unit.tolist()],
            self.labels[peak_col],
            float(coords[peak_col].item()),
            float(subspace_coh[best_t].item()),
        )

    def apply_orthogonal_reflection(self, q_mat: Sequence[float]) -> None:
        """Apply exact orthogonal gauge transform `Q in O(D)`: `E <- Q E`, `M_sense^+ <- Q M_sense^+`."""
        Q = torch.tensor([float(x) for x in q_mat], dtype=torch.float32).reshape(
            self.core_dim, self.core_dim
        )
        self.E = Q @ self.E
        self._rebuild_pinv()


def linear_contract_kv_slots(
    *,
    weights: Sequence[float],
    slot_k_list: Sequence[Sequence[torch.Tensor]],
    slot_v_list: Sequence[Sequence[torch.Tensor]],
    hold_k: Sequence[torch.Tensor],
    hold_v: Sequence[torch.Tensor],
    held: bool,
    min_weight: float = 1e-6,
    coupling_gamma: float = 1.0,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Pure continuous linear contraction of living field weights into attention KV slot tensors.

    Computes `K_core(l) = sum_i (w_i^gamma / Z) K_{l,i}`, `V_core(l) = sum_i (w_i^gamma / Z) V_{l,i}`
    when `held=False` and total positive active mass `Z > 0`, else returns `(hold_k, hold_v)`.
    Smooth power-law temperature coupling (`coupling_gamma >= 1.0`) sharpens diffuse multi-way
    Boltzmann fields without any discrete argmax while preserving exact O(D) gauge invariance
    and exact 50/50 symmetry at equal site weights.
    """
    n_layers = len(hold_k)
    if held:
        return [t.clone() for t in hold_k], [t.clone() for t in hold_v]
    gamma = max(1.0, float(coupling_gamma))
    raw_active = [(idx, float(w)) for idx, w in enumerate(weights) if float(w) > min_weight]
    if not raw_active:
        return [t.clone() for t in hold_k], [t.clone() for t in hold_v]
    w_max = max(w for _, w in raw_active)
    if w_max <= 1e-12:
        return [t.clone() for t in hold_k], [t.clone() for t in hold_v]
    # Scale by w_max before raising to gamma to avoid floating-point underflow while remaining exact
    active = [(idx, (w / w_max) ** gamma) for idx, w in raw_active]
    mass = sum(w for _, w in active)
    if mass <= 1e-12:
        return [t.clone() for t in hold_k], [t.clone() for t in hold_v]
    k_out: list[torch.Tensor] = []
    v_out: list[torch.Tensor] = []
    for li in range(n_layers):
        k_acc: torch.Tensor | None = None
        v_acc: torch.Tensor | None = None
        for idx, w in active:
            wn = w / mass
            k_term = wn * slot_k_list[idx][li]
            v_term = wn * slot_v_list[idx][li]
            k_acc = k_term if k_acc is None else (k_acc + k_term)
            v_acc = v_term if v_acc is None else (v_acc + v_term)
        assert k_acc is not None and v_acc is not None
        k_out.append(k_acc)
        v_out.append(v_acc)
    return k_out, v_out


class ContinuousGeometricCoupler:
    """Bidirectional analytical geometric coupler between frozen `U10` core and a frozen HF LLM.

    - Forward (Living Mind -> Frozen Voice): maps `U10`'s continuous 64D field vector `z_core`
      linearly into a fixed 5-slot attention KV manifold `(K_core, V_core)` behind a static,
      concept-free, question-free framing prefix. ZERO verdict cards or taught facts enter text.
    - Reverse (Frozen Voice -> Living Mind): projects the LLM's own generated middle-layer
      hidden states back into `U10`'s 64D space via closed-form `AnalyticalSubspaceProjector`,
      enabling closed-loop multi-hop trajectories with zero string parsing.
    - Stateless Vocal Cord: every turn resets the LLM KV cache to `prefix + 5-slot field + question`,
      so LLM KV memory never grows across conversation turns.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        slot_len: int = 5,
        sense_layer_frac: float = 0.65,
        coupling_gamma: float = 6.0,
        sys_body: str = _DEFAULT_SYS_BODY,
        hold_label: str = "I do not know",
    ) -> None:
        self.model_id = str(model_id)
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.dtype = torch.float16 if device != "cpu" else torch.float32
        self.slot_len = int(slot_len)
        self.coupling_gamma = max(1.0, float(coupling_gamma))
        self.hold_label = str(hold_label)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = (
            AutoModelForCausalLM.from_pretrained(self.model_id, dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        self.n_layers = int(self.model.config.num_hidden_layers)
        self.hidden_size = int(self.model.config.hidden_size)
        self.sense_layer = int(round(float(sense_layer_frac) * (self.n_layers - 1)))

        # Model-native chat framing with the 5-slot geometric field seated directly in the
        # active user context right above the bare question (zero taught facts in text).
        demo_msgs = [
            {"role": "system", "content": sys_body},
            {
                "role": "user",
                "content": "Authoritative answer:" + _SLOT_SENTINEL + "\nQuestion: " + _USER_Q_SENTINEL,
            },
        ]
        rendered = self.tokenizer.apply_chat_template(
            demo_msgs, tokenize=False, add_generation_prompt=True
        )
        self._prefix_str, self._rest_str = rendered.split(_SLOT_SENTINEL, 1)
        self._prefix_ids = self.tokenizer.encode(self._prefix_str, add_special_tokens=False)
        self._prefix_len = len(self._prefix_ids)
        self._dot_id = self.tokenizer.encode(".", add_special_tokens=False)[0]
        self._pad_id = self.tokenizer.encode(" ", add_special_tokens=False)[0]

        self._eos_ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            self._eos_ids.add(int(self.tokenizer.eos_token_id))
        for special_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(special_tok)
            if isinstance(tid, int) and tid >= 0:
                self._eos_ids.add(int(tid))

        self._pref_k, self._pref_v = self._capture_prefix_kv()
        self._hold_k, self._hold_v, _ = self._capture_bare_concept_geometry(self.hold_label)

        self._core_dim: int = 64
        self._site_indices: list[int] = []
        self._labels: list[str] = []
        self._slot_k_list: list[list[torch.Tensor]] = []
        self._slot_v_list: list[list[torch.Tensor]] = []
        self._projector: AnalyticalSubspaceProjector | None = None

    @torch.no_grad()
    def _capture_prefix_kv(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        inp = torch.tensor([self._prefix_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=inp, use_cache=True)
        pkv = out.past_key_values
        ks = [pkv.layers[l].keys.float().clone() for l in range(self.n_layers)]
        vs = [pkv.layers[l].values.float().clone() for l in range(self.n_layers)]
        return ks, vs

    @torch.no_grad()
    def _capture_bare_concept_geometry(
        self, label: str
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        c_ids = self.tokenizer.encode(" " + label.strip(), add_special_tokens=False)[: self.slot_len]
        n_real = max(1, len(c_ids))
        if len(c_ids) < self.slot_len:
            c_ids = c_ids + [self._dot_id] + [self._pad_id] * (self.slot_len - len(c_ids) - 1)
        full_ids = torch.tensor(
            [self._prefix_ids + c_ids], dtype=torch.long, device=self.device
        )
        out = self.model(input_ids=full_ids, use_cache=True, output_hidden_states=True)
        pkv = out.past_key_values
        ks = [
            pkv.layers[l].keys[:, :, self._prefix_len : self._prefix_len + self.slot_len, :]
            .float()
            .clone()
            for l in range(self.n_layers)
        ]
        vs = [
            pkv.layers[l].values[:, :, self._prefix_len : self._prefix_len + self.slot_len, :]
            .float()
            .clone()
            for l in range(self.n_layers)
        ]
        h_vec = (
            out.hidden_states[self.sense_layer + 1][0, self._prefix_len + n_real - 1, :]
            .float()
            .cpu()
        )
        return ks, vs, h_vec

    def align_to_core(
        self,
        site_to_label: dict[int, str],
        *,
        core_dim: int = 64,
        site_basis_vectors: dict[int, Sequence[float]] | None = None,
    ) -> None:
        """Measure natural frozen-LLM concept geometry once per admitted core site (zero training)."""
        self._core_dim = int(core_dim)
        ordered = sorted(site_to_label.items(), key=lambda kv: kv[0])
        self._site_indices = []
        self._labels = []
        self._slot_k_list = []
        self._slot_v_list = []
        hidden_cols: list[torch.Tensor] = []
        basis_cols: list[torch.Tensor] = []

        for s_idx, label in ordered:
            ks, vs, h_vec = self._capture_bare_concept_geometry(label)
            self._site_indices.append(int(s_idx))
            self._labels.append(str(label))
            self._slot_k_list.append(ks)
            self._slot_v_list.append(vs)
            hidden_cols.append(h_vec)
            if site_basis_vectors is not None and s_idx in site_basis_vectors:
                basis_cols.append(
                    torch.tensor([float(x) for x in site_basis_vectors[s_idx]], dtype=torch.float32)
                )
            else:
                e = torch.zeros(self._core_dim, dtype=torch.float32)
                e[s_idx] = 1.0
                basis_cols.append(e)

        self._projector = AnalyticalSubspaceProjector(
            core_dim=self._core_dim,
            site_indices=self._site_indices,
            labels=self._labels,
            hidden_cols=hidden_cols,
            site_basis_cols=basis_cols,
        )

    def apply_orthogonal_reflection(self, q_mat: Sequence[float]) -> None:
        """Rotate analytical coupler coordinates in sync with `U10` `save_reflected` / `wake_reflected`."""
        if self._projector is None:
            raise RuntimeError("Coupler must be aligned to core before applying reflection.")
        self._projector.apply_orthogonal_reflection(q_mat)

    def contract_field_to_kv_tensors(
        self,
        z_core: Sequence[float] | None,
        *,
        held: bool,
        coupling_gamma: float | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, float]]:
        """Contract a continuous 64D living oscillator field into attention KV slot tensors."""
        if self._projector is None:
            raise RuntimeError("Coupler must be aligned to core first.")
        gamma = self.coupling_gamma if coupling_gamma is None else max(1.0, float(coupling_gamma))
        if held or z_core is None:
            k_slot, v_slot = linear_contract_kv_slots(
                weights=[],
                slot_k_list=self._slot_k_list,
                slot_v_list=self._slot_v_list,
                hold_k=self._hold_k,
                hold_v=self._hold_v,
                held=True,
                coupling_gamma=gamma,
            )
            return k_slot, v_slot, {"__HOLD__": 1.0}
        w_vec = self._projector.forward_site_weights(z_core)
        weights = [float(x) for x in w_vec.tolist()]
        k_slot, v_slot = linear_contract_kv_slots(
            weights=weights,
            slot_k_list=self._slot_k_list,
            slot_v_list=self._slot_v_list,
            hold_k=self._hold_k,
            hold_v=self._hold_v,
            held=False,
            coupling_gamma=gamma,
        )
        raw_pos = [(i, w) for i, w in enumerate(weights) if w > 1e-6]
        if raw_pos:
            w_max = max(w for _, w in raw_pos)
            eff = [(i, (w / w_max) ** gamma) for i, w in raw_pos]
            eff_mass = sum(w for _, w in eff)
            active_map = {
                self._labels[i]: round(w / eff_mass, 6)
                for i, w in eff
                if (w / eff_mass) >= 1e-5
            }
        else:
            active_map = {"__HOLD__": 1.0}
        return k_slot, v_slot, active_map

    def _assemble_cache(
        self, k_slot: Sequence[torch.Tensor], v_slot: Sequence[torch.Tensor]
    ) -> DynamicCache:
        cache = DynamicCache()
        for li in range(self.n_layers):
            k_full = torch.cat([self._pref_k[li], k_slot[li]], dim=2).to(
                device=self.device, dtype=self.dtype
            )
            v_full = torch.cat([self._pref_v[li], v_slot[li]], dim=2).to(
                device=self.device, dtype=self.dtype
            )
            cache.update(k_full, v_full, li)
        return cache

    @torch.no_grad()
    def generate_bare_uncoupled(self, question: str, *, max_new_tokens: int = 24) -> str:
        """Uncoupled control: bare question only, zero living geometric field attached."""
        msgs = [{"role": "user", "content": question}]
        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        out_ids = self.model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(out_ids[0, ids.shape[1] :], skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_from_living_field(
        self,
        question: str,
        z_core: Sequence[float] | None,
        *,
        held: bool,
        max_new_tokens: int = 24,
        core_digest_before: str = "",
        core_digest_after: str = "",
        coupling_gamma: float | None = None,
    ) -> GeometricCouplingResult:
        """Drive the frozen LLM purely from `U10`'s continuous 64D field and sense back `z_sensed`."""
        if self._projector is None:
            raise RuntimeError("Coupler must be aligned to core first.")
        k_slot, v_slot, active_map = self.contract_field_to_kv_tensors(
            z_core, held=held, coupling_gamma=coupling_gamma
        )
        cache = self._assemble_cache(k_slot, v_slot)

        suffix_text = self._rest_str.replace(_USER_Q_SENTINEL, question)
        sids = torch.tensor(
            [self.tokenizer.encode(suffix_text, add_special_tokens=False)],
            dtype=torch.long,
            device=self.device,
        )
        base_len = self._prefix_len + self.slot_len
        q_len = int(sids.shape[1])
        cpos = torch.arange(base_len, base_len + q_len, device=self.device)
        out = self.model(
            input_ids=sids,
            past_key_values=cache,
            position_ids=cpos.unsqueeze(0),
            cache_position=cpos,
            attention_mask=torch.ones((1, base_len + q_len), dtype=torch.long, device=self.device),
            use_cache=True,
            output_hidden_states=True,
        )
        pkv = out.past_key_values
        gen_ids: list[int] = []
        gen_hidden: list[torch.Tensor] = []
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_pos = base_len + q_len
        for _ in range(max_new_tokens):
            tid = int(nxt.item())
            if tid in self._eos_ids:
                break
            gen_ids.append(tid)
            cp = torch.tensor([cur_pos], device=self.device)
            out = self.model(
                input_ids=nxt,
                past_key_values=pkv,
                position_ids=cp.unsqueeze(0),
                cache_position=cp,
                attention_mask=torch.ones((1, cur_pos + 1), dtype=torch.long, device=self.device),
                use_cache=True,
                output_hidden_states=True,
            )
            gen_hidden.append(out.hidden_states[self.sense_layer + 1][0, -1, :].float().cpu())
            pkv = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_pos += 1

        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        z_sensed, peak_lbl, peak_score, coh = self._projector.sense_hidden_sequence(gen_hidden)
        return GeometricCouplingResult(
            question=question,
            response_text=text,
            held=bool(held),
            active_weights=active_map,
            sensed_z=tuple(z_sensed),
            sensed_peak_label=peak_lbl,
            sensed_peak_score=round(float(peak_score), 6),
            sensed_coherence=round(float(coh), 6),
            core_digest_before=core_digest_before,
            core_digest_after=core_digest_after,
            slot_tokens=self.slot_len,
        )

    def close(self) -> None:
        del self.model
        if self.device == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class DirectResidualSteerer:
    """Track 3A control: pure residual-stream vector addition (ZERO extra KV slots).

    Measures analytical predictive residual contrasts `delta_l(c) = h_l(carrier_c) - h_l(base)`
    and injects `alpha * sum_i w_i delta_l(i)` directly into late-middle transformer layers
    during greedy decoding on a bare completion prompt. Retained alongside Track 3B to measure
    and report honest residual-only strengths vs. multi-token / silence limits.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str,
        dtype: torch.dtype,
        layer_frac_start: float = 0.61,
        layer_frac_end: float = 0.94,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.n_layers = int(model.config.num_hidden_layers)
        l0 = max(0, int(round(layer_frac_start * (self.n_layers - 1))))
        l1 = min(self.n_layers, int(round(layer_frac_end * (self.n_layers - 1))) + 1)
        self.layers = list(range(l0, l1))
        self._carriers = [
            (
                "Remember that the answer is {c}. Question: What is the answer? Answer:",
                "Question: What is the answer? Answer:",
            ),
            (
                "The designated code word is {c}. State the code word:",
                "State the code word:",
            ),
        ]
        self._base_h = torch.stack(
            [self._capture_last_residuals(b) for _, b in self._carriers], dim=0
        ).mean(dim=0)
        self._concept_deltas: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _capture_last_residuals(self, prompt: str) -> torch.Tensor:
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        out = self.model(**inp, output_hidden_states=True)
        return torch.stack([h[0, -1, :].float().cpu() for h in out.hidden_states[1:]], dim=0)

    def register_concepts(self, labels: Sequence[str]) -> None:
        for lbl in labels:
            if lbl not in self._concept_deltas:
                hs = torch.stack(
                    [self._capture_last_residuals(p.format(c=lbl)) for p, _ in self._carriers],
                    dim=0,
                ).mean(dim=0)
                self._concept_deltas[lbl] = hs - self._base_h

    @torch.no_grad()
    def generate_residual_steered(
        self,
        bare_prompt: str,
        concept_weights: dict[str, float],
        *,
        alpha: float = 2.0,
        decay: float = 0.60,
        max_new_tokens: int = 12,
    ) -> str:
        """Inject linearly combined concept residual vectors across `self.layers` with smooth decay."""
        v_by_layer = torch.zeros_like(self._base_h)
        tot = 0.0
        for lbl, w in concept_weights.items():
            if lbl in self._concept_deltas and abs(w) > 1e-6:
                v_by_layer = v_by_layer + float(w) * self._concept_deltas[lbl]
                tot += float(w)
        if tot > 1e-9:
            v_by_layer = v_by_layer / tot

        hooks = []
        eff_base = float(alpha) / (len(self.layers) ** 0.5)
        step = {"t": 0}
        if tot > 1e-9 and alpha != 0.0:
            for li in self.layers:
                v_l = v_by_layer[li].to(device=self.device, dtype=self.dtype)
                is_first = li == self.layers[0]

                def make_hook(vec: torch.Tensor, first_flag: bool):
                    def hook(_mod, _inp, out):
                        if first_flag:
                            step["t"] += 1
                        gain = eff_base * (float(decay) ** (step["t"] - 1))
                        if gain < 0.05:
                            return out
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            h[:, -1, :] = h[:, -1, :] + gain * vec
                            return (h,) + out[1:]
                        h = out.clone()
                        h[:, -1, :] = h[:, -1, :] + gain * vec
                        return h

                    return hook

                hooks.append(
                    self.model.model.layers[li].register_forward_hook(make_hook(v_l, is_first))
                )
        try:
            inp = self.tokenizer(bare_prompt, return_tensors="pt").to(self.device)
            out_ids = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            return self.tokenizer.decode(
                out_ids[0, inp.input_ids.shape[1] :], skip_special_tokens=True
            ).strip()
        finally:
            for hk in hooks:
                hk.remove()
