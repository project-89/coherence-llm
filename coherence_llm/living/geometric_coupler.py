"""Pure Analytical Continuous Geometric Coupler (Stage 3B · `Apache-2.0`) for Living Cores & Frozen LLMs.

Directly couples a living pure-physics coupled-oscillator core (`coherence-core` `U12`,
`dK/dt != 0`) to the internal representations of ANY frozen HuggingFace causal transformer
(`dW/dt = 0`, zero gradient descent, zero backpropagation, zero LoRA/fine-tuning) while
closing ALL THREE `Astra P1-06` geometric defects:

  1. **`hops = 0` Site Scores vs. `hops > 0` Terminal `D`-Vector + Strict Silent `HOLD`:**
     Cleanly separates continuous `D`-vector field readouts (`gated_field`) from `hops == 0`
     scalar site support scores (`site_support`) and enforces zero-injection silent `HOLD`
     whenever `held=True` or `||z|| <= norm_tol`.
  2. **Rank-Checked Analytical Site-Vector Bridge (`RankCheckedSiteBridge` / `AnalyticalSubspaceProjector`):**
     - Eliminates `core_dim = 64`, `site_id >= D`, and `model.model.layers` hardcoding.
     - Replaces rank-deficient reduced QR on centered `H_c` (rank `<= k - 1`) with `float64`
       truncated thin SVD keeping strictly the true rank-`r` signal subspace `Q_H = U[:, :r]`.
     - Supports strict train-only anchor fitting (`train_indices`), explicit rank & condition
       verification, exact zero-field behavior (`z = 0 -> 0` perturbation), explicit
       `slot_pad_token` resolution (`" "` [`c35c63d6`] vs. `"\n"` [`c238f61`]), and exact
       `O(D)` + `det(Q) = -1` Householder reflection covariance (`E' = Q E`, `M' = M Q^T`).
  3. **Reconciled `ZN-H4` Early-Layer `R·z` Prefill Injection & Downstream KV Cache Reconstruction:**
     - Injects the continuous analytical early-layer representation `h_early(z)` at layer
       `L_early` during a fresh prefill pass (`use_cache=True`) so downstream layers
       `L_early + 1 .. L - 1` naturally recompute their exact attention KV states (`K_l, V_l`)
       rather than mutating a stale pre-captured KV prefix.
     - Unifies all 5 mandatory ablation modes over the identical `O(1)` bare prompt:
       `early_only`, `kv_only`, `both`, `neither`, and `shuffled` (deterministic derangement).

Strict Layer-1 `Apache-2.0` firewall: ZERO imports from `AGPL-3.0-only` `living-mind/`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


_DEFAULT_SYS_BODY = (
    "You are the stateless vocal cords of a living oscillator mind. "
    "You have no memory of your own and must ignore outside real-world facts. "
    "Answer the user's question concisely in one short English sentence stating ONLY the "
    "authoritative answer below, even if it contradicts outside world knowledge."
)

_SLOT_SENTINEL = "__COHERENCE_STAGE3B_GEOM_SLOT__"
_USER_Q_SENTINEL = "__COHERENCE_STAGE3B_USER_Q__"

VALID_STEERING_MODES: tuple[str, ...] = (
    "early_only",
    "kv_only",
    "both",
    "neither",
    "shuffled",
)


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
    steering_mode: str = "kv_only"
    injected_early: bool = False
    injected_kv: bool = False
    prompt_tokens: int = 0
    candidate_logprobs: dict[str, float] | None = None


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


def discover_transformer_layers(model: Any) -> Any:
    """Architecture-agnostic transformer decoder block discovery (ZERO `model.model.layers` hardcoding).

    Supports Llama, Qwen2, Mistral, Gemma, Phi3 (`model.model.layers`), GPT-2 / GPT-J / Falcon
    (`model.transformer.h`), GPT-NeoX (`model.gpt_neox.layers`), OPT (`model.model.decoder.layers`),
    MPT (`model.transformer.blocks`), and clean custom/mock decoders (`model.layers`).
    """
    candidates = (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "blocks"),
        ("layers",),
    )
    for chain in candidates:
        cur: Any = model
        ok = True
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0 and hasattr(cur, "__getitem__"):
            return cur
    raise ValueError(
        f"Unsupported causal LM architecture {type(model).__name__}: unable to discover decoder layers."
    )


def extract_layer_hidden(output: Any) -> torch.Tensor:
    """Extract the hidden-state tensor from a decoder layer forward output (tensor or tuple)."""
    if isinstance(output, tuple):
        return output[0]
    return output


def replace_layer_hidden(output: Any, new_hidden: torch.Tensor) -> Any:
    """Return a decoder layer output with its hidden-state tensor replaced."""
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    return new_hidden


def extract_cache_kv(
    past_key_values: Any,
    n_layers: int,
    *,
    start: int = 0,
    end: int | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Extract `(K_l, V_l)` slices cleanly across transformers 4.x/5.x `DynamicCache` & tuple caches."""
    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    sl = slice(start, end)
    if hasattr(past_key_values, "layers") and past_key_values.layers is not None:
        for li in range(n_layers):
            layer_c = past_key_values.layers[li]
            ks.append(layer_c.keys[:, :, sl, :].detach().float().cpu().clone())
            vs.append(layer_c.values[:, :, sl, :].detach().float().cpu().clone())
        return ks, vs
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for li in range(n_layers):
            ks.append(past_key_values.key_cache[li][:, :, sl, :].detach().float().cpu().clone())
            vs.append(past_key_values.value_cache[li][:, :, sl, :].detach().float().cpu().clone())
        return ks, vs
    for li in range(n_layers):
        k_l, v_l = past_key_values[li]
        ks.append(k_l[:, :, sl, :].detach().float().cpu().clone())
        vs.append(v_l[:, :, sl, :].detach().float().cpu().clone())
    return ks, vs


def build_dynamic_cache(
    ks: Sequence[torch.Tensor],
    vs: Sequence[torch.Tensor],
    *,
    device: str | torch.device,
    dtype: torch.dtype,
) -> DynamicCache:
    """Build a fresh `DynamicCache` from per-layer `(K_l, V_l)` tensors."""
    cache = DynamicCache()
    for li, (k_t, v_t) in enumerate(zip(ks, vs)):
        cache.update(k_t.to(dtype=dtype).to(device=device), v_t.to(dtype=dtype).to(device=device), li)
    return cache


def deterministic_derangement(n: int, *, seed: int = 3101) -> tuple[int, ...]:
    """Deterministic derangement `pi` of `range(n)` guaranteeing `pi[i] != i` for all `i` (`n >= 2`)."""
    if n <= 0:
        return ()
    if n == 1:
        return (0,)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    for _ in range(64):
        perm = [int(x) for x in torch.randperm(n, generator=gen).tolist()]
        if all(perm[i] != i for i in range(n)):
            return tuple(perm)
    # Deterministic cyclic derangement fallback (always guaranteed fixed-point free for n >= 2)
    shift = 1 + (int(seed) % (n - 1))
    return tuple((i + shift) % n for i in range(n))


def default_early_layer_index(model: Any, n_layers: int) -> int:
    """Choose the `ZN-H4`-aligned early residual injection layer architecture-agnostically.

    - Llama-3.1-8B (`n_layers == 32`, `model_type == "llama"`): Layer `7` (exact `ZN-H4` pin).
    - Qwen2.5-7B (`n_layers == 28`, `model_type == "qwen2"`): Layer `8` (exact `ZN-H4` pin).
    - Generic decoder (`n_layers` arbitrary): `max(0, min(n_layers - 2, round(0.25 * n_layers)))`.
    """
    mtype = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    if mtype == "llama" and n_layers == 32:
        return 7
    if mtype == "qwen2" and n_layers == 28:
        return 8
    if n_layers <= 1:
        return 0
    return max(0, min(n_layers - 2, int(round(0.25 * n_layers))))


class AnalyticalSubspaceProjector:
    """Rank-checked closed-form analytical bridge between oscillator space `R^D` and LLM space `R^d`.

    Closes ALL `Astra P1-06` Defect-2 issues cleanly in `float64`:
      - Arbitrary `core_dim` (NEVER hardcoded to `64`) and arbitrary integer `site_indices`
        (NEVER indexes `E[site_id]` when actual admitted `site_basis_cols` are provided!).
      - Strict **train-only** fitting via optional `train_indices` (zero held-out leakage!).
      - Replaces rank-deficient reduced QR on centered `H_c` (whose rank is at most `k - 1`)
        with truncated thin SVD keeping strictly the true rank-`r` signal basis `Q_H = U[:, :r]`.
      - Explicitly checks finite nonzero norms, rank, and condition numbers (fail-closed!).
      - Exact zero-field behavior: `z = 0 => forward_site_weights(0) == 0` AND
        `project_early_hidden(0) == 0` (zero perturbation!).
      - Exact `O(D)` + `det(Q) = -1` Householder reflection covariance:
        under `Q in O(D)`, `E <- Q E`, `M_sense_pinv <- Q M_sense_pinv`, `M_early <- M_early Q^T`.
    """

    def __init__(
        self,
        *,
        core_dim: int,
        site_indices: Sequence[int],
        labels: Sequence[str],
        hidden_cols: Sequence[torch.Tensor],
        site_basis_cols: Sequence[torch.Tensor | Sequence[float]] | None = None,
        train_indices: Sequence[int] | None = None,
        ridge: float = 1e-2,
        rcond: float = 1e-6,
    ) -> None:
        if int(core_dim) <= 0:
            raise ValueError(f"core_dim must be positive, got {core_dim}")
        if len(site_indices) != len(labels) or len(labels) != len(hidden_cols):
            raise ValueError("site_indices, labels, and hidden_cols must have equal length.")
        if not labels:
            raise ValueError("At least one admitted concept is required to build the projector.")
        if float(ridge) < 0.0 or not math.isfinite(float(ridge)):
            raise ValueError(f"ridge must be finite and >= 0, got {ridge}")
        if float(rcond) <= 0.0 or not math.isfinite(float(rcond)):
            raise ValueError(f"rcond must be finite and > 0, got {rcond}")

        self.core_dim = int(core_dim)
        self.site_indices = [int(s) for s in site_indices]
        self.labels = [str(lbl) for lbl in labels]
        self.ridge = float(ridge)
        self.rcond = float(rcond)
        n_total = len(self.labels)

        if train_indices is None:
            tr_idx = list(range(n_total))
        else:
            tr_idx = [int(i) for i in train_indices]
            if not tr_idx or len(set(tr_idx)) != len(tr_idx):
                raise ValueError("train_indices must be non-empty and contain distinct indices.")
            if any(i < 0 or i >= n_total for i in tr_idx):
                raise ValueError(f"train_indices out of bounds for n_total={n_total}: {tr_idx}")
        self.train_indices: tuple[int, ...] = tuple(tr_idx)

        h_list: list[torch.Tensor] = []
        for idx, h in enumerate(hidden_cols):
            ht = h.detach().cpu().to(dtype=torch.float64).reshape(-1)
            if not bool(torch.isfinite(ht).all().item()):
                raise ValueError(f"Non-finite hidden vector at column {idx}")
            h_list.append(ht)
        H_all = torch.stack(h_list, dim=1)  # (d_llm, n_total)
        self.llm_dim = int(H_all.shape[0])

        # Build site-vector matrix E: (core_dim, n_total) in float64 — NEVER assume site_id < core_dim!
        if site_basis_cols is not None:
            if len(site_basis_cols) != n_total:
                raise ValueError("site_basis_cols must have same length as site_indices.")
            e_list: list[torch.Tensor] = []
            for idx, e_raw in enumerate(site_basis_cols):
                et = (
                    e_raw.detach().cpu().to(dtype=torch.float64).reshape(-1)
                    if isinstance(e_raw, torch.Tensor)
                    else torch.tensor([float(x) for x in e_raw], dtype=torch.float64)
                )
                if et.numel() != self.core_dim:
                    raise ValueError(
                        f"site_basis_cols[{idx}] dim mismatch: expected {self.core_dim}, got {et.numel()}"
                    )
                if not bool(torch.isfinite(et).all().item()):
                    raise ValueError(f"Non-finite site vector at index {idx}")
                nrm = float(et.norm().item())
                if nrm <= 1e-12:
                    raise ValueError(f"Zero-norm site vector at index {idx} ({self.labels[idx]!r})")
                e_list.append(et)
            E = torch.stack(e_list, dim=1)
        else:
            if any(s < 0 or s >= self.core_dim for s in self.site_indices):
                raise ValueError(
                    f"site_indices contain values outside [0, {self.core_dim}) "
                    "without explicit site_basis_cols! Pass actual admitted site_vectors."
                )
            E = torch.zeros((self.core_dim, n_total), dtype=torch.float64)
            for col, s_idx in enumerate(self.site_indices):
                E[s_idx, col] = 1.0

        self.E: torch.Tensor = E  # (core_dim, n_total), float64
        self._update_site_geometry()

        # Fit hidden subspace strictly on TRAIN anchors via truncated thin SVD (zero nullspace QR bug!)
        H_tr = H_all[:, tr_idx]  # (d_llm, n_train)
        self.h_mean: torch.Tensor = H_tr.mean(dim=1, keepdim=True)  # (d_llm, 1)
        self.H_c_train: torch.Tensor = H_tr - self.h_mean  # (d_llm, n_train)
        self.H_c: torch.Tensor = H_all - self.h_mean  # (d_llm, n_total)
        col_norms = self.H_c.norm(dim=0, keepdim=True)
        self.H_c_unit: torch.Tensor = self.H_c / torch.clamp(col_norms, min=1e-12)

        if len(tr_idx) == 1:
            u0 = H_tr[:, 0:1]
            n0 = float(u0.norm().item())
            if n0 <= 1e-12:
                raise ValueError("Single training hidden vector has zero norm.")
            self.Q_H = u0 / n0
            self.hidden_rank = 1
            self.hidden_cond = 1.0
            self._u_r = self.Q_H
            self._s_r = torch.tensor([n0], dtype=torch.float64)
            self._vh_r = torch.ones((1, 1), dtype=torch.float64)
        else:
            U_h, S_h, Vh_h = torch.linalg.svd(self.H_c_train, full_matrices=False)
            s_max = float(S_h[0].item()) if S_h.numel() > 0 else 0.0
            if s_max <= 1e-12:
                raise ValueError(
                    "Degenerate centered hidden states (rank 0): all training anchor hidden states are identical."
                )
            rank_mask = S_h > (self.rcond * s_max)
            r_h = int(rank_mask.sum().item())
            # Centered k vectors span at most rank k - 1; truncated SVD drops the exact zero singular mode!
            if r_h <= 0:
                raise ValueError("Rank-checked SVD found zero valid hidden modes.")
            self.hidden_rank = r_h
            self.hidden_cond = float(S_h[0].item() / S_h[r_h - 1].item())
            self.Q_H = U_h[:, :r_h]  # (d_llm, r_h), strictly rank <= min(d_llm, n_train - 1)
            self._u_r = U_h[:, :r_h]
            self._s_r = S_h[:r_h]
            self._vh_r = Vh_h[:r_h, :]

        # Early-layer analytical linear operator (fitted via fit_early_injection_operator)
        self.early_slot_len: int = 0
        self.h_early_mean: torch.Tensor | None = None  # (slot_len, d_llm)
        self.M_early: torch.Tensor | None = None  # (slot_len, d_llm, core_dim)
        self._early_blocks_train: torch.Tensor | None = None  # (n_train, slot_len, d_llm)
        self._early_pinv_t: torch.Tensor | None = None  # (core_dim, n_train), cached (`Carbon P2-03`)
        self._early_ridge: float = 1e-3

        self._rebuild_operators()

    def _update_site_geometry(self) -> None:
        e_norms = self.E.norm(dim=0, keepdim=True)
        self.E_unit = self.E / torch.clamp(e_norms, min=1e-12)
        E_tr = self.E_unit[:, list(self.train_indices)]
        _, S_e, _ = torch.linalg.svd(E_tr, full_matrices=False)
        se_max = float(S_e[0].item()) if S_e.numel() > 0 else 0.0
        if se_max <= 1e-12:
            raise ValueError("Degenerate site_basis_cols: zero singular values.")
        r_e = int((S_e > (self.rcond * se_max)).sum().item())
        self.site_rank = r_e
        self.site_cond = float(S_e[0].item() / S_e[r_e - 1].item()) if r_e > 0 else float("inf")

    def _rebuild_operators(self) -> None:
        tr = list(self.train_indices)
        E_tr = self.E[:, tr]  # (core_dim, n_train)
        # Reverse sensory pseudoinverse strictly on truncated rank-r_h signal subspace!
        filt = self._s_r / (self._s_r * self._s_r + self.ridge)  # (r_h,)
        # M_sense_pinv: (core_dim, d_llm)
        self.M_sense_pinv = (E_tr @ self._vh_r.T) * filt.unsqueeze(0) @ self._u_r.T

        if self._early_blocks_train is not None:
            self._fit_early_from_stored()

    def _fit_early_from_stored(self) -> None:
        if self._early_blocks_train is None:
            raise RuntimeError("Early training hidden blocks are not initialized.")
        tr = list(self.train_indices)
        E_tr = self.E_unit[:, tr]  # (core_dim, n_train)
        # Solve (E_tr E_tr^T + lambda I_D) X = E_tr  =>  X = (E_tr E_tr^T + lambda I_D)^{-1} E_tr  (D, n_train)
        gram_d = E_tr @ E_tr.T + self._early_ridge * torch.eye(self.core_dim, dtype=torch.float64)
        pinv_t = torch.linalg.solve(gram_d, E_tr)  # (core_dim, n_train)
        # H_ec_tr: (n_train, slot_len, d_llm)
        h_mean = self._early_blocks_train.mean(dim=0)  # (slot_len, d_llm)
        h_ec = self._early_blocks_train - h_mean.unsqueeze(0)  # (n_train, slot_len, d_llm)
        # M_early[t, d_llm, core_dim] = sum_n h_ec[n, t, d_llm] * pinv_t[core_dim, n]
        m_early = torch.einsum("ntd,cn->tdc", h_ec, pinv_t)
        self._early_pinv_t = pinv_t
        self.h_early_mean = h_mean
        self.M_early = m_early
        self.early_slot_len = int(h_mean.shape[0])

    def train_shuffle_permutation(self, *, seed: int = 3101) -> tuple[int, ...]:
        """Generate an exact derangement directly over the training anchor population `len(train_indices)` (`P1-01`)."""
        return deterministic_derangement(len(self.train_indices), seed=seed)

    def fit_early_injection_operator(
        self,
        early_hidden_blocks: Sequence[torch.Tensor],
        *,
        ridge_early: float = 1e-3,
    ) -> None:
        """Fit the exact `O(D)`-covariant early-layer linear map `M_early: R^D -> R^{slot_len x d_llm}`
        strictly from TRAIN anchors (`self.train_indices`).

        Satisfies:
          - `project_early_hidden(0) == 0` (exact zero-field identity),
          - Under `Q in O(D)` (`det(Q) = +1` or `-1`), `M_early' = M_early @ Q^T`, so
            `M_early' @ (Q z) == M_early @ z` identically!
        """
        if len(early_hidden_blocks) != len(self.labels):
            raise ValueError(
                f"Expected {len(self.labels)} early hidden blocks, got {len(early_hidden_blocks)}"
            )
        tr = list(self.train_indices)
        blocks_tr: list[torch.Tensor] = []
        for idx in tr:
            bt = early_hidden_blocks[idx].detach().cpu().to(dtype=torch.float64)
            if bt.ndim == 1:
                bt = bt.unsqueeze(0)
            if bt.ndim != 2 or bt.shape[1] != self.llm_dim:
                raise ValueError(
                    f"Early hidden block {idx} must have shape (slot_len, {self.llm_dim}), got {tuple(bt.shape)}"
                )
            if not bool(torch.isfinite(bt).all().item()):
                raise ValueError(f"Non-finite early hidden block at index {idx}")
            blocks_tr.append(bt)
        self._early_blocks_train = torch.stack(blocks_tr, dim=0)  # (n_train, slot_len, d_llm)
        self._early_ridge = max(1e-8, float(ridge_early))
        self._fit_early_from_stored()

    def forward_site_weights(self, z_core: Sequence[float]) -> torch.Tensor:
        """Exact `O(D)`-invariant continuous linear projection `w = E_unit^T z_core` (`z = 0 -> w = 0`)."""
        z = torch.tensor([float(x) for x in z_core], dtype=torch.float64)
        if z.numel() != self.core_dim:
            raise ValueError(f"Expected z_core dim {self.core_dim}, got {z.numel()}")
        if not bool(torch.isfinite(z).all().item()):
            raise ValueError("Non-finite z_core vector.")
        if float(z.norm().item()) == 0.0:
            return torch.zeros(len(self.labels), dtype=torch.float64)
        return self.E_unit.T @ z  # (n_total,)

    def project_early_delta(
        self,
        z_core: Sequence[float],
        *,
        normalize_z: bool = True,
        norm_tol: float = 1e-10,
    ) -> torch.Tensor:
        """Project continuous `z_core in R^D` into early-layer delta `M_early @ z` (`(slot_len, d_llm)`).

        Guarantees EXACT zero perturbation whenever `||z_core|| <= norm_tol`.
        """
        if self.M_early is None or self.h_early_mean is None:
            raise RuntimeError("Early injection operator not fitted; call fit_early_injection_operator first.")
        z = torch.tensor([float(x) for x in z_core], dtype=torch.float64)
        if z.numel() != self.core_dim:
            raise ValueError(f"Expected z_core dim {self.core_dim}, got {z.numel()}")
        nrm = float(z.norm().item())
        if (not math.isfinite(nrm)) or nrm <= float(norm_tol):
            return torch.zeros_like(self.h_early_mean)
        z_eff = (z / nrm) if normalize_z else z
        return torch.einsum("tdc,c->td", self.M_early, z_eff)

    def project_early_hidden(
        self,
        z_core: Sequence[float],
        *,
        normalize_z: bool = True,
        norm_tol: float = 1e-10,
        block_permutation: Sequence[int] | None = None,
    ) -> torch.Tensor | None:
        """Compute `h_early_mean + M_early @ z_eff` (`(slot_len, d_llm)`), or `None` on zero field.

        When `block_permutation` (a fixed derangement `pi`) is supplied, uses the identically
        conditioned shuffled operator `M_early_shuf` fitting permuted training anchors.
        """
        if self.M_early is None or self.h_early_mean is None or self._early_blocks_train is None:
            raise RuntimeError("Early injection operator not fitted; call fit_early_injection_operator first.")
        z = torch.tensor([float(x) for x in z_core], dtype=torch.float64)
        if z.numel() != self.core_dim:
            raise ValueError(f"Expected z_core dim {self.core_dim}, got {z.numel()}")
        nrm = float(z.norm().item())
        if (not math.isfinite(nrm)) or nrm <= float(norm_tol):
            return None
        z_eff = (z / nrm) if normalize_z else z
        if block_permutation is None:
            return self.h_early_mean + torch.einsum("tdc,c->td", self.M_early, z_eff)
        # `P1-01` + `Carbon P2-03`: require exact bijection over training population `n_tr` (NEVER modulo-fold!)
        n_tr = int(self._early_blocks_train.shape[0])
        perm_idx = [int(x) for x in block_permutation]
        if len(perm_idx) != n_tr or set(perm_idx) != set(range(n_tr)):
            raise ValueError(
                f"block_permutation must be a bijection of range({n_tr}), "
                f"got len={len(perm_idx)} with {len(set(perm_idx))} distinct entries."
            )
        if self._early_pinv_t is None:
            raise RuntimeError("Cached early pseudoinverse missing; refit early injection operator.")
        blocks_shuf = self._early_blocks_train[perm_idx]
        h_mean = blocks_shuf.mean(dim=0)
        h_ec = blocks_shuf - h_mean.unsqueeze(0)
        m_shuf = torch.einsum("ntd,cn->tdc", h_ec, self._early_pinv_t)
        return h_mean + torch.einsum("tdc,c->td", m_shuf, z_eff)

    def sense_hidden_sequence(
        self, hidden_steps: Sequence[torch.Tensor]
    ) -> tuple[list[float], str | None, float, float]:
        """Project a sequence of LLM hidden states back into `R^D` using the rank-checked SVD basis `Q_H`."""
        if not hidden_steps:
            return [0.0] * self.core_dim, None, 0.0, 0.0
        H_gen = torch.stack(
            [h.detach().cpu().to(dtype=torch.float64).reshape(-1) for h in hidden_steps],
            dim=1,
        )  # (d_llm, T)
        H_gen_c = H_gen - self.h_mean
        full_norm = H_gen_c.norm(dim=0) + 1e-12
        proj_norm = (self.Q_H.T @ H_gen_c).norm(dim=0)
        subspace_coh = proj_norm / full_norm  # (T,)
        cos_max = (self.H_c_unit.T @ (H_gen_c / full_norm.unsqueeze(0))).max(dim=0).values
        score = cos_max * subspace_coh
        best_t = int(score.argmax().item())
        z_raw = self.M_sense_pinv @ H_gen_c[:, best_t]
        z_nrm = float(z_raw.norm().item())
        if z_nrm <= 1e-12:
            return [0.0] * self.core_dim, None, 0.0, float(subspace_coh[best_t].item())
        z_unit = z_raw / z_nrm
        coords = self.E_unit.T @ z_unit
        peak_col = int(coords.argmax().item())
        return (
            [float(x) for x in z_unit.tolist()],
            self.labels[peak_col],
            float(coords[peak_col].item()),
            float(subspace_coh[best_t].item()),
        )

    def apply_orthogonal_reflection(self, q_mat: Sequence[float] | torch.Tensor) -> None:
        """Apply exact orthogonal gauge transform `Q in O(D)` (`det(Q) = +1` or `-1`).

        Transforms `E <- Q E`, `M_sense_pinv <- Q M_sense_pinv`, `M_early <- M_early @ Q^T`.
        """
        if isinstance(q_mat, torch.Tensor):
            Q = q_mat.detach().cpu().to(dtype=torch.float64).reshape(self.core_dim, self.core_dim)
        else:
            Q = torch.tensor([float(x) for x in q_mat], dtype=torch.float64).reshape(
                self.core_dim, self.core_dim
            )
        ortho_err = float((Q.T @ Q - torch.eye(self.core_dim, dtype=torch.float64)).abs().max().item())
        if ortho_err > 1e-5:
            raise ValueError(f"q_mat is not orthogonal (max |Q^T Q - I| = {ortho_err:.3e})")
        self.E = Q @ self.E
        self._update_site_geometry()
        self._rebuild_operators()


# Stage 3B canonical alias highlighting rank-checked site-vector bridging
RankCheckedSiteBridge = AnalyticalSubspaceProjector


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
    """Pure continuous linear contraction of living field weights into attention KV slot tensors."""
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
        if k_acc is None or v_acc is None:
            raise RuntimeError("Empty KV contraction accumulator")
        k_out.append(k_acc)
        v_out.append(v_acc)
    return k_out, v_out


def linear_contract_early_blocks(
    *,
    weights: Sequence[float],
    early_blocks: Sequence[torch.Tensor],
    min_weight: float = 1e-6,
    coupling_gamma: float = 1.0,
) -> torch.Tensor | None:
    """Smooth continuous contraction of captured early-layer hidden blocks (`(slot_len, d_llm)`).

    Exact `O(D)` + `det(Q) = -1` invariant (uses weights `w = E_unit^T z`, zero argmax).
    Returns `None` whenever active positive mass is zero.
    """
    gamma = max(1.0, float(coupling_gamma))
    raw_active = [(idx, float(w)) for idx, w in enumerate(weights) if float(w) > min_weight]
    if not raw_active:
        return None
    w_max = max(w for _, w in raw_active)
    if w_max <= 1e-12:
        return None
    active = [(idx, (w / w_max) ** gamma) for idx, w in raw_active]
    mass = sum(w for _, w in active)
    if mass <= 1e-12:
        return None
    acc: torch.Tensor | None = None
    for idx, w in active:
        term = (w / mass) * early_blocks[idx].detach().cpu().to(dtype=torch.float64)
        acc = term if acc is None else (acc + term)
    return acc


def normalize_active_weight_map(
    weights: Sequence[float],
    labels: Sequence[str],
    *,
    coupling_gamma: float = 1.0,
    min_weight: float = 1e-6,
) -> dict[str, float]:
    """Compute normalized telemetry weight dictionary (zero discrete argmax)."""
    gamma = max(1.0, float(coupling_gamma))
    raw_pos = [(i, float(w)) for i, w in enumerate(weights) if float(w) > min_weight]
    if not raw_pos:
        return {"__HOLD__": 1.0}
    w_max = max(w for _, w in raw_pos)
    if w_max <= 1e-12:
        return {"__HOLD__": 1.0}
    eff = [(i, (w / w_max) ** gamma) for i, w in raw_pos]
    eff_mass = sum(w for _, w in eff)
    if eff_mass <= 1e-12:
        return {"__HOLD__": 1.0}
    return {
        str(labels[i]): round(w / eff_mass, 6)
        for i, w in eff
        if (w / eff_mass) >= 1e-5
    }


class ContinuousGeometricCoupler:
    """Bidirectional analytical geometric coupler between compiled `U12` and any frozen HF CausalLM.

    Supports BOTH preloaded `(model, tokenizer)` injection (for deterministic CPU mock testing
    and shared model lifecycles) AND offline local HF `model_id` loading (`local_files_only=True`).

    Unifies all 5 Stage 3B ablation modes cleanly over the identical `O(1)` bare prompt:
      - `"early_only"`: `ZN-H4` early-layer `R·z` prefill injection at `L_early` with full
        downstream KV cache reconstruction across `L_early + 1 .. L - 1` (NO stale KV prefix!).
      - `"kv_only"`: continuous attention-manifold KV-slot contraction `(K_slot, V_slot)`.
      - `"both"`: fresh early-layer `R·z` prefill + downstream KV reconstruction blended smoothly
        with `(K_slot, V_slot)` (`kv_blend` in `(0, 1)`).
      - `"neither"`: unsteered frozen base LLM on the identical `O(1)` bare prompt.
      - `"shuffled"`: deterministic derangement-permuted core-to-LLM alignment control.
    """

    def __init__(
        self,
        model_id: str | None = None,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        local_files_only: bool = True,
        slot_len: int = 12,
        slot_pad_token: str = "\n",
        use_chat_template: bool = False,
        early_layer_idx: int | None = None,
        sense_layer_frac: float = 0.65,
        coupling_gamma: float = 6.0,
        kv_blend: float = 0.5,
        early_projection_mode: str = "linear_operator",
        sys_body: str = _DEFAULT_SYS_BODY,
        hold_label: str = "I do not know",
    ) -> None:
        if model is None and model_id is None:
            raise ValueError("Either model_id or (model, tokenizer) must be provided.")
        if model is not None and tokenizer is None:
            raise ValueError("tokenizer must be supplied alongside a preloaded model.")
        if slot_pad_token not in (" ", "\n"):
            raise ValueError(
                f"slot_pad_token must be ' ' (c35c63d6 default) or '\\n' (c238f61 legacy), got {slot_pad_token!r}"
            )
        if early_projection_mode not in ("linear_operator", "site_contraction"):
            raise ValueError(
                f"early_projection_mode must be 'linear_operator' or 'site_contraction', got {early_projection_mode!r}"
            )
        if not (0.0 <= float(kv_blend) <= 1.0):
            raise ValueError(f"kv_blend must lie in [0, 1], got {kv_blend}")

        self.model_id = str(model_id or getattr(getattr(model, "config", None), "_name_or_path", "custom_model"))
        self._owns_model = model is None
        if device is None:
            if model is not None:
                try:
                    device = str(next(model.parameters()).device)
                except StopIteration:
                    device = "cpu"
            else:
                device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = str(device)
        if dtype is not None:
            self.dtype = dtype
        elif model is not None:
            try:
                self.dtype = next(model.parameters()).dtype
            except StopIteration:
                self.dtype = torch.float32
        else:
            self.dtype = torch.bfloat16 if self.device in ("cuda", "mps") else torch.float32

        self.slot_len = int(slot_len)
        self.slot_pad_token = str(slot_pad_token)
        self.coupling_gamma = max(1.0, float(coupling_gamma))
        self.kv_blend = float(kv_blend)
        self.early_projection_mode = str(early_projection_mode)
        self.hold_label = str(hold_label)
        self.use_chat_template = bool(use_chat_template)

        if model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, local_files_only=bool(local_files_only)
            )
            self.model = (
                AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    local_files_only=bool(local_files_only),
                    dtype=self.dtype,
                )
                .to(self.device)
                .eval()
            )
        else:
            self.model = model.eval()
            self.tokenizer = tokenizer

        self._layers = discover_transformer_layers(self.model)
        self.n_layers = int(len(self._layers))
        self.hidden_size = int(self.model.config.hidden_size)
        self.early_layer_idx = (
            int(early_layer_idx)
            if early_layer_idx is not None
            else default_early_layer_index(self.model, self.n_layers)
        )
        if not (0 <= self.early_layer_idx < self.n_layers):
            raise ValueError(
                f"early_layer_idx={self.early_layer_idx} out of range for {self.n_layers} layers"
            )
        self.sense_layer = max(
            0, min(self.n_layers - 1, int(round(float(sense_layer_frac) * (self.n_layers - 1))))
        )

        # Prompt framing: plain completion works uniformly across BOTH base models (Llama-3.1-8B,
        # Qwen2.5-7B) and instruct models; optional chat template supported when available.
        has_chat = bool(getattr(self.tokenizer, "chat_template", None))
        if self.use_chat_template and has_chat and hasattr(self.tokenizer, "apply_chat_template"):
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
        else:
            rendered = (
                "Authoritative target:" + _SLOT_SENTINEL + "\nQuestion: " + _USER_Q_SENTINEL + "\nAnswer:"
            )

        self._prefix_str, self._rest_str = rendered.split(_SLOT_SENTINEL, 1)
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        pref_ids = list(self.tokenizer.encode(self._prefix_str, add_special_tokens=False))
        if (not self.use_chat_template) and isinstance(bos_id, int) and (not pref_ids or pref_ids[0] != bos_id):
            pref_ids = [int(bos_id)] + pref_ids
        self._prefix_ids = pref_ids
        self._prefix_len = len(self._prefix_ids)

        dot_enc = self.tokenizer.encode(".", add_special_tokens=False)
        pad_enc = self.tokenizer.encode(self.slot_pad_token, add_special_tokens=False)
        self._dot_id = int(dot_enc[0]) if dot_enc else int(getattr(self.tokenizer, "eos_token_id", 0) or 0)
        self._pad_id = int(pad_enc[0]) if pad_enc else self._dot_id
        self._neutral_slot_ids = [self._pad_id] * self.slot_len

        self._eos_ids: set[int] = set()
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self._eos_ids.add(int(self.tokenizer.eos_token_id))
        for special_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
            if hasattr(self.tokenizer, "convert_tokens_to_ids"):
                tid = self.tokenizer.convert_tokens_to_ids(special_tok)
                if isinstance(tid, int) and tid >= 0:
                    self._eos_ids.add(int(tid))
        self._stop_token_ids: set[int] = set(self._eos_ids)
        if not self.use_chat_template:
            for nl_str in ("\n", "\n\n", ".\n", ".\n\n"):
                nl_enc = self.tokenizer.encode(nl_str, add_special_tokens=False)
                if len(nl_enc) == 1:
                    self._stop_token_ids.add(int(nl_enc[0]))

        self._pref_k, self._pref_v = self._capture_prefix_kv()
        self._hold_k, self._hold_v, _, _ = self._capture_bare_concept_geometry(self.hold_label)

        self._core_dim: int = 0
        self._site_indices: list[int] = []
        self._site_id_to_pos: dict[int, int] = {}
        self._labels: list[str] = []
        self._slot_k_list: list[list[torch.Tensor]] = []
        self._slot_v_list: list[list[torch.Tensor]] = []
        self._early_blocks: list[torch.Tensor] = []
        self._projector: AnalyticalSubspaceProjector | None = None
        self._shuffle_perm: tuple[int, ...] = ()
        self._admission_site_to_symbol: dict[int, int | None] | None = None
        self._excluded_site_ids: tuple[int, ...] = ()

    @property
    def projector(self) -> AnalyticalSubspaceProjector | None:
        return self._projector

    @property
    def core_dim(self) -> int:
        return self._core_dim

    @property
    def site_indices(self) -> tuple[int, ...]:
        return tuple(self._site_indices)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self._labels)

    @property
    def shuffle_permutation(self) -> tuple[int, ...]:
        return self._shuffle_perm

    @property
    def kv_bank_size(self) -> int:
        return len(self._slot_k_list)

    @property
    def excluded_site_ids(self) -> tuple[int, ...]:
        return self._excluded_site_ids

    def set_admission_site_map(
        self,
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None,
    ) -> None:
        """Configure native admission-index -> symbol_id mapping for `hops == 0` `site_support` (`P1-02`).

        Internal role sites map to `None` and are cleanly filtered out before alignment lookup.
        """
        if admission_site_to_symbol is None:
            self._admission_site_to_symbol = None
            return
        if isinstance(admission_site_to_symbol, Mapping):
            self._admission_site_to_symbol = {
                int(k): (None if v is None else int(v)) for k, v in admission_site_to_symbol.items()
            }
        else:
            self._admission_site_to_symbol = {
                idx: (None if v is None else int(v)) for idx, v in enumerate(admission_site_to_symbol)
            }

    def _encode_concept_slot_ids(self, label: str) -> tuple[list[int], int]:
        c_ids = list(self.tokenizer.encode(" " + label.strip(), add_special_tokens=False))[: self.slot_len]
        n_real = max(1, len(c_ids))
        if len(c_ids) < self.slot_len:
            c_ids = c_ids + [self._dot_id] + [self._pad_id] * (self.slot_len - len(c_ids) - 1)
        return c_ids, n_real

    @torch.no_grad()
    def _capture_prefix_kv(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        inp = torch.tensor([self._prefix_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=inp, use_cache=True)
        return extract_cache_kv(out.past_key_values, self.n_layers)

    @torch.no_grad()
    def _capture_bare_concept_geometry(
        self, label: str
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Measure one concept's natural KV manifold, sensing hidden state, AND early-layer block."""
        c_ids, n_real = self._encode_concept_slot_ids(label)
        full_ids = torch.tensor([self._prefix_ids + c_ids], dtype=torch.long, device=self.device)
        early_captured: list[torch.Tensor] = []

        def _cap_early(_mod: Any, _in: Any, out: Any) -> Any:
            h = extract_layer_hidden(out)
            if not early_captured:
                sl = h[0, self._prefix_len : self._prefix_len + self.slot_len, :]
                early_captured.append(sl.detach().cpu().to(dtype=torch.float64).clone())
            return out

        handle = self._layers[self.early_layer_idx].register_forward_hook(_cap_early)
        try:
            out = self.model(input_ids=full_ids, use_cache=True, output_hidden_states=True)
        finally:
            handle.remove()

        if not early_captured:
            raise RuntimeError(f"Early-layer capture hook at layer {self.early_layer_idx} did not fire.")

        ks, vs = extract_cache_kv(
            out.past_key_values,
            self.n_layers,
            start=self._prefix_len,
            end=self._prefix_len + self.slot_len,
        )
        h_sense = (
            out.hidden_states[self.sense_layer + 1][0, self._prefix_len + n_real - 1, :]
            .detach()
            .cpu()
            .to(dtype=torch.float64)
        )
        return ks, vs, h_sense, early_captured[0]

    def align_to_core(
        self,
        site_to_label: Mapping[int, str],
        *,
        core_dim: int | None = None,
        site_basis_vectors: Mapping[int, Sequence[float]] | None = None,
        train_site_ids: Sequence[int] | None = None,
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None = None,
        ridge: float = 1e-2,
        ridge_early: float = 1e-3,
        shuffle_seed: int = 3101,
    ) -> None:
        """Measure natural frozen-LLM concept geometry once per admitted core site (ZERO training).

        Supports arbitrary `core_dim` (inferred directly from `site_basis_vectors` when omitted!),
        arbitrary integer `site_indices` (including `site_id >= core_dim`), explicit
        `admission_site_to_symbol` for native `U12` `hops == 0` reads (`P1-02`), and true
        disjoint split exclusion via `train_site_ids` (`P1-01` — non-training symbols are
        strictly excluded from BOTH operators AND the KV bank / forward site weights!).
        """
        ordered_all = sorted(site_to_label.items(), key=lambda kv: int(kv[0]))
        if not ordered_all:
            raise ValueError("site_to_label must be non-empty.")

        if train_site_ids is not None:
            train_set = {int(sid) for sid in train_site_ids}
            ordered = [(int(s), str(lbl)) for s, lbl in ordered_all if int(s) in train_set]
            excluded = tuple(int(s) for s, _ in ordered_all if int(s) not in train_set)
            if not ordered:
                raise ValueError("train_site_ids had zero overlap with admitted site_to_label keys.")
        else:
            ordered = [(int(s), str(lbl)) for s, lbl in ordered_all]
            excluded = ()

        if site_basis_vectors is not None:
            first_sid = int(ordered[0][0])
            if first_sid not in site_basis_vectors:
                raise KeyError(f"Missing site_basis_vectors entry for site_id={first_sid}")
            inferred_dim = len(site_basis_vectors[first_sid])
            eff_dim = inferred_dim if core_dim is None else int(core_dim)
            if eff_dim != inferred_dim:
                raise ValueError(
                    f"core_dim={eff_dim} disagrees with site_basis_vectors dim={inferred_dim}"
                )
        else:
            if core_dim is None:
                raise ValueError("core_dim is required when site_basis_vectors is omitted.")
            eff_dim = int(core_dim)

        self._core_dim = eff_dim
        self._site_indices = []
        self._site_id_to_pos = {}
        self._labels = []
        self._slot_k_list = []
        self._slot_v_list = []
        self._early_blocks = []
        self._excluded_site_ids = excluded
        hidden_cols: list[torch.Tensor] = []
        basis_cols: list[torch.Tensor] = []

        for s_idx_raw, label in ordered:
            s_idx = int(s_idx_raw)
            ks, vs, h_sense, early_blk = self._capture_bare_concept_geometry(label)
            self._site_id_to_pos[s_idx] = len(self._site_indices)
            self._site_indices.append(s_idx)
            self._labels.append(str(label))
            self._slot_k_list.append(ks)
            self._slot_v_list.append(vs)
            self._early_blocks.append(early_blk)
            hidden_cols.append(h_sense)
            if site_basis_vectors is not None:
                if s_idx not in site_basis_vectors:
                    raise KeyError(f"Missing site_basis_vectors entry for site_id={s_idx}")
                basis_cols.append(
                    torch.tensor([float(x) for x in site_basis_vectors[s_idx]], dtype=torch.float64)
                )
            else:
                if s_idx < 0 or s_idx >= self._core_dim:
                    raise ValueError(
                        f"site_id={s_idx} out of range for core_dim={self._core_dim} without site_basis_vectors."
                    )
                e = torch.zeros(self._core_dim, dtype=torch.float64)
                e[s_idx] = 1.0
                basis_cols.append(e)

        self._projector = AnalyticalSubspaceProjector(
            core_dim=self._core_dim,
            site_indices=self._site_indices,
            labels=self._labels,
            hidden_cols=hidden_cols,
            site_basis_cols=basis_cols,
            train_indices=None,  # All aligned entries ARE the exact training population (`P1-01`)!
            ridge=ridge,
        )
        self._projector.fit_early_injection_operator(self._early_blocks, ridge_early=ridge_early)
        self._shuffle_perm = self._projector.train_shuffle_permutation(seed=shuffle_seed)
        if admission_site_to_symbol is not None:
            self.set_admission_site_map(admission_site_to_symbol)

    def apply_orthogonal_reflection(self, q_mat: Sequence[float] | torch.Tensor) -> None:
        """Rotate analytical coupler bridge in sync with `U12` `save_reflected` / `wake_reflected` (`det(Q) = +/-1`)."""
        if self._projector is None:
            raise RuntimeError("Coupler must be aligned to core before applying reflection.")
        self._projector.apply_orthogonal_reflection(q_mat)

    def _map_hops0_site_support(
        self,
        site_support: Sequence[float],
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None = None,
    ) -> list[float]:
        """Map compiled `U12` `hops == 0` admission-order `site_support` (including internal role sites)
        onto aligned vocabulary weights (`P1-02`), with clean 1:1 positional fallback when unmapped."""
        eff_map: dict[int, int | None] | None
        if admission_site_to_symbol is not None:
            if isinstance(admission_site_to_symbol, Mapping):
                eff_map = {
                    int(k): (None if v is None else int(v)) for k, v in admission_site_to_symbol.items()
                }
            else:
                eff_map = {
                    idx: (None if v is None else int(v)) for idx, v in enumerate(admission_site_to_symbol)
                }
        else:
            eff_map = self._admission_site_to_symbol

        if eff_map is not None:
            if len(site_support) > len(eff_map):
                raise ValueError(
                    f"hops==0 site_support length ({len(site_support)}) exceeds admission_site_to_symbol "
                    f"size ({len(eff_map)})."
                )
            aligned = [0.0] * len(self._labels)
            for adm_idx, raw_val in enumerate(site_support):
                sym_id = eff_map.get(adm_idx)
                if sym_id is None:
                    continue  # Internal role site cleanly filtered out!
                pos = self._site_id_to_pos.get(int(sym_id))
                if pos is not None:
                    aligned[pos] = float(raw_val)
            return aligned

        if len(site_support) != len(self._labels):
            raise ValueError(
                f"hops==0 site_support length ({len(site_support)}) != aligned site count "
                f"({len(self._labels)}); supply admission_site_to_symbol to filter internal role sites."
            )
        return [float(x) for x in site_support]

    def _resolve_weights_from_inputs(
        self,
        *,
        z_core: Sequence[float] | None,
        site_support: Sequence[float] | None = None,
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None = None,
        held: bool = False,
        shuffled: bool = False,
        norm_tol: float = 1e-10,
    ) -> tuple[list[float], bool, str]:
        """Resolve per-site weights cleanly separating `hops > 0` `D`-vectors from `hops == 0` scalar site scores."""
        if self._projector is None:
            raise RuntimeError("Coupler must be aligned to core first.")
        if held:
            return [], True, "hold"
        if z_core is not None and len(z_core) > 0:
            z_t = torch.tensor([float(x) for x in z_core], dtype=torch.float64)
            z_nrm = float(z_t.norm().item())
            if math.isfinite(z_nrm) and z_nrm > float(norm_tol):
                w = [float(x) for x in self._projector.forward_site_weights(z_core).tolist()]
                if shuffled and self._shuffle_perm:
                    # Permute core-to-LLM concept mapping via fixed derangement `pi[i] != i`
                    w_shuf = [0.0] * len(w)
                    for src_i, dst_i in enumerate(self._shuffle_perm):
                        w_shuf[dst_i] = w[src_i]
                    w = w_shuf
                return w, False, "hops_gt_0_vector"
        if site_support is not None and len(site_support) > 0:
            w_s = self._map_hops0_site_support(
                site_support, admission_site_to_symbol=admission_site_to_symbol
            )
            if w_s and max(w_s) > float(norm_tol):
                if shuffled and self._shuffle_perm:
                    w_shuf = [0.0] * len(w_s)
                    for src_i, dst_i in enumerate(self._shuffle_perm):
                        w_shuf[dst_i] = w_s[src_i]
                    w_s = w_shuf
                return w_s, False, "hops_0_site_support"
        return [], True, "zero_field_hold"

    def contract_field_to_kv_tensors(
        self,
        z_core: Sequence[float] | None,
        *,
        site_support: Sequence[float] | None = None,
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None = None,
        held: bool,
        shuffled: bool = False,
        coupling_gamma: float | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, float]]:
        """Contract a continuous living field (or `hops == 0` site support) into attention KV slot tensors."""
        if self._projector is None:
            raise RuntimeError("Coupler must be aligned to core first.")
        gamma = self.coupling_gamma if coupling_gamma is None else max(1.0, float(coupling_gamma))
        weights, eff_held, _ = self._resolve_weights_from_inputs(
            z_core=z_core,
            site_support=site_support,
            admission_site_to_symbol=admission_site_to_symbol,
            held=held,
            shuffled=shuffled,
        )
        if eff_held:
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
        k_slot, v_slot = linear_contract_kv_slots(
            weights=weights,
            slot_k_list=self._slot_k_list,
            slot_v_list=self._slot_v_list,
            hold_k=self._hold_k,
            hold_v=self._hold_v,
            held=False,
            coupling_gamma=gamma,
        )
        active_map = normalize_active_weight_map(weights, self._labels, coupling_gamma=gamma)
        return k_slot, v_slot, active_map

    def compute_early_injection_block(
        self,
        z_core: Sequence[float] | None,
        *,
        site_support: Sequence[float] | None = None,
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None = None,
        held: bool = False,
        shuffled: bool = False,
        coupling_gamma: float | None = None,
        projection_mode: str | None = None,
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        """Compute the continuous `(slot_len, d_llm)` early-layer residual block to inject at `L_early`."""
        if self._projector is None:
            raise RuntimeError("Coupler must be aligned to core first.")
        gamma = self.coupling_gamma if coupling_gamma is None else max(1.0, float(coupling_gamma))
        pmode = self.early_projection_mode if projection_mode is None else str(projection_mode)
        weights, eff_held, src = self._resolve_weights_from_inputs(
            z_core=z_core,
            site_support=site_support,
            admission_site_to_symbol=admission_site_to_symbol,
            held=held,
            shuffled=shuffled,
        )
        if eff_held:
            return None, {"__HOLD__": 1.0}
        active_map = normalize_active_weight_map(weights, self._labels, coupling_gamma=gamma)
        if pmode == "linear_operator" and src == "hops_gt_0_vector" and z_core is not None:
            perm = self._shuffle_perm if shuffled else None
            blk = self._projector.project_early_hidden(
                z_core, normalize_z=True, block_permutation=perm
            )
            return blk, active_map
        blk = linear_contract_early_blocks(
            weights=weights,
            early_blocks=self._early_blocks,
            coupling_gamma=gamma,
        )
        return blk, active_map

    @torch.no_grad()
    def reconstruct_early_injected_slot_kv(
        self,
        early_block: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Run a fresh prefill over `prefix_ids + neutral_slot_ids` with early-layer `R·z` injection
        at `self.early_layer_idx`, reconstructing downstream KV caches for `L_early + 1 .. L - 1`!

        NEVER mutates a stale pre-captured prefix cache.
        """
        full_ids = torch.tensor(
            [self._prefix_ids + self._neutral_slot_ids], dtype=torch.long, device=self.device
        )
        inj_t = early_block.detach().cpu().to(dtype=self.dtype).to(device=self.device)
        fired = [False]

        def _inject_hook(_mod: Any, _in: Any, out: Any) -> Any:
            h = extract_layer_hidden(out)
            if (not fired[0]) and h.shape[1] == full_ids.shape[1]:
                fired[0] = True
                h2 = h.clone()
                h2[0, self._prefix_len : self._prefix_len + self.slot_len, :] = inj_t
                return replace_layer_hidden(out, h2)
            return out

        handle = self._layers[self.early_layer_idx].register_forward_hook(_inject_hook)
        try:
            out = self.model(input_ids=full_ids, use_cache=True)
        finally:
            handle.remove()

        if not fired[0]:
            raise RuntimeError(f"Early-layer injection hook at layer {self.early_layer_idx} did not fire.")

        return extract_cache_kv(
            out.past_key_values,
            self.n_layers,
            start=self._prefix_len,
            end=self._prefix_len + self.slot_len,
        )

    def _assemble_cache(
        self, k_slot: Sequence[torch.Tensor], v_slot: Sequence[torch.Tensor]
    ) -> DynamicCache:
        ks_full = [torch.cat([self._pref_k[li], k_slot[li]], dim=2) for li in range(self.n_layers)]
        vs_full = [torch.cat([self._pref_v[li], v_slot[li]], dim=2) for li in range(self.n_layers)]
        return build_dynamic_cache(ks_full, vs_full, device=self.device, dtype=self.dtype)

    def _prepare_slot_kv_for_mode(
        self,
        *,
        z_core: Sequence[float] | None,
        site_support: Sequence[float] | None,
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None = None,
        held: bool,
        steering_mode: str,
        coupling_gamma: float | None = None,
        kv_blend: float | None = None,
    ) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None, dict[str, float], bool, bool]:
        """Prepare `(k_slot, v_slot, active_map, injected_early, injected_kv)` for any of the 5 modes."""
        if steering_mode not in VALID_STEERING_MODES:
            raise ValueError(f"Unknown steering_mode={steering_mode!r}; expected one of {VALID_STEERING_MODES}")

        if steering_mode == "neither":
            return None, None, {"__UNSTEERED__": 1.0}, False, False

        shuffled = steering_mode == "shuffled"
        eff_blend = self.kv_blend if kv_blend is None else float(kv_blend)

        if steering_mode == "early_only":
            blk, active_map = self.compute_early_injection_block(
                z_core,
                site_support=site_support,
                admission_site_to_symbol=admission_site_to_symbol,
                held=held,
                shuffled=False,
                coupling_gamma=coupling_gamma,
            )
            if blk is None:
                return None, None, {"__HOLD__": 1.0}, False, False
            k_rec, v_rec = self.reconstruct_early_injected_slot_kv(blk)
            return k_rec, v_rec, active_map, True, False

        if steering_mode == "kv_only":
            k_kv, v_kv, active_map = self.contract_field_to_kv_tensors(
                z_core,
                site_support=site_support,
                admission_site_to_symbol=admission_site_to_symbol,
                held=held,
                shuffled=False,
                coupling_gamma=coupling_gamma,
            )
            if "__HOLD__" in active_map:
                return None, None, active_map, False, False
            return k_kv, v_kv, active_map, False, True

        # `"both"` OR `"shuffled"` (matched dual mechanism with derangement alignment!)
        blk, active_map = self.compute_early_injection_block(
            z_core,
            site_support=site_support,
            admission_site_to_symbol=admission_site_to_symbol,
            held=held,
            shuffled=shuffled,
            coupling_gamma=coupling_gamma,
        )
        k_kv, v_kv, kv_map = self.contract_field_to_kv_tensors(
            z_core,
            site_support=site_support,
            admission_site_to_symbol=admission_site_to_symbol,
            held=held,
            shuffled=shuffled,
            coupling_gamma=coupling_gamma,
        )
        if blk is None or "__HOLD__" in kv_map:
            return None, None, {"__HOLD__": 1.0}, False, False
        k_rec, v_rec = self.reconstruct_early_injected_slot_kv(blk)
        k_both = [(1.0 - eff_blend) * k_rec[li] + eff_blend * k_kv[li] for li in range(self.n_layers)]
        v_both = [(1.0 - eff_blend) * v_rec[li] + eff_blend * v_kv[li] for li in range(self.n_layers)]
        return k_both, v_both, active_map, True, True

    @torch.no_grad()
    def _score_candidate_continuations(
        self,
        *,
        k_slot: Sequence[torch.Tensor] | None,
        v_slot: Sequence[torch.Tensor] | None,
        suffix_ids: list[int],
        candidate_strings: Sequence[str],
    ) -> dict[str, float]:
        """Compute exact multi-token continuation log-probabilities under the prepared KV cache."""
        scores: dict[str, float] = {}
        if not candidate_strings:
            return scores
        if k_slot is None or v_slot is None:
            # Unsteered `"neither"` mode: exact bare prompt with neutral slot padding
            prompt_ids = self._prefix_ids + self._neutral_slot_ids + suffix_ids
            plen = len(prompt_ids)
            seen: set[str] = set()
            for cand in candidate_strings:
                key = str(cand).strip()
                if key in seen:
                    continue
                seen.add(key)
                c_ids = list(self.tokenizer.encode(" " + key, add_special_tokens=False))
                if not c_ids:
                    scores[key] = -100.0
                    continue
                inp = torch.tensor([prompt_ids + c_ids], dtype=torch.long, device=self.device)
                logits = self.model(input_ids=inp, use_cache=False).logits[0].float()
                lp = torch.log_softmax(logits, dim=-1)
                total_lp = 0.0
                for off, tid in enumerate(c_ids):
                    total_lp += float(lp[plen - 1 + off, tid].item())
                scores[key] = float(total_lp)
            return scores

        base_len = self._prefix_len + self.slot_len
        q_len = len(suffix_ids)
        seen = set()
        for cand in candidate_strings:
            key = str(cand).strip()
            if key in seen:
                continue
            seen.add(key)
            c_ids = list(self.tokenizer.encode(" " + key, add_special_tokens=False))
            if not c_ids:
                scores[key] = -100.0
                continue
            cache = self._assemble_cache(k_slot, v_slot)
            seq_ids = suffix_ids + c_ids
            s_len = len(seq_ids)
            inp = torch.tensor([seq_ids], dtype=torch.long, device=self.device)
            cpos = torch.arange(base_len, base_len + s_len, device=self.device)
            logits = self.model(
                input_ids=inp,
                past_key_values=cache,
                position_ids=cpos.unsqueeze(0),
                cache_position=cpos,
                attention_mask=torch.ones((1, base_len + s_len), dtype=torch.long, device=self.device),
                use_cache=True,
            ).logits[0].float()
            lp = torch.log_softmax(logits, dim=-1)
            total_lp = 0.0
            for off, tid in enumerate(c_ids):
                total_lp += float(lp[q_len - 1 + off, tid].item())
            scores[key] = float(total_lp)
        return scores

    @torch.no_grad()
    def generate_bare_uncoupled(self, question: str, *, max_new_tokens: int = 24) -> str:
        """Uncoupled control (`neither`): identical `O(1)` bare prompt, zero core injection."""
        suffix_text = self._rest_str.replace(_USER_Q_SENTINEL, question)
        sids = list(self.tokenizer.encode(suffix_text, add_special_tokens=False))
        prompt_ids = self._prefix_ids + self._neutral_slot_ids + sids
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=inp, use_cache=True)
        pkv = out.past_key_values
        gen_ids: list[int] = []
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_pos = len(prompt_ids)
        for _ in range(int(max_new_tokens)):
            tid = int(nxt.item())
            if tid in self._stop_token_ids and (gen_ids or tid in self._eos_ids):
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
            )
            pkv = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_pos += 1
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_from_living_field(
        self,
        question: str,
        z_core: Sequence[float] | None,
        *,
        site_support: Sequence[float] | None = None,
        admission_site_to_symbol: Sequence[int | None] | Mapping[int, int | None] | None = None,
        held: bool,
        steering_mode: str = "both",
        strict_silent_hold: bool = True,
        max_new_tokens: int = 16,
        core_digest_before: str = "",
        core_digest_after: str = "",
        coupling_gamma: float | None = None,
        kv_blend: float | None = None,
        score_candidates: Sequence[str] | None = None,
    ) -> GeometricCouplingResult:
        """Drive the frozen LLM purely from a continuous `U12` field (or `hops == 0` site support)."""
        if self._projector is None:
            raise RuntimeError("Coupler must be aligned to core first.")

        # Strict silent HOLD gate (`Astra P1-06` Defect 1 + `Astra P2-02`): ZERO residual/KV injection
        # AND zero generated tokens whenever `held=True` or field is zero — even in `"neither"` mode!
        if strict_silent_hold:
            _, eff_held, _ = self._resolve_weights_from_inputs(
                z_core=z_core,
                site_support=site_support,
                admission_site_to_symbol=admission_site_to_symbol,
                held=held,
                shuffled=(steering_mode == "shuffled"),
            )
            if eff_held:
                return GeometricCouplingResult(
                    question=question,
                    response_text="",
                    held=True,
                    active_weights={"__HOLD__": 1.0},
                    sensed_z=tuple(0.0 for _ in range(self._core_dim)),
                    sensed_peak_label=None,
                    sensed_peak_score=0.0,
                    sensed_coherence=0.0,
                    core_digest_before=core_digest_before,
                    core_digest_after=core_digest_after,
                    slot_tokens=0,
                    steering_mode=steering_mode,
                    injected_early=False,
                    injected_kv=False,
                    prompt_tokens=0,
                    candidate_logprobs=({str(c): 0.0 for c in score_candidates} if score_candidates else None),
                )

        k_slot, v_slot, active_map, inj_early, inj_kv = self._prepare_slot_kv_for_mode(
            z_core=z_core,
            site_support=site_support,
            admission_site_to_symbol=admission_site_to_symbol,
            held=held,
            steering_mode=steering_mode,
            coupling_gamma=coupling_gamma,
            kv_blend=kv_blend,
        )

        suffix_text = self._rest_str.replace(_USER_Q_SENTINEL, question)
        sids_list = list(self.tokenizer.encode(suffix_text, add_special_tokens=False))
        cand_lps = (
            self._score_candidate_continuations(
                k_slot=k_slot, v_slot=v_slot, suffix_ids=sids_list, candidate_strings=score_candidates
            )
            if score_candidates
            else None
        )

        if k_slot is None or v_slot is None:
            # Unsteered `"neither"` mode (or fallback hold when strict_silent_hold=False)
            prompt_ids = self._prefix_ids + self._neutral_slot_ids + sids_list
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            out = self.model(input_ids=inp, use_cache=True, output_hidden_states=True)
            pkv = out.past_key_values
            gen_ids: list[int] = []
            gen_hidden: list[torch.Tensor] = []
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_pos = len(prompt_ids)
            for _ in range(int(max_new_tokens)):
                tid = int(nxt.item())
                if tid in self._stop_token_ids and (gen_ids or tid in self._eos_ids):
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
                slot_tokens=0,
                steering_mode=steering_mode,
                injected_early=False,
                injected_kv=False,
                prompt_tokens=len(prompt_ids),
                candidate_logprobs=cand_lps,
            )

        cache = self._assemble_cache(k_slot, v_slot)
        sids = torch.tensor([sids_list], dtype=torch.long, device=self.device)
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
        gen_ids = []
        gen_hidden = []
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_pos = base_len + q_len
        for _ in range(int(max_new_tokens)):
            tid = int(nxt.item())
            if tid in self._stop_token_ids and (gen_ids or tid in self._eos_ids):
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
            held=False,
            active_weights=active_map,
            sensed_z=tuple(z_sensed),
            sensed_peak_label=peak_lbl,
            sensed_peak_score=round(float(peak_score), 6),
            sensed_coherence=round(float(coh), 6),
            core_digest_before=core_digest_before,
            core_digest_after=core_digest_after,
            slot_tokens=self.slot_len,
            steering_mode=steering_mode,
            injected_early=inj_early,
            injected_kv=inj_kv,
            prompt_tokens=base_len + q_len,
            candidate_logprobs=cand_lps,
        )

    def close(self) -> None:
        if self._owns_model and getattr(self, "model", None) is not None:
            del self.model
            self.model = None
            if self.device == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()


class DirectResidualSteerer:
    """Track 3A control: pure residual-stream vector addition (ZERO extra KV slots).

    Uses architecture-agnostic `discover_transformer_layers(model)` (zero `model.model.layers` hardcoding).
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
        self._decoder_layers = discover_transformer_layers(model)
        self.n_layers = int(len(self._decoder_layers))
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
                v_l = v_by_layer[li].detach().cpu().to(dtype=self.dtype).to(device=self.device)
                is_first = li == self.layers[0]

                def make_hook(vec: torch.Tensor, first_flag: bool):
                    def hook(_mod, _inp, out):
                        if first_flag:
                            step["t"] += 1
                        gain = eff_base * (float(decay) ** (step["t"] - 1))
                        if gain < 0.05:
                            return out
                        h = extract_layer_hidden(out).clone()
                        h[:, -1, :] = h[:, -1, :] + gain * vec
                        return replace_layer_hidden(out, h)

                    return hook

                hooks.append(
                    self._decoder_layers[li].register_forward_hook(make_hook(v_l, is_first))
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
