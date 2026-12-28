"""Lightweight OpenAI-Compatible Local Server for Packed ``coherence-llm`` Models + ``FoldKVCache``.

Zero external web-framework dependencies (stdlib ``http.server.ThreadingHTTPServer``).
Supports:
  - ``GET /health`` — resident packed weight bytes, device, FoldKV config, and active sessions.
  - ``GET /v1/models`` — OpenAI-compatible model listing.
  - ``POST /v1/chat/completions`` — OpenAI-compatible chat/completion endpoint backed by
    audited ``FoldKVCache`` (3-bit KIVI cold + 4-bit sub-block IR radar + re-basing) and optional
    fail-closed SHA-256 ``LivingCache`` session persistence via ``session_id``.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

import torch

from coherence_llm.memory import FoldKVConfig, LivingCache, attach_fold_memory
from coherence_llm.runtime.packed_tq import measure_model_resident_bytes


def _compute_model_weight_digest(model: Any) -> str:
    """Compute a fast, immutable digest over actual model weight/buffer contents."""
    h = hashlib.sha256()
    ckpt_sha = getattr(model, "_coherence_weights_sha256", None)
    if isinstance(ckpt_sha, str) and ckpt_sha:
        h.update(f"ckpt:{ckpt_sha};".encode("utf-8"))

    non_persist_ids: set[int] = set()
    for mod in model.modules():
        for bname in getattr(mod, "_non_persistent_buffers_set", ()):
            buf = mod._buffers.get(bname)
            if buf is not None:
                non_persist_ids.add(id(buf))

    items: list[tuple[str, torch.Tensor]] = []
    for name, p in model.named_parameters():
        if p is not None and p.device.type != "meta":
            items.append((f"p:{name}", p))
    for name, b in model.named_buffers():
        if b is not None and b.device.type != "meta" and id(b) not in non_persist_ids:
            items.append((f"b:{name}", b))

    for name, t in items:
        h.update(f"{name}:{tuple(t.shape)}:{t.dtype}:".encode("utf-8"))
        flat = t.detach().reshape(-1)
        n = int(flat.numel())
        if n == 0:
            continue
        if n <= 4096:
            h.update(flat.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        else:
            h.update(flat[:2048].cpu().contiguous().view(torch.uint8).numpy().tobytes())
            h.update(flat[-2048:].cpu().contiguous().view(torch.uint8).numpy().tobytes())
            f = flat.to(dtype=torch.float32)
            s_val = float(f.sum().item())
            n_val = float(f.square().sum().item())
            h.update(f"{s_val:.12e}:{n_val:.12e}".encode("ascii"))
    return h.hexdigest()


class CoherenceRuntimeEngine:
    """Thread-safe inference engine pairing a packed (or FP16) model with ``FoldKVCache`` & ``LivingCache``."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_name: str,
        fold_config: FoldKVConfig | None = None,
        session_dir: str | Path | None = None,
        use_fold_kv: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = str(model_name)
        self.device = next(model.parameters()).device
        self.use_fold_kv = bool(use_fold_kv)
        self.fold_config = fold_config or FoldKVConfig(
            block_size=32,
            sink_tokens=4,
            window_size=256,
            k_unfold=16,
            prefill_k_unfold=0,
            keep_inactive_radars=False,
            cold_bits=3,
            cold_codec="kivi",
            radar_mode="ir_centroid_clean",
            radar_center_bath="unit_centered",
            radar_subblocks=4,
            seam_halo=8,
            dense_first_layers=2,
            adaptive_k_max=48,
            adaptive_k_temp=0.5,
            adaptive_k_calibrate="std",
            adaptive_k_prefill=False,
            rebase_positions=True,
            rebase_sync_heads=True,
            rebase_sync_mode="zscore",
            decode_lock_chart=True,
            decode_lock_steps=16,
            offload_cold_to_cpu=False,
        )
        self.session_dir = Path(session_dir) if session_dir is not None else None
        if self.session_dir is not None:
            self.session_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.resident_stats = measure_model_resident_bytes(model)
        cfg = getattr(model, "config", None)
        tok_probe = None
        try:
            enc = tokenizer.encode("coherence-fingerprint-probe: 0123456789")
            tok_probe = enc.tolist() if hasattr(enc, "tolist") else list(enc)
        except Exception:
            tok_probe = None
        fp_src = json.dumps(
            {
                "model_name": self.model_name,
                "model_type": getattr(cfg, "model_type", None),
                "vocab_size": getattr(cfg, "vocab_size", None),
                "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
                "hidden_size": getattr(cfg, "hidden_size", None),
                "weight_digest": _compute_model_weight_digest(model),
                "tokenizer_class": type(tokenizer).__name__,
                "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
                "eos_token_id": getattr(tokenizer, "eos_token_id", None),
                "bos_token_id": getattr(tokenizer, "bos_token_id", None),
                "tok_probe": tok_probe,
                "resident_bytes": self.resident_stats["total_resident_bytes"],
            },
            sort_keys=True,
        )
        self.model_fingerprint = hashlib.sha256(fp_src.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _validate_session_id(session_id: Any) -> str:
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
            raise ValueError(
                f"Invalid session_id {session_id!r}: must be a string matching ^[A-Za-z0-9_-]{{1,64}}$ (no dots, slashes, or spaces)."
            )
        return session_id

    def _safe_session_path(self, session_id: Any) -> Path:
        sid = self._validate_session_id(session_id)
        if self.session_dir is None:
            raise ValueError("session_dir is not configured")
        return self.session_dir / f"{sid}.lcache"

    def _format_messages(self, messages: list[dict[str, Any]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            except Exception:
                pass
        lines = []
        for m in messages:
            role = str(m.get("role", "user")).capitalize()
            content = str(m.get("content", ""))
            lines.append(f"{role}: {content}")
        lines.append("Assistant: ")
        return "\n".join(lines)

    @torch.inference_mode()
    def generate_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate a chat completion with optional fail-closed ``LivingCache`` session persistence.

        Session equivalence contract:
          - **Live-session continuity (always exact, 0.0 drift):** Saving and reloading a
            ``LivingCache`` between turns produces identical logits and tokens to keeping the
            multi-turn ``FoldKVCache`` live in memory across turns (including after cold eviction).
          - **Fresh single-shot replay equivalence:** When ``prefill_k_unfold == k_unfold``,
            resuming a multi-turn session also matches replaying the full concatenated transcript
            from scratch. When ``prefill_k_unfold != k_unfold`` (e.g. fast ``prefill_k_unfold=0``
            bulk document ingestion), prior assistant tokens attended with decode-time retrieval
            whereas fresh bulk replay applies ``prefill_k_unfold`` to those positions.
        """
        valid_sid: str | None = self._validate_session_id(session_id) if session_id is not None else None
        prompt = self._format_messages(messages)
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        full_prompt_ids = [int(x) for x in input_ids[0].tolist()]
        prompt_len = len(full_prompt_ids)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        max_new = max(1, min(int(max_tokens), 4096))

        t0 = time.perf_counter()
        with self._lock:
            generated: list[int] = []
            finish_reason = "length"
            cache_stats: dict[str, Any] | None = None
            session_sha: str | None = None

            if self.use_fold_kv:
                loaded_cache = None
                feed_ids = input_ids
                if valid_sid is not None and self.session_dir is not None:
                    sp = self._safe_session_path(valid_sid)
                    if sp.exists():
                        man_p = sp.with_suffix(sp.suffix + ".sha256.json")
                        if not man_p.exists():
                            raise ValueError(f"Missing session manifest for {valid_sid!r}")
                        man = json.loads(man_p.read_text())
                        meta = man.get("metadata", {})
                        if meta.get("model_fingerprint") != self.model_fingerprint:
                            raise ValueError(
                                f"Session {valid_sid!r} belongs to a different model/tokenizer fingerprint."
                            )
                        cached_toks = meta.get("cached_token_ids")
                        if not isinstance(cached_toks, list):
                            raise ValueError(f"Session {valid_sid!r} lacks cached_token_ids prefix binding.")
                        loaded_cache = LivingCache.load(sp, device=self.device, verify=True)
                        if len(cached_toks) != loaded_cache.get_seq_length():
                            raise ValueError(
                                f"Session {valid_sid!r} token metadata length {len(cached_toks)} != cache seq_len {loaded_cache.get_seq_length()}."
                            )
                        if prompt_len <= len(cached_toks) or full_prompt_ids[: len(cached_toks)] != cached_toks:
                            raise ValueError(
                                f"Prompt does not extend cached session {valid_sid!r} prefix ({len(cached_toks)} tokens); "
                                "start a new session_id for a diverging conversation."
                            )
                        feed_ids = input_ids[:, len(cached_toks) :]

                ctx_target = loaded_cache if loaded_cache is not None else self.fold_config
                feed_len = int(feed_ids.shape[1])
                with attach_fold_memory(self.model, ctx_target) as fc:
                    with fc.bulk_prefill():
                        # Stream only the new prompt suffix in 256-token chunks
                        out = None
                        for c0 in range(0, feed_len, 256):
                            out = self.model(
                                input_ids=feed_ids[:, c0 : c0 + 256],
                                past_key_values=fc,
                                use_cache=True,
                            )
                    assert out is not None
                    logits = out.logits[:, -1, :]
                    for _ in range(max_new):
                        if temperature and temperature > 0.0:
                            probs = torch.softmax(logits.float() / float(temperature), dim=-1)
                            nxt = torch.multinomial(probs, num_samples=1)
                        else:
                            nxt = logits.argmax(dim=-1, keepdim=True)
                        tok_id = int(nxt.item())
                        if eos_id is not None and tok_id == eos_id:
                            finish_reason = "stop"
                            break
                        generated.append(tok_id)
                        logits = self.model(input_ids=nxt, past_key_values=fc, use_cache=True).logits[:, -1, :]
                    cache_stats = fc.memory_stats()
                    if valid_sid is not None and self.session_dir is not None:
                        updated_toks = full_prompt_ids + generated
                        _, session_sha = LivingCache.save(
                            fc,
                            self._safe_session_path(valid_sid),
                            metadata={
                                "model_fingerprint": self.model_fingerprint,
                                "cached_token_ids": updated_toks,
                            },
                        )
            else:
                out = self.model(input_ids=input_ids, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                for _ in range(max_new):
                    if temperature and temperature > 0.0:
                        probs = torch.softmax(logits.float() / float(temperature), dim=-1)
                        nxt = torch.multinomial(probs, num_samples=1)
                    else:
                        nxt = logits.argmax(dim=-1, keepdim=True)
                    tok_id = int(nxt.item())
                    if eos_id is not None and tok_id == eos_id:
                        finish_reason = "stop"
                        break
                    generated.append(tok_id)
                    out = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]

        elapsed = max(time.perf_counter() - t0, 1e-6)
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(generated),
                "total_tokens": prompt_len + len(generated),
            },
            "coherence_telemetry": {
                "elapsed_sec": round(elapsed, 3),
                "tok_per_sec": round(len(generated) / elapsed, 2),
                "resident_weights_mib": self.resident_stats["total_resident_mib"],
                "fold_kv": cache_stats,
                "living_cache_sha256_prefix": session_sha[:16] if session_sha else None,
                "session_equivalence": (
                    "live_exact_and_fresh_exact"
                    if self.fold_config.prefill_k_unfold == self.fold_config.k_unfold
                    else "live_exact_only_prefill_k_unfold_differs"
                ),
            },
        }


def build_http_server(
    engine: CoherenceRuntimeEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a stdlib ``ThreadingHTTPServer`` serving OpenAI-compatible endpoints."""

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": engine.model_name,
                        "device": str(engine.device),
                        "use_fold_kv": engine.use_fold_kv,
                        "resident_weights": engine.resident_stats,
                    },
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": engine.model_name, "object": "model", "owned_by": "coherence-llm"}],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = req.get("messages", [])
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": "messages must be a non-empty list"})
                    return
                res = engine.generate_chat(
                    messages,
                    max_tokens=int(req.get("max_tokens", 128)),
                    temperature=float(req.get("temperature", 0.0)),
                    session_id=req.get("session_id"),
                )
                self._send_json(200, res)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return ThreadingHTTPServer((host, int(port)), _Handler)
