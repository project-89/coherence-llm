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
import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid

import torch

from coherence_llm.memory import FoldKVConfig, LivingCache, attach_fold_memory
from coherence_llm.runtime.packed_tq import measure_model_resident_bytes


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

    def _safe_session_path(self, session_id: str) -> Path:
        if self.session_dir is None:
            raise ValueError("session_dir is not configured")
        clean = "".join(ch for ch in str(session_id) if ch.isalnum() or ch in ("-", "_"))
        if not clean:
            raise ValueError("session_id must contain alphanumeric characters")
        return self.session_dir / f"{clean}.lcache"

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
        lines.append("Assistant:")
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
        prompt = self._format_messages(messages)
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        prompt_len = int(input_ids.shape[1])
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        max_new = max(1, min(int(max_tokens), 4096))

        t0 = time.perf_counter()
        with self._lock:
            generated: list[int] = []
            cache_stats: dict[str, Any] | None = None
            session_sha: str | None = None

            if self.use_fold_kv:
                loaded_cache = None
                if session_id and self.session_dir is not None:
                    sp = self._safe_session_path(session_id)
                    if sp.exists():
                        loaded_cache = LivingCache.load(sp, device=self.device, verify=True)

                ctx_target = loaded_cache if loaded_cache is not None else self.fold_config
                with attach_fold_memory(self.model, ctx_target) as fc:
                    with fc.bulk_prefill():
                        # Stream prefill in 256-token chunks so long prompts stay bounded in peak VRAM
                        out = None
                        for c0 in range(0, prompt_len, 256):
                            out = self.model(
                                input_ids=input_ids[:, c0 : c0 + 256],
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
                            break
                        generated.append(tok_id)
                        logits = self.model(input_ids=nxt, past_key_values=fc, use_cache=True).logits[:, -1, :]
                    cache_stats = fc.memory_stats()
                    if session_id and self.session_dir is not None:
                        _, session_sha = LivingCache.save(fc, self._safe_session_path(session_id))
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
                    "finish_reason": "stop",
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
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return ThreadingHTTPServer((host, int(port)), _Handler)
