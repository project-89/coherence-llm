"""Unit tests for LivingCodebaseMind AST ingestion, expression sandbox, and U10 integration."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from coherence_llm.living.codebase_mind import (
    LivingCodebaseMind,
    eval_python_expression_sandbox,
    extract_python_call_graph,
    extract_python_expression,
)


_SAMPLE_MODULE = '''
def ingress_request(req):
    return auth_guard(req)

def auth_guard(req):
    return policy_eval(req)

def policy_eval(req):
    return audit_commit(req)

def audit_commit(req):
    return {"ok": True}
'''


def test_extract_python_call_graph_extracts_exact_chain():
    graph = extract_python_call_graph(_SAMPLE_MODULE)
    assert graph.functions == ("ingress_request", "auth_guard", "policy_eval", "audit_commit")
    assert graph.edges == (
        ("ingress_request", "auth_guard"),
        ("auth_guard", "policy_eval"),
        ("policy_eval", "audit_commit"),
    )


def test_eval_python_expression_sandbox_runs_valid_and_blocks_dunders():
    assert extract_python_expression("```python\nreturn seal_v2(payload)\n```") == "seal_v2(payload)"
    env = {
        "payload": "hello",
        "seal_v2": lambda x: f"sealed:{x}",
        "legacy_md5": lambda _x: (_ for _ in ()).throw(RuntimeError("DEPRECATED_API_CALLED")),
    }
    ok, val, detail = eval_python_expression_sandbox("`seal_v2(payload)`.", env=env)
    assert ok and val == "sealed:hello" and detail == "ok"

    ok_dep, _, detail_dep = eval_python_expression_sandbox("legacy_md5(payload)", env=env)
    assert not ok_dep and "DEPRECATED_API_CALLED" in detail_dep

    ok_bad, _, detail_bad = eval_python_expression_sandbox("payload.__class__", env=env)
    assert not ok_bad and detail_bad == "disallowed_dunder_access"


def test_living_codebase_mind_ast_ingestion_on_u10_if_available():
    u10_root = os.environ.get("COHERENCE_CORE_U10_ROOT")
    if not u10_root or not Path(u10_root).is_dir():
        pytest.skip("COHERENCE_CORE_U10_ROOT not set")

    mind = LivingCodebaseMind(core_root=u10_root)
    try:
        graph = mind.ingest_python_source(_SAMPLE_MODULE, repeats=3)
        assert len(graph.edges) == 3
        # Verify U10 core itself recalls the entire AST call graph with zero LLM attached!
        v1 = mind.core.ask_fact("ingress_request")
        v2 = mind.core.ask_fact("auth_guard")
        v3 = mind.core.ask_fact("policy_eval")
        v_unk = mind.core.ask_fact("nonexistent_api_hook")
        assert v1.answer == "auth_guard"
        assert v2.answer == "policy_eval"
        assert v3.answer == "audit_commit"
        assert v_unk.held and v_unk.act == "HOLD"
    finally:
        mind.close()
