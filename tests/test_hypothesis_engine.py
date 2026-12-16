"""Unit tests for Step 5 unified falsifiable hypothesis-testing engine."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.hypothesis_engine import (
    PREREGISTERED_HYPOTHESIS_ENGINE_SHA256,
    VALID_VERDICTS,
    _gate_verdict,
    _normalize_verdict,
    evaluate_sign_substitution_hypothesis,
    evaluate_word_role_hypothesis,
)

FORBIDDEN_LLM_MODULES = (
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "litellm",
    "langchain",
    "transformers",
)


def test_step5_module_contains_zero_llm_imports() -> None:
    src = Path("glypheion/hypothesis_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_verdict_schema_and_guardrails() -> None:
    for v in ("confirmed", "SUGGESTIVE", " null "):
        assert _normalize_verdict(v) in VALID_VERDICTS

    with pytest.raises(ValueError):
        _normalize_verdict("PROVEN_TRANSLATION")

    # Single-tablet coincidences are ALWAYS NULL even with extreme z/p
    assert _gate_verdict(p_raw=0.0001, p_holm=0.0001, z_score=25.0, n_tablets=1) == "NULL"

    # Multi-tablet extreme signal clears CONFIRMED when uncapped
    assert _gate_verdict(p_raw=0.001, p_holm=0.004, z_score=8.5, n_tablets=5) == "CONFIRMED"

    # Unread phonetic substitution is ALWAYS capped at SUGGESTIVE (never CONFIRMED)
    assert (
        _gate_verdict(p_raw=0.001, p_holm=0.001, z_score=12.0, n_tablets=10, cap_at_suggestive=True)
        == "SUGGESTIVE"
    )


def test_word_role_query_kuro_confirmed_and_unknown_null() -> None:
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))

    # Need n_permutations >= 400 so 4-role Holm floor (4 / (N + 1)) can clear p_holm < 0.01
    res_kuro = evaluate_word_role_hypothesis("KU-RO", la_records, n_permutations=500, seed=20261250)
    assert res_kuro["verdict"] == "CONFIRMED"
    assert res_kuro["top_supported_role"] == "TOTAL_OPERATOR"

    res_saru = evaluate_word_role_hypothesis("SA-RU", la_records, n_permutations=200, seed=20261251)
    assert res_saru["verdict"] == "SUGGESTIVE"
    assert res_saru["top_supported_role"] in {"SITE_ANCHOR", "RECIPIENT_ENTRY"}
    # Confirm single-tablet total coincidence stays NULL
    tot_test = next(t for t in res_saru["role_tests"] if t["role"] == "TOTAL_OPERATOR")
    assert tot_test["verdict"] == "NULL"

    res_absent = evaluate_word_role_hypothesis("ZZ-NOT-A-WORD", la_records, n_permutations=100, seed=1)
    assert res_absent["verdict"] == "NULL"
    assert res_absent["occurrences"] == 0


def test_sign_substitution_query_capped_at_suggestive() -> None:
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    lb_records = load_corpus_jsonl(Path("data/processed/linear_b.jsonl"))

    res = evaluate_sign_substitution_hypothesis(
        "*310", "TA", la_records, lb_records, n_permutations=200, seed=20261260
    )
    assert res["verdict"] == "SUGGESTIVE"
    assert all(t["verdict"] in {"SUGGESTIVE", "NULL"} for t in res["tests"])

    with pytest.raises(ValueError):
        evaluate_sign_substitution_hypothesis("*310", "*999", la_records, lb_records, n_permutations=50)


def test_saved_hypothesis_ledger_integrity() -> None:
    path = Path("data/processed/hypothesis_ledger.json")
    assert path.exists(), "Run `glypheion run-hypotheses` to generate hypothesis_ledger.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["engine_config_sha256"] == PREREGISTERED_HYPOTHESIS_ENGINE_SHA256
    assert data["manifest_integrity_check"]["verified"] is True
    assert data["manifest_integrity_check"]["files_checked"] >= 28

    ledger = data["hypothesis_ledger"]
    assert len(ledger) == 16
    steps_present = {h["step"] for h in ledger}
    assert steps_present == {"Step 1A", "Step 2", "Step 3", "Step 4"}
    for h in ledger:
        assert h["verdict"] in VALID_VERDICTS
        assert Path(h["proof_file"]).exists()

    # Every sign substitution benchmark must obey the phonetic guardrail
    for sq in data["sample_sign_substitution_queries"]:
        assert sq["verdict"] in {"SUGGESTIVE", "NULL"}
