"""Unit tests for Phase 11 zero-LLM internal structural decipherment sprint."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import (
    TARGET_RECONCILED_LEDGERS,
    analyze_functional_roles,
    analyze_joint_ledger_sequence_audit,
    analyze_ritual_vs_clay_grammar,
)

CORPUS_PATH = Path("data/processed/linear_a.jsonl")
REPORT_PATH = Path("data/processed/internal_structure_report.json")


def test_internal_structure_module_uses_zero_llms() -> None:
    """Static AST check guaranteeing zero LLM client imports in internal_structure.py."""
    src = Path("glypheion/engine/internal_structure.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"openai", "anthropic", "google", "genai", "langchain", "litellm", "transformers"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0].lower())
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0].lower())
    assert imported.isdisjoint(forbidden), f"Forbidden LLM import detected: {imported & forbidden}"


@pytest.mark.skipif(not CORPUS_PATH.exists(), reason="Normalized Linear A corpus not built locally")
def test_pillar1_functional_role_clustering_gate() -> None:
    """Pillar 1 clusters recurring clean words above shuffled-feature null with valid verdicts."""
    records = load_corpus_jsonl(CORPUS_PATH)
    res = analyze_functional_roles(records, n_permutations=200, seed=20261215)
    gate = res["global_cluster_separation_gate"]
    assert res["vocabulary_summary"]["total_clean_lexical_words"] >= 900
    assert res["vocabulary_summary"]["recurring_words_clustered_ge2"] >= 100
    assert gate["observed_silhouette"] > gate["null_mean_silhouette"]
    assert gate["z_score"] >= 3.0
    assert gate["verdict"] == "CONFIRMED"
    assert all(c["verdict"] in {"CONFIRMED", "SUGGESTIVE", "NULL"} for c in res["clusters"])
    assert res["n_confirmed_enrichment_tests"] >= 4


@pytest.mark.skipif(not CORPUS_PATH.exists(), reason="Normalized Linear A corpus not built locally")
def test_pillar2_stone_vs_clay_grammar_split() -> None:
    """Pillar 2 cleanly separates numeral-free stone inscriptions from clay ledgers."""
    records = load_corpus_jsonl(CORPUS_PATH)
    res = analyze_ritual_vs_clay_grammar(records, n_permutations=200, seed=20261215)
    sp = res["corpus_split"]
    assert sp["stone_ritual_numeral_free_inscriptions"] >= 50
    assert sp["clay_accounting_ledger_inscriptions"] >= 200
    assert sp["jaccard_lexical_overlap"] < 0.05

    by_test = {r["test"]: r for r in res["holm_verdict_table"]}
    assert by_test["stone_prefix_productivity"]["z_score"] >= 3.0
    assert by_test["clay_prefix_productivity"]["z_score"] >= 3.0
    assert by_test["clay_suffix_productivity"]["z_score"] >= 3.0
    assert by_test["stone_vs_clay_word_length_gap"]["z_score"] >= 3.0
    assert res["regime_contrast"]["stone_mean_syllables_per_word"] > res["regime_contrast"]["clay_mean_syllables_per_word"]


@pytest.mark.skipif(not CORPUS_PATH.exists(), reason="Normalized Linear A corpus not built locally")
def test_pillar3_joint_ledger_and_bounded_partition_guardrails() -> None:
    """Pillar 3 verifies all 10 reconciled ledgers, HT39/HT11a joint hits, and SUGGESTIVE bounded partitions."""
    records = load_corpus_jsonl(CORPUS_PATH)
    res = analyze_joint_ledger_sequence_audit(records)
    s = res["summary"]
    assert s["target_reconciled_ledgers_audited"] == len(TARGET_RECONCILED_LEDGERS)
    assert s["target_ledgers_confirmed_exact_algebra"] == 10

    joint_ids = {j["inscription_id"] for j in res["joint_math_sequence_intersections"]}
    assert "HT39" in joint_ids
    assert "HT11a" in joint_ids
    for j in res["joint_math_sequence_intersections"]:
        assert j["algebraic_verdict"] == "CONFIRMED"
        assert j["sequence_verdict"] == "SUGGESTIVE"
        assert j["entropy_bits"] < 0.30

    # Strict guardrail: bounded underdetermined partitions MUST remain SUGGESTIVE, never CONFIRMED
    assert len(res["bounded_underdetermined_ledgers"]) >= 1
    for b in res["bounded_underdetermined_ledgers"]:
        assert b["verdict"] == "SUGGESTIVE"
        assert b["arithmetic_status"] == "underdetermined_bounded"


@pytest.mark.skipif(not REPORT_PATH.exists(), reason="Phase 11 report not generated locally")
def test_saved_phase11_report_metadata_and_verdicts() -> None:
    """Verify the saved 2,000-shuffle Phase 11 JSON report matches strict gate rules."""
    data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert data["metadata"]["zero_llm_verified"] is True
    assert data["metadata"]["n_permutations"] == 2000
    assert data["metadata"]["fwer_correction"] == "Holm-Bonferroni"
    assert data["pillar_1_functional_roles"]["global_cluster_separation_gate"]["verdict"] == "CONFIRMED"
    assert data["pillar_3_joint_ledger_sequence_audit"]["summary"]["target_ledgers_confirmed_exact_algebra"] == 10
