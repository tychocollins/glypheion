"""Unit and provenance tests for the Phase 11 pre-registered methodological audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.engine.internal_structure import _support_bucket
from glypheion.engine.internal_structure_audit import (
    PREREGISTERED_THRESHOLDS_SHA256,
    _collapse_ja_a_variants,
    _support_bucket_corrected,
    _support_bucket_legacy_pre_audit,
    is_libation_formula_word,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_MODULE = REPO_ROOT / "glypheion" / "engine" / "internal_structure_audit.py"
AUDIT_REPORT_JSON = REPO_ROOT / "data" / "processed" / "internal_structure_audit_report.json"


def test_audit_module_contains_zero_llm_imports() -> None:
    """AST gate: Phase 11 audit module must never import LLM or generative AI libraries."""
    tree = ast.parse(AUDIT_MODULE.read_text(encoding="utf-8"))
    forbidden = {"openai", "anthropic", "google", "genai", "langchain", "litellm", "transformers", "ollama"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in forbidden


def test_corrected_support_bucket_fixes_zakros_za_bug() -> None:
    """Zakros clay tablets (ZA1a) must NOT be misclassified as stone_ritual; PKZa11 must remain stone_ritual."""
    zakros_tablet = {"inscription_id": "ZA1a", "site": "Zakros", "metadata": {"support": "Tablet"}}
    palaikastro_stone = {"inscription_id": "PKZa11", "site": "Palaikastro", "metadata": {"support": "Stone vessel"}}
    assert _support_bucket_legacy_pre_audit(zakros_tablet) == "stone_ritual"  # legacy pre-audit bug
    assert _support_bucket(zakros_tablet) == "clay_tablet"  # live production fix verified
    assert _support_bucket_corrected(zakros_tablet) == "clay_tablet"
    assert _support_bucket(palaikastro_stone) == "stone_ritual"
    assert _support_bucket_corrected(palaikastro_stone) == "stone_ritual"


def test_libation_formula_and_ja_a_collapse_predicates() -> None:
    """Libation formula predicate and JA-/A- variant collapse behave deterministically."""
    assert is_libation_formula_word("A-TA-I-*301-WA-JA") is True
    assert is_libation_formula_word("JA-SA-SA-RA-ME") is True
    assert is_libation_formula_word("U-NA-KA-NA-SI") is True
    assert is_libation_formula_word("SI-RU-TE") is True
    assert is_libation_formula_word("KU-RO") is False
    assert is_libation_formula_word("DA-RE") is False

    collapsed, merged = _collapse_ja_a_variants(
        ["JA-SA-SA-RA-ME", "A-SA-SA-RA-ME", "SA-SA-RA-ME", "DA-KU-NA"]
    )
    assert "SA-SA-RA-ME" in collapsed
    assert "DA-KU-NA" in collapsed
    assert len(collapsed) == 2
    assert len(merged) == 1


def test_saved_audit_report_integrity_and_honest_verdicts() -> None:
    """Verify the saved Phase 11 audit report enforces locked thresholds and all 5 audit sections."""
    assert AUDIT_REPORT_JSON.exists(), "Run `glypheion audit-internal-structure` to generate audit report."
    report = json.loads(AUDIT_REPORT_JSON.read_text(encoding="utf-8"))

    assert report["zero_llm_verified"] is True
    assert report["thresholds_locked_before_run"] is True
    assert report["preregistered_thresholds_sha256"] == PREREGISTERED_THRESHOLDS_SHA256

    # Audit 1: Overlap null + Zakros bug + Linear B reference
    a1 = report["audit_1_overlap_null"]
    assert a1["zakros_support_bug_finding"]["n_misclassified_zakros_records"] == 52
    assert a1["linear_a_published_90_322"]["observed_shared_words"] == 3
    assert a1["linear_a_published_90_322"]["proportional_site_stratified_null"]["n_splits"] == 1000
    assert a1["linear_a_published_90_322"]["verdict"] == "NULL"
    assert a1["linear_b_reference"]["n_religious_tablets"] >= 100

    # Audit 2: Length on unique types & excluding libation formula
    a2 = report["audit_2_word_length"]
    assert a2["published_90_322"]["all_unique_types"]["n_stone_types"] == 117
    assert a2["published_90_322"]["excluding_libation_formula_types"]["n_stone_types"] < 117
    assert a2["published_90_322"]["verdict"] == "SUGGESTIVE"

    # Audit 3: Stone affixes excluding formula & collapsing JA-/A-
    a3 = report["audit_3_stone_affixes"]
    assert a3["corrected_true_support"]["strict_excluding_formula_and_collapsing_ja_a"]["prefix_z"] >= 3.0
    assert a3["corrected_true_support"]["verdict"] == "CONFIRMED"

    # Audit 4 & 5: Role clusters holdout + 100-bootstrap ARI + shuffle null + ablation + coverage
    a45 = report["audit_4_and_5_role_clusters_and_coverage"]
    for cfg_key in (
        "published_19feat_with_support_flags",
        "corrected_19feat_with_support_flags",
        "ablated_16feat_no_support_flags",
        "strict_15feat_text_only_no_support_or_numfree",
    ):
        cfg = a45[cfg_key]
        assert cfg["stability_gate"]["n_bootstraps"] == 100
        # Pre-registered rule: CONFIRMED only if all three gates pass
        if cfg["all_three_gates_passed"]:
            assert cfg["verdict"] == "CONFIRMED"
        else:
            assert cfg["verdict"] in {"SUGGESTIVE", "NULL"}
        cov = cfg["coverage"]
        assert cov["total_clean_lexical_words"] == 958
        assert cov["hapax_words_count1_unreliable"] == 805
        assert 0 < cov["confident_role_words_strict"] < cov["recurring_words_ge2"]
