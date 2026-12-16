"""Unit and provenance tests for the pre-registered 4-part Core-Discoveries Audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.engine.core_discoveries_audit import PREREGISTERED_CORE_AUDIT_SHA256

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_MODULE = REPO_ROOT / "glypheion" / "engine" / "core_discoveries_audit.py"
AUDIT_JSON = REPO_ROOT / "data" / "processed" / "core_discoveries_audit_report.json"


def test_core_audit_module_uses_zero_llms() -> None:
    """AST gate: core_discoveries_audit.py must contain zero LLM imports."""
    tree = ast.parse(AUDIT_MODULE.read_text(encoding="utf-8"))
    forbidden = {"openai", "anthropic", "google", "genai", "langchain", "litellm", "transformers", "ollama"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in forbidden


def test_saved_core_discoveries_audit_integrity_and_findings() -> None:
    """Verify locked thresholds, honest verdicts, and all 4 audit sections in the saved report."""
    assert AUDIT_JSON.exists(), "Run `glypheion audit-core` to generate core_discoveries_audit_report.json."
    r = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))

    assert r["zero_llm_verified"] is True
    assert r["thresholds_locked_before_run"] is True
    assert r["preregistered_thresholds_sha256"] == PREREGISTERED_CORE_AUDIT_SHA256

    # Audit A: HT 13 & 10 ledgers
    a = r["audit_a_ledgers_and_ht13"]
    assert a["full_corpus_ledger_census"]["total_inscriptions_scanned"] == 1721
    assert a["full_corpus_ledger_census"]["kuro_tablets"] == 35
    assert a["ht13_exhaustive_audit"]["n_epigraphically_damaged_lines"] == 1
    assert a["ht13_exhaustive_audit"]["symbolic_j_cancellation_verified"] is True
    assert a["ht13_exhaustive_audit"]["verdict"] == "CONFIRMED"
    assert a["ten_reconciled_ledgers_audit"]["n_audited"] == 10

    # Audit B: Minoan fractions (honest exposure of hardcoded priors & inequality bound)
    b = r["audit_b_minoan_fractions"]
    assert b["accounting_py_prior_audit_finding"]["hardcoded_priors_found_in_accounting_py"] is True
    assert b["audited_verdicts"]["B_rules_out_1_3_via_HT27a_ligature"] == "CONFIRMED"
    assert b["audited_verdicts"]["B_equals_1_5_exact_from_clay_alone"] == "INEQUALITY_BOUNDED_EXCLUDES_1_3_ONLY"
    assert b["random_rational_null_1000"]["n_null_grids"] == 1000

    # Audit C: 5-fold tablet-disjoint inpainting & strong baselines
    c = r["audit_c_lacuna_inpainting"]
    assert c["leakage_and_split_audit"]["phase3b_split_is_tablet_disjoint"] is True
    cv_all = c["five_fold_site_stratified_cv"]["all_held_out_tablets"]
    cv_ded = c["five_fold_site_stratified_cv"]["strictly_deduplicated_tablets"]
    assert cv_all["phase3b_markov_skip"]["top5_mean"] > cv_all["unigram_baseline"]["top5_mean"] + 0.15
    assert cv_ded["phase3b_markov_skip"]["top5_mean"] > cv_ded["unigram_baseline"]["top5_mean"] + 0.15
    assert cv_all["l2_logistic_regression"]["top5_mean"] >= 0.45
    assert cv_all["regularized_mlp_128"]["top5_mean"] >= 0.45

    # Audit D: Shannon scale ceiling & Phase 9 cognate power audit
    d = r["audit_d_scale_ceiling_and_power"]
    sc = d["shannon_scale_ceiling_audit"]
    assert sc["empirical_interpolation_at_la_tokens"]["verdict"] == "CONFIRMED"
    assert sc["point_estimate_239k_40x_verdict"] == "MODEL_DEPENDENT_EXTRAPOLATION_ORDER_OF_MAGNITUDE_ONLY"
    assert sc["max_to_min_model_t85_ratio"] > 2.0
    assert d["cognate_power_audit_verification"]["zero_training_leakage"] is True
    assert d["cognate_power_audit_verification"]["verdict"] == "CONFIRMED_BOUNDED_BY_POWER"
