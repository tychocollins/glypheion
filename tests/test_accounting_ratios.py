"""Unit, synthetic-control, and provenance tests for Step 1A (glypheion/accounting_ratios.py)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from glypheion.accounting_ratios import (
    PREREGISTERED_RATIO_THRESHOLDS_SHA256,
    _classify_ratio_verdict,
    evaluate_multiline_balance_residuals,
    evaluate_word_quantity_and_proportion_consistency,
    parse_accounting_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "glypheion" / "accounting_ratios.py"
REPORT_JSON = REPO_ROOT / "data" / "processed" / "accounting_ratios_report.json"


def _make_rec(tid: str, lines: list[list[str]], site: str = "Haghia Triada", hand: str = "S1") -> dict[str, Any]:
    flat = [tok for ln in lines for tok in ln]
    return {
        "inscription_id": tid,
        "site": site,
        "scribe_hand": hand,
        "metadata": {"support": "Tablet"},
        "transliterated_tokens": flat,
        "damage_mask": [False] * len(flat),
        "lines": lines,
    }


def test_accounting_ratios_module_uses_zero_llms() -> None:
    """AST gate: accounting_ratios.py must never import LLM libraries."""
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    forbidden = {"openai", "anthropic", "google", "genai", "langchain", "litellm", "transformers", "ollama"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in forbidden


def test_single_tablet_coincidence_never_promoted() -> None:
    """Guardrail: a single-tablet coincidence MUST ALWAYS be labeled NULL regardless of p/z."""
    assert _classify_ratio_verdict(p_raw=0.0001, p_holm=0.0001, abs_z=10.0, n_tablets=1) == "NULL"
    assert _classify_ratio_verdict(p_raw=0.0005, p_holm=0.005, abs_z=4.2, n_tablets=3) == "CONFIRMED"
    assert _classify_ratio_verdict(p_raw=0.002, p_holm=0.03, abs_z=2.8, n_tablets=3) == "SUGGESTIVE"


def test_synthetic_exact_sum_and_null_balance_detection() -> None:
    """Synthetic control: exact KU-RO sums must pass CONFIRMED while random unmarked rows must be NULL."""
    recs: list[dict[str, Any]] = []
    # 6 synthetic exact KU-RO tablets with varied integers so shuffled totals virtually never match
    triples = [
        (11, 23, 37),
        (14, 41, 19),
        (29, 13, 52),
        (7, 64, 18),
        (33, 27, 45),
        (16, 58, 21),
    ]
    for idx, (a, b, c) in enumerate(triples):
        recs.append(
            _make_rec(
                f"SYN_KURO_{idx}",
                [
                    ["SA-RA₂", "GRA"],
                    ["PA-TA", str(a)],
                    ["TE-TU", str(b)],
                    ["DA-ME", str(c)],
                    ["KU-RO", str(a + b + c)],
                ],
            )
        )
    # 6 synthetic unmarked tablets where the final row is NOT the sum
    for idx, (a, b, c) in enumerate(triples):
        recs.append(
            _make_rec(
                f"SYN_UNMARKED_{idx}",
                [
                    ["PA-TA", "GRA", str(a)],
                    ["TE-TU", str(b)],
                    ["DA-ME", str(c)],
                    ["KU-ZU", str(a + 3)],
                ],
            )
        )

    parsed = parse_accounting_lines(recs)
    res = evaluate_multiline_balance_residuals(parsed, n_permutations=400, seed=7)

    kuro_tol0 = res["explicit_kuro_balance_test"]["results_by_tolerance"]["tol_0.0"]
    assert kuro_tol0["observed_matches"] == 6
    assert kuro_tol0["z_score"] >= 3.0
    assert kuro_tol0["verdict"] == "CONFIRMED"

    unm_tol0 = res["unmarked_multiline_balance_test"]["results_by_tolerance"]["tol_0.0"]
    assert unm_tol0["observed_matches"] == 0
    assert unm_tol0["verdict"] == "NULL"


def test_synthetic_exact_inter_commodity_ratio_vs_noise() -> None:
    """Synthetic control: exact 2:1 GRA:NI scaling across 8 tablets must beat shuffled pairing null."""
    recs: list[dict[str, Any]] = []
    scales = [10, 15, 22, 30, 45, 60, 85, 120]
    for idx, s in enumerate(scales):
        recs.append(
            _make_rec(
                f"SYN_RATIO_{idx}",
                [
                    ["SA-RA₂", "GRA", str(2 * s), "NI", str(s)],
                    ["DA-RE", "VIN", str(((idx * 37) % 90) + 5)],
                ],
            )
        )
    parsed = parse_accounting_lines(recs)
    res = evaluate_word_quantity_and_proportion_consistency(parsed, n_permutations=400, seed=11)
    by_pair = {p["pair"]: p for p in res["inter_commodity_ratio_tests"]["all_pairs"]}
    assert "GRA:NI" in by_pair
    assert by_pair["GRA:NI"]["median_ratio_a_over_b"] == 2.0
    assert by_pair["GRA:NI"]["observed_log_ratio_std"] == 0.0
    assert by_pair["GRA:NI"]["verdict"] == "CONFIRMED"


def test_saved_step1a_report_integrity_and_verdicts() -> None:
    """Verify saved Step 1A report preserves locked SHA-256 thresholds and expected empirical findings."""
    assert REPORT_JSON.exists(), "Run `glypheion audit-accounting-ratios` to generate report."
    r = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    assert r["zero_llm_verified"] is True
    assert r["thresholds_locked_before_run"] is True
    assert r["preregistered_thresholds_sha256"] == PREREGISTERED_RATIO_THRESHOLDS_SHA256
    assert r["parsed_table_summary"]["total_inscriptions"] == 1721

    h2 = r["hypothesis_2_balance_residuals"]
    assert h2["explicit_kuro_balance_test"]["results_by_tolerance"]["tol_0.0"]["verdict"] == "CONFIRMED"
    assert h2["unmarked_multiline_balance_test"]["results_by_tolerance"]["tol_0.0"]["verdict"] == "NULL"

    h3 = r["hypothesis_3_site_and_hand_consistency"]
    assert h3["within_scribe_hand_quantity_consistency"]["verdict"] == "CONFIRMED"
