"""Unit, synthetic-control, and provenance tests for Step 3 (glypheion/transitional_signs.py)."""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

from glypheion.transitional_signs import (
    PREREGISTERED_TRANSITIONAL_SHA256,
    _find_minimal_pairs_for_sign,
    evaluate_blind_known_sign_calibration,
    parse_known_cv_sign,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "glypheion" / "transitional_signs.py"
REPORT_JSON = REPO_ROOT / "data" / "processed" / "transitional_signs_report.json"


def test_transitional_signs_module_uses_zero_llms() -> None:
    """AST gate: transitional_signs.py must never import LLM libraries."""
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    forbidden = {"openai", "anthropic", "google", "genai", "langchain", "litellm", "transformers", "ollama"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in forbidden


def test_cv_sign_parser_and_minimal_pair_extractor() -> None:
    """Known CV parser cleanly separates CV/V signs from unread *NNN signs and ideograms; minimal pairs work."""
    assert parse_known_cv_sign("KA") == ("K", "A")
    assert parse_known_cv_sign("PA₃") == ("P", "A")
    assert parse_known_cv_sign("A") == ("V_PURE", "A")
    assert parse_known_cv_sign("*301") is None
    assert parse_known_cv_sign("GRA") is None

    wc = Counter(
        {
            "A-*325-ZA": 2,
            "A-DU-ZA": 3,
            "U-*325-ZA": 3,
            "U-DE-ZA": 2,
            "*815-QA-PA₃": 1,
            "QA-PA₃": 4,
            "DA-KU-NA": 2,
        }
    )
    subst, stems = _find_minimal_pairs_for_sign("*325", sorted(wc.keys()), wc)
    assert len(subst) == 2
    assert {p["known_partner_sign"] for p in subst} == {"DU", "DE"}

    subst2, stems2 = _find_minimal_pairs_for_sign("*815", sorted(wc.keys()), wc)
    assert len(subst2) == 0
    assert len(stems2) == 1
    assert stems2[0]["bare_stem_word"] == "QA-PA₃"


def test_synthetic_consonant_row_calibration_recovers_grid() -> None:
    """Synthetic control: CV signs sharing identical consonant-row stems must clear blind consonant calibration."""
    # Construct 4 consonant rows (K, T, P, M) x 5 vowels (A, E, I, O, U) = 20 CV signs
    rows = {
        "K": ["KA", "KE", "KI", "KO", "KU"],
        "T": ["TA", "TE", "TI", "TO", "TU"],
        "P": ["PA", "PE", "PI", "PO", "PU"],
        "M": ["MA", "ME", "MI", "MO", "MU"],
    }
    stems = {
        "K": ["*901", "*902", "*903", "*904", "*905"],
        "T": ["*906", "*907", "*908", "*909", "*910"],
        "P": ["*911", "*912", "*913", "*914", "*915"],
        "M": ["*916", "*917", "*918", "*919", "*920"],
    }
    wc: Counter[str] = Counter()
    for c, signs in rows.items():
        for s in signs:
            for st in stems[c]:
                wc[f"{s}-{st}"] = 2
                wc[f"{st}-{s}"] = 1

    cal = evaluate_blind_known_sign_calibration(wc, n_permutations=300, seed=9)
    assert cal["n_known_signs_evaluated"] == 20
    assert cal["consonant_row_blind_recovery"]["top1_accuracy"] >= 0.95
    assert cal["consonant_row_blind_recovery"]["verdict"] == "CONFIRMED"


def test_saved_step3_report_integrity_and_strict_suggestive_cap() -> None:
    """Verify saved Step 3 report preserves locked SHA-256 hash, blind control, and NEVER confirms unread phonetics."""
    assert REPORT_JSON.exists(), "Run `glypheion audit-transitional-signs` to generate report."
    r = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    assert r["zero_llm_verified"] is True
    assert r["thresholds_locked_before_run"] is True
    assert r["preregistered_thresholds_sha256"] == PREREGISTERED_TRANSITIONAL_SHA256

    cal = r["blind_known_sign_calibration"]
    assert cal["n_known_signs_evaluated"] >= 40
    assert cal["consonant_row_blind_recovery"]["verdict"] == "CONFIRMED"
    assert cal["vowel_column_blind_recovery"]["verdict"] == "NULL"

    tr = r["unread_transitional_signs_audit"]
    assert tr["n_unread_signs_profiled"] >= 20
    # Strict guardrail: NO unread sign's phonetic candidate may ever be marked CONFIRMED!
    for s in tr["signs"]:
        dt = s["distributional_triangulation"]
        assert dt["vowel_candidate_verdict"] in {"SUGGESTIVE", "NULL"}
        assert dt["consonant_candidate_verdict"] in {"SUGGESTIVE", "NULL"}
        # Because vowel calibration was NULL, every vowel candidate MUST be NULL!
        assert dt["vowel_candidate_verdict"] == "NULL"
