"""Unit, synthetic-control, and provenance tests for Step 2 (glypheion/prosopography_slots.py)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from glypheion.accounting_ratios import parse_accounting_lines
from glypheion.prosopography_slots import (
    PREREGISTERED_PROSOPOGRAPHY_SHA256,
    evaluate_prosopography_and_operator_separation,
    evaluate_slot_and_hand_concentration,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "glypheion" / "prosopography_slots.py"
REPORT_JSON = REPO_ROOT / "data" / "processed" / "prosopography_slots_report.json"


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


def test_prosopography_module_uses_zero_llms() -> None:
    """AST gate: prosopography_slots.py must never import LLM libraries."""
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    forbidden = {"openai", "anthropic", "google", "genai", "langchain", "litellm", "transformers", "ollama"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in forbidden


def test_synthetic_slot_rigidity_hand_lock_and_roster_detection() -> None:
    """Synthetic control: locked headers/recipients, scribe hands, and recurring rosters must pass CONFIRMED."""
    recs: list[dict[str, Any]] = []
    # 6 disjoint synthetic teams (18 recipient names across 18 tablets, 153 possible pairs)
    teams = [
        ("KA-PA", "GRA", "HT Scribe 1", ["SA-RU", "KU-NI-SU", "DA-ME"]),
        ("A-KA-RU", "VIN", "HT Scribe 2", ["DA-RE", "DI-NA-U", "PA-DE"]),
        ("U-TA-NO", "OLE", "HT Scribe 3", ["MA-DI", "TA-NA-TI", "SI-PI-KI"]),
        ("DA-QE-RA", "NI", "HT Scribe 4", ["DI-DE-RU", "MI-NU-TE", "KU-PA-NU"]),
        ("JE-DI", "VIR", "HT Scribe 5", ["A-SE", "SA-MA", "I-KA"]),
        ("SA-RA-ME", "CYP", "HT Scribe 6", ["TA-NU", "QA-RA", "RU-DI"]),
    ]
    for t_i, (hdr, comm, hand, names) in enumerate(teams):
        for r_i in range(3):
            recs.append(
                _make_rec(
                    f"SYN_T{t_i}_{r_i}",
                    [[hdr, comm]] + [[nm, str(10 + idx * 5)] for idx, nm in enumerate(names)],
                    site="Haghia Triada",
                    hand=hand,
                )
            )

    parsed = parse_accounting_lines(recs)
    p1 = evaluate_slot_and_hand_concentration(parsed, n_permutations=400, seed=13)
    assert p1["global_slot_rigidity"]["verdict"] == "CONFIRMED"
    assert p1["global_within_site_scribal_hand_concentration"]["verdict"] == "CONFIRMED"

    p2 = evaluate_prosopography_and_operator_separation(parsed, p1, n_permutations=400, seed=17)
    assert p2["role_partition_counts"]["header_operator_or_place_candidates"] == 6
    assert p2["role_partition_counts"]["recipient_entry_candidates"] == 18
    assert p2["prosopography_roster_network"]["verdict"] == "CONFIRMED"
    assert len(p2["prosopography_roster_network"]["recurring_rosters"]) == 6


def test_saved_step2_report_integrity_and_guardrails() -> None:
    """Verify saved Step 2 report preserves locked SHA-256 thresholds, confirmed rosters, and SUGGESTIVE match guardrail."""
    assert REPORT_JSON.exists(), "Run `glypheion audit-prosopography` to generate report."
    r = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    assert r["zero_llm_verified"] is True
    assert r["thresholds_locked_before_run"] is True
    assert r["preregistered_thresholds_sha256"] == PREREGISTERED_PROSOPOGRAPHY_SHA256

    p1 = r["pillar_2_1_slot_and_hand_concentration"]
    assert p1["global_slot_rigidity"]["verdict"] == "CONFIRMED"
    assert p1["global_within_site_scribal_hand_concentration"]["verdict"] == "CONFIRMED"
    assert p1["global_tablet_site_concentration"]["verdict"] == "CONFIRMED"

    p2 = r["pillar_2_2_prosopography_and_operator_separation"]
    assert p2["prosopography_roster_network"]["verdict"] == "CONFIRMED"
    assert len(p2["prosopography_roster_network"]["recurring_rosters"]) >= 3

    # Strict guardrail: every individual cross-script candidate match must stay flagged SUGGESTIVE
    p3 = r["pillar_2_3_cross_script_onomastics"]
    for gk in (
        "recipient_entry_candidates_audit",
        "header_operator_or_place_candidates_audit",
        "combined_accounting_candidates_audit",
    ):
        for cand in p3[gk]["candidates_all_flagged_suggestive"]:
            assert cand["candidate_status"] == "SUGGESTIVE"
