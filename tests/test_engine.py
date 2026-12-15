"""Tests for Phase 3 Linear A discovery engine (allographs, inpainting, ledger math)."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from glypheion.engine.accounting import format_fraction, parse_minoan_number


def test_minoan_fraction_parser_and_formatter() -> None:
    assert parse_minoan_number("130") == Fraction(130, 1)
    assert parse_minoan_number("¹⁄₂") == Fraction(1, 2)
    assert parse_minoan_number("³⁄₄") == Fraction(3, 4)
    assert parse_minoan_number("¹⁄₁₆") == Fraction(1, 16)
    assert format_fraction(Fraction(261, 2)) == "130 1/2"
    assert format_fraction(Fraction(-1, 2)) == "-1/2"
    assert format_fraction(Fraction(-5, 2)) == "-2 1/2"
    assert format_fraction(Fraction(5, 1)) == "5"


def test_phase3_metrics_artifacts_valid() -> None:
    allo = json.loads(Path("metrics/linear_a_allographs.json").read_text(encoding="utf-8"))
    assert allo["summary"]["signs_analyzed"] >= 75
    assert allo["summary"]["signs_with_visual_crops"] >= 65
    assert allo["summary"]["scribe_hand_controlled"] is True
    assert allo["summary"]["same_scribe_minimal_pair_veto"] is True
    assert allo["summary"]["sigla_stats"]["sigla_documents"] >= 750
    assert len(allo["mystery_sign_identifications"]) >= 10
    assert len(allo["structural_confusability_pairs"]) >= 10
    # Verify known contrastive core CV pairs (PA/TO, DI/TO) are NEVER proposed as mystery merges
    mystery_pairs = {tuple(sorted((c["sign_a"], c["sign_b"]))) for c in allo["mystery_sign_identifications"]}
    assert ("PA", "TO") not in mystery_pairs
    assert ("DI", "TO") not in mystery_pairs
    # Verify HT 13 mystery sign *118 report is present
    r118 = allo["ht13_mystery_sign_118_report"]
    assert r118["present_in_analysis"] is True
    assert len(r118["top_unvetoed_joint_matches"]) >= 3
    assert len(allo["galaxy_nodes"]) == allo["summary"]["signs_analyzed"]

    inp = json.loads(Path("metrics/linear_a_inpaint.json").read_text(encoding="utf-8"))
    assert inp["summary"]["held_out_masked_signs"] >= 400
    assert inp["summary"]["held_out_top1_accuracy"] > inp["summary"]["frequency_baseline_top1"]
    assert inp["summary"]["held_out_top5_accuracy"] > inp["summary"]["frequency_baseline_top5"]
    assert inp["summary"]["sigla_documents_matched"] >= 700
    assert inp["summary"]["broken_lacuna_slots_restored"] >= 100
    # Verify ZA26a context never glues across word break into 'KI-KI [?]'
    za26_slots = [r for r in inp["top_lacuna_restorations"] if r["inscription_id"] == "ZA26a"]
    for slot in za26_slots:
        assert "KI-KI" not in slot["display_context"]

    acc = json.loads(Path("metrics/linear_a_accounting.json").read_text(encoding="utf-8"))
    assert acc["summary"]["total_ledger_tablets"] >= 35
    assert acc["summary"]["exact_sum_matches"] >= 5
    assert acc["summary"]["solved_missing_entries"] >= 5
    assert acc["summary"]["fraction_signs_solved"] >= 8
    j_entry = next(f for f in acc["fraction_solver"]["solved_fractions"] if f["sign_code"] == "J")
    assert j_entry["solved_fraction"] == "1/2"
    assert acc["ht13_forensic_analysis"]["damaged_entry"]["solved_exact_value"] == "5"

    # Verify HT 13 exact mathematical solution for damaged RE-ZA
    ht13 = next(ledger for ledger in acc["all_ledgers"] if ledger["inscription_id"] == "HT13")
    eq = ht13["equations"][0]
    assert eq["status"] == "uniquely_solved"
    assert eq["solved_entries"][0]["label"] == "RE-ZA"
    assert eq["solved_entries"][0]["solved_exact_value"] == "5"
