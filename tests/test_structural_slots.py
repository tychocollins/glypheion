"""Unit tests for Phase 10: Ideogram slots, structural motifs, and damaged-tablet restorations."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from glypheion.engine.structural_slots import (
    SHOWCASE_EXCLUDED_IDS,
    analyze_edge_restorations,
    analyze_ideogram_slots,
    analyze_structural_motifs,
    classify_logogram_slot,
    classify_verdict,
    format_structural_report,
    holm_bonferroni,
    is_clean_lexical_word,
    run_structural_slot_investigation,
)


def test_holm_bonferroni_monotonic_and_exact() -> None:
    raw = [0.04, 0.001, 0.02, 0.50]
    adj = holm_bonferroni(raw)
    assert len(adj) == 4
    # Sorted: 0.001 (*4 = 0.004), 0.02 (*3 = 0.06), 0.04 (*2 = 0.08), 0.50 (*1 = 0.50)
    assert np.isclose(adj[1], 0.004)
    assert np.isclose(adj[2], 0.06)
    assert np.isclose(adj[0], 0.08)
    assert np.isclose(adj[3], 0.50)
    assert all(0.0 <= p <= 1.0 for p in adj)


def test_classify_verdict_strict_gates() -> None:
    assert classify_verdict(p_raw=0.0005, p_holm=0.005, z_score=3.5) == "CONFIRMED"
    assert classify_verdict(p_raw=0.002, p_holm=0.04, z_score=3.5) == "SUGGESTIVE"
    assert classify_verdict(p_raw=0.005, p_holm=0.25, z_score=2.5) == "SUGGESTIVE"
    assert classify_verdict(p_raw=0.005, p_holm=0.008, z_score=2.1) == "SUGGESTIVE"
    assert classify_verdict(p_raw=0.18, p_holm=1.0, z_score=0.9) == "NULL"


def test_logogram_and_lexical_classifiers() -> None:
    assert classify_logogram_slot("VINa") == ["VIN"]
    assert classify_logogram_slot("OLE+U") == ["OLE"]
    assert classify_logogram_slot("*411-VS") == ["VESSEL"]
    assert set(classify_logogram_slot("KU-RO")) == {"KU-RO", "TOTAL_DEFICIT"}
    assert set(classify_logogram_slot("KI-RO")) == {"KI-RO", "TOTAL_DEFICIT"}
    assert is_clean_lexical_word("SA-RA₂") == "SA-RA₂"
    assert is_clean_lexical_word("130") is None
    assert is_clean_lexical_word("[DAMAGED]") is None
    assert is_clean_lexical_word("VIN") is None
    assert is_clean_lexical_word("KU-RO") is None


def test_ideogram_slot_planted_signal_vs_null() -> None:
    # Build synthetic corpus where word WA-NA locks onto VIN and word TE-KI locks onto OLE
    records = []
    for i in range(20):
        records.append(
            {
                "inscription_id": f"SYN_V_{i}",
                "site": "Haghia Triada",
                "transliterated_tokens": ["WA-NA", "PA-TO", "VIN", "10"],
            }
        )
        records.append(
            {
                "inscription_id": f"SYN_O_{i}",
                "site": "Haghia Triada",
                "transliterated_tokens": ["TE-KI", "MU-RU", "OLE", "12"],
            }
        )
    res = analyze_ideogram_slots(records, n_permutations=400, seed=7)
    g_word = next(
        t for t in res["global_concentration_tests"] if t["metric"] == "tablet_word_x_logogram_MI"
    )
    assert g_word["verdict"] == "CONFIRMED"
    assert g_word["z_score"] > 3.0
    top_pairs = {(r["feature"], r["slot"]): r["verdict"] for r in res["word_slot_enrichment"]["top_pairs"]}
    assert top_pairs[("WA-NA", "VIN")] == "CONFIRMED"
    assert top_pairs[("TE-KI", "OLE")] == "CONFIRMED"


def test_structural_motifs_planted_support_clustering() -> None:
    records = []
    for i in range(12):
        records.append(
            {
                "inscription_id": f"ST_{i}",
                "site": "Iouktas",
                "scribe_hand": "",
                "transliterated_tokens": ["JA-SA-SA-RA", "U-NA-KA-NA-SI", "I-PI-NA-MA"],
                "lines": [["JA-SA-SA-RA", "U-NA-KA-NA-SI", "I-PI-NA-MA"]],
                "metadata": {"support": "Stone vessel"},
            }
        )
        records.append(
            {
                "inscription_id": f"TB_{i}",
                "site": "Haghia Triada",
                "scribe_hand": "Scribe A" if i < 6 else "Scribe B",
                "transliterated_tokens": ["SA-RA₂", "GRA", "10", "KU-RO", "10"],
                "lines": [["SA-RA₂", "GRA", "10"], ["KU-RO", "10"]],
                "metadata": {"support": "Tablet"},
            }
        )
    res = analyze_structural_motifs(records, n_permutations=300, seed=11)
    sup_align = next(
        t
        for t in res["structural_clustering"]["alignment_tests"]
        if t["alignment_target"] == "structural_clusters_vs_archaeological_support"
    )
    assert sup_align["verdict"] == "CONFIRMED"
    assert sup_align["observed_ami"] > 0.5


def test_edge_restoration_excludes_showcase_and_flags_uncertainty() -> None:
    records = [
        # Showcase tablet HT13 must be excluded
        {
            "inscription_id": "HT13",
            "site": "Haghia Triada",
            "transliterated_tokens": ["RE-ZA", "5", "KU-RO", "10"],
            "damage_mask": [False, True, False, False],
            "lines": [["RE-ZA", "5"], ["KU-RO", "10"]],
            "metadata": {"support": "Tablet"},
        },
        # Non-showcase uniquely solvable damaged ledger
        {
            "inscription_id": "SYN_UNIQ",
            "site": "Haghia Triada",
            "transliterated_tokens": ["A-NA", "4", "BE-RO", "[DAMAGED]", "KU-RO", "10"],
            "damage_mask": [False, False, False, True, False, False],
            "lines": [["A-NA", "4"], ["BE-RO", "[DAMAGED]"], ["KU-RO", "10"]],
            "metadata": {"support": "Tablet"},
        },
        # Non-showcase underdetermined 2-unknown damaged ledger
        {
            "inscription_id": "SYN_BOUND",
            "site": "Khania",
            "transliterated_tokens": ["A-NA", "[DAMAGED]", "BE-RO", "[DAMAGED]", "KU-RO", "10"],
            "damage_mask": [False, True, False, True, False, False],
            "lines": [["A-NA", "[DAMAGED]"], ["BE-RO", "[DAMAGED]"], ["KU-RO", "10"]],
            "metadata": {"support": "Tablet"},
        },
    ]
    res = analyze_edge_restorations(records, sigla_index={})
    ids = {r["inscription_id"] for r in res["ledger_reconciliation_candidates"]["tablets"]}
    assert "HT13" not in ids
    assert res["showcase_ledgers_excluded_count"] == 1
    assert "HT13" in SHOWCASE_EXCLUDED_IDS

    by_id = {r["inscription_id"]: r for r in res["ledger_reconciliation_candidates"]["tablets"]}
    assert by_id["SYN_UNIQ"]["verdict"] == "CONFIRMED"
    assert by_id["SYN_UNIQ"]["solved_or_residual"] == "6"
    assert by_id["SYN_BOUND"]["verdict"] == "SUGGESTIVE"
    assert by_id["SYN_BOUND"]["solved_or_residual"] == "10"

    # Probabilistic edge sign candidates are NEVER falsely marked CONFIRMED
    for cand in res["edge_sign_restoration_candidates"]["top_candidates"]:
        assert cand["verdict"] in {"SUGGESTIVE", "NULL"}


def test_zero_llm_static_ast_check() -> None:
    src = Path("glypheion/engine/structural_slots.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"openai", "anthropic", "google", "genai", "litellm", "langchain"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


def test_real_corpus_smoke_and_report_outputs(tmp_path: Path) -> None:
    corpus_path = Path("data/processed/linear_a.jsonl")
    if not corpus_path.exists():
        return
    out_json = tmp_path / "structural_slots_report.json"
    out_txt = tmp_path / "structural_slots_report.txt"
    report = run_structural_slot_investigation(
        corpus_path=corpus_path,
        output_json=out_json,
        output_txt=out_txt,
        n_permutations=50,
        seed=42,
    )
    assert out_json.exists()
    assert out_txt.exists()
    assert report["metadata"]["zero_llm_verified"] is True
    assert report["metadata"]["inscriptions_loaded"] == 1721
    assert all(v["verdict"] in {"CONFIRMED", "SUGGESTIVE", "NULL"} for v in report["verdict_ledger"])
    txt = format_structural_report(report)
    assert "EXECUTIVE VERDICT LEDGER" in txt
    assert "[CONFIRMED ]" in txt
