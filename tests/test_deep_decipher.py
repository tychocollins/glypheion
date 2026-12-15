"""Tests for Phase 6 Deep Structural Decipherment (Za MSA, 5-Stratum Semantics, Typology)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from glypheion.engine.deep_decipher import (
    REFERENCE_STRATA,
    _needleman_wunsch_align_to_profile,
    _phonological_similarity,
    _to_aegean_phonemes,
)


def test_needleman_wunsch_aligns_canonical_ioza2_libation_sentence() -> None:
    ioza2 = [
        ("A", "TA", "I", "*301", "WA", "JA"),
        ("JA", "DI", "KI", "TU"),
        ("JA", "SA", "SA", "RA", "ME"),
        ("U", "NA", "KA", "NA", "SI"),
        ("I", "PI", "NA", "MA"),
        ("SI", "RU", "TE"),
    ]
    aligned, score, fixed_slots = _needleman_wunsch_align_to_profile(ioza2)
    assert score > 10.0
    assert fixed_slots == [0, 1, 3, 4, 5, 6]
    assert aligned[0] == ["A-TA-I-*301-WA-JA"]
    assert aligned[3] == ["JA-SA-SA-RA-ME"]
    assert aligned[6] == ["SI-RU-TE"]


def test_aegean_phonological_folding_and_similarity() -> None:
    assert _to_aegean_phonemes("SU-PU") == "SuPu"
    assert _to_aegean_phonemes("sappu") == "SaPu"
    assert _phonological_similarity("SU-PU", "sappu") > 0.80
    assert _phonological_similarity("KU-RO", "kullu") > 0.70
    # Reference strata cover all 5 candidate language families with >= 60 total entries
    assert len(REFERENCE_STRATA) == 5
    total_ref = sum(len(v) for strat in REFERENCE_STRATA.values() for v in strat.values())
    assert total_ref >= 60


def test_phase6_decipher_outputs_and_flagship_figure() -> None:
    out_path = Path("data/processed/linear_a_deep_decipher.json")
    assert out_path.exists(), "Run `glypheion decipher` first."
    data = json.loads(out_path.read_text(encoding="utf-8"))

    # 1. Za Libation Formula MSA
    lib = data["libation_formula_msa"]
    assert lib["summary"]["n_permutations"] >= 2000
    assert lib["summary"]["aligned_formula_inscriptions"] >= 20
    assert lib["summary"]["order_concordance_observed"] >= 0.85
    assert lib["summary"]["order_concordance_p_value"] < 0.002
    assert len(lib["slot_profiles"]) == 7

    # 2. Semantic Anchor 5-Stratum Test
    sem = data["semantic_anchor_test"]
    assert sem["summary"]["n_permutations"] >= 2000
    assert len(sem["strata_comparison"]) == 5
    vessels = set(sem["summary"]["vessel_anchors"])
    assert {"SU-PU", "KA-RO-PA3", "PA-TA-QE"}.issubset(vessels)

    # 3. Typological & Vowel-Harmony Fingerprint
    typ = data["typological_fingerprint"]
    inv = typ["linear_a_invariants"]
    assert 0.5 < inv["prefix_to_suffix_ratio"] < 1.2
    assert inv["cv_reduplication_rate"] > typ["linear_b_matched_bootstrap"]["cv_reduplication_rate"]
    assert len(inv["vowel_transition_matrix_5x5"]) == 5
    assert len(typ["typological_rankings"]) == 8

    # 4. Flagship 4-panel visual figure
    png_path = Path("outputs/minoan_structural_decipherment.png")
    assert png_path.exists()
    with Image.open(png_path) as img:
        w, h = img.size
        assert w >= 1400 and h >= 1000
