"""Tests for Phase 5 Cross-Corpus Stem, Minoan Affix & Linear B Bridge Engine."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from glypheion.engine.cross_reference import (
    HT13_TARGET_WORDS,
    _score_affix_lexicon,
    _soft_phonetic_match,
)


def test_affix_scorer_detects_bare_and_alternating_stems() -> None:
    toy = {
        ("A", "SA", "SA", "RA"),
        ("A", "SA", "SA", "RA", "ME"),
        ("JA", "SA", "SA", "RA", "ME"),
        ("PA", "I", "TO"),
        ("PA", "I", "TI"),
    }
    pre, suf = _score_affix_lexicon(toy)
    assert suf["ME"]["bare_stem_attachments"] == 1
    assert suf["TO"]["alternating_stems"] == 1
    assert pre["JA"]["alternating_stems"] == 1


def test_soft_phonetic_match_controlled_aegean_classes() -> None:
    ok, n_diff, diffs = _soft_phonetic_match(("KU", "ZU", "NI"), ("KU", "DO", "NI"))
    assert ok is True
    assert n_diff == 1
    assert diffs == ["ZU↔DO"]

    ok2, _, _ = _soft_phonetic_match(("KU", "ZU", "NI"), ("PA", "I", "TO"))
    assert ok2 is False


def test_phase5_bridge_artifact_and_permutation_gates() -> None:
    bridge_path = Path("data/processed/linear_a_bridge.json")
    assert bridge_path.exists(), "Run `glypheion bridge` first."
    data = json.loads(bridge_path.read_text(encoding="utf-8"))

    # 1. Internal network & HT 13 7-word dossier
    internal = data["internal_network"]
    dossier = internal["ht13_dossier"]
    assert [d["word"] for d in dossier] == HT13_TARGET_WORDS
    assert internal["summary"]["ht13_words_with_external_matches"] >= 4

    # 2. Minoan affix discovery & permutation gate
    aff = data["minoan_affixes"]
    assert aff["summary"]["n_permutations"] >= 1000
    assert aff["summary"]["global_suffix_p_value"] < 0.01
    assert len(aff["top_suffixes"]) >= 5
    assert len(aff["top_prefixes"]) >= 5

    # 3. Linear A <-> Linear B bridge Tier 1, Tier 2, Tier 3
    br = data["linear_a_b_bridge"]
    bs = br["summary"]
    assert bs["tier1_exact_ge3_matches"] >= 10
    assert bs["tier1_p_value"] < 0.002
    assert bs["tier1_cretan_p_value"] < 0.002
    t1_words = {m["word"] for m in br["tier1_exact_anchors"]}
    assert "PA-I-TO" in t1_words

    # Tier 3 wildcard solver evaluated all 5 target mystery signs
    wc_signs = {w["mystery_sign"] for w in br["tier3_wildcard_solver"]}
    assert {"*118", "*301", "*22", "*79/ZU", "*86"}.issubset(wc_signs)

    # 4. Visual diagram rendered
    png_path = Path("outputs/cretan_bridge_network.png")
    assert png_path.exists()
    with Image.open(png_path) as img:
        w, h = img.size
        assert w >= 1200 and h >= 900
