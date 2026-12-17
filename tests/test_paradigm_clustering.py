"""Unit tests for Step 8A Deep Morphological Paradigm Clustering (Clay + Stone + Pottery)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.paradigm_clustering import (
    PREREGISTERED_PARADIGM_SHA256,
    _cv_consonant_vowel,
    _parse_clean_word,
    compute_paradigm_box_metrics,
)

FORBIDDEN_LLM_MODULES = (
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "litellm",
    "langchain",
    "transformers",
)


def test_step8a_module_zero_llm() -> None:
    src = Path("glypheion/paradigm_clustering.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_step8a_paradigm_box_math_and_cv_parser() -> None:
    assert _parse_clean_word("ko-no-so") == ("KO", "NO", "SO")
    assert _parse_clean_word("A-SI-*118") == ("A", "SI", "*118")
    assert _parse_clean_word("GRA-PA") is None
    assert _parse_clean_word("*212VAS+U") is None

    assert _cv_consonant_vowel("TA") == ("T", "A")
    assert _cv_consonant_vowel("PA₃") == ("P", "A")
    assert _cv_consonant_vowel("A") == ("V_PURE", "A")
    assert _cv_consonant_vowel("*118") is None

    # Synthetic 2x2 strict suffix box + 2x2 strict prefix box + 2-sign ending
    synth = {
        ("S1", "A", "TE"),
        ("S1", "A", "ME"),
        ("S2", "B", "TE"),
        ("S2", "B", "ME"),
        ("JA", "R1", "R2"),
        ("A", "R1", "R2"),
        ("JA", "R3", "R4"),
        ("A", "R3", "R4"),
        ("P1", "P2", "NA", "SI"),
        ("P3", "P4", "NA", "SI"),
    }
    m = compute_paradigm_box_metrics(synth)
    assert m["suf_strict_boxes"] == 1
    assert m["pref_strict_boxes"] == 1
    assert m["suf2_shared_stem_pairs"] == 1


def test_saved_step8a_paradigm_clustering_integrity() -> None:
    path = Path("data/processed/step8a_paradigm_clustering.json")
    assert path.exists(), "Run `glypheion audit-paradigms` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_PARADIGM_SHA256
    assert data["n_permutations"] == 2000

    # Pillar 1: Blind Linear B (Greek) is suffix-swapping (CONFIRMED strict suffix boxes, NULL strict prefix boxes)
    p1 = data["pillar_1_linear_b_blind_calibration"]
    assert p1["suffix_strict_2x2_boxes"]["verdict"] == "CONFIRMED"
    assert p1["suffix_bare_2x2_boxes"]["verdict"] == "CONFIRMED"
    assert p1["prefix_strict_2x2_boxes"]["verdict"] == "NULL"

    # Pillar 2: Linear A (Minoan) is the exact typological mirror on strict boxes:
    # NULL strict suffix boxes, CONFIRMED strict prefix boxes, CONFIRMED bare+1 suffix & prefix boxes, CONFIRMED 2-sign endings
    p2 = data["pillar_2_linear_a_paradigm_boxes"]
    assert p2["suffix_strict_2x2_boxes"]["verdict"] == "NULL"
    assert p2["suffix_bare_2x2_boxes"]["verdict"] == "CONFIRMED"
    assert p2["prefix_strict_2x2_boxes"]["verdict"] == "CONFIRMED"
    assert p2["prefix_bare_2x2_boxes"]["verdict"] == "CONFIRMED"
    assert p2["two_sign_ending_shared_pairs"]["verdict"] == "CONFIRMED"

    # Pillar 3: Honest NULL guardrails on slot/register shifts
    p3 = data["pillar_3_slot_and_register_validation"]
    assert p3["tablet_suffix_l0_header_shift"]["verdict"] == "NULL"
    assert p3["jai_prefix_za_stone_register_shift"]["verdict"] == "NULL"

    # Pillar 4: Canonical bare-affix sorting ('Ø' first) & key discovered clusters present
    p4 = data["pillar_4_paradigm_tables"]
    assert p4["top_suffix_bare_clusters"][0]["affix_a"] == "Ø"
    assert p4["top_prefix_bare_clusters"][0]["affix_a"] == "Ø"
    endings = {e["ending"] for e in p4["top_2sign_endings"]}
    assert {"-NA-SI", "-MI-NA", "-NA-TE", "-I-SE"}.issubset(endings)
    pref_pairs = {(c["affix_a"], c["affix_b"]) for c in p4["top_prefix_strict_clusters"]}
    assert ("A", "JA") in pref_pairs
