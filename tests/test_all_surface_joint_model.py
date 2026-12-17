"""Unit tests for Step 9A All-Surface Joint Model (Rooms + Glyph Geometry + Chronology + 4 Scripts)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.all_surface_joint_model import (
    PREREGISTERED_ALL_SURFACE_SHA256,
    _classify_glyph_box_token,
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


def test_step9a_module_zero_llm() -> None:
    src = Path("glypheion/all_surface_joint_model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_step9a_glyph_box_classifier() -> None:
    assert _classify_glyph_box_token("GRA") == "COMMODITY_IDEOGRAM"
    assert _classify_glyph_box_token("OLE+DI") == "COMMODITY_IDEOGRAM"
    assert _classify_glyph_box_token("*304") == "COMMODITY_IDEOGRAM"
    assert _classify_glyph_box_token("KU") == "PHONETIC_SYLLABOGRAM"
    assert _classify_glyph_box_token("RA₂") == "PHONETIC_SYLLABOGRAM"
    assert _classify_glyph_box_token("100") == "WHOLE_NUMERAL"
    assert _classify_glyph_box_token("¹⁄₂") == "FRACTION"
    assert _classify_glyph_box_token("*900") == "META"


def test_saved_step9a_all_surface_integrity() -> None:
    path = Path("data/processed/step9a_all_surface_joint_model.json")
    assert path.exists(), "Run `glypheion audit-all-surface` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_ALL_SURFACE_SHA256
    assert data["n_permutations"] == 2000

    # Pillar 1: HT Room x Support CONFIRMED (Portico 11/Room 13 holds all 858 Wa); Commodity & Vocab Purity NULL
    p1 = data["pillar_1_hagia_triada_room_archives"]
    assert p1["room_support_chi2"]["verdict"] == "CONFIRMED"
    assert p1["room_commodity_chi2"]["verdict"] == "NULL"
    assert p1["room_vocabulary_purity"]["verdict"] == "NULL"
    assert p1["room_by_support_counts"]["Portico 11 and Room 13"]["Wa"] == 858

    # Pillar 2: Strict 4-tier carved physical height hierarchy (Ideogram > Phonetic > Numeral > Fraction)
    p2 = data["pillar_2_physical_glyph_geometry"]
    assert p2["n_surfaces_analyzed"] >= 700
    assert p2["commodity_ideogram_vs_phonetic_height"]["verdict"] == "CONFIRMED"
    assert p2["whole_numeral_vs_fraction_height"]["verdict"] == "CONFIRMED"
    assert p2["opening_header_vs_body_height"]["verdict"] == "NULL"
    assert p2["kuro_kiro_operator_vs_body_height"]["verdict"] == "NULL"
    assert p2["unsolved_logogram_physical_heights"]["*305"]["mean_rel_h"] > 1.05

    # Pillar 3: Old Palace MM vs Neo-Palatial LM support shift & sign continuity both CONFIRMED
    p3 = data["pillar_3_chronological_stratigraphy"]
    assert p3["era_support_chi2"]["verdict"] == "CONFIRMED"
    assert p3["cross_era_sign_continuity_spearman"]["verdict"] == "CONFIRMED"
    assert "A-TA-I-*301-WA-JA" in p3["chronological_survivor_words_mm_to_lm"]

    # Pillar 4: Archival Clay vs Seals/Ritual numeric convergence CONFIRMED
    p4 = data["pillar_4_multiscript_surface_graph"]
    assert p4["archival_clay_vs_seal_ritual_numeric_rate"]["verdict"] == "CONFIRMED"
