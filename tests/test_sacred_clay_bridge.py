"""Unit tests for Step 7D Sacred Stone & Non-Clay (Za/Zb/Zf/Zg) <-> Clay Tablet Bridge."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.sacred_clay_bridge import (
    PREREGISTERED_SACRED_CLAY_SHA256,
    _clean_phonetic_word,
    _count_cross_register_pairs,
    _is_libation_formula_word,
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


def test_step7d_module_zero_llm() -> None:
    src = Path("glypheion/sacred_clay_bridge.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_step7d_helpers() -> None:
    assert _clean_phonetic_word("JA-SA-SA-RA-ME") == ("JA", "SA", "SA", "RA", "ME")
    assert _clean_phonetic_word("*188-DU-SE") == ("*188", "DU", "SE")
    assert _clean_phonetic_word("KU") is None
    assert _clean_phonetic_word("*409-VS") is None
    assert _clean_phonetic_word("GRA-PA") is None
    assert _clean_phonetic_word("*304+PA") is None

    assert _is_libation_formula_word("A-TA-I-*301-WA-JA") is True
    assert _is_libation_formula_word("JA-SA-SA-RA-ME") is True
    assert _is_libation_formula_word("I-KU-PA₃-NA-TU-NA-TE") is False

    wa = {("I", "DA"), ("I", "JA", "PA"), ("I", "KU", "PA₃", "NA", "TU")}
    wb = {("I", "DA"), ("I", "JA", "PA", "ME"), ("KU", "PA₃", "NA", "TU")}
    cnts = _count_cross_register_pairs(wa, wb)
    assert cnts["exact_words"] == 1
    assert cnts["one_sign_prefix_bridges"] == 1
    assert cnts["one_sign_suffix_bridges"] == 1
    assert cnts["shared_nonidentical_3sign_stems"] >= 2


def test_saved_step7d_sacred_clay_bridge_integrity() -> None:
    path = Path("data/processed/step7d_sacred_clay_bridge.json")
    assert path.exists(), "Run `glypheion audit-sacred-clay-bridge` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_SACRED_CLAY_SHA256
    assert data["n_permutations"] == 3000

    # Pillar 1: Za/Zb <-> Tablet lexical overlap NULL under collision baseline; Zf <-> Za 3-stems CONFIRMED; Zf <-> Tablet NULL
    p1 = data["pillar_1_cross_register_stem_bridges"]
    assert p1["za_full_vs_tablet"]["exact_words"]["verdict"] == "NULL"
    assert p1["za_full_vs_tablet"]["one_sign_affix_bridges"]["verdict"] == "NULL"
    assert p1["zb_pottery_vs_tablet"]["exact_words"]["verdict"] == "NULL"
    assert p1["zf_metal_vs_za_stone"]["shared_nonidentical_3sign_stems"]["verdict"] == "CONFIRMED"
    assert p1["zf_metal_vs_tablet"]["exact_words"]["observed"] == 0
    assert p1["zf_metal_vs_tablet"]["exact_words"]["verdict"] == "NULL"

    # Pillar 2: Shared phonotactics CONFIRMED across all 10 tests (including De-Formulaized Za <-> Tablet)
    p2 = data["pillar_2_shared_phonotactics"]
    for key in ("za_full_vs_tablet", "za_deform_vs_tablet"):
        assert p2[key]["overall_sign_freq_spearman"]["verdict"] == "CONFIRMED"
        assert p2[key]["word_initial_sign_spearman"]["verdict"] == "CONFIRMED"
        assert p2[key]["word_final_sign_spearman"]["verdict"] == "CONFIRMED"
        assert p2[key]["bigram_transition_cosine"]["verdict"] == "CONFIRMED"
    assert p2["zb_pottery_vs_tablet"]["overall_sign_freq_spearman"]["verdict"] == "CONFIRMED"
    assert p2["zb_pottery_vs_tablet"]["bigram_transition_cosine"]["verdict"] == "CONFIRMED"

    # Pillar 3: JA-/A- initial enrichment CONFIRMED on Full Za, SUGGESTIVE on De-Formulaized Za
    p3 = data["pillar_3_register_affix_divergence"]
    assert p3["ja_a_initial_enrichment_za_full_vs_tablet"]["verdict"] == "CONFIRMED"
    assert p3["ja_a_initial_enrichment_za_deform_vs_tablet"]["verdict"] == "SUGGESTIVE"

    # Pillar 4: Key cross-register specimens verified in catalog
    p4 = data["pillar_4_bridge_catalog"]
    za_stems = {s["shared_stem"] for s in p4["za_stone_vs_tablet"]["shared_3sign_stem_pairs"]}
    assert "KU-PA₃-NA" in za_stems
    assert "I-JA-PA" in za_stems
    zf_za_exact = {e["word"] for e in p4["zf_metal_vs_za_stone"]["exact_word_bridges"]}
    assert "JA-SA-SA-RA-ME" in zf_za_exact
