"""Unit tests for Step 8B Null-Calibrated Linear A <-> Linear B Alignment."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.la_lb_alignment import (
    PREREGISTERED_LA_LB_SHA256,
    _final_vowel_key,
    _parse_norm_word,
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


def test_step8b_module_zero_llm() -> None:
    src = Path("glypheion/la_lb_alignment.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_step8b_subscript_normalization_and_fv_key() -> None:
    assert _parse_norm_word("SA-RA₂") == ("SA", "RA2")
    assert _parse_norm_word("sa-ra2") == ("SA", "RA2")
    assert _parse_norm_word("KU-PA₃-NU") == ("KU", "PA3", "NU")
    assert _parse_norm_word("GRA-PA") is None
    assert _parse_norm_word("*146;2") is None

    assert _final_vowel_key(("DI", "DE", "RU")) == (("DI", "DE"), "R")
    assert _final_vowel_key(("DI", "DE", "RO")) == (("DI", "DE"), "R")
    assert _final_vowel_key(("PA", "I")) is None


def test_saved_step8b_la_lb_alignment_integrity() -> None:
    path = Path("data/processed/step8b_la_lb_alignment.json")
    assert path.exists(), "Run `glypheion audit-la-lb-alignment` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_LA_LB_SHA256
    assert data["n_permutations"] == 2000

    # Pillar 1: Exact len>=3 & len>=4 CONFIRMED; len==2 NULL
    p1 = data["pillar_1_exact_and_geographic_overlap"]
    assert p1["exact_len3p_vs_null"]["verdict"] == "CONFIRMED"
    assert p1["exact_len4p_vs_null"]["verdict"] == "CONFIRMED"
    assert p1["exact_len4p_vs_null"]["observed"] == 3
    assert p1["exact_len2_collision_baseline"]["verdict"] == "NULL"

    # Pillar 2: Final-vowel adaptation CONFIRMED with majority non-O -> -O; Crete-Only adapted SUGGESTIVE
    p2 = data["pillar_2_hellenized_stem_and_vowel_alignment"]
    assert p2["final_vowel_adaptation_len3p_vs_null"]["verdict"] == "CONFIRMED"
    assert p2["final_vowel_adaptation_len3p_vs_null"]["non_o_to_o_hellenized_count"] >= 15
    assert p2["crete_specificity_adapted_len3p"]["verdict"] == "SUGGESTIVE"
    assert p2["stem_extension_len3p_vs_null"]["verdict"] == "NULL"

    # Pillar 3: 2-sign endings CONFIRMED DISJOINT_ANTI_CORRELATED
    p3 = data["pillar_3_role_stratification_and_syntax"]
    e2 = p3["two_sign_ending_freq_spearman"]
    assert e2["verdict"] == "CONFIRMED"
    assert e2["direction"] == "DISJOINT_ANTI_CORRELATED"
    assert e2["observed_rho"] < -0.5

    # Pillar 4: All three 4-sign exact matches are CRETE_ONLY, and DI-DE-RU -> DI-DE-RO & PA-JA-RE -> PA-JA-RO are logged
    p4 = data["pillar_4_auditable_match_ledger"]
    len4_matches = {m["word"]: m["lb_region"] for m in p4["exact_len3p_matches"] if m["n_signs"] >= 4}
    assert len4_matches == {
        "DA-I-PI-TA": "CRETE_ONLY",
        "SE-TO-I-JA": "CRETE_ONLY",
        "SU-KI-RI-TA": "CRETE_ONLY",
    }
    fv_by_la = {f["la_word"]: {t["lb_word"] for t in f["lb_vowel_adapted_forms"]} for f in p4["final_vowel_candidates"]}
    assert "DI-DE-RO" in fv_by_la["DI-DE-RU"]
    assert "PA-JA-RO" in fv_by_la["PA-JA-RE"]
