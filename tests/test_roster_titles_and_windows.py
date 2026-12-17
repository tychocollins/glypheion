"""Unit tests for Step 6C roster vs. admin title, context-window & RA2 audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.roster_titles_and_windows import (
    PREREGISTERED_STEP6C_SHA256,
    _classify_neighbor_token,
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


def test_step6c_module_zero_llm() -> None:
    src = Path("glypheion/roster_titles_and_windows.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_neighbor_token_classifier() -> None:
    assert _classify_neighbor_token(None) == "LINE_EDGE"
    assert _classify_neighbor_token("20") == "NUMERAL"
    assert _classify_neighbor_token("GRA") == "COMMODITY_IDEOGRAM"
    assert _classify_neighbor_token("KI-MA-RU") == "SYLLABIC_WORD"


def test_saved_step6c_audit_integrity() -> None:
    path = Path("data/processed/step6c_rosters_titles_windows.json")
    assert path.exists(), "Run `glypheion audit-rosters-and-windows` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_STEP6C_SHA256

    # Pillar 1: Roster entities separate cleanly from Admin headers/operators on numeral_rate
    p1 = data["pillar_1_roster_vs_title_classifier"]
    assert p1["separation_tests_roster_vs_admin"]["numeral_rate"]["verdict"] == "CONFIRMED"
    assert p1["bucket_counts"]["SEALING_NODULE_TAG"] == 4

    # Pillar 2: Sealing nodule catches on I-RA2, SI-KA, DA-KA vs. genuine Zakros numeric tablets
    p2 = data["pillar_2_borderline_context_windows"]
    ht_map = {r["word"]: r for r in p2["hagia_triada_5_6_tablet_cliff"]}
    for nod_w in ("I-RA₂", "SI-KA", "DA-KA"):
        assert ht_map[nod_w]["all_tablets"] is False
        assert ht_map[nod_w]["numeral_line_rate"] == 0.0

    za_map = {r["word"]: r for r in p2["zakros_marginal_words"]}
    for za_w in ("SI-PI-KI", "*28B-NU-MA-RE", "QE-SI-ZU-E"):
        assert za_map[za_w]["all_tablets"] is True
        assert za_map[za_w]["numeral_line_rate"] == 1.0
        assert za_map[za_w]["right_neighbor_classes"] == {"NUMERAL": za_map[za_w]["occurrences"]}

    # Pillar 3: RA2 token-level CONFIRMED vs. type-level NULL honestly recorded
    ra2 = data["pillar_3_bipartite_compounds_and_ra2_audit"]["corpus_wide_ra2_vs_ra_audit"]
    assert ra2["token_level_ht_test"]["verdict"] == "CONFIRMED"
    assert ra2["type_level_ht_test"]["verdict"] == "NULL"
