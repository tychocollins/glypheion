"""Unit tests for Step 6D compound/bridge neighborhood frames & local-vs-cross-palace audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.neighborhood_frames import PREREGISTERED_STEP6D_SHA256

FORBIDDEN_LLM_MODULES = (
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "litellm",
    "langchain",
    "transformers",
)


def test_step6d_module_zero_llm() -> None:
    src = Path("glypheion/neighborhood_frames.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_saved_step6d_audit_integrity() -> None:
    path = Path("data/processed/step6d_neighborhood_frames.json")
    assert path.exists(), "Run `glypheion audit-neighborhood-frames` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_STEP6D_SHA256

    # Pillar 1: Ordered bigram total weight SUGGESTIVE; Zakros *28B-NU-MA-RE -> SI-PI-KI spans 3 physical objects
    p1 = data["pillar_1_ordered_bigram_frames"]
    assert p1["ordered_bigram_weight_test"]["verdict"] == "SUGGESTIVE"
    frames = {b["frame"]: b for b in p1["recurring_ordered_bigrams"]}
    assert frames["*28B-NU-MA-RE -> SI-PI-KI"]["distinct_physical_objects"] == 3
    assert frames["DA-RE -> KU-RO"]["distinct_physical_objects"] == 2

    # Pillar 2: Both Step 6C bucket split and clean single-vs-multi-site split recorded
    p2 = data["pillar_2_local_vs_cross_palace_body"]
    assert p2["step6c_bucket_split"]["tests"]["occurrence_log10_quantity"]["verdict"] == "NULL"
    assert p2["clean_site_count_split"]["tests"]["occurrence_log10_quantity"]["verdict"] == "CONFIRMED"
    assert p2["clean_site_count_split"]["tests"]["word_mean_log10_quantity"]["verdict"] == "NULL"

    # Pillar 3: Header -> Body global lock honestly gated NULL
    assert data["pillar_3_header_to_body_frames"]["verdict"] == "NULL"
