"""Unit tests for Step 6A cross-site word bridge role & commodity consistency audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.cross_site_bridges import (
    PREREGISTERED_CROSS_SITE_BRIDGES_SHA256,
    _physical_object_id,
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


def test_cross_site_bridges_module_zero_llm() -> None:
    src = Path("glypheion/cross_site_bridges.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_physical_object_id_collapses_recto_verso() -> None:
    assert _physical_object_id("ZA11a") == "ZA11"
    assert _physical_object_id("ZA11b") == "ZA11"
    assert _physical_object_id("HT13") == "HT13"
    assert _physical_object_id("HTWa1020") == "HTWa1020"


def test_saved_cross_site_bridges_audit_integrity() -> None:
    path = Path("data/processed/cross_site_bridges_audit.json")
    assert path.exists(), "Run `glypheion audit-cross-site-bridges` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_CROSS_SITE_BRIDGES_SHA256

    gt = data["global_consistency_tests"]
    # Slot preservation across 18 recurring bridges is CONFIRMED (agreement & entropy)
    assert gt["slot_agreement_18_recurring_bridges"]["verdict"] == "CONFIRMED"
    assert gt["slot_entropy_18_recurring_bridges"]["verdict"] == "CONFIRMED"
    # Commodity preservation across sites is NULL (words switch commodities freely)
    assert gt["commodity_preservation_across_sites"]["verdict"] == "NULL"

    # Spotlight epigraphic facts verified
    sp = data["spotlight_bridges"]
    assert set(sp["RE-ZA"]["summary"]["unique_commodities"]) == {"CYP", "VIN", "VIR"}
    assert sp["DA-RE"]["summary"]["never_L0_header"] is True
    assert sp["KU-PA"]["summary"]["distinct_physical_objects"] == 4
    assert sp["KU-PA"]["summary"]["crosses_support_types"] is True
