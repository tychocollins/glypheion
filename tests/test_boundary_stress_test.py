"""Unit tests for Step 5B adversarial boundary stress-test audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.boundary_stress_test import PREREGISTERED_STRESS_TEST_SHA256

FORBIDDEN_LLM_MODULES = (
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "litellm",
    "langchain",
    "transformers",
)


def test_boundary_stress_test_module_zero_llm() -> None:
    src = Path("glypheion/boundary_stress_test.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_saved_boundary_stress_test_report_guardrails() -> None:
    path = Path("data/processed/boundary_stress_test_report.json")
    assert path.exists(), "Run `glypheion stress-test` to generate boundary_stress_test_report.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_STRESS_TEST_SHA256

    # Battery 1: single-tablet repetition trap must be 100% NULL
    b1 = data["battery_1_word_boundaries"]
    assert b1["single_tablet_repetition_trap"]["all_gated_null"] is True
    assert len(b1["compound_and_variant_pairs"]) == 7

    # Battery 2: 91 sign-row substitutions must have 0 CONFIRMED leaks & 100% single-tablet NULL
    b2 = data["battery_2_sign_multi_row_sweep"]
    assert b2["total_substitutions_tested"] == 91
    assert b2["zero_confirmed_phonetic_leaks"] is True
    assert b2["single_tablet_signs_100pct_null"] is True

    # Battery 3: all 9 CHIC matches audited & 4 subcorpora ablated
    b3 = data["battery_3_cross_script_and_subcorpus_splits"]
    assert b3["chic_9_matches_linear_a_role_audit"]["n_matches"] == 9
    assert len(b3["subcorpus_ablation"]) == 4
