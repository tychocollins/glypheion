"""Unit tests for Step 7A exact rational fractional arithmetic & commodity metrology audit."""

from __future__ import annotations

import ast
import json
from fractions import Fraction
from pathlib import Path

from glypheion.metrology_audit import (
    PREREGISTERED_METROLOGY_SHA256,
    _parse_line_exact_fraction,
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


def test_step7a_module_zero_llm() -> None:
    src = Path("glypheion/metrology_audit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_exact_fraction_parser_handles_mixed_and_erased() -> None:
    q1, hf1, er1 = _parse_line_exact_fraction(["PA-DE", "5", "³⁄₄"])
    assert q1 == Fraction(23, 4)
    assert hf1 is True
    assert er1 is False

    q2, hf2, er2 = _parse_line_exact_fraction(["[[KI+MU]]", "[[14]]"])
    assert q2 == Fraction(14)
    assert hf2 is False
    assert er2 is True


def test_saved_step7a_metrology_audit_integrity() -> None:
    path = Path("data/processed/step7a_metrology_audit.json")
    assert path.exists(), "Run `glypheion audit-metrology` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_METROLOGY_SHA256

    # Pillar 1: All 5 special multi-col / recto-verso proofs are exact zero-residual matches
    p1 = data["pillar_1_kuro_exact_census"]
    assert p1["special_exact_proofs_count"] == 5
    assert all(sp["exact_match"] is True for sp in p1["special_exact_proofs"])

    # Pillar 2: 4 symbolic zero-free-parameter fraction proofs (HT104, HT9a impossibility, HT123+124a)
    p2 = data["pillar_2_symbolic_fraction_proofs"]
    assert len(p2) == 4
    assert all(sp["verdict"] == "CONFIRMED" for sp in p2)

    # Pillar 3: VIR integer headcount law CONFIRMED; Dry vs Liquid vs CYP fraction-sign mix NULL
    p3 = data["pillar_3_commodity_fraction_metrology"]
    assert p3["vir_integer_headcount_law"]["verdict"] == "CONFIRMED"
    assert p3["fraction_sign_regime_specialization_chi2"]["verdict"] == "NULL"
    assert p3["dry_vs_liquid_fraction_chi2"]["verdict"] == "NULL"

    # Pillar 4: 4-row HT 123+124a ratio honestly gated NULL by small sample size
    assert data["pillar_4_ht123_proportionality_and_kiro"]["verdict"] == "NULL"
