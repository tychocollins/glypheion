"""Unit tests for Step 6B systematic morphological split, affix-flip & compound audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.morphological_splits import (
    PREREGISTERED_MORPHOLOGICAL_SPLITS_SHA256,
    _extract_affix_pairs,
    _strip_subscripts,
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


def test_morphological_splits_module_zero_llm() -> None:
    src = Path("glypheion/morphological_splits.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_affix_and_subscript_helpers() -> None:
    assert _strip_subscripts("SA-RA₂") == "SA-RA"
    assert _strip_subscripts("KU-PA₃-NU") == "KU-PA-NU"

    ext = _extract_affix_pairs({"A-SE", "RE-ZA", "A-SE-RE-ZA", "KI-RE-ZA", "RE-ZA-JA"})
    assert ("KI", "RE-ZA", "KI-RE-ZA") in ext["prefix_1sign"]
    assert ("JA", "RE-ZA", "RE-ZA-JA") in ext["suffix_1sign"]
    assert ("A-SE", "RE-ZA", "A-SE-RE-ZA") in ext["bipartite_compounds"]


def test_saved_morphological_splits_audit_integrity() -> None:
    path = Path("data/processed/morphological_splits_audit.json")
    assert path.exists(), "Run `glypheion audit-morphological-splits` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_MORPHOLOGICAL_SPLITS_SHA256

    # Pillar 1: all 5 productive morphology & compound counts beat positional syllabary null
    p1 = data["pillar_1_syllabary_collision_null"]
    for key in ("prefix_1sign", "suffix_1sign", "prefix_2sign", "suffix_2sign", "bipartite_compounds"):
        assert p1[key]["verdict"] == "CONFIRMED"

    # Pillar 2: suffix same-site affinity is SUGGESTIVE while global directional slot flips are NULL
    p2_suf = data["pillar_2_global_affix_proximity_and_shifts"]["suffix_1sign"]["tests"]
    assert p2_suf["same_site_overlap_rate"]["verdict"] == "SUGGESTIVE"
    assert p2_suf["delta_header_rate_affixed_minus_stem"]["verdict"] == "NULL"

    # Pillar 3: SA-RA₂ vs SA-RA role flip recorded
    subs = {r["subscript_form"]: r for r in data["pillar_3_per_affix_and_subscript_audits"]["subscript_variants"]}
    assert subs["SA-RA₂"]["role_flipped"] is True
    assert subs["SA-RA₂"]["sub_occs"] == 20
