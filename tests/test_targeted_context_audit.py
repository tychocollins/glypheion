"""Unit tests for Step 8C Targeted Context Audit (Knossos CRETE_ONLY & Strict Prefix-Swap Pairs)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.targeted_context_audit import (
    PREREGISTERED_STEP8C_SHA256,
    _extract_lb_series,
    _is_kn_roster_series,
    _jaccard,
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


def test_step8c_module_zero_llm() -> None:
    src = Path("glypheion/targeted_context_audit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_step8c_helpers() -> None:
    assert _extract_lb_series({"metadata": {"label": "KN Da 1132"}}) == "Da"
    assert _extract_lb_series({"metadata": {"label": "KN As(2) 1516"}}) == "As"
    assert _is_kn_roster_series("Da") is True
    assert _is_kn_roster_series("As") is True
    assert _is_kn_roster_series("Ga") is False
    assert abs(_jaccard({"Tablet"}, {"Tablet"}) - 1.0) < 1e-9
    assert abs(_jaccard({"Za"}, {"Zb"}) - 0.0) < 1e-9


def test_saved_step8c_targeted_context_audit_integrity() -> None:
    path = Path("data/processed/step8c_targeted_context_audit.json")
    assert path.exists(), "Run `glypheion audit-targeted-contexts` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_STEP8C_SHA256
    assert data["n_permutations"] == 2000

    # Audit A: A2 Central-South Crete HT+PH SUGGESTIVE; A1 & A3 honestly NULL
    aa = data["audit_a_knossos_crete_only_context"]
    assert aa["a1_la_body_numeric_enrichment"]["verdict"] == "NULL"
    assert aa["a2_central_south_crete_provenance"]["verdict"] == "SUGGESTIVE"
    assert aa["a3_knossos_roster_series_enrichment"]["verdict"] == "NULL"
    assert len(aa["dossier_21_words"]) == 21

    # Audit B: All 3 global prefix-swap tests honestly NULL on n=9 pairs; dossier logs all 9 pairs
    ab = data["audit_b_strict_prefix_swap_pairs"]
    assert ab["b1_same_support_register_agreement"]["verdict"] == "NULL"
    assert ab["b2_same_site_colocality"]["verdict"] == "NULL"
    assert ab["b3_tablet_body_numeric_slot_agreement"]["verdict"] == "NULL"
    assert len(ab["dossier_9_pairs"]) == 9
