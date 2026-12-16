"""Unit tests for Step 5C Non-Hagia Triada subcorpus audit."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from glypheion.non_ht_subcorpus_audit import PREREGISTERED_NON_HT_SHA256

FORBIDDEN_LLM_MODULES = (
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "litellm",
    "langchain",
    "transformers",
)


def test_non_ht_module_zero_llm() -> None:
    src = Path("glypheion/non_ht_subcorpus_audit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_saved_non_ht_subcorpus_audit_integrity() -> None:
    path = Path("data/processed/non_ht_subcorpus_audit.json")
    assert path.exists(), "Run `glypheion audit-non-ht` to generate non_ht_subcorpus_audit.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_NON_HT_SHA256

    cp = data["corpus_partition"]
    assert cp["hagia_triada_clay"] + cp["non_ht_all"] == cp["total_linear_a"]
    assert cp["non_ht_clay_only"] == 552

    # Pillar 2: Zakros 3-word roster confirmed strictly outside Hagia Triada
    p2 = data["pillar_2_non_ht_syntax_and_rosters"]
    rn = p2["non_ht_roster_network"]
    assert rn["verdict"] == "CONFIRMED"
    assert any(
        {"*28B-NU-MA-RE", "SI-PI-KI", "QE-SI-ZU-E"}.issubset(set(c["words"]))
        for c in rn["rosters"]
    )

    # Pillar 3: Commodity specialization confirmed both entry-level and tablet-level outside HT
    p3 = data["pillar_3_commodity_specialization_and_86ro"]
    assert p3["all_major_sites_chi2"]["verdict"] == "CONFIRMED"
    assert p3["non_ht_sites_only_chi2"]["verdict"] == "CONFIRMED"
    assert p3["tablet_level_all_sites_chi2"]["verdict"] == "CONFIRMED"
    assert p3["tablet_level_non_ht_sites_chi2"]["verdict"] == "CONFIRMED"

    # Khania *86-RO sealing-nodule caveat explicitly recorded
    k86 = p3["khania_86ro_audit"]
    assert k86["all_sealing_nodules_batch"] is True
    assert "KH Wa" in k86["caveat"]
