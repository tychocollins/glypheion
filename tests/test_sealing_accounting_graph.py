"""Unit tests for Step 7C Hidden Accounting Graph (Wa/Wb/Wc Sealings <-> Clay Tablets)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from glypheion.sealing_accounting_graph import (
    PREREGISTERED_SEALING_GRAPH_SHA256,
    _average_ranks,
    _is_clean_word,
    _is_standalone_single_sign,
    _spearman_rho,
    _support_code,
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


def test_step7c_module_zero_llm() -> None:
    src = Path("glypheion/sealing_accounting_graph.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(m) for m in FORBIDDEN_LLM_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(m) for m in FORBIDDEN_LLM_MODULES)


def test_step7c_helpers_and_midrank_spearman() -> None:
    assert _support_code("HTWa1020") == "Wa"
    assert _support_code("KHWc2001") == "Wc"
    assert _support_code("HT122a") == "Tablet"
    assert _support_code("IOZa2") == "Za"

    assert _is_clean_word("KA-KU-PA") is True
    assert _is_clean_word("*188-DU") is True
    assert _is_clean_word("*409-VS") is False
    assert _is_clean_word("*304+PA") is False
    assert _is_clean_word("KU") is False

    assert _is_standalone_single_sign("*301") is True
    assert _is_standalone_single_sign("KU") is True
    assert _is_standalone_single_sign("GRA") is False
    assert _is_standalone_single_sign("KA-KU-PA") is False

    ranks = _average_ranks(np.array([0.0, 0.0, 0.0, 5.0, 5.0, 10.0]))
    assert np.allclose(ranks, np.array([2.0, 2.0, 2.0, 4.5, 4.5, 6.0]))
    assert abs(_spearman_rho(np.array([0.0, 0.0, 1.0, 2.0]), np.array([0.0, 0.0, 1.0, 2.0])) - 1.0) < 1e-9
    assert abs(_spearman_rho(np.array([0.0, 0.0, 1.0, 2.0]), np.array([2.0, 2.0, 1.0, 0.0])) + 1.0) < 1e-9


def test_saved_step7c_sealing_graph_integrity() -> None:
    path = Path("data/processed/step7c_sealing_accounting_graph.json")
    assert path.exists(), "Run `glypheion audit-sealing-graph` first"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["zero_llm_verified"] is True
    assert data["preregistered_config_sha256"] == PREREGISTERED_SEALING_GRAPH_SHA256

    # Pillar 1: Regional archival sealing-technology split CONFIRMED
    p1 = data["pillar_1_regional_sealing_architecture"]
    assert p1["all_3_supports_chi2"]["verdict"] == "CONFIRMED"
    assert p1["wa_vs_wc_only_chi2"]["verdict"] == "CONFIRMED"

    # Pillar 2: Wa countermarks vs standalone tablet signs NULL (with unbiased midrank null mean ~ 0)
    p2 = data["pillar_2_wa_countermarks_vs_tablets"]
    assert p2["spearman_rank_correlation"]["verdict"] == "NULL"
    assert abs(p2["spearman_rank_correlation"]["null_mean_rho"]) < 0.05
    assert p2["top10_countermark_overlap"]["verdict"] == "NULL"

    # Pillar 3: Wc vs Wa richness CONFIRMED; L0 header enrichment NULL
    p3 = data["pillar_3_sealing_to_tablet_bridges"]
    assert p3["wc_vs_wa_lexical_logogram_richness"]["verdict"] == "CONFIRMED"
    assert p3["wc_vs_wa_lexical_logogram_richness"]["wc_rich_rate"] > 0.55
    assert p3["wc_vs_wa_lexical_logogram_richness"]["wa_rich_rate"] < 0.06
    assert p3["bridge_word_tablet_l0_header_enrichment"]["verdict"] == "NULL"

    # Pillar 4: 4 famous Wa nodule batches isolated from tablets; 6 same-site word bridges & *304+PA ligature bridge
    p4 = data["pillar_4_bipartite_reconciliation_graph"]
    iso = p4["famous_nodule_batch_isolation_check"]
    for w in ("I-RA₂", "SI-KA", "DA-KA", "*86-RO"):
        assert iso[w]["completely_isolated_from_tablets"] is True
        assert iso[w]["tablet_count"] == 0

    same_site_words = {wb["word"] for wb in p4["word_bridges"] if wb["same_site_reconciled"]}
    assert {"KU-PA", "KA-KU-PA", "PA-SE-JA", "PA-TA-NE", "*188-DU", "KU-MI-NA-QE"}.issubset(same_site_words)

    same_site_ligs = {lb["ligature_or_ideogram"] for lb in p4["ligature_bridges"] if lb["same_site_reconciled"]}
    assert "*304+PA" in same_site_ligs
