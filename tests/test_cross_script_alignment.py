"""Unit, synthetic-control, and provenance tests for Step 4 (glypheion/cross_script_alignment.py)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from glypheion.cross_script_alignment import (
    PREREGISTERED_CROSS_SCRIPT_SHA256,
    _classify_alignment_verdict,
    _run_dual_null_sequence_alignment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "glypheion" / "cross_script_alignment.py"
REPORT_JSON = REPO_ROOT / "data" / "processed" / "cross_script_alignment_report.json"


def test_cross_script_module_uses_zero_llms() -> None:
    """AST gate: cross_script_alignment.py must never import LLM libraries."""
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    forbidden = {"openai", "anthropic", "google", "genai", "langchain", "litellm", "transformers", "ollama"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in forbidden


def test_dual_null_alignment_passes_true_bridge_and_rejects_random_plugging() -> None:
    """Synthetic control: true 3-sign formula bridge must pass BOTH nulls; scrambled map must fail NULL."""
    rng = np.random.default_rng(123)
    # 15 signs in synthetic script A mapped 1-to-1 to 15 CV values in script B
    true_map = {
        f"{i:03d}": cv
        for i, cv in enumerate(
            ["KA", "TA", "RA", "SA", "NA", "DA", "PA", "MA", "KU", "TU", "RU", "SU", "NI", "DI", "PI"],
            start=1,
        )
    }
    # 12 shared 3-sign formulas + 12 non-matching source words
    src_groups = [
        ("001", "002", "003"),
        ("004", "005", "006"),
        ("007", "008", "009"),
        ("010", "011", "012"),
        ("013", "014", "015"),
        ("001", "004", "007"),
        ("002", "005", "008"),
        ("003", "006", "009"),
        ("010", "013", "001"),
        ("011", "014", "002"),
        ("012", "015", "003"),
        ("005", "010", "015"),
    ]
    target_vocab = {"-".join(true_map[s] for s in g) for g in src_groups}
    # Add 12 unmatched source formulas so not 100% of groups match
    extra_src = [
        ("015", "001", "008"),
        ("014", "002", "007"),
        ("013", "003", "006"),
        ("012", "004", "005"),
        ("011", "009", "001"),
        ("010", "008", "002"),
        ("009", "007", "003"),
        ("008", "006", "004"),
        ("007", "005", "011"),
        ("006", "004", "012"),
        ("005", "003", "013"),
        ("004", "002", "014"),
    ]

    res_true = _run_dual_null_sequence_alignment(
        src_groups + extra_src, true_map, target_vocab, min_len=3, n_permutations=400, rng=rng, label="true"
    )
    verdict_true = _classify_alignment_verdict(
        res_true["sign_map_null_p"],
        res_true["sign_map_null_z"],
        res_true["sequence_null_p"],
        res_true["sequence_null_z"],
        res_true["sign_map_null_p"],
        res_true["sequence_null_p"],
        res_true["observed_exact_matches"],
    )
    assert res_true["observed_exact_matches"] == 12
    assert verdict_true == "CONFIRMED"

    # Negative control: arbitrary random scrambled sign map (motif-plugging decoy) must return NULL!
    keys = list(true_map.keys())
    vals = list(true_map.values())
    bad_vals = [str(v) for v in np.random.default_rng(999).permutation(vals)]
    bad_map = {k: v for k, v in zip(keys, bad_vals, strict=True)}
    res_bad = _run_dual_null_sequence_alignment(
        src_groups + extra_src, bad_map, target_vocab, min_len=3, n_permutations=400, rng=rng, label="bad"
    )
    verdict_bad = _classify_alignment_verdict(
        res_bad["sign_map_null_p"],
        res_bad["sign_map_null_z"],
        res_bad["sequence_null_p"],
        res_bad["sequence_null_z"],
        res_bad["sign_map_null_p"],
        res_bad["sequence_null_p"],
        res_bad["observed_exact_matches"],
    )
    assert verdict_bad == "NULL"


def test_saved_step4_report_integrity_and_guardrails() -> None:
    """Verify saved Step 4 report enforces locked SHA-256 hash, dual nulls, and SUGGESTIVE candidate tags."""
    assert REPORT_JSON.exists(), "Run `glypheion audit-cross-script` to generate report."
    r = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    assert r["zero_llm_verified"] is True
    assert r["thresholds_locked_before_run"] is True
    assert r["preregistered_thresholds_sha256"] == PREREGISTERED_CROSS_SCRIPT_SHA256

    p1 = r["pillar_4_1_chic_vs_linear_a"]
    by_ch = {t["label"]: t for t in p1["alignment_tests"]}
    assert by_ch["chic_archives_vs_la_clay_ledgers"]["verdict"] == "CONFIRMED"
    assert by_ch["chic_seals_vs_la_stone_ritual"]["verdict"] == "NULL"

    p2 = r["pillar_4_2_linear_a_vs_cypro_minoan"]
    by_cm = {t["label"]: t for t in p2["alignment_tests"]}
    assert by_cm["cm_vs_la_lr_merged_len3plus"]["observed_exact_matches"] == 0
    assert by_cm["cm_vs_la_lr_merged_len3plus"]["verdict"] == "NULL"

    # Every individual cross-script candidate match must stay flagged SUGGESTIVE
    for section in (p1["alignment_tests"], p2["alignment_tests"]):
        for t in section:
            for pair in t.get("matched_pairs_suggestive", []):
                assert pair["candidate_status"] == "SUGGESTIVE"

    p3 = r["pillar_4_3_three_script_structural_typology"]
    prof_by = {p["subcorpus"]: p for p in p3["structural_morphology_profiles"]}
    assert prof_by["Cypro_Minoan_All"]["prefix_verdict"] == "CONFIRMED"
    assert prof_by["Cypro_Minoan_All"]["suffix_verdict"] == "CONFIRMED"
    assert prof_by["Linear_A_Stone_Ritual"]["recurring_token_share"] > 0.0
