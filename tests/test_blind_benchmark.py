"""Tests for Phase 2 blind Linear B verification gate (zero phonetic leakage)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from glypheion.benchmarks.blind_kober_ventris import (
    blind_encode_corpus,
    detect_kober_triplets,
    extract_clean_linear_b_words,
    parse_ground_truth_cv,
    sinkhorn_knopp,
)


def test_blind_encoding_strips_all_phonetic_labels() -> None:
    words = [(("ko", "no", "so"), 10), (("pa", "i", "to"), 8), (("ko", "wo"), 5)]
    blind_words, blind_to_real = blind_encode_corpus(words, seed=7)
    for w, _ in blind_words:
        for sign_id in w:
            assert sign_id.startswith("SIGN_")
            assert sign_id in blind_to_real
    assert len(blind_to_real) == len({s for w, _ in words for s in w})


def test_parse_ground_truth_cv() -> None:
    assert parse_ground_truth_cv("ko") == ("k", "o")
    assert parse_ground_truth_cv("a") == ("", "a")
    assert parse_ground_truth_cv("ra2") == ("r", "a")
    assert parse_ground_truth_cv("pte") == ("pt", "e")


def test_sinkhorn_knopp_projects_to_doubly_stochastic() -> None:
    rng = np.random.default_rng(0)
    M = rng.uniform(0.1, 2.0, size=(6, 6))
    S = sinkhorn_knopp(M, n_iters=60)
    np.testing.assert_allclose(S.sum(axis=1), np.ones(6), atol=1e-4)
    np.testing.assert_allclose(S.sum(axis=0), np.ones(6), atol=1e-4)


def test_kober_triplets_and_saved_benchmark_gate_passed() -> None:
    words = extract_clean_linear_b_words(Path("data/processed/linear_b.jsonl"), min_sign_count=15)
    blind_words, _ = blind_encode_corpus(words, seed=42)
    kober = detect_kober_triplets(blind_words)
    assert kober["productive_triplets_count"] >= 50
    assert kober["stem_suffix_mi_types"] > 2.0

    report = json.loads(Path("metrics/linear_b_blind_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["gate_passed"] is True
    assert report["summary"]["vowel_column_accuracy"] >= 0.65
    assert report["summary"]["vowel_column_p_value"] < 0.002
    assert report["summary"]["consonant_pair_p_value"] < 0.002
