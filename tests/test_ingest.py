"""Tests for Phase 1 normalized corpus ingestion & schema integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from glypheion.data.ingest import load_corpus_jsonl


def test_processed_corpora_exist_and_match_schema() -> None:
    proc = Path("data/processed")
    for stem in ("linear_b", "linear_a"):
        pq_path = proc / f"{stem}.parquet"
        jl_path = proc / f"{stem}.jsonl"
        assert pq_path.exists(), f"Missing {pq_path}"
        assert jl_path.exists(), f"Missing {jl_path}"

        df = pd.read_parquet(pq_path)
        required_cols = {
            "inscription_id",
            "script",
            "site",
            "scribe_hand",
            "raw_unicode_glyphs",
            "transliterated_tokens",
            "logograms",
            "numerals",
            "image_path",
            "damage_mask",
        }
        assert required_cols.issubset(set(df.columns))
        assert len(df) > 1000

        records = load_corpus_jsonl(jl_path)
        assert len(records) == len(df)
        sample = records[0]
        assert len(sample["transliterated_tokens"]) == len(sample["damage_mask"])


def test_ht13_present_and_reconciled_with_kaphtor() -> None:
    records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    ht13 = next((r for r in records if r["inscription_id"] == "HT13"), None)
    assert ht13 is not None
    assert ht13["site"] == "Haghia Triada"
    assert "KU-RO" in ht13["transliterated_tokens"]
    assert ht13["metadata"].get("in_kaphtor") is True

    stats = json.loads(Path("data/processed/corpus_stats.json").read_text(encoding="utf-8"))
    assert stats["linear_b"]["inscriptions"] >= 5000
    assert stats["linear_a"]["inscriptions"] >= 1700
    assert stats["linear_a"]["kaphtor_cross_check"]["reconciled_overlap"] >= 1650
