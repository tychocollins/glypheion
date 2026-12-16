"""Integrity and hygiene tests for the unified Git-tracked proofs/ archive."""

from __future__ import annotations

import json
from pathlib import Path

from glypheion.engine.cognate_decipher import NULL_RESULT_CAVEAT
from glypheion.proofs import verify_proofs_manifest

PROOFS_DIR = Path(__file__).resolve().parents[1] / "proofs"


def test_proofs_manifest_sha256_and_hygiene() -> None:
    """Every saved proof file must exist, match its SHA-256 checksum, and contain no local paths."""
    res = verify_proofs_manifest(PROOFS_DIR)
    assert res["verified"] is True
    assert res["files_checked"] >= 14


def test_proofs_cover_all_phases_and_honest_verdicts() -> None:
    """Verify all major research phases are archived with honest verdicts and verbatim caveat."""
    manifest = json.loads((PROOFS_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    files = {entry["file"] for entry in manifest["proofs"]}

    required = {
        "01_corpus_stats.json",
        "02_linear_b_blind_benchmark.json",
        "03a_linear_a_accounting_ht13.json",
        "03b_linear_a_lacuna_inpainting.json",
        "03c_linear_a_allographs.json",
        "05_linear_a_b_bridge.json",
        "06_deep_decipher_za_prayers.json",
        "07_minoan_lexicon_and_grammar.json",
        "08_linear_a_bedrock_shannon.json",
        "09_cognate_decipher_audit.json",
        "09_cognate_decipher_audit.txt",
        "09_preregistered.json",
        "10_structural_slots_and_motifs.json",
        "10_structural_slots_and_motifs.txt",
    }
    assert required.issubset(files)
    assert manifest["null_result_caveat"] == NULL_RESULT_CAVEAT
    assert (PROOFS_DIR / "README.md").exists()
