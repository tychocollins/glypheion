"""Phase 7 tests: Unsupervised Minoan Grammar Induction, Functional Headers & Phonetic Recalibration."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from glypheion.engine.minoan_lexicon import _compute_mdl_grammar, _split_cv

LEXICON_JSON = Path("data/processed/minoan_lexicon_and_grammar.json")
FIGURE_PNG = Path("outputs/minoan_grammar_and_lexicon.png")


def test_split_cv_preserves_special_linear_a_series() -> None:
    """Ensure PA3 (*56), TA2 (*66), and pure vowels remain distinguishable in phonetic shift modeling."""
    assert _split_cv("PA3") == ("P3", "A")
    assert _split_cv("TA2") == ("T2", "A")
    assert _split_cv("ZU") == ("Z", "U")
    assert _split_cv("I") == ("V", "I")


def test_mdl_grammar_compresses_synthetic_paradigms() -> None:
    """Verify two-part MDL achieves strictly positive bit savings on productive prefix/suffix paradigms."""
    stems = [
        ("SA", "SA", "RA"),
        ("DI", "KI", "TE"),
        ("NA", "KA", "NA"),
        ("KA", "PA", "RA"),
        ("MI", "DA", "TU"),
        ("KU", "ZU", "NI"),
    ]
    toy_words: list[tuple[str, ...]] = []
    for st in stems:
        toy_words.append(st)
        toy_words.append(("A",) + st)
        toy_words.append(("JA",) + st)
        toy_words.append(st + ("ME",))
        toy_words.append(st + ("TE",))
        toy_words.append(("JA",) + st + ("ME",))

    flat_dl, gain_bits, info = _compute_mdl_grammar(toy_words)
    assert flat_dl > 0.0
    assert gain_bits > 50.0
    assert len(info["reused_roots"]) >= 4


def test_phase7_json_scientific_gates() -> None:
    """Verify exported Phase 7 JSON contains audited non-toponym, header, MDL, LOOCV, and 100-word lexicon."""
    assert LEXICON_JSON.exists(), "Run `glypheion lexicon` before testing Phase 7 outputs."
    data = json.loads(LEXICON_JSON.read_text(encoding="utf-8"))

    # 1. Pre-Greek Non-Toponym Audit
    audit = data["pregreek_non_toponym_audit"]
    assert audit["n_permutations"] >= 2000
    assert audit["pure_non_toponym_count"] >= 20
    assert audit["toponym_sanctuary_count"] >= 2
    assert len(audit["pure_non_toponym_results"]) == 5
    assert len(audit["toponym_sanctuary_results"]) == 5

    # 2. Functional Headers Accounting Physics Clustering
    headers = data["functional_headers"]
    hsum = headers["summary"]
    assert hsum["silhouette_score"] > 0.15
    assert hsum["cluster_p_value"] < 0.05
    assert headers["ht13_header_profile"] is not None
    assert headers["ht13_header_profile"]["word"] == "KA-U-DE-TA"
    header_words = {h["word"] for h in headers["all_headers"]}
    for required in ("KU-RO", "PO-TO-KU-RO", "KI-RO", "SA-RA2", "A-DU", "KA-U-DE-TA"):
        assert required in header_words

    # 3. MDL Grammar Induction
    mdl = data["mdl_grammar_paradigms"]
    msum = mdl["summary"]
    assert msum["mdl_compression_gain_bits"] > 0.0
    assert msum["mdl_p_value"] < 0.01
    assert len(mdl["top_paradigms"]) >= 15

    # 4. Phonetic Shift Recalibration
    phon = data["phonetic_shift_recalibration"]
    assert phon["back_vowel_merger_test"]["p_value"] < 0.01
    assert phon["back_vowel_merger_test"]["la_final_o_rate"] < 0.05
    loocv = phon["loocv_recalibration"]
    assert loocv["n_calibration_anchors"] >= 12
    assert loocv["delta_log_likelihood"] > 0.0

    # 5. Empirical Minoan Functional Lexicon (100 entries)
    lex = data["empirical_minoan_lexicon"]
    assert lex["entry_count"] == 100
    assert len(lex["entries"]) == 100
    lex_words = {e["word"] for e in lex["entries"]}
    assert "KU-RO" in lex_words
    assert "JA-SA-SA-RA-ME" in lex_words


def test_phase7_publication_figure_exists() -> None:
    """Verify high-resolution 4-panel Phase 7 figure was rendered."""
    assert FIGURE_PNG.exists()
    with Image.open(FIGURE_PNG) as im:
        assert im.width >= 1400
        assert im.height >= 1000
