"""Unit tests for Phase 9 Zero-LLM MCF-EM Cognate Decipherment & Pre-Registration."""

from __future__ import annotations

import json
from pathlib import Path

from glypheion.data.candidate_lexicons import (
    build_all_candidate_lexicons,
    build_greek_distractor_lexicon,
    lexicon_digest,
)
from glypheion.engine.cognate_decipher import (
    NULL_RESULT_CAVEAT,
    UNIVERSAL_CV_VOCAB,
    build_lb_homomorph_prior,
    build_site_stratified_split,
    format_plain_text_report,
    holm_bonferroni,
    ipa_to_cv_classes,
    run_blind_linear_b_control,
    run_linear_a_scale_power_analysis,
    run_step1_padded_lexicon_audit,
)


def test_eight_equal_sized_candidate_lexicons() -> None:
    lexs = build_all_candidate_lexicons(target_size=120)
    expected_langs = {
        "hattic",
        "hurrian",
        "hittite_luwian",
        "nw_semitic",
        "egyptian",
        "pre_greek",
        "decoy_basque",
        "decoy_random",
    }
    assert set(lexs.keys()) == expected_langs
    valid_slots = {"commodity", "vessel", "person", "place", "ritual", "total", "other"}
    for lang, entries in lexs.items():
        assert len(entries) == 120, f"{lang} has {len(entries)} entries"
        ipas = [e.ipa for e in entries]
        assert len(set(ipas)) == 120, f"{lang} has duplicate IPA forms"
        for e in entries:
            assert e.slot in valid_slots
            assert e.source.strip()
            assert len(ipa_to_cv_classes(e.ipa)) >= 1
    # Deterministic digest
    assert lexicon_digest(lexs) == lexicon_digest(build_all_candidate_lexicons(target_size=120))


def test_holm_bonferroni_correction() -> None:
    p_vals = {"a": 0.002, "b": 0.02, "c": 0.04, "d": 0.50}
    adj = holm_bonferroni(p_vals)
    assert adj["a"] == 0.008
    assert adj["b"] == 0.06
    assert adj["c"] == 0.08
    assert adj["d"] == 0.50
    assert adj["a"] <= adj["b"] <= adj["c"] <= adj["d"] <= 1.0


def test_site_stratified_split_is_disjoint_and_twenty_percent() -> None:
    la_path = Path("data/processed/linear_a.jsonl")
    if not la_path.exists():
        return
    recs = [json.loads(line) for line in la_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev, hold = build_site_stratified_split(recs, holdout_frac=0.20, seed=20261215)
    dev_ids = {r["inscription_id"] for r in dev}
    hold_ids = {r["inscription_id"] for r in hold}
    assert dev_ids.isdisjoint(hold_ids)
    assert len(dev_ids) + len(hold_ids) == len(recs)
    frac = len(hold_ids) / len(recs)
    assert 0.18 <= frac <= 0.22


def test_unknown_linear_a_signs_get_uniform_prior() -> None:
    sign_to_idx = {"*118": 0, "*301": 1, "KU": 2}
    prior = build_lb_homomorph_prior(sign_to_idx, UNIVERSAL_CV_VOCAB, allow_vowel_ou_shift=True)
    assert prior.shape == (3, len(UNIVERSAL_CV_VOCAB))
    # Unknown * signs must be strictly uniform
    expected_u = 1.0 / len(UNIVERSAL_CV_VOCAB)
    assert abs(float(prior[0].max()) - expected_u) < 1e-9
    assert abs(float(prior[1].min()) - expected_u) < 1e-9
    # Known LB homomorph KU must peak at Ku and allow soft o/u shift to Ko
    idx_ku = UNIVERSAL_CV_VOCAB.index("Ku")
    idx_ko = UNIVERSAL_CV_VOCAB.index("Ko")
    assert prior[2, idx_ku] > prior[2, idx_ko] > expected_u


def test_step1_blind_linear_b_control_scramble_invariance() -> None:
    cog = Path("data/raw/mit_neurodecipher/data/linear_b-greek.cog")
    if not cog.exists():
        return
    r1 = run_blind_linear_b_control(n_em_rounds=6, n_null_shuffles=20, seed=101)
    r2 = run_blind_linear_b_control(n_em_rounds=6, n_null_shuffles=20, seed=9999)
    assert r1["mcf_cognate_accuracy"] >= 0.80
    assert r2["mcf_cognate_accuracy"] >= 0.80
    # Different random sign-ID permutations produce identical blind recovery!
    assert abs(r1["mcf_cognate_accuracy"] - r2["mcf_cognate_accuracy"]) < 0.02


def test_greek_distractor_lexicon_is_five_x_and_disjoint() -> None:
    cog = Path("data/raw/mit_neurodecipher/data/linear_b-greek.cog")
    if not cog.exists():
        return
    existing = set()
    for line in cog.read_text(encoding="utf-8").splitlines()[1:]:
        _, gr_s = line.split("\t")
        existing.update(gr_s.split("|"))
    distractors = build_greek_distractor_lexicon(existing, n_distractors=4600, seed=20261215)
    assert len(distractors) == 4600
    assert len(distractors) >= 5 * 919
    assert len(set(distractors)) == 4600
    assert set(distractors).isdisjoint({w.lower() for w in existing})


def test_step1_padded_lexicon_audit_no_leakage_and_comparison() -> None:
    cog = Path("data/raw/mit_neurodecipher/data/linear_b-greek.cog")
    if not cog.exists():
        return
    audit = run_step1_padded_lexicon_audit(
        n_distractors=4600,
        n_em_rounds=4,
        n_null_shuffles=20,
        seed=20261215,
    )
    la = audit["leakage_audit"]
    assert la["true_sign_mapping_exposed_in_training"] is False
    assert la["cognate_pairs_exposed_in_training"] is False
    assert la["opaque_sign_permutation_verified"] is True
    pc = audit["padding_config"]
    assert pc["unrelated_greek_distractors_added"] >= 4595
    assert pc["zero_distractor_cognate_overlap"] is True
    cmp = audit["comparison_to_original_and_luo_2019"]
    assert cmp["luo_et_al_2019_published_accuracy"] == 0.673
    assert 0.0 <= cmp["padded_5x_open_world_mcf_accuracy"] <= 1.0


def test_linear_a_scale_power_analysis_structure() -> None:
    cog = Path("data/raw/mit_neurodecipher/data/linear_b-greek.cog")
    lb = Path("data/processed/linear_b.jsonl")
    if not (cog.exists() and lb.exists()):
        return
    pwr = run_linear_a_scale_power_analysis(
        cognate_shares=(0.05, 0.40),
        n_repeats=2,
        n_lex_corp_shuffles=20,
        n_hold_shuffles=20,
        n_sem_shuffles=20,
        seed=42,
        max_workers=1,
    )
    assert pwr["null_result_caveat"] == NULL_RESULT_CAVEAT
    assert pwr["config"]["dev_tablets"] == 1377
    assert pwr["config"]["lexicon_size"] == 120
    assert pwr["config"]["sign_perturbation_rate"] == 0.15
    assert len(pwr["power_table"]) == 2
    for row in pwr["power_table"]:
        assert 0.0 <= row["all_gates_power"] <= 1.0
        assert row["n_repeats"] == 2
        assert row["all_gates_power"] <= row["lexicon_null_pass_rate"] + 1e-9
    assert isinstance(pwr["plain_english_verdict"], str) and len(pwr["plain_english_verdict"]) > 40


def test_report_wording_not_rejected_and_verbatim_caveat() -> None:
    report_path = Path("data/processed/cognate_decipher_report.json")
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if "null_result_caveat" not in report:
        return
    assert report["null_result_caveat"] == NULL_RESULT_CAVEAT
    assert report["findings_verdicts"]["H0_aegean_isolate_consistent"] == "NOT REJECTED"
    txt = format_plain_text_report(report)
    assert NULL_RESULT_CAVEAT in txt
    assert "Aegean Language Isolate         : NOT REJECTED" in txt
    assert "Consistent w/ Aegean Isolate    : CONFIRMED" not in txt
