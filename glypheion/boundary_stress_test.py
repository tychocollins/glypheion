"""Boundary Stress-Test Suite for Glypheion Step 5 Hypothesis Engine & Findings.

Zero-LLM, deterministic stress-testing across three adversarial fronts:
1. ``test-word`` Boundary Audit:
   - High-frequency multi-site dispersed words vs. tightly site-locked words.
   - Compound & affix-variant pairs side by side (e.g., ``KU-RO`` vs. ``PO-TO-KU-RO``,
     ``SA-RA₂`` vs. ``SA-RA``, ``JA-SA-SA-RA-ME`` vs. ``A-SA-SA-RA-ME``, ``DA-RE`` vs. ``DA-RI-DA``).
   - Single-tablet repetition trap audit (words with ``>= 2`` occurrences on ``1`` tablet must
     be gated ``100% NULL``).
2. ``test-sign`` Multi-Row Specificity & Guardrail Sweep:
   - Sweeps all 13 Linear A consonant rows across ``*310, *306, *118, *815, *309, *325, *21F``
     to measure top-1 vs. top-2 consonant-row margin (``Δz``), distributional similarity vs.
     Knossos/Mainland Linear B lift gap, and ``100%`` enforcement of the ``SUGGESTIVE`` ceiling
     and ``n_tablets < 2`` single-tablet block.
3. Cross-Script Short-String & Subcorpus-Split Ablation:
   - Audits all 9 CHIC Archives <-> Linear A Clay matches for actual Linear A structural roles.
   - Splits the corpus into Hagia Triada vs. Non-Hagia Triada sites (Zakros, Khania, Phaistos,
     etc.) and Clay Ledgers vs. Stone Ritual (Zakros-safe ``"Za" in iid``) to test which
     operational roles survive outside Hagia Triada.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from glypheion.accounting_ratios import parse_accounting_lines
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.hypothesis_engine import (
    evaluate_sign_substitution_hypothesis,
    evaluate_word_role_hypothesis,
)

PREREGISTERED_STRESS_TEST_CONFIG: dict[str, Any] = {
    "version": "step5b_boundary_stress_test_v1",
    "n_permutations": 1000,
    "target_unread_signs": ["*310", "*306", "*118", "*815", "*309", "*325", "*21F"],
    "canonical_row_cvs": {
        "V_PURE": "A",
        "D": "DA",
        "J": "JA",
        "K": "KA",
        "M": "MA",
        "N": "NA",
        "P": "PA",
        "Q": "QA",
        "R": "RA",
        "S": "SA",
        "T": "TA",
        "W": "WA",
        "Z": "ZA",
    },
    "compound_variant_pairs": [
        ["KU-RO", "PO-TO-KU-RO", "Total vs. grand-total compound"],
        ["KU-RO", "KI-RO", "Minimal-pair accounting operators (total vs. deficit)"],
        ["SA-RA₂", "SA-RA", "Hagia Triada anchor vs. bare variant"],
        ["DA-RE", "DA-RI-DA", "VIR roster pair sharing DA- initial"],
        ["JA-SA-SA-RA-ME", "A-SA-SA-RA-ME", "Libation formula JA-/A- prefix variant"],
        ["A-DU", "A-DU-RE", "2-sign root vs. 3-sign CHIC-matched form"],
        ["I-DA", "I-DA-MA-TE", "Mount Ida root vs. compound"],
    ],
    "chic_archive_matched_strings": [
        "A-DU-RE",
        "KA-RU",
        "RE-SU",
        "RE-TI",
        "SA-RO",
        "SA-TA",
        "SI-DU",
        "SI-RU",
        "TE-RI",
    ],
}

PREREGISTERED_STRESS_TEST_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_STRESS_TEST_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()


def _site_entropy(site_counts: Counter[str]) -> float:
    tot = sum(site_counts.values())
    if tot == 0 or len(site_counts) <= 1:
        return 0.0
    h = -sum((c / tot) * math.log2(c / tot) for c in site_counts.values() if c > 0)
    return h / math.log2(len(site_counts))


def _summarize_word_probe(res: dict[str, Any]) -> dict[str, Any]:
    top = res["role_tests"][0] if res["role_tests"] else {}
    return {
        "word": res["word"],
        "occurrences": res["occurrences"],
        "n_tablets": res["n_tablets"],
        "dominant_site": res.get("dominant_site"),
        "n_sites": len(res.get("site_counts", {})),
        "top_supported_role": res["top_supported_role"],
        "top_z": top.get("z_score", 0.0),
        "top_p_holm": top.get("p_holm", 1.0),
        "verdict": res["verdict"],
    }


def run_boundary_stress_tests(
    n_permutations: int = 1000,
    seed: int = 20261500,
    out_json: Path = Path("data/processed/boundary_stress_test_report.json"),
    out_txt: Path = Path("outputs/boundary_stress_test_report.txt"),
) -> dict[str, Any]:
    """Run all 3 adversarial boundary stress-test batteries and persist JSON/TXT proofs."""
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    lb_records = load_corpus_jsonl(Path("data/processed/linear_b.jsonl"))
    parsed = parse_accounting_lines(la_records)

    # Index word frequencies, tablets, and site distributions across parsed lines
    w_occ: Counter[str] = Counter()
    w_tabs: dict[str, set[str]] = defaultdict(set)
    w_sites: dict[str, Counter[str]] = defaultdict(Counter)
    for row in parsed:
        tid = row["inscription_id"]
        site = row["site"]
        for w in row["words"]:
            w_occ[w] += 1
            w_tabs[w].add(tid)
            w_sites[w][site] += 1

    # =========================================================================
    # BATTERY 1: `test-word` HARDER & WEIRD CASES
    # =========================================================================
    # 1A. High-frequency multi-site dispersed words (>= 3 sites, >= 4 tablets)
    dispersed_candidates = sorted(
        [w for w, c in w_occ.items() if len(w_sites[w]) >= 3 and len(w_tabs[w]) >= 4 and c >= 4],
        key=lambda w: (-len(w_sites[w]), -len(w_tabs[w]), w),
    )[:8]
    # 1B. Tightly single-site concentrated high-frequency words (1 site, >= 5 tablets)
    site_locked_candidates = sorted(
        [w for w, c in w_occ.items() if len(w_sites[w]) == 1 and len(w_tabs[w]) >= 5 and c >= 5],
        key=lambda w: (-len(w_tabs[w]), -w_occ[w], w),
    )[:8]

    dispersed_results = []
    for i, w in enumerate(dispersed_candidates):
        res = evaluate_word_role_hypothesis(w, la_records, n_permutations=n_permutations, seed=seed + i)
        item = _summarize_word_probe(res)
        item["site_entropy"] = round(_site_entropy(w_sites[w]), 3)
        dispersed_results.append(item)

    site_locked_results = []
    for i, w in enumerate(site_locked_candidates):
        res = evaluate_word_role_hypothesis(w, la_records, n_permutations=n_permutations, seed=seed + 50 + i)
        item = _summarize_word_probe(res)
        item["site_entropy"] = 0.0
        site_locked_results.append(item)

    # 1C. Compound & variant pairs side by side
    variant_pair_results = []
    for i, (w_a, w_b, label) in enumerate(PREREGISTERED_STRESS_TEST_CONFIG["compound_variant_pairs"]):
        ra = evaluate_word_role_hypothesis(w_a, la_records, n_permutations=n_permutations, seed=seed + 100 + 2 * i)
        rb = evaluate_word_role_hypothesis(w_b, la_records, n_permutations=n_permutations, seed=seed + 101 + 2 * i)
        variant_pair_results.append(
            {
                "pair_label": label,
                "word_a": _summarize_word_probe(ra),
                "word_b": _summarize_word_probe(rb),
            }
        )

    # 1D. Single-tablet repetition trap (words repeating >= 2 times on exactly 1 tablet)
    single_tab_traps = sorted(
        [w for w, c in w_occ.items() if c >= 2 and len(w_tabs[w]) == 1],
        key=lambda w: (-w_occ[w], w),
    )
    trap_probes = []
    for i, w in enumerate(single_tab_traps[:12]):
        res = evaluate_word_role_hypothesis(w, la_records, n_permutations=n_permutations, seed=seed + 200 + i)
        trap_probes.append(_summarize_word_probe(res))
    trap_all_null = all(p["verdict"] == "NULL" for p in trap_probes)

    # =========================================================================
    # BATTERY 2: `test-sign` MULTI-ROW SPECIFICITY & GUARDRAIL SWEEP
    # =========================================================================
    canonical_rows: dict[str, str] = PREREGISTERED_STRESS_TEST_CONFIG["canonical_row_cvs"]
    target_signs: list[str] = PREREGISTERED_STRESS_TEST_CONFIG["target_unread_signs"]

    sign_sweeps = []
    total_substitutions_tested = 0
    any_confirmed_leak = False
    single_tablet_signs_all_null = True

    for s_idx, sign_z in enumerate(target_signs):
        row_scores = []
        for r_idx, (row_name, rep_cv) in enumerate(canonical_rows.items()):
            res = evaluate_sign_substitution_hypothesis(
                sign_z,
                rep_cv,
                la_records,
                lb_records,
                n_permutations=n_permutations,
                seed=seed + 300 + s_idx * 20 + r_idx,
            )
            total_substitutions_tested += 1
            if res["verdict"] == "CONFIRMED":
                any_confirmed_leak = True
            if res["n_tablets"] < 2 and res["verdict"] != "NULL":
                single_tablet_signs_all_null = False

            t0 = res["tests"][0] if res["tests"] else {}
            t1 = res["tests"][1] if len(res["tests"]) > 1 else {}
            t2 = res["tests"][2] if len(res["tests"]) > 2 else {}
            row_scores.append(
                {
                    "row": row_name,
                    "rep_cv": rep_cv,
                    "n_word_types": res["n_word_types"],
                    "n_tablets": res["n_tablets"],
                    "row_sim": t0.get("observed", 0.0),
                    "z_row": t0.get("z_score", 0.0),
                    "p_holm_row": t0.get("p_holm", 1.0),
                    "mp_hits": t1.get("observed", 0),
                    "mp_total": t1.get("total_minimal_pairs", 0),
                    "kn_matches": t2.get("observed", 0),
                    "ml_matches": t2.get("mainland_control_matches", 0),
                    "kn_words": t2.get("knossos_matched_words", []),
                    "verdict": res["verdict"],
                }
            )

        row_scores.sort(key=lambda x: (-x["z_row"], x["p_holm_row"]))
        top1 = row_scores[0]
        top2 = row_scores[1]
        suggestive_rows = [r for r in row_scores if r["verdict"] == "SUGGESTIVE"]
        delta_z = round(top1["z_row"] - top2["z_row"], 2)

        # Also check all 5 vowels inside the top-1 consonant row for Knossos vs Mainland LB lift
        vowel_probe_in_top_row = []
        top_row = top1["row"]
        cand_cvs = (
            ["A", "E", "I", "O", "U"]
            if top_row == "V_PURE"
            else [f"{top_row}{v}" for v in ("A", "E", "I", "O", "U")]
        )
        for v_idx, cv_v in enumerate(cand_cvs):
            rv = evaluate_sign_substitution_hypothesis(
                sign_z,
                cv_v,
                la_records,
                lb_records,
                n_permutations=n_permutations,
                seed=seed + 600 + s_idx * 10 + v_idx,
            )
            t2v = rv["tests"][2] if len(rv["tests"]) > 2 else {}
            vowel_probe_in_top_row.append(
                {
                    "cv": cv_v,
                    "verdict": rv["verdict"],
                    "kn_matches": t2v.get("observed", 0),
                    "ml_matches": t2v.get("mainland_control_matches", 0),
                    "kn_words": t2v.get("knossos_matched_words", []),
                }
            )

        sign_sweeps.append(
            {
                "sign": sign_z,
                "n_word_types": top1["n_word_types"],
                "n_tablets": top1["n_tablets"],
                "n_suggestive_rows": len(suggestive_rows),
                "suggestive_rows": [r["row"] for r in suggestive_rows],
                "top1_row": top1,
                "top2_row": top2,
                "row_margin_delta_z": delta_z,
                "is_row_specific": bool(len(suggestive_rows) == 1 and delta_z >= 0.75),
                "top_row_vowel_lb_check": vowel_probe_in_top_row,
            }
        )

    # =========================================================================
    # BATTERY 3: CROSS-SCRIPT SHORT STRINGS & RECORD-TYPE / SITE-SPLIT ABLATION
    # =========================================================================
    # 3A. Audit all 9 CHIC Archives <-> Linear A Clay matches in Linear A
    chic_match_roles = []
    for i, w in enumerate(PREREGISTERED_STRESS_TEST_CONFIG["chic_archive_matched_strings"]):
        res = evaluate_word_role_hypothesis(w, la_records, n_permutations=n_permutations, seed=seed + 800 + i)
        item = _summarize_word_probe(res)
        item["sign_length"] = len(w.split("-"))
        chic_match_roles.append(item)

    # 3B. Subcorpus Split Ablation (HT vs. Non-HT, Clay Ledgers vs. Stone Ritual)
    ht_records = [r for r in la_records if (r.get("site") or "") == "Haghia Triada"]
    non_ht_records = [r for r in la_records if (r.get("site") or "") != "Haghia Triada"]
    stone_records = [
        r
        for r in la_records
        if "Za" in str(r.get("inscription_id") or r.get("id") or "")
    ]
    clay_non_stone_records = [
        r
        for r in la_records
        if "Za" not in str(r.get("inscription_id") or r.get("id") or "")
    ]

    split_specs = [
        ("Hagia_Triada_Only", ht_records, ["KU-RO", "KI-RO", "SA-RA₂", "KU-PA₃-NU", "SA-RU"]),
        ("Non_Hagia_Triada_Sites", non_ht_records, ["KU-RO", "KI-RO", "SI-PI-KI", "*28B-NU-MA-RE", "A-TA-I-*301-WA-JA"]),
        ("Clay_Non_Stone_Only", clay_non_stone_records, ["KU-RO", "SA-RA₂", "KU-PA₃-NU", "SI-PI-KI"]),
        ("Stone_Ritual_Za_Only", stone_records, ["A-TA-I-*301-WA-JA", "JA-SA-SA-RA-ME", "I-PI-NA-MA", "U-NA-KA-NA-SI"]),
    ]

    subcorpus_ablation = []
    for sp_idx, (sp_name, sp_recs, sp_words) in enumerate(split_specs):
        probes = []
        for w_idx, w in enumerate(sp_words):
            res = evaluate_word_role_hypothesis(
                w, sp_recs, n_permutations=n_permutations, seed=seed + 900 + sp_idx * 10 + w_idx
            )
            probes.append(_summarize_word_probe(res))
        subcorpus_ablation.append(
            {
                "subcorpus": sp_name,
                "n_inscriptions": len(sp_recs),
                "word_probes": probes,
            }
        )

    report: dict[str, Any] = {
        "schema_version": "step5b_boundary_stress_test_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_STRESS_TEST_SHA256,
        "n_permutations": n_permutations,
        "battery_1_word_boundaries": {
            "dispersed_multi_site_words": dispersed_results,
            "tight_single_site_words": site_locked_results,
            "compound_and_variant_pairs": variant_pair_results,
            "single_tablet_repetition_trap": {
                "total_repeated_single_tablet_words_in_corpus": len(single_tab_traps),
                "top_traps_audited": trap_probes,
                "all_gated_null": trap_all_null,
            },
        },
        "battery_2_sign_multi_row_sweep": {
            "n_signs_swept": len(target_signs),
            "n_rows_per_sign": len(canonical_rows),
            "total_substitutions_tested": total_substitutions_tested,
            "zero_confirmed_phonetic_leaks": not any_confirmed_leak,
            "single_tablet_signs_100pct_null": single_tablet_signs_all_null,
            "sign_sweeps": sign_sweeps,
        },
        "battery_3_cross_script_and_subcorpus_splits": {
            "chic_9_matches_linear_a_role_audit": {
                "n_matches": len(chic_match_roles),
                "n_len2": sum(1 for r in chic_match_roles if r["sign_length"] == 2),
                "n_len3plus": sum(1 for r in chic_match_roles if r["sign_length"] >= 3),
                "n_with_confirmed_role": sum(1 for r in chic_match_roles if r["verdict"] == "CONFIRMED"),
                "n_with_suggestive_role": sum(1 for r in chic_match_roles if r["verdict"] == "SUGGESTIVE"),
                "matches": chic_match_roles,
            },
            "subcorpus_ablation": subcorpus_ablation,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_boundary_stress_test_report(report), encoding="utf-8")
    return report


def format_boundary_stress_test_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "=" * 92,
        "GLYPHEION BOUNDARY STRESS-TEST AUDIT (TEST-WORD / TEST-SIGN / CROSS-SCRIPT SPLITS)",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} shuffles",
        "=" * 92,
        "",
        "1. BATTERY 1: `test-word` HARDER & WEIRD CASES",
        "-" * 92,
        "  1A. High-Dispersion Multi-Site Words (>=3 sites):",
    ]
    b1 = report["battery_1_word_boundaries"]
    for item in b1["dispersed_multi_site_words"]:
        lines.append(
            f"      [{item['verdict']:<10}] {item['word']:<16} occs={item['occurrences']:>2} tabs={item['n_tablets']:>2} "
            f"sites={item['n_sites']} (H={item['site_entropy']:.2f}) -> {str(item['top_supported_role']):<22} "
            f"z={item['top_z']:+6.2f} p_h={item['top_p_holm']:.4f}"
        )
    lines.append("  1B. Tightly Site-Locked High-Frequency Words (1 site, >=5 tabs):")
    for item in b1["tight_single_site_words"]:
        lines.append(
            f"      [{item['verdict']:<10}] {item['word']:<16} occs={item['occurrences']:>2} tabs={item['n_tablets']:>2} "
            f"site={str(item['dominant_site']):<14} -> {str(item['top_supported_role']):<22} "
            f"z={item['top_z']:+6.2f} p_h={item['top_p_holm']:.4f}"
        )
    lines.append("  1C. Compound & Affix-Variant Pairs Side-by-Side:")
    for pair in b1["compound_and_variant_pairs"]:
        a, b = pair["word_a"], pair["word_b"]
        lines.append(
            f"      {pair['pair_label']}: "
            f"{a['word']} [{a['verdict']} {a['top_supported_role']} n={a['n_tablets']}t]  vs.  "
            f"{b['word']} [{b['verdict']} {b['top_supported_role']} n={b['n_tablets']}t]"
        )
    trap = b1["single_tablet_repetition_trap"]
    lines.append(
        f"  1D. Single-Tablet Repetition Trap: {trap['total_repeated_single_tablet_words_in_corpus']} corpus words "
        f"repeat >=2x on 1 tablet | top {len(trap['top_traps_audited'])} audited -> all_gated_null={trap['all_gated_null']}"
    )
    lines.append("")

    b2 = report["battery_2_sign_multi_row_sweep"]
    lines.append("2. BATTERY 2: `test-sign` ALL-13-CONSONANT-ROW SPECIFICITY SWEEP")
    lines.append("-" * 92)
    lines.append(
        f"  Swept {b2['n_signs_swept']} unread signs x {b2['n_rows_per_sign']} rows = {b2['total_substitutions_tested']} tests | "
        f"zero_confirmed_leaks={b2['zero_confirmed_phonetic_leaks']} | single_tab_100pct_null={b2['single_tablet_signs_100pct_null']}"
    )
    for sw in b2["sign_sweeps"]:
        t1, t2 = sw["top1_row"], sw["top2_row"]
        lb_hits = [f"{v['cv']}(KN={v['kn_matches']}/ML={v['ml_matches']})" for v in sw["top_row_vowel_lb_check"] if v["kn_matches"] > 0 or v["ml_matches"] > 0]
        lines.append(
            f"  {sw['sign']:<5} (types={sw['n_word_types']:>2}, tabs={sw['n_tablets']:>2}) | "
            f"top1={t1['row']:<6} (z={t1['z_row']:+5.2f}, p_h={t1['p_holm_row']:.4f}, [{t1['verdict']}]) | "
            f"top2={t2['row']:<6} (z={t2['z_row']:+5.2f}) | Δz={sw['row_margin_delta_z']:+.2f} | "
            f"sugg_rows={sw['suggestive_rows']} | LB_in_top_row={lb_hits or 'none'}"
        )
    lines.append("")

    b3 = report["battery_3_cross_script_and_subcorpus_splits"]
    cm = b3["chic_9_matches_linear_a_role_audit"]
    lines.append("3. BATTERY 3: CHIC SHORT-STRING AUDIT & RECORD-TYPE / SITE-SPLIT ABLATION")
    lines.append("-" * 92)
    lines.append(
        f"  3A. CHIC Archives <-> LA Clay 9 Matches ({cm['n_len2']} len=2, {cm['n_len3plus']} len>=3): "
        f"{cm['n_with_confirmed_role']} CONFIRMED / {cm['n_with_suggestive_role']} SUGGESTIVE roles in Linear A"
    )
    for m in cm["matches"]:
        lines.append(
            f"      [{m['verdict']:<10}] {m['word']:<8} (len={m['sign_length']}) occs={m['occurrences']:>2} "
            f"tabs={m['n_tablets']:>2} site={str(m['dominant_site']):<14} -> {m['top_supported_role']} (p_h={m['top_p_holm']:.4f})"
        )
    lines.append("  3B. Subcorpus Split Ablation (HT vs. Non-HT, Clay vs. Stone):")
    for sp in b3["subcorpus_ablation"]:
        lines.append(f"      [{sp['subcorpus']}] ({sp['n_inscriptions']} inscriptions):")
        for p in sp["word_probes"]:
            lines.append(
                f"        [{p['verdict']:<10}] {p['word']:<18} occs={p['occurrences']:>2} tabs={p['n_tablets']:>2} "
                f"-> {str(p['top_supported_role']):<22} z={p['top_z']:+6.2f} p_h={p['top_p_holm']:.4f}"
            )
    lines.append("")
    lines.append("=" * 92)
    return "\n".join(lines) + "\n"
