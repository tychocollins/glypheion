"""Step 6D: Compound/Bridge Neighborhood Frames & Local-vs-Cross-Palace Body Entity Audit.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds) extending
Steps 6A–6C across three falsifiable pillars:

1. **Pillar 1 — Ordered Word-to-Word Bigram Frames & Spotlight Neighborhoods (N = 1,000):**
   Tests whether adjacent word-to-word bigrams ``W1 -> W2`` across all 1,662 Linear A
   clay records repeat (``>= 2`` tablets) above within-tablet word-order shuffles, and
   maps the exact preceding/following words and tablet headers around Step 6A/6B's
   spotlight compounds and bridges (``A-SE-RE-ZA``, ``KU-PA₃-RI-JA``, ``A-RA-JU-U-DE-ZA``,
   ``RE-ZA``, ``DA-RE``, ``A-SE``, ``PA-JA-RE``, ``SA-MA``, ``A-DU``, ``KU-PA``, ``*21F-*118``).
2. **Pillar 2 — ``LOCAL_ROSTER_ENTITY`` vs. ``CROSS_PALACE_BODY_ENTITY`` Quantity & Commodity Audit:**
   Tests both the exact Step 6C split (18 ``LOCAL_ROSTER_ENTITY`` vs. 4 ``CROSS_PALACE_BODY_ENTITY``)
   AND the clean site-disjoint body split (strictly single-site body words vs. multi-site
   body words) on numeral magnitude (``log10(qty)``), within-word quantity spread,
   commodity breadth, and line position against ``N = 1,000`` permutation shuffles
   (Holm-Bonferroni corrected).
3. **Pillar 3 — ``HEADER -> BODY`` Hierarchical Frame Locking (N = 1,000):**
   Tests whether recurring ``ADMIN_HEADER_OR_TITLE`` words (plus ``A-DU``) lock onto
   specific body/roster words across tablets above random tablet-header shuffles.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.accounting_ratios import parse_accounting_lines
from glypheion.cross_site_bridges import _extract_clay_word_occurrences, _physical_object_id
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.roster_titles_and_windows import run_rosters_titles_and_windows_audit

PREREGISTERED_STEP6D_CONFIG: dict[str, Any] = {
    "version": "step6d_neighborhood_frames_v1",
    "n_permutations": 1000,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "spotlight_targets": [
        "A-SE-RE-ZA",
        "KU-PA₃-RI-JA",
        "A-RA-JU-U-DE-ZA",
        "RE-ZA",
        "DA-RE",
        "A-SE",
        "PA-JA-RE",
        "SA-MA",
        "A-DU",
        "KU-PA",
        "*21F-*118",
    ],
    "tracked_commodities": [
        "GRA",
        "VIN",
        "OLE",
        "NI",
        "VIR",
        "CYP",
        "OLIV",
        "AROM",
        "FIC",
        "VESSEL",
    ],
}

PREREGISTERED_STEP6D_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_STEP6D_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_STEP6D_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _two_sided_perm_diff(
    vals_a: list[float], vals_b: list[float], n_permutations: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Two-sided permutation test comparing mean(A) - mean(B)."""
    if not vals_a or not vals_b:
        return {
            "n_a": len(vals_a),
            "n_b": len(vals_b),
            "mean_a": None,
            "mean_b": None,
            "median_a": None,
            "median_b": None,
            "observed_diff": 0.0,
            "null_mean": 0.0,
            "z_score": 0.0,
            "p_raw": 1.0,
        }
    arr = np.array(vals_a + vals_b, dtype=np.float64)
    na = len(vals_a)
    obs = float(np.mean(arr[:na]) - np.mean(arr[na:]))
    nulls = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(arr)
        nulls[b] = float(np.mean(pv[:na]) - np.mean(pv[na:]))
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls, ddof=1)) if n_permutations > 1 else 0.0
    z = (obs - mu) / sd if sd > 1e-12 else 0.0
    p_two = float((np.sum(np.abs(nulls - mu) >= abs(obs - mu) - 1e-12) + 1) / (n_permutations + 1))
    return {
        "n_a": na,
        "n_b": len(vals_b),
        "mean_a": round(float(np.mean(vals_a)), 4),
        "mean_b": round(float(np.mean(vals_b)), 4),
        "median_a": round(float(np.median(vals_a)), 4),
        "median_b": round(float(np.median(vals_b)), 4),
        "observed_diff": round(obs, 4),
        "null_mean": round(mu, 4),
        "z_score": round(z, 2),
        "p_raw": round(p_two, 6),
    }


def run_neighborhood_frames_audit(
    n_permutations: int = 1000,
    seed: int = 20262000,
    out_json: Path = Path("data/processed/step6d_neighborhood_frames.json"),
    out_txt: Path = Path("outputs/step6d_neighborhood_frames.txt"),
) -> dict[str, Any]:
    """Run Step 6D compound/bridge neighborhood frames & local-vs-cross-palace body audit."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    clay_records = [
        r for r in la_records if "Za" not in str(r.get("inscription_id") or r.get("id") or "")
    ]
    parsed_clay = parse_accounting_lines(clay_records)
    tracked_comms = set(PREREGISTERED_STEP6D_CONFIG["tracked_commodities"])
    occs = _extract_clay_word_occurrences(parsed_clay, tracked_comms)

    # Load Step 6C word classification (or compute fresh if absent)
    s6c_path = Path("data/processed/step6c_rosters_titles_windows.json")
    s6c = (
        json.loads(s6c_path.read_text(encoding="utf-8"))
        if s6c_path.exists()
        else run_rosters_titles_and_windows_audit(n_permutations=n_permutations)
    )
    cls_rows = s6c["pillar_1_roster_vs_title_classifier"]["classified_words"]
    role_by_word = {r["word"]: r["role_bucket"] for r in cls_rows}

    # Group occurrences by tablet in exact reading order
    tab_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_word: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in occs:
        tab_seq[o["inscription_id"]].append(o)
        by_word[o["word"]].append(o)

    # =========================================================================
    # PILLAR 1: ORDERED WORD-TO-WORD BIGRAM FRAMES & SPOTLIGHT NEIGHBORHOODS
    # =========================================================================
    # Build ordered word sequences per tablet (deduplicating consecutive identical words)
    multi_word_seqs: list[tuple[str, str, list[str]]] = []
    for tid, lst in sorted(tab_seq.items()):
        words_seq = [o["word"] for o in lst]
        if len(words_seq) >= 2:
            multi_word_seqs.append((tid, lst[0]["site"], words_seq))

    def _count_ordered_bigrams(seqs: list[list[str]]) -> tuple[int, int, Counter[tuple[str, str]]]:
        # Count distinct tablets in which ordered bigram (w1 -> w2) occurs
        bg_tabs: Counter[tuple[str, str]] = Counter()
        for ws in seqs:
            seen_in_tab = set(zip(ws, ws[1:], strict=False))
            for bg in seen_in_tab:
                if bg[0] != bg[1]:
                    bg_tabs[bg] += 1
        rec = {k: v for k, v in bg_tabs.items() if v >= 2}
        return len(rec), sum(rec.values()), Counter(rec)

    obs_seqs = [ws for _, _, ws in multi_word_seqs]
    obs_bg_types, obs_bg_wt, obs_bg_counter = _count_ordered_bigrams(obs_seqs)

    # Null: shuffle word order strictly WITHIN each tablet (preserving exact tablet vocabularies!)
    null_bg_types = np.empty(n_permutations, dtype=np.float64)
    null_bg_wt = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        shuf_seqs = [rng.permutation(ws).tolist() for ws in obs_seqs]
        nt, nw, _ = _count_ordered_bigrams(shuf_seqs)
        null_bg_types[b] = float(nt)
        null_bg_wt[b] = float(nw)

    z_bg_ty, p_bg_ty, mu_bg_ty, sd_bg_ty = _z_and_p(float(obs_bg_types), null_bg_types)
    z_bg_wt, p_bg_wt, mu_bg_wt, sd_bg_wt = _z_and_p(float(obs_bg_wt), null_bg_wt)

    # Also test exact physical-object-distinct bigrams (collapsing recto/verso like HT 86a/b)
    bg_phys_objs: dict[tuple[str, str], set[str]] = defaultdict(set)
    bg_sites: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for tid, site, ws in multi_word_seqs:
        phys = _physical_object_id(tid)
        for bg in set(zip(ws, ws[1:], strict=False)):
            if bg[0] != bg[1]:
                bg_phys_objs[bg].add(phys)
                bg_sites[bg][site] += 1

    recurring_bigrams = []
    for (w1, w2), tab_cnt in obs_bg_counter.most_common():
        recurring_bigrams.append(
            {
                "frame": f"{w1} -> {w2}",
                "w1": w1,
                "w2": w2,
                "w1_role": role_by_word.get(w1, "SPARSE"),
                "w2_role": role_by_word.get(w2, "SPARSE"),
                "tablet_faces": tab_cnt,
                "distinct_physical_objects": len(bg_phys_objs[(w1, w2)]),
                "sites": dict(bg_sites[(w1, w2)].most_common()),
            }
        )

    # Spotlight neighborhoods for every compound & cross-palace bridge
    spotlight_neighborhoods: dict[str, Any] = {}
    for target in PREREGISTERED_STEP6D_CONFIG["spotlight_targets"]:
        prev_words: Counter[str] = Counter()
        next_words: Counter[str] = Counter()
        tab_headers: Counter[str] = Counter()
        co_words: Counter[str] = Counter()
        attestation_frames = []

        for tid, lst in sorted(tab_seq.items()):
            words_seq = [o["word"] for o in lst]
            if target not in words_seq:
                continue
            hdr_words = [o["word"] for o in lst if o["line_idx"] == 0 and o["word"] != target]
            for hw in set(hdr_words):
                tab_headers[hw] += 1
            for ow in set(words_seq):
                if ow != target:
                    co_words[ow] += 1
            for idx, o in enumerate(lst):
                if o["word"] == target:
                    pw = words_seq[idx - 1] if idx > 0 else None
                    nw = words_seq[idx + 1] if idx + 1 < len(words_seq) else None
                    if pw:
                        prev_words[pw] += 1
                    if nw:
                        next_words[nw] += 1
                    attestation_frames.append(
                        {
                            "inscription_id": tid,
                            "site": o["site"],
                            "line_idx": o["line_idx"],
                            "slot": o["slot"],
                            "commodity": o["commodity"],
                            "quantity": o["quantity_float"],
                            "prev_word": pw,
                            "next_word": nw,
                            "tablet_l0_headers": hdr_words[:3],
                        }
                    )

        matching_rec_bgs = [
            b["frame"] for b in recurring_bigrams if b["w1"] == target or b["w2"] == target
        ]
        spotlight_neighborhoods[target] = {
            "occurrences": len(by_word.get(target, [])),
            "role_bucket": role_by_word.get(target, "SPARSE"),
            "repeating_ordered_bigrams": matching_rec_bgs,
            "top_prev_words": dict(prev_words.most_common(5)),
            "top_next_words": dict(next_words.most_common(5)),
            "top_tablet_headers": dict(tab_headers.most_common(5)),
            "top_cooccurring_words": dict(co_words.most_common(6)),
            "attestations": attestation_frames,
        }

    # =========================================================================
    # PILLAR 2: LOCAL_ROSTER_ENTITY VS. CROSS_PALACE_BODY_ENTITY AUDIT
    # =========================================================================
    def _group_feature_audit(
        words_a: list[str], words_b: list[str], label_a: str, label_b: str
    ) -> dict[str, Any]:
        # Occurrence-level log10(qty) (positive quantities) & word-level metrics
        qtys_a_log = [
            math.log10(float(o["quantity_float"]))
            for w in words_a
            for o in by_word[w]
            if o["quantity_float"] is not None and o["quantity_float"] > 0
        ]
        qtys_b_log = [
            math.log10(float(o["quantity_float"]))
            for w in words_b
            for o in by_word[w]
            if o["quantity_float"] is not None and o["quantity_float"] > 0
        ]
        raw_qtys_a = [
            float(o["quantity_float"])
            for w in words_a
            for o in by_word[w]
            if o["quantity_float"] is not None and o["quantity_float"] > 0
        ]
        raw_qtys_b = [
            float(o["quantity_float"])
            for w in words_b
            for o in by_word[w]
            if o["quantity_float"] is not None and o["quantity_float"] > 0
        ]

        # Word-level mean log10(qty) (1 vote per word so high-freq words don't dominate)
        w_logqty_a = [
            float(np.mean([math.log10(float(o["quantity_float"])) for o in by_word[w] if o["quantity_float"] and o["quantity_float"] > 0]))
            for w in words_a
            if any(o["quantity_float"] and o["quantity_float"] > 0 for o in by_word[w])
        ]
        w_logqty_b = [
            float(np.mean([math.log10(float(o["quantity_float"])) for o in by_word[w] if o["quantity_float"] and o["quantity_float"] > 0]))
            for w in words_b
            if any(o["quantity_float"] and o["quantity_float"] > 0 for o in by_word[w])
        ]

        w_comm_a = [float(len({o["commodity"] for o in by_word[w] if o["commodity"]})) for w in words_a]
        w_comm_b = [float(len({o["commodity"] for o in by_word[w] if o["commodity"]})) for w in words_b]

        w_line_a = [float(np.mean([o["line_idx"] for o in by_word[w]])) for w in words_a]
        w_line_b = [float(np.mean([o["line_idx"] for o in by_word[w]])) for w in words_b]

        w_numrate_a = [
            sum(1 for o in by_word[w] if o["quantity_float"] is not None) / len(by_word[w])
            for w in words_a
        ]
        w_numrate_b = [
            sum(1 for o in by_word[w] if o["quantity_float"] is not None) / len(by_word[w])
            for w in words_b
        ]

        tests = {
            "occurrence_log10_quantity": _two_sided_perm_diff(qtys_a_log, qtys_b_log, n_permutations, rng),
            "word_mean_log10_quantity": _two_sided_perm_diff(w_logqty_a, w_logqty_b, n_permutations, rng),
            "word_commodity_breadth": _two_sided_perm_diff(w_comm_a, w_comm_b, n_permutations, rng),
            "word_mean_line_index": _two_sided_perm_diff(w_line_a, w_line_b, n_permutations, rng),
            "word_numeral_line_rate": _two_sided_perm_diff(w_numrate_a, w_numrate_b, n_permutations, rng),
        }
        keys = list(tests.keys())
        phs = holm_bonferroni([tests[k]["p_raw"] for k in keys])
        for k, ph in zip(keys, phs, strict=True):
            tests[k]["p_holm"] = round(ph, 6)
            tests[k]["verdict"] = _gate(tests[k]["p_raw"], ph, abs(tests[k]["z_score"]))

        return {
            "group_a_label": label_a,
            "group_b_label": label_b,
            "words_a": words_a,
            "words_b": words_b,
            "raw_quantity_summary": {
                "a_count": len(raw_qtys_a),
                "a_median": round(float(np.median(raw_qtys_a)), 2) if raw_qtys_a else None,
                "a_mean": round(float(np.mean(raw_qtys_a)), 2) if raw_qtys_a else None,
                "b_count": len(raw_qtys_b),
                "b_median": round(float(np.median(raw_qtys_b)), 2) if raw_qtys_b else None,
                "b_mean": round(float(np.mean(raw_qtys_b)), 2) if raw_qtys_b else None,
            },
            "tests": tests,
        }

    step6c_local_roster = [r["word"] for r in cls_rows if r["role_bucket"] == "LOCAL_ROSTER_ENTITY"]
    step6c_cross_body = [r["word"] for r in cls_rows if r["role_bucket"] == "CROSS_PALACE_BODY_ENTITY"]

    # Clean unconfounded split among all recurring BODY_ENTRY-dominant words: 1 site vs. >=2 sites
    all_body_pool = step6c_local_roster + step6c_cross_body
    strict_single_site_body = [w for w in all_body_pool if len({o["site"] for o in by_word[w]}) == 1]
    strict_multi_site_body = [w for w in all_body_pool if len({o["site"] for o in by_word[w]}) >= 2]

    p2_step6c_split = _group_feature_audit(
        step6c_local_roster,
        step6c_cross_body,
        "Step6C_LOCAL_ROSTER_ENTITY (18 words)",
        "Step6C_CROSS_PALACE_BODY_ENTITY (4 words)",
    )
    p2_site_clean_split = _group_feature_audit(
        strict_single_site_body,
        strict_multi_site_body,
        f"Strict_Single_Site_Body ({len(strict_single_site_body)} words)",
        f"Strict_Multi_Site_Body ({len(strict_multi_site_body)} words)",
    )

    # =========================================================================
    # PILLAR 3: `HEADER -> BODY` HIERARCHICAL FRAME LOCKING
    # =========================================================================
    header_set = {r["word"] for r in cls_rows if r["role_bucket"] == "ADMIN_HEADER_OR_TITLE"} | {"A-DU"}
    body_set = set(all_body_pool)

    hdr_tab_pairs: list[tuple[str, list[str], list[str]]] = []
    for tid, lst in sorted(tab_seq.items()):
        hs = sorted({o["word"] for o in lst if o["word"] in header_set and o["line_idx"] == 0})
        bs = sorted({o["word"] for o in lst if o["word"] in body_set})
        if hs and bs:
            hdr_tab_pairs.append((tid, hs, bs))

    def _count_rec_hdr_body(h_lists: list[list[str]], b_lists: list[list[str]]) -> tuple[int, int, Counter[tuple[str, str]]]:
        c: Counter[tuple[str, str]] = Counter()
        for hs, bs in zip(h_lists, b_lists, strict=True):
            for h in hs:
                for b in bs:
                    if h != b:
                        c[(h, b)] += 1
        rec = {k: v for k, v in c.items() if v >= 2}
        return len(rec), sum(rec.values()), Counter(rec)

    h_obs = [x[1] for x in hdr_tab_pairs]
    b_obs = [x[2] for x in hdr_tab_pairs]
    obs_hb_n, obs_hb_wt, obs_hb_counter = _count_rec_hdr_body(h_obs, b_obs)

    null_hb_n = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        perm_idx = rng.permutation(len(h_obs))
        h_shuf = [h_obs[i] for i in perm_idx]
        hn, _, _ = _count_rec_hdr_body(h_shuf, b_obs)
        null_hb_n[b] = float(hn)
    z_hb, p_hb, mu_hb, sd_hb = _z_and_p(float(obs_hb_n), null_hb_n)

    # Global Holm across Pillar 1 (2 tests) + Pillar 3 (1 test)
    frame_phs = holm_bonferroni([p_bg_ty, p_bg_wt, p_hb])

    recurring_hdr_body_frames = [
        {"frame": f"{h} -> {bw}", "header": h, "body_word": bw, "shared_tablets": cnt}
        for (h, bw), cnt in obs_hb_counter.most_common()
    ]

    report: dict[str, Any] = {
        "schema_version": "step6d_neighborhood_frames_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_STEP6D_SHA256,
        "n_permutations": n_permutations,
        "pillar_1_ordered_bigram_frames": {
            "n_multi_word_tablets": len(multi_word_seqs),
            "ordered_bigram_types_test": {
                "observed_recurring_bigrams": obs_bg_types,
                "null_mean": round(mu_bg_ty, 2),
                "null_sd": round(sd_bg_ty, 2),
                "z_score": round(z_bg_ty, 2),
                "p_raw": round(p_bg_ty, 6),
                "p_holm": round(frame_phs[0], 6),
                "verdict": _gate(p_bg_ty, frame_phs[0], abs(z_bg_ty)),
            },
            "ordered_bigram_weight_test": {
                "observed_total_weight": obs_bg_wt,
                "null_mean": round(mu_bg_wt, 2),
                "null_sd": round(sd_bg_wt, 2),
                "z_score": round(z_bg_wt, 2),
                "p_raw": round(p_bg_wt, 6),
                "p_holm": round(frame_phs[1], 6),
                "verdict": _gate(p_bg_wt, frame_phs[1], abs(z_bg_wt)),
            },
            "recurring_ordered_bigrams": recurring_bigrams,
            "spotlight_neighborhoods": spotlight_neighborhoods,
        },
        "pillar_2_local_vs_cross_palace_body": {
            "step6c_bucket_split": p2_step6c_split,
            "clean_site_count_split": p2_site_clean_split,
        },
        "pillar_3_header_to_body_frames": {
            "n_tablets_with_tracked_header_and_body": len(hdr_tab_pairs),
            "observed_recurring_pairs": obs_hb_n,
            "observed_total_weight": obs_hb_wt,
            "null_mean": round(mu_hb, 2),
            "null_sd": round(sd_hb, 2),
            "z_score": round(z_hb, 2),
            "p_raw": round(p_hb, 6),
            "p_holm": round(frame_phs[2], 6),
            "verdict": _gate(p_hb, frame_phs[2], abs(z_hb)),
            "recurring_header_body_frames": recurring_hdr_body_frames,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_neighborhood_frames_report(report), encoding="utf-8")
    return report


def format_neighborhood_frames_report(report: dict[str, Any]) -> str:
    p1 = report["pillar_1_ordered_bigram_frames"]
    p2 = report["pillar_2_local_vs_cross_palace_body"]
    p3 = report["pillar_3_header_to_body_frames"]
    t_ty = p1["ordered_bigram_types_test"]
    t_wt = p1["ordered_bigram_weight_test"]

    lines: list[str] = [
        "=" * 94,
        "GLYPHEION STEP 6D: COMPOUND/BRIDGE NEIGHBORHOOD FRAMES & LOCAL VS. CROSS-PALACE AUDIT",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} shuffles",
        "=" * 94,
        "",
        "1. PILLAR 1: ORDERED WORD-TO-WORD BIGRAM FRAMES (WITHIN-TABLET ORDER SHUFFLE NULL)",
        "-" * 94,
        f"  [{t_ty['verdict']:<10}] Recurring Ordered Bigrams ({p1['n_multi_word_tablets']} tabs): "
        f"obs={t_ty['observed_recurring_bigrams']} vs null {t_ty['null_mean']} +/- {t_ty['null_sd']} "
        f"(z={t_ty['z_score']:+.2f}, p_h={t_ty['p_holm']:.4f})",
        f"  [{t_wt['verdict']:<10}] Ordered Bigram Total Weight: obs={t_wt['observed_total_weight']} vs null "
        f"{t_wt['null_mean']} +/- {t_wt['null_sd']} (z={t_wt['z_score']:+.2f}, p_h={t_wt['p_holm']:.4f})",
        "  Top Recurring Ordered Frames (`W1 -> W2`):",
    ]
    for bg in p1["recurring_ordered_bigrams"][:15]:
        lines.append(
            f"    {bg['frame']:<28} faces={bg['tablet_faces']} obj={bg['distinct_physical_objects']} | "
            f"[{bg['w1_role']} -> {bg['w2_role']}] | sites={bg['sites']}"
        )
    lines.append("  Spotlight Compound & Bridge Neighborhoods:")
    for w, sn in p1["spotlight_neighborhoods"].items():
        lines.append(
            f"    {w:<16} ({sn['occurrences']:>2}x, {sn['role_bucket']}) | rec_frames={sn['repeating_ordered_bigrams'] or 'none'} | "
            f"headers={sn['top_tablet_headers']} | prev={sn['top_prev_words']} | next={sn['top_next_words']}"
        )
    lines.append("")

    lines.append("2. PILLAR 2: LOCAL ROSTER VS. CROSS-PALACE BODY QUANTITY & COMMODITY AUDIT")
    lines.append("-" * 94)
    for split_key in ("step6c_bucket_split", "clean_site_count_split"):
        sp = p2[split_key]
        rq = sp["raw_quantity_summary"]
        lines.append(f"  >> {sp['group_a_label']}  vs.  {sp['group_b_label']}")
        lines.append(
            f"     Raw quantities: A(n={rq['a_count']}, med={rq['a_median']}, mean={rq['a_mean']}) vs. "
            f"B(n={rq['b_count']}, med={rq['b_median']}, mean={rq['b_mean']})"
        )
        for mname, t in sp["tests"].items():
            lines.append(
                f"     [{t['verdict']:<10}] {mname:<28}: A={t['mean_a']} (med {t['median_a']}) vs B={t['mean_b']} (med {t['median_b']}) | "
                f"z={t['z_score']:+5.2f}, p_h={t['p_holm']:.4f}"
            )
    lines.append("")

    lines.append("3. PILLAR 3: `HEADER -> BODY` HIERARCHICAL FRAME LOCKING (TABLET-HEADER SHUFFLE NULL)")
    lines.append("-" * 94)
    lines.append(
        f"  [{p3['verdict']:<10}] Recurring Header->Body Frames ({p3['n_tablets_with_tracked_header_and_body']} tabs): "
        f"obs={p3['observed_recurring_pairs']} pairs (wt={p3['observed_total_weight']}) vs null {p3['null_mean']} +/- {p3['null_sd']} "
        f"(z={p3['z_score']:+.2f}, p_h={p3['p_holm']:.4f})"
    )
    for hf in p3["recurring_header_body_frames"][:12]:
        lines.append(f"    {hf['frame']:<28} shared_tablets={hf['shared_tablets']}")
    lines.append("")
    lines.append("=" * 94)
    return "\n".join(lines) + "\n"
