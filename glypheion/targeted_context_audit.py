"""Step 8C: Targeted Context Audit of Knossos CRETE_ONLY Matches & Step 8A Strict Prefix-Swap Pairs.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds, N = 2,000 shuffles,
M = 6 global Holm-Bonferroni tests) answering two surgical follow-up questions from Steps 8A–8B
and keeping strictly what clears the null bar:

1. **Audit A — Context, Role & Provenance of Knossos `CRETE_ONLY` Exact Matches (`8`) & `-O` Adaptations (`13`):**
   - Inspects every Linear A line (tablet/support, site, line index, commodity, numeral) and
     Knossos Linear B tablet-series context for all 21 `CRETE_ONLY` matches from Step 8B.
   - Tests (A1) non-L0 numeric body-entry enrichment on Linear A tablets, (A2) Central-South Crete
     (Hagia Triada + Phaistos) provenance enrichment, and (A3) Knossos Linear B archive-series
     concentration (`D` sheep/shepherd + `As/B/V` personnel + toponym records) against N = 2,000
     random draws from the matched `>= 3`-sign baseline lexicons.
2. **Audit B — Register, Provenance & Slot Alignment of Step 8A's 9 Strict Prefix-Swap Pairs:**
   - Inspects every attestation line of all 18 words forming Step 8A's `CONFIRMED` `2x2` prefix
     boxes (`A-/JA-`, `A-/DA-`, `A-/SI-`, `KU-/SA-`).
   - Tests (B1) same-support/register Jaccard agreement, (B2) same-site geographic co-locality,
     and (B3) clay-tablet numeric/body-slot agreement against N = 2,000 length-matched random pairs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.la_lb_alignment import _parse_norm_word
from glypheion.sealing_accounting_graph import _support_code

PREREGISTERED_STEP8C_CONFIG: dict[str, Any] = {
    "version": "step8c_targeted_context_audit_v1",
    "n_permutations": 2000,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "crete_exact_8": [
        "DA-I-PI-TA",
        "SE-TO-I-JA",
        "SU-KI-RI-TA",
        "PA-I-TO",
        "I-TA-JA",
        "KI-DA-RO",
        "PA-RA-NE",
        "TA-NA-TI",
    ],
    "crete_non_o_to_o_13": [
        "DI-DE-RU",
        "PA-JA-RE",
        "QA-QA-RU",
        "KA-SA-RU",
        "A-RA-NA-RE",
        "TE-JA-RE",
        "SI-KI-RA",
        "A-SA-RA2",
        "A-TA-NA",
        "DU-RU-WI",
        "QA-RA2-WA",
        "TA-NA-TE",
        "KU-PA-RI",
    ],
    "crete_o_targets": {
        "DI-DE-RU": "DI-DE-RO",
        "PA-JA-RE": "PA-JA-RO",
        "QA-QA-RU": "QA-QA-RO",
        "KA-SA-RU": "KA-SA-RO",
        "A-RA-NA-RE": "A-RA-NA-RO",
        "TE-JA-RE": "TE-JA-RO",
        "SI-KI-RA": "SI-KI-RO",
        "A-SA-RA2": "A-SA-RO",
        "A-TA-NA": "A-TA-NO",
        "DU-RU-WI": "DU-RU-WO",
        "QA-RA2-WA": "QA-RA2-WO",
        "TA-NA-TE": "TA-NA-TO",
        "KU-PA-RI": "KU-PA-RO",
    },
    "strict_prefix_swap_pairs": [
        {"box": "A-/JA-", "word_a": "A-SA-SA-RA", "word_b": "JA-SA-SA-RA"},
        {"box": "A-/JA-", "word_a": "A-SA-SA-RA-ME", "word_b": "JA-SA-SA-RA-ME"},
        {"box": "A-/JA-", "word_a": "A-WA-PI", "word_b": "JA-WA-PI"},
        {"box": "A-/DA-", "word_a": "A-SI-*118", "word_b": "DA-SI-*118"},
        {"box": "A-/DA-", "word_a": "A-TA-RE", "word_b": "DA-TA-RE"},
        {"box": "A-/SI-", "word_a": "A-DA-RO", "word_b": "SI-DA-RO"},
        {"box": "A-/SI-", "word_a": "A-MI-TA", "word_b": "SI-MI-TA"},
        {"box": "KU-/SA-", "word_a": "KU-MA-RO", "word_b": "SA-MA-RO"},
        {"box": "KU-/SA-", "word_a": "KU-RE-JU", "word_b": "SA-RE-JU"},
    ],
    "central_south_crete_sites": ["Haghia Triada", "Phaistos"],
    "kn_roster_series_prefixes": ["D", "As", "Ak", "Am", "Ap", "B", "V"],
}

PREREGISTERED_STEP8C_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_STEP8C_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()

COMMODITY_SET = {"GRA", "VIN", "OLE", "NI", "CYP", "OLIV", "VIR", "CAP", "BOS", "OVIS", "FIC", "AROM", "VESSEL"}
LB_SERIES_RE = re.compile(r"^[A-Z]{2}\s+([A-Za-z]{1,3})\b")


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_STEP8C_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _extract_lb_series(rec: dict[str, Any]) -> str:
    label = str((rec.get("metadata") or {}).get("label") or "")
    m = LB_SERIES_RE.match(label)
    return m.group(1) if m else "UNK"


def _is_kn_roster_series(series: str) -> bool:
    if not series or series == "UNK":
        return False
    if series.startswith("D"):
        return True
    return series in {"As", "Ak", "Am", "Ap", "B", "V", "Vc", "Vd"}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_targeted_context_audit(
    n_permutations: int = 2000,
    seed: int = 20262700,
    out_json: Path = Path("data/processed/step8c_targeted_context_audit.json"),
    out_txt: Path = Path("outputs/step8c_targeted_context_audit.txt"),
) -> dict[str, Any]:
    """Run Step 8C Targeted Audit of Knossos CRETE_ONLY Matches & Step 8A Prefix-Swap Pairs."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    lb_records = load_corpus_jsonl(Path("data/processed/linear_b.jsonl"))

    # 1. Index every Linear A word with full line context (tablet, site, support, line_idx, numeric, commodities, neighbors)
    la_occ: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in la_records:
        iid = r["inscription_id"]
        site = str(r.get("site") or "UNKNOWN")
        sup = _support_code(iid)
        # Also record tablet-wide commodities for context
        tab_comms = sorted(
            {
                str(t).strip()
                for ln in (r.get("lines") or [])
                for t in ln
                if str(t).strip() in COMMODITY_SET or "+" in str(t)
            }
        )
        for l_idx, ln in enumerate(r.get("lines") or []):
            toks = [str(t).strip() for t in ln if str(t).strip()]
            has_num = any(t.isdigit() or "⁄" in t or "/" in t for t in toks)
            line_comms = [t for t in toks if t in COMMODITY_SET or "+" in t]
            for t_idx, tok in enumerate(toks):
                wt = _parse_norm_word(tok)
                if wt is not None:
                    w_str = "-".join(wt)
                    la_occ[w_str].append(
                        {
                            "iid": iid,
                            "site": site,
                            "support": sup,
                            "line_idx": l_idx,
                            "has_num": has_num,
                            "is_body_numeric": (sup == "Tablet" and l_idx > 0 and has_num),
                            "line_tokens": toks,
                            "line_commodities": line_comms,
                            "tablet_commodities": tab_comms[:5],
                            "left_tok": toks[t_idx - 1] if t_idx > 0 else "LINE_EDGE",
                            "right_tok": toks[t_idx + 1] if t_idx + 1 < len(toks) else "LINE_EDGE",
                        }
                    )

    # 2. Index Knossos Linear B words with tablet series & findspot metadata
    kn_lb_occ: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ml_lb_words: set[str] = set()
    crete_sites_lb = {"Knossos", "Vases - Knossos", "Khania", "Vases - Khania", "Vases - Mallia", "Sissi"}
    for r in lb_records:
        site = str(r.get("site") or "UNKNOWN")
        is_crete = site in crete_sites_lb
        series = _extract_lb_series(r)
        label = str((r.get("metadata") or {}).get("label") or r["inscription_id"])
        for ln in r.get("lines") or []:
            for tok in ln:
                wt = _parse_norm_word(tok)
                if wt is not None:
                    w_str = "-".join(wt)
                    if is_crete:
                        kn_lb_occ[w_str].append({"label": label, "site": site, "series": series})
                    else:
                        ml_lb_words.add(w_str)

    # =========================================================================
    # AUDIT A: CONTEXT & PROVENANCE OF 21 CRETE_ONLY KNOSSOS MATCHES
    # =========================================================================
    cfg = PREREGISTERED_STEP8C_CONFIG
    exact8 = cfg["crete_exact_8"]
    adapt13 = cfg["crete_non_o_to_o_13"]
    target21 = exact8 + adapt13
    o_targets = cfg["crete_o_targets"]
    cs_sites = set(cfg["central_south_crete_sites"])

    la_3p_all = sorted(w for w in la_occ if len(w.split("-")) >= 3)
    la_3p_tab = sorted(w for w in la_3p_all if any(o["support"] == "Tablet" for o in la_occ[w]))

    # Helper: per-word metrics on Linear A
    def _word_body_num_rate(w: str) -> float:
        tab_o = [o for o in la_occ[w] if o["support"] == "Tablet"]
        return sum(1.0 for o in tab_o if o["line_idx"] > 0 and o["has_num"]) / len(tab_o) if tab_o else 0.0

    def _word_is_cs_crete(w: str) -> float:
        return 1.0 if any(o["site"] in cs_sites for o in la_occ[w]) else 0.0

    # Test A1: Non-L0 numeric body-entry rate on Linear A tablets (target21 tablet words vs all other >=3-sign tablet words)
    t21_tab = [w for w in target21 if w in set(la_3p_tab)]
    oth_tab = [w for w in la_3p_tab if w not in set(target21)]
    obs_a1_t = float(np.mean([_word_body_num_rate(w) for w in t21_tab]))
    obs_a1_o = float(np.mean([_word_body_num_rate(w) for w in oth_tab]))
    obs_a1_diff = obs_a1_t - obs_a1_o
    pool_a1 = np.array([_word_body_num_rate(w) for w in t21_tab + oth_tab], dtype=np.float64)
    na1 = len(t21_tab)
    null_a1 = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(pool_a1)
        null_a1[b] = float(np.mean(pv[:na1]) - np.mean(pv[na1:]))
    z_a1, p_a1, mu_a1, _ = _z_and_p(obs_a1_diff, null_a1)

    # Test A2: Central-South Crete (Hagia Triada + Phaistos) provenance rate (target21 vs all other >=3-sign LA words)
    t21_all = [w for w in target21 if w in la_occ]
    oth_all = [w for w in la_3p_all if w not in set(target21)]
    obs_a2_t = float(np.mean([_word_is_cs_crete(w) for w in t21_all]))
    obs_a2_o = float(np.mean([_word_is_cs_crete(w) for w in oth_all]))
    obs_a2_diff = obs_a2_t - obs_a2_o
    pool_a2 = np.array([_word_is_cs_crete(w) for w in t21_all + oth_all], dtype=np.float64)
    na2 = len(t21_all)
    null_a2 = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(pool_a2)
        null_a2[b] = float(np.mean(pv[:na2]) - np.mean(pv[na2:]))
    z_a2, p_a2, mu_a2, _ = _z_and_p(obs_a2_diff, null_a2)

    # Test A3: Knossos Linear B D-sheep/shepherd + As/Ak/Am/Ap/B/V personnel roster series share
    # Compare the 21 Knossos LB targets against all other >=3-sign CRETE_ONLY Knossos LB words
    kn_targets_21 = [o_targets.get(w, w) for w in target21]
    kn_only_3p = sorted(w for w in kn_lb_occ if len(w.split("-")) >= 3 and w not in ml_lb_words)

    def _kn_roster_rate(lb_w: str) -> float:
        occs = kn_lb_occ.get(lb_w, [])
        return sum(1.0 for o in occs if _is_kn_roster_series(o["series"])) / len(occs) if occs else 0.0

    t21_kn = [w for w in kn_targets_21 if w in kn_lb_occ]
    oth_kn = [w for w in kn_only_3p if w not in set(t21_kn)]
    obs_a3_t = float(np.mean([_kn_roster_rate(w) for w in t21_kn]))
    obs_a3_o = float(np.mean([_kn_roster_rate(w) for w in oth_kn]))
    obs_a3_diff = obs_a3_t - obs_a3_o
    pool_a3 = np.array([_kn_roster_rate(w) for w in t21_kn + oth_kn], dtype=np.float64)
    na3 = len(t21_kn)
    null_a3 = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(pool_a3)
        null_a3[b] = float(np.mean(pv[:na3]) - np.mean(pv[na3:]))
    z_a3, p_a3, mu_a3, _ = _z_and_p(obs_a3_diff, null_a3)

    # Build full forensic dossier for all 21 CRETE_ONLY words
    audit_a_dossier: list[dict[str, Any]] = []
    for w in target21:
        kind = "EXACT_CRETE_ONLY" if w in exact8 else "NON_O_TO_O_CRETE_ONLY"
        lb_w = o_targets.get(w, w)
        occs = la_occ.get(w, [])
        kn_occs = kn_lb_occ.get(lb_w, [])
        kn_series = Counter(o["series"] for o in kn_occs)
        audit_a_dossier.append(
            {
                "la_word": w,
                "lb_knossos_word": lb_w,
                "match_kind": kind,
                "la_n_occ": len(occs),
                "la_supports": sorted({o["support"] for o in occs}),
                "la_sites": sorted({o["site"] for o in occs}),
                "la_body_numeric_rate": round(_word_body_num_rate(w), 3),
                "la_attestations": [
                    {
                        "iid": o["iid"],
                        "site": o["site"],
                        "support": o["support"],
                        "line_idx": o["line_idx"],
                        "has_num": o["has_num"],
                        "line": o["line_tokens"],
                        "tablet_commodities": o["tablet_commodities"],
                    }
                    for o in occs[:4]
                ],
                "kn_lb_n_occ": len(kn_occs),
                "kn_lb_series": dict(kn_series.most_common(6)),
                "kn_lb_roster_series_rate": round(_kn_roster_rate(lb_w), 3),
                "kn_lb_sample_labels": [o["label"] for o in kn_occs[:4]],
            }
        )

    # =========================================================================
    # AUDIT B: REGISTER, PROVENANCE & SLOT ALIGNMENT OF 9 STRICT PREFIX-SWAP PAIRS
    # =========================================================================
    pairs_cfg = cfg["strict_prefix_swap_pairs"]
    words_by_len: dict[int, list[str]] = defaultdict(list)
    tab_words_by_len: dict[int, list[str]] = defaultdict(list)
    for w, occs in la_occ.items():
        lw = len(w.split("-"))
        words_by_len[lw].append(w)
        if any(o["support"] == "Tablet" for o in occs):
            tab_words_by_len[lw].append(w)

    def _pair_metrics(wa: str, wb: str) -> dict[str, Any]:
        oa = la_occ.get(wa, [])
        ob = la_occ.get(wb, [])
        sup_a = {o["support"] for o in oa}
        sup_b = {o["support"] for o in ob}
        site_a = {o["site"] for o in oa}
        site_b = {o["site"] for o in ob}
        both_tab = ("Tablet" in sup_a) and ("Tablet" in sup_b)
        slot_agree = None
        if both_tab:
            ra = _word_body_num_rate(wa)
            rb = _word_body_num_rate(wb)
            slot_agree = 1.0 - abs(ra - rb)
        return {
            "sup_jaccard": _jaccard(sup_a, sup_b),
            "site_jaccard": _jaccard(site_a, site_b),
            "both_tablet": both_tab,
            "slot_agreement": slot_agree,
        }

    obs_b_sup = []
    obs_b_site = []
    obs_b_slot = []
    pair_lens = []
    tab_pair_lens = []
    audit_b_dossier: list[dict[str, Any]] = []

    for item in pairs_cfg:
        wa, wb = item["word_a"], item["word_b"]
        pm = _pair_metrics(wa, wb)
        lw = len(wa.split("-"))
        pair_lens.append(lw)
        obs_b_sup.append(pm["sup_jaccard"])
        obs_b_site.append(pm["site_jaccard"])
        if pm["both_tablet"] and pm["slot_agreement"] is not None:
            obs_b_slot.append(pm["slot_agreement"])
            tab_pair_lens.append(lw)

        def _compact_att(w: str) -> dict[str, Any]:
            occs = la_occ.get(w, [])
            return {
                "word": w,
                "n_occ": len(occs),
                "supports": sorted({o["support"] for o in occs}),
                "sites": sorted({o["site"] for o in occs}),
                "body_numeric_rate": round(_word_body_num_rate(w), 3),
                "lines": [
                    {"iid": o["iid"], "site": o["site"], "line_idx": o["line_idx"], "line": o["line_tokens"]}
                    for o in occs[:3]
                ],
            }

        audit_b_dossier.append(
            {
                "box": item["box"],
                "word_a": _compact_att(wa),
                "word_b": _compact_att(wb),
                "support_jaccard": round(pm["sup_jaccard"], 3),
                "site_jaccard": round(pm["site_jaccard"], 3),
                "both_tablet": pm["both_tablet"],
                "slot_agreement": round(pm["slot_agreement"], 3) if pm["slot_agreement"] is not None else None,
            }
        )

    mean_b_sup = float(np.mean(obs_b_sup))
    mean_b_site = float(np.mean(obs_b_site))
    mean_b_slot = float(np.mean(obs_b_slot)) if obs_b_slot else 0.0

    null_b_sup = np.empty(n_permutations, dtype=np.float64)
    null_b_site = np.empty(n_permutations, dtype=np.float64)
    null_b_slot = np.empty(n_permutations, dtype=np.float64)

    for b in range(n_permutations):
        s_j = []
        g_j = []
        for lw in pair_lens:
            pool = words_by_len[lw]
            i1, i2 = rng.choice(len(pool), size=2, replace=False)
            w1, w2 = pool[int(i1)], pool[int(i2)]
            s_j.append(_jaccard({o["support"] for o in la_occ[w1]}, {o["support"] for o in la_occ[w2]}))
            g_j.append(_jaccard({o["site"] for o in la_occ[w1]}, {o["site"] for o in la_occ[w2]}))
        null_b_sup[b] = float(np.mean(s_j))
        null_b_site[b] = float(np.mean(g_j))

        sl_j = []
        for lw in tab_pair_lens:
            pool = tab_words_by_len[lw]
            i1, i2 = rng.choice(len(pool), size=2, replace=False)
            w1, w2 = pool[int(i1)], pool[int(i2)]
            sl_j.append(1.0 - abs(_word_body_num_rate(w1) - _word_body_num_rate(w2)))
        null_b_slot[b] = float(np.mean(sl_j)) if sl_j else 0.0

    z_b1, p_b1, mu_b1, _ = _z_and_p(mean_b_sup, null_b_sup)
    z_b2, p_b2, mu_b2, _ = _z_and_p(mean_b_site, null_b_site)
    z_b3, p_b3, mu_b3, _ = _z_and_p(mean_b_slot, null_b_slot)

    # =========================================================================
    # GLOBAL HOLM-BONFERRONI ACROSS ALL 6 PRE-REGISTERED TESTS
    # =========================================================================
    a1_res = {
        "n_target_tablet_words": len(t21_tab),
        "target_mean_body_numeric_rate": round(obs_a1_t, 4),
        "baseline_mean_body_numeric_rate": round(obs_a1_o, 4),
        "observed_diff": round(obs_a1_diff, 4),
        "null_mean_diff": round(mu_a1, 4),
        "z_score": round(z_a1, 2),
        "p_raw": round(p_a1, 6),
    }
    a2_res = {
        "n_target_words": len(t21_all),
        "target_central_south_crete_rate": round(obs_a2_t, 4),
        "baseline_central_south_crete_rate": round(obs_a2_o, 4),
        "observed_diff": round(obs_a2_diff, 4),
        "null_mean_diff": round(mu_a2, 4),
        "z_score": round(z_a2, 2),
        "p_raw": round(p_a2, 6),
    }
    a3_res = {
        "n_target_kn_words": len(t21_kn),
        "target_kn_roster_series_rate": round(obs_a3_t, 4),
        "baseline_kn_roster_series_rate": round(obs_a3_o, 4),
        "observed_diff": round(obs_a3_diff, 4),
        "null_mean_diff": round(mu_a3, 4),
        "z_score": round(z_a3, 2),
        "p_raw": round(p_a3, 6),
    }
    b1_res = {
        "n_pairs": len(obs_b_sup),
        "observed_mean_support_jaccard": round(mean_b_sup, 4),
        "null_mean_support_jaccard": round(mu_b1, 4),
        "z_score": round(z_b1, 2),
        "p_raw": round(p_b1, 6),
    }
    b2_res = {
        "n_pairs": len(obs_b_site),
        "observed_mean_site_jaccard": round(mean_b_site, 4),
        "null_mean_site_jaccard": round(mu_b2, 4),
        "z_score": round(z_b2, 2),
        "p_raw": round(p_b2, 6),
    }
    b3_res = {
        "n_both_tablet_pairs": len(obs_b_slot),
        "observed_mean_slot_agreement": round(mean_b_slot, 4),
        "null_mean_slot_agreement": round(mu_b3, 4),
        "z_score": round(z_b3, 2),
        "p_raw": round(p_b3, 6),
    }

    test_refs = [
        (a1_res, a1_res["p_raw"]),
        (a2_res, a2_res["p_raw"]),
        (a3_res, a3_res["p_raw"]),
        (b1_res, b1_res["p_raw"]),
        (b2_res, b2_res["p_raw"]),
        (b3_res, b3_res["p_raw"]),
    ]
    phs = holm_bonferroni([p for _, p in test_refs])
    for (entry, p_raw), p_h in zip(test_refs, phs, strict=True):
        entry["p_holm"] = round(p_h, 6)
        entry["verdict"] = _gate(p_raw, p_h, abs(float(entry["z_score"])))

    report: dict[str, Any] = {
        "schema_version": "step8c_targeted_context_audit_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_STEP8C_SHA256,
        "n_permutations": n_permutations,
        "n_global_holm_tests": len(test_refs),
        "audit_a_knossos_crete_only_context": {
            "a1_la_body_numeric_enrichment": a1_res,
            "a2_central_south_crete_provenance": a2_res,
            "a3_knossos_roster_series_enrichment": a3_res,
            "dossier_21_words": audit_a_dossier,
        },
        "audit_b_strict_prefix_swap_pairs": {
            "b1_same_support_register_agreement": b1_res,
            "b2_same_site_colocality": b2_res,
            "b3_tablet_body_numeric_slot_agreement": b3_res,
            "dossier_9_pairs": audit_b_dossier,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_targeted_context_report(report), encoding="utf-8")
    return report


def format_targeted_context_report(report: dict[str, Any]) -> str:
    aa = report["audit_a_knossos_crete_only_context"]
    ab = report["audit_b_strict_prefix_swap_pairs"]

    lines: list[str] = [
        "=" * 96,
        "GLYPHEION STEP 8C: TARGETED AUDIT — KNOSSOS CRETE_ONLY MATCHES & STRICT PREFIX-SWAP PAIRS",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} | Holm M={report['n_global_holm_tests']}",
        "=" * 96,
        "",
        "1. AUDIT A: 21 KNOSSOS CRETE_ONLY MATCHES (8 EXACT + 13 NON-O -> -O ADAPTATIONS)",
        "-" * 96,
    ]
    a1 = aa["a1_la_body_numeric_enrichment"]
    a2 = aa["a2_central_south_crete_provenance"]
    a3 = aa["a3_knossos_roster_series_enrichment"]
    lines.append(
        f"  [{a1['verdict']:<10}] A1 LA Body-Numeric Slot (n={a1['n_target_tablet_words']}): "
        f"target={100*a1['target_mean_body_numeric_rate']:.1f}% vs base {100*a1['baseline_mean_body_numeric_rate']:.1f}% "
        f"(z={a1['z_score']:+.2f}, p_h={a1['p_holm']:.4f})"
    )
    lines.append(
        f"  [{a2['verdict']:<10}] A2 Central-South Crete HT+PH (n={a2['n_target_words']}): "
        f"target={100*a2['target_central_south_crete_rate']:.1f}% vs base {100*a2['baseline_central_south_crete_rate']:.1f}% "
        f"(z={a2['z_score']:+.2f}, p_h={a2['p_holm']:.4f})"
    )
    lines.append(
        f"  [{a3['verdict']:<10}] A3 Knossos Roster Series D/As/B/V (n={a3['n_target_kn_words']}): "
        f"target={100*a3['target_kn_roster_series_rate']:.1f}% vs base {100*a3['baseline_kn_roster_series_rate']:.1f}% "
        f"(z={a3['z_score']:+.2f}, p_h={a3['p_holm']:.4f})"
    )
    lines.append("  Forensic Dossier (21 CRETE_ONLY words):")
    for d in aa["dossier_21_words"]:
        sample_ln = d["la_attestations"][0]["line"] if d["la_attestations"] else []
        iid0 = d["la_attestations"][0]["iid"] if d["la_attestations"] else ""
        lines.append(
            f"    {d['la_word']:<12} -> {d['lb_knossos_word']:<12} | LA={d['la_sites']} {d['la_supports']} "
            f"bodyNum={d['la_body_numeric_rate']:.2f} ({iid0}: {sample_ln[:4]}) | KN={d['kn_lb_series']}"
        )

    lines.extend(["", "2. AUDIT B: 9 STEP-8A STRICT PREFIX-SWAP PAIRS (A-/JA-, A-/DA-, A-/SI-, KU-/SA-)", "-" * 96])
    b1 = ab["b1_same_support_register_agreement"]
    b2 = ab["b2_same_site_colocality"]
    b3 = ab["b3_tablet_body_numeric_slot_agreement"]
    lines.append(
        f"  [{b1['verdict']:<10}] B1 Same-Support/Register Jaccard (n={b1['n_pairs']}): "
        f"obs={b1['observed_mean_support_jaccard']:.3f} vs null {b1['null_mean_support_jaccard']:.3f} "
        f"(z={b1['z_score']:+.2f}, p_h={b1['p_holm']:.4f})"
    )
    lines.append(
        f"  [{b2['verdict']:<10}] B2 Same-Site Co-Locality Jaccard (n={b2['n_pairs']}): "
        f"obs={b2['observed_mean_site_jaccard']:.3f} vs null {b2['null_mean_site_jaccard']:.3f} "
        f"(z={b2['z_score']:+.2f}, p_h={b2['p_holm']:.4f})"
    )
    lines.append(
        f"  [{b3['verdict']:<10}] B3 Tablet Body-Numeric Slot Agreement (n={b3['n_both_tablet_pairs']}): "
        f"obs={b3['observed_mean_slot_agreement']:.3f} vs null {b3['null_mean_slot_agreement']:.3f} "
        f"(z={b3['z_score']:+.2f}, p_h={b3['p_holm']:.4f})"
    )
    lines.append("  Pair-by-Pair Line Inspection:")
    for p in ab["dossier_9_pairs"]:
        wa = p["word_a"]
        wb = p["word_b"]
        lines.append(
            f"    [{p['box']:<7}] {wa['word']:<14} ({wa['supports']} {wa['sites']} bNum={wa['body_numeric_rate']:.2f}) "
            f"<-> {wb['word']:<14} ({wb['supports']} {wb['sites']} bNum={wb['body_numeric_rate']:.2f}) "
            f"| supJ={p['support_jaccard']:.2f} siteJ={p['site_jaccard']:.2f}"
        )
    lines.append("")
    lines.append("=" * 96)
    return "\n".join(lines) + "\n"
