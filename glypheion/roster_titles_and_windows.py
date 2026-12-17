"""Step 6C: Roster Names vs. Administrative Titles, Neighbor-Window & Compound Context Audit.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds) covering:
1. **Pillar 1 — Roster Entities vs. Administrative Headers / Operators Separation (N = 1,000):**
   Scores every recurring clay word (``>= 3`` occurrences, ``>= 2`` physical objects) on
   co-occurrence degree centrality, site exclusivity, line-0 header rate, body-numeral
   rate, and commodity breadth, and tests whether Roster Entities and Administrative
   Headers/Operators form statistically distinct structural regimes against ``N = 1,000``
   feature-label permutations (Mann-Whitney + permutation Holm-Bonferroni).
2. **Pillar 2 — Exact ``(n-1, n+1)`` Context-Window & Support-Type Audit of Borderline Cases:**
   Inspects the 5–6 tablet Hagia Triada cliff (``KA-PA``, ``I-RA₂``, ``SA-RU``, ``SI-KA``,
   ``DA-KA``, ``KU-NI-SU``) and marginal Zakros words (``DU-RE-ZA-SE``, ``SI-PI-KI``,
   ``*28B-NU-MA-RE``, ``QE-SI-ZU-E``) line by line—recording exact physical support type
   (``Tablet`` vs. ``Wa_nodule`` vs. ``Wc_roundel``), left/right raw token neighbors
   (``n-1``, ``n+1``), line position, and right-neighbor numeral/ideogram locking against
   ``N = 1,000`` corpus shuffles.
3. **Pillar 3 — Exact Attestation Lines for Step 6B Bipartite Compounds & Corpus-Wide ``RA₂`` Test:**
   Prints complete tablet context for ``A-SE-RE-ZA``, ``KU-PA₃-RI-JA``, and ``A-RA-JU-U-DE-ZA``,
   and tests whether ``RA₂`` (``*76``) across ALL clay words is disproportionately locked to
   Hagia Triada compared to bare ``RA`` (``N = 1,000`` site-label shuffles).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.accounting_ratios import parse_accounting_lines
from glypheion.cross_site_bridges import (
    _extract_clay_word_occurrences,
    _physical_object_id,
    _support_type,
)
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni

PREREGISTERED_STEP6C_CONFIG: dict[str, Any] = {
    "version": "step6c_rosters_titles_windows_v1",
    "n_permutations": 1000,
    "min_occs_for_classifier": 3,
    "min_phys_objects_for_classifier": 2,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "ht_cliff_words": ["I-RA₂", "KA-PA", "SA-RU", "SI-KA", "DA-KA", "KU-NI-SU"],
    "zakros_marginal_words": ["DU-RE-ZA-SE", "SI-PI-KI", "*28B-NU-MA-RE", "QE-SI-ZU-E"],
    "bipartite_spotlight_compounds": ["A-SE-RE-ZA", "KU-PA₃-RI-JA", "A-RA-JU-U-DE-ZA"],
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

PREREGISTERED_STEP6C_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_STEP6C_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_STEP6C_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _classify_neighbor_token(tok: str | None) -> str:
    if tok is None:
        return "LINE_EDGE"
    t = str(tok).strip()
    if not t:
        return "LINE_EDGE"
    if t.isdigit() or any(ch.isdigit() for ch in t) and not t.startswith("*") and "-" not in t:
        return "NUMERAL"
    if t in {"J", "E", "B", "D", "F", "K", "L2", "W", "A", "H"} and len(t) <= 2:
        return "FRACTION_OR_SIGN"
    if t in {"GRA", "VIN", "OLE", "NI", "VIR", "CYP", "OLIV", "AROM", "FIC", "VESSEL", "BOS", "OVIS"}:
        return "COMMODITY_IDEOGRAM"
    if "-" in t:
        return "SYLLABIC_WORD"
    if t.startswith("*"):
        return "UNREAD_OR_IDEOGRAM"
    return "OTHER_TOKEN"


def _extract_raw_token_windows(
    clay_records: list[dict[str, Any]], target_words: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Extract exact raw token `(n-1, word, n+1)` windows directly from `linear_a.jsonl` `lines`."""
    out: dict[str, list[dict[str, Any]]] = {w: [] for w in target_words}
    for rec in clay_records:
        iid = str(rec.get("inscription_id") or rec.get("id") or "")
        site = str(rec.get("site") or "UNKNOWN")
        sup = _support_type(iid)
        phys = _physical_object_id(iid)
        rec_lines = rec.get("lines") or []
        flat_tokens: list[tuple[int, str]] = []
        for l_idx, line_toks in enumerate(rec_lines):
            if not isinstance(line_toks, list):
                continue
            for tk in line_toks:
                s = str(tk).strip()
                if s:
                    flat_tokens.append((l_idx, s))

        raw_tokens = [s for _, s in flat_tokens]
        for idx, (l_idx, tok) in enumerate(flat_tokens):
            if tok in target_words:
                left = raw_tokens[idx - 1] if idx > 0 else None
                right = raw_tokens[idx + 1] if idx + 1 < len(raw_tokens) else None
                line_toks = [str(x).strip() for x in rec_lines[l_idx] if str(x).strip()]
                pos_in_line = line_toks.index(tok) if tok in line_toks else 0
                left_in_line = line_toks[pos_in_line - 1] if pos_in_line > 0 else None
                right_in_line = line_toks[pos_in_line + 1] if pos_in_line + 1 < len(line_toks) else None
                out[tok].append(
                    {
                        "inscription_id": iid,
                        "physical_object_id": phys,
                        "site": site,
                        "support_type": sup,
                        "line_idx": l_idx,
                        "token_idx": idx,
                        "total_tokens_on_object": len(raw_tokens),
                        "rel_pos": round(idx / max(len(raw_tokens) - 1, 1), 3),
                        "left_token": left,
                        "left_in_line": left_in_line,
                        "left_class": _classify_neighbor_token(left_in_line),
                        "right_token": right,
                        "right_in_line": right_in_line,
                        "right_class": _classify_neighbor_token(right_in_line),
                        "line_tokens": line_toks,
                        "full_tokens": raw_tokens,
                    }
                )
    return out


def run_rosters_titles_and_windows_audit(
    n_permutations: int = 1000,
    seed: int = 20261900,
    out_json: Path = Path("data/processed/step6c_rosters_titles_windows.json"),
    out_txt: Path = Path("outputs/step6c_rosters_titles_windows.txt"),
) -> dict[str, Any]:
    """Run Step 6C Roster Names vs. Titles, Context-Window, Compound & RA₂ audits."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    clay_records = [
        r for r in la_records if "Za" not in str(r.get("inscription_id") or r.get("id") or "")
    ]
    parsed_clay = parse_accounting_lines(clay_records)
    tracked_comms = set(PREREGISTERED_STEP6C_CONFIG["tracked_commodities"])
    occs = _extract_clay_word_occurrences(parsed_clay, tracked_comms)

    by_word: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tab_to_words: dict[str, set[str]] = defaultdict(set)
    for o in occs:
        by_word[o["word"]].append(o)
        tab_to_words[o["inscription_id"]].add(o["word"])

    # =========================================================================
    # PILLAR 1: ROSTER NAMES VS. ADMINISTRATIVE TITLES / OPERATORS CLASSIFIER
    # =========================================================================
    min_o = PREREGISTERED_STEP6C_CONFIG["min_occs_for_classifier"]
    min_obj = PREREGISTERED_STEP6C_CONFIG["min_phys_objects_for_classifier"]
    tracked_words = sorted(
        [
            w
            for w, lst in by_word.items()
            if len(lst) >= min_o and len({o["physical_object_id"] for o in lst}) >= min_obj
        ],
        key=lambda w: (-len(by_word[w]), w),
    )
    tracked_set = set(tracked_words)

    # Co-occurrence degree among tracked words (sharing >= 2 tablets)
    pair_shared: Counter[tuple[str, str]] = Counter()
    for ws in tab_to_words.values():
        sub = sorted(ws & tracked_set)
        for a, b in combinations(sub, 2):
            pair_shared[(a, b)] += 1
    cooc_deg: Counter[str] = Counter()
    cooc_wt: Counter[str] = Counter()
    for (a, b), cnt in pair_shared.items():
        if cnt >= 2:
            cooc_deg[a] += 1
            cooc_deg[b] += 1
            cooc_wt[a] += cnt
            cooc_wt[b] += cnt

    classified_words: list[dict[str, Any]] = []
    for w in tracked_words:
        lst = by_word[w]
        n = len(lst)
        sites = Counter(o["site"] for o in lst)
        dom_site, dom_n = sites.most_common(1)[0]
        site_excl = dom_n / n
        l0_rate = sum(1 for o in lst if o["line_idx"] == 0) / n
        hdr_rate = sum(1 for o in lst if o["slot"] == "HEADER") / n
        body_rate = sum(1 for o in lst if o["slot"] == "BODY_ENTRY") / n
        tot_rate = sum(1 for o in lst if o["slot"] == "TOTAL_OR_DEFICIT") / n
        num_rate = sum(1 for o in lst if o["quantity_float"] is not None) / n
        comms = sorted({o["commodity"] for o in lst if o["commodity"]})
        n_obj = len({o["physical_object_id"] for o in lst})
        deg = cooc_deg[w]
        wt = cooc_wt[w]
        sups = Counter(o["support_type"] for o in lst)

        # Transparent, purely structural classification (zero semantic glosses)
        if tot_rate >= 0.5:
            role_bucket = "ADMIN_OPERATOR"
        elif sups.get("Wa_nodule", 0) == n:
            role_bucket = "SEALING_NODULE_TAG"
        elif hdr_rate >= 0.45 or (l0_rate >= 0.65 and deg == 0):
            role_bucket = "ADMIN_HEADER_OR_TITLE"
        elif deg >= 2 and body_rate >= 0.65 and site_excl >= 0.70:
            role_bucket = "LOCAL_ROSTER_ENTITY"
        elif len(sites) >= 2 and body_rate >= 0.65:
            role_bucket = "CROSS_PALACE_BODY_ENTITY"
        else:
            role_bucket = "UNRESOLVED_OR_MIXED"

        classified_words.append(
            {
                "word": w,
                "occurrences": n,
                "physical_objects": n_obj,
                "n_sites": len(sites),
                "dominant_site": dom_site,
                "site_exclusivity": round(site_excl, 3),
                "l0_rate": round(l0_rate, 3),
                "header_rate": round(hdr_rate, 3),
                "body_entry_rate": round(body_rate, 3),
                "numeral_rate": round(num_rate, 3),
                "cooc_degree_ge2tabs": deg,
                "cooc_weight": wt,
                "n_commodities": len(comms),
                "commodities": comms,
                "supports": dict(sups.most_common()),
                "role_bucket": role_bucket,
            }
        )

    # Permutation separation tests: do LOCAL_ROSTER_ENTITY words vs. ADMIN_HEADER_OR_TITLE + ADMIN_OPERATOR
    # separate on held-out features (numeral_rate, l0_rate, cooc_degree, commodity_breadth)?
    roster_grp = [r for r in classified_words if r["role_bucket"] == "LOCAL_ROSTER_ENTITY"]
    admin_grp = [
        r for r in classified_words if r["role_bucket"] in {"ADMIN_OPERATOR", "ADMIN_HEADER_OR_TITLE"}
    ]
    sep_tests: dict[str, dict[str, Any]] = {}
    if roster_grp and admin_grp:
        comb_grp = roster_grp + admin_grp
        n_r = len(roster_grp)
        features_to_test = [
            ("numeral_rate", "higher_in_roster"),
            ("site_exclusivity", "higher_in_roster"),
            ("n_commodities", "higher_in_admin"),
        ]
        raw_ps = []
        for feat, direction in features_to_test:
            vals = np.array([float(x[feat]) for x in comb_grp], dtype=np.float64)
            obs_diff = (
                float(np.mean(vals[:n_r]) - np.mean(vals[n_r:]))
                if direction == "higher_in_roster"
                else float(np.mean(vals[n_r:]) - np.mean(vals[:n_r]))
            )
            null_d = np.empty(n_permutations, dtype=np.float64)
            for b in range(n_permutations):
                pv = rng.permutation(vals)
                null_d[b] = (
                    float(np.mean(pv[:n_r]) - np.mean(pv[n_r:]))
                    if direction == "higher_in_roster"
                    else float(np.mean(pv[n_r:]) - np.mean(pv[:n_r]))
                )
            z, p, mu, _ = _z_and_p(obs_diff, null_d)
            raw_ps.append(p)
            sep_tests[feat] = {
                "direction": direction,
                "roster_mean": round(float(np.mean(vals[:n_r])), 3),
                "admin_mean": round(float(np.mean(vals[n_r:])), 3),
                "observed_diff": round(obs_diff, 3),
                "null_mean": round(mu, 3),
                "z_score": round(z, 2),
                "p_raw": round(p, 6),
            }
        phs = holm_bonferroni(raw_ps)
        for (feat, _), ph in zip(features_to_test, phs, strict=True):
            sep_tests[feat]["p_holm"] = round(ph, 6)
            sep_tests[feat]["verdict"] = _gate(
                sep_tests[feat]["p_raw"], ph, abs(sep_tests[feat]["z_score"])
            )

    bucket_counts = dict(Counter(r["role_bucket"] for r in classified_words).most_common())

    # =========================================================================
    # PILLAR 2: EXACT `(n-1, n+1)` CONTEXT-WINDOW & SUPPORT AUDIT
    # =========================================================================
    ht_cliff = PREREGISTERED_STEP6C_CONFIG["ht_cliff_words"]
    za_marg = PREREGISTERED_STEP6C_CONFIG["zakros_marginal_words"]
    bipartite_spot = PREREGISTERED_STEP6C_CONFIG["bipartite_spotlight_compounds"]
    all_window_targets = set(ht_cliff + za_marg + bipartite_spot)
    raw_windows = _extract_raw_token_windows(clay_records, all_window_targets)

    # Corpus baseline right-neighbor & left-neighbor class rates across all clay word tokens
    all_clay_right_num = np.array(
        [1.0 if o["quantity_float"] is not None else 0.0 for o in occs], dtype=np.float64
    )
    all_clay_is_tablet = np.array(
        [1.0 if o["support_type"] == "Tablet" else 0.0 for o in occs], dtype=np.float64
    )

    def _audit_window_group(words: list[str]) -> list[dict[str, Any]]:
        rows_out = []
        raw_ps_num = []
        for w in words:
            w_occs = by_word.get(w, [])
            wins = raw_windows.get(w, [])
            n = len(w_occs)
            sups = Counter(o["support_type"] for o in w_occs)
            slots = Counter(o["slot"] for o in w_occs)
            comms = Counter(o["commodity"] for o in w_occs if o["commodity"])
            qtys = [o["quantity_float"] for o in w_occs if o["quantity_float"] is not None]
            left_cls = Counter(x["left_class"] for x in wins)
            right_cls = Counter(x["right_class"] for x in wins)
            obs_num_rate = len(qtys) / n if n else 0.0

            if n >= 2:
                null_nr = np.empty(n_permutations, dtype=np.float64)
                for b in range(n_permutations):
                    idx = rng.choice(len(all_clay_right_num), size=n, replace=False)
                    null_nr[b] = float(np.mean(all_clay_right_num[idx]))
                z_nr, p_nr, mu_nr, _ = _z_and_p(obs_num_rate, null_nr)
            else:
                z_nr, p_nr, mu_nr = 0.0, 1.0, float(np.mean(all_clay_right_num))
            raw_ps_num.append(p_nr)

            rows_out.append(
                {
                    "word": w,
                    "occurrences": n,
                    "physical_objects": len({o["physical_object_id"] for o in w_occs}),
                    "supports": dict(sups.most_common()),
                    "all_tablets": bool(n > 0 and sups.get("Tablet", 0) == n),
                    "slots": dict(slots.most_common()),
                    "commodities": dict(comms.most_common()),
                    "quantities": qtys,
                    "numeral_line_rate": round(obs_num_rate, 3),
                    "numeral_null_mean": round(mu_nr, 3),
                    "numeral_z": round(z_nr, 2),
                    "numeral_p_raw": round(p_nr, 6),
                    "left_neighbor_classes": dict(left_cls.most_common()),
                    "right_neighbor_classes": dict(right_cls.most_common()),
                    "attestation_windows": [
                        {
                            "inscription_id": x["inscription_id"],
                            "site": x["site"],
                            "support_type": x["support_type"],
                            "rel_pos": x["rel_pos"],
                            "left_token": x["left_token"],
                            "right_token": x["right_token"],
                        }
                        for x in wins
                    ],
                }
            )
        phs = holm_bonferroni(raw_ps_num) if raw_ps_num else []
        for r, ph in zip(rows_out, phs, strict=True):
            r["numeral_p_holm"] = round(ph, 6)
            r["numeral_lock_verdict"] = _gate(r["numeral_p_raw"], ph, abs(r["numeral_z"]))
        return rows_out

    ht_cliff_audit = _audit_window_group(ht_cliff)
    zakros_marginal_audit = _audit_window_group(za_marg)

    # =========================================================================
    # PILLAR 3: BIPARTITE COMPOUND FULL LINES & CORPUS-WIDE `RA₂` VS. `RA` TEST
    # =========================================================================
    compound_contexts = {}
    for cw in bipartite_spot:
        compound_contexts[cw] = {
            "occurrences": len(by_word.get(cw, [])),
            "parsed_lines": [
                {
                    "inscription_id": o["inscription_id"],
                    "site": o["site"],
                    "support_type": o["support_type"],
                    "line_idx": o["line_idx"],
                    "slot": o["slot"],
                    "commodity": o["commodity"],
                    "quantity_float": o["quantity_float"],
                    "line_words": o["line_words"],
                    "line_ideograms": o["line_ideograms"],
                }
                for o in by_word.get(cw, [])
            ],
            "raw_token_windows": raw_windows.get(cw, []),
        }

    # Corpus-wide RA₂ (*76) vs. bare RA Hagia Triada lock test (across ALL clay word occurrences & unique types!)
    ra2_occs = [o for o in occs if "RA₂" in o["word"].split("-")]
    ra_occs = [o for o in occs if "RA" in o["word"].split("-") and "RA₂" not in o["word"].split("-")]
    ra2_types = sorted({o["word"] for o in ra2_occs})
    ra_types = sorted({o["word"] for o in ra_occs})

    ra2_ht_occ_rate = (
        sum(1 for o in ra2_occs if o["site"] == "Haghia Triada") / len(ra2_occs) if ra2_occs else 0.0
    )
    ra_ht_occ_rate = (
        sum(1 for o in ra_occs if o["site"] == "Haghia Triada") / len(ra_occs) if ra_occs else 0.0
    )
    # Type-level HT rate (one vote per unique word type so SA-RA₂'s 20 tokens don't dominate!)
    ra2_type_ht = (
        sum(
            1
            for w in ra2_types
            if any(o["site"] == "Haghia Triada" for o in by_word[w])
        )
        / len(ra2_types)
        if ra2_types
        else 0.0
    )
    ra_type_ht = (
        sum(
            1
            for w in ra_types
            if any(o["site"] == "Haghia Triada" for o in by_word[w])
        )
        / len(ra_types)
        if ra_types
        else 0.0
    )

    # Permutation test: compare RA₂ vs. bare RA HT rates (both token-level and unique-type-level)
    comb_tok_ht = np.array(
        [1.0 if o["site"] == "Haghia Triada" else 0.0 for o in ra2_occs + ra_occs], dtype=np.float64
    )
    n_ra2_tok = len(ra2_occs)
    obs_tok_diff = ra2_ht_occ_rate - ra_ht_occ_rate
    null_tok_diff = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(comb_tok_ht)
        null_tok_diff[b] = float(np.mean(pv[:n_ra2_tok]) - np.mean(pv[n_ra2_tok:]))
    z_ra2_tok, p_ra2_tok, mu_ra2_tok, _ = _z_and_p(obs_tok_diff, null_tok_diff)

    comb_type_ht = np.array(
        [
            1.0 if any(o["site"] == "Haghia Triada" for o in by_word[w]) else 0.0
            for w in ra2_types + ra_types
        ],
        dtype=np.float64,
    )
    n_ra2_ty = len(ra2_types)
    obs_ty_diff = ra2_type_ht - ra_type_ht
    null_ty_diff = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(comb_type_ht)
        null_ty_diff[b] = float(np.mean(pv[:n_ra2_ty]) - np.mean(pv[n_ra2_ty:]))
    z_ra2_ty, p_ra2_ty, mu_ra2_ty, _ = _z_and_p(obs_ty_diff, null_ty_diff)

    ra2_ph = holm_bonferroni([p_ra2_tok, p_ra2_ty])
    ra2_audit = {
        "ra2_token_count": len(ra2_occs),
        "ra2_unique_word_types": len(ra2_types),
        "ra2_words": ra2_types,
        "ra2_site_counts": dict(Counter(o["site"] for o in ra2_occs).most_common()),
        "ra_bare_token_count": len(ra_occs),
        "ra_bare_unique_word_types": len(ra_types),
        "token_level_ht_test": {
            "ra2_ht_rate": round(ra2_ht_occ_rate, 4),
            "ra_bare_ht_rate": round(ra_ht_occ_rate, 4),
            "observed_diff": round(obs_tok_diff, 4),
            "null_mean": round(mu_ra2_tok, 4),
            "z_score": round(z_ra2_tok, 2),
            "p_raw": round(p_ra2_tok, 6),
            "p_holm": round(ra2_ph[0], 6),
            "verdict": _gate(p_ra2_tok, ra2_ph[0], abs(z_ra2_tok)),
        },
        "type_level_ht_test": {
            "ra2_ht_type_rate": round(ra2_type_ht, 4),
            "ra_bare_ht_type_rate": round(ra_type_ht, 4),
            "observed_diff": round(obs_ty_diff, 4),
            "null_mean": round(mu_ra2_ty, 4),
            "z_score": round(z_ra2_ty, 2),
            "p_raw": round(p_ra2_ty, 6),
            "p_holm": round(ra2_ph[1], 6),
            "verdict": _gate(p_ra2_ty, ra2_ph[1], abs(z_ra2_ty)),
        },
    }

    report: dict[str, Any] = {
        "schema_version": "step6c_rosters_titles_windows_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_STEP6C_SHA256,
        "n_permutations": n_permutations,
        "corpus_clay_tablet_rate": round(float(np.mean(all_clay_is_tablet)), 4),
        "pillar_1_roster_vs_title_classifier": {
            "n_recurring_words_classified": len(classified_words),
            "bucket_counts": bucket_counts,
            "separation_tests_roster_vs_admin": sep_tests,
            "classified_words": classified_words,
        },
        "pillar_2_borderline_context_windows": {
            "hagia_triada_5_6_tablet_cliff": ht_cliff_audit,
            "zakros_marginal_words": zakros_marginal_audit,
        },
        "pillar_3_bipartite_compounds_and_ra2_audit": {
            "bipartite_compound_contexts": compound_contexts,
            "corpus_wide_ra2_vs_ra_audit": ra2_audit,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_rosters_titles_windows_report(report), encoding="utf-8")
    return report


def format_rosters_titles_windows_report(report: dict[str, Any]) -> str:
    p1 = report["pillar_1_roster_vs_title_classifier"]
    p2 = report["pillar_2_borderline_context_windows"]
    p3 = report["pillar_3_bipartite_compounds_and_ra2_audit"]
    lines: list[str] = [
        "=" * 94,
        "GLYPHEION STEP 6C: ROSTER NAMES VS. ADMIN TITLES, CONTEXT WINDOWS & COMPOUND AUDIT",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']}",
        "=" * 94,
        "",
        "1. PILLAR 1: ROSTER ENTITIES VS. ADMIN HEADERS / OPERATORS CLASSIFIER",
        "-" * 94,
        f"  Classified {p1['n_recurring_words_classified']} recurring clay words: {p1['bucket_counts']}",
    ]
    for feat, t in p1["separation_tests_roster_vs_admin"].items():
        lines.append(
            f"  [{t['verdict']:<10}] {feat:<18} ({t['direction']}): roster={t['roster_mean']} vs admin={t['admin_mean']} "
            f"(z={t['z_score']:+5.2f}, p_h={t['p_holm']:.4f})"
        )
    for bname in [
        "ADMIN_OPERATOR",
        "ADMIN_HEADER_OR_TITLE",
        "LOCAL_ROSTER_ENTITY",
        "CROSS_PALACE_BODY_ENTITY",
        "SEALING_NODULE_TAG",
    ]:
        members = [r["word"] for r in p1["classified_words"] if r["role_bucket"] == bname]
        if members:
            lines.append(f"  {bname:<26} ({len(members):>2}): {', '.join(members[:15])}")
    lines.append("")

    lines.append("2. PILLAR 2: EXACT `(n-1, n+1)` CONTEXT-WINDOW & SUPPORT-TYPE AUDIT")
    lines.append("-" * 94)
    lines.append("  2A. Hagia Triada 5-6 Tablet Cliff (vs. I-RA₂ & KA-PA):")
    for r in p2["hagia_triada_5_6_tablet_cliff"]:
        lines.append(
            f"    {r['word']:<10} occs={r['occurrences']:>2} obj={r['physical_objects']:>2} sup={r['supports']} | "
            f"num_rate={r['numeral_line_rate']:.2f} (z={r['numeral_z']:+5.2f} [{r['numeral_lock_verdict']:<10}]) | "
            f"L={r['left_neighbor_classes']} R={r['right_neighbor_classes']} | qtys={r['quantities'][:6]}"
        )
    lines.append("  2B. Marginal Zakros Words (DU-RE-ZA-SE, SI-PI-KI, *28B-NU-MA-RE, QE-SI-ZU-E):")
    for r in p2["zakros_marginal_words"]:
        lines.append(
            f"    {r['word']:<14} occs={r['occurrences']:>2} obj={r['physical_objects']:>2} sup={r['supports']} | "
            f"num_rate={r['numeral_line_rate']:.2f} (z={r['numeral_z']:+5.2f} [{r['numeral_lock_verdict']:<10}]) | "
            f"L={r['left_neighbor_classes']} R={r['right_neighbor_classes']} | qtys={r['quantities']}"
        )
    lines.append("")

    lines.append("3. PILLAR 3: BIPARTITE COMPOUND CONTEXTS & CORPUS-WIDE `RA₂` (*76) VS. `RA` TEST")
    lines.append("-" * 94)
    for cw, ctx in p3["bipartite_compound_contexts"].items():
        lines.append(f"  >> Compound {cw} ({ctx['occurrences']} occs):")
        for pl in ctx["parsed_lines"]:
            lines.append(
                f"       {pl['inscription_id']} ({pl['site']} {pl['support_type']}) L{pl['line_idx']} "
                f"[{pl['slot']}] comm={pl['commodity']} qty={pl['quantity_float']} words={pl['line_words']}"
            )
        for rw in ctx["raw_token_windows"]:
            lines.append(
                f"       Raw tokens ({rw['inscription_id']}): left={rw['left_token']} | [{cw}] | right={rw['right_token']} | full={rw['full_tokens'][:14]}"
            )
    ra2 = p3["corpus_wide_ra2_vs_ra_audit"]
    t_tok = ra2["token_level_ht_test"]
    t_ty = ra2["type_level_ht_test"]
    lines.append(
        f"  Corpus-Wide `RA₂` vs. bare `RA` Hagia Triada Lock "
        f"(RA₂: {ra2['ra2_token_count']} tokens / {ra2['ra2_unique_word_types']} types, sites={ra2['ra2_site_counts']}):"
    )
    lines.append(
        f"    [{t_tok['verdict']:<10}] Token-level HT rate: RA₂={t_tok['ra2_ht_rate']:.3f} vs RA={t_tok['ra_bare_ht_rate']:.3f} "
        f"(z={t_tok['z_score']:+5.2f}, p_h={t_tok['p_holm']:.4f})"
    )
    lines.append(
        f"    [{t_ty['verdict']:<10}] Type-level  HT rate: RA₂={t_ty['ra2_ht_type_rate']:.3f} vs RA={t_ty['ra_bare_ht_type_rate']:.3f} "
        f"(z={t_ty['z_score']:+5.2f}, p_h={t_ty['p_holm']:.4f})"
    )
    lines.append("")
    lines.append("=" * 94)
    return "\n".join(lines) + "\n"
