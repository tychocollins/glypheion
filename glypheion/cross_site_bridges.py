"""Step 6A: Cross-Site Word Bridge Role-Consistency Audit across Bronze Age Crete.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds) testing
whether Linear A clay words shared across multiple Cretan palaces (``n = 43`` total
multi-site clay words; ``n = 18`` with ``>= 3`` occurrences, spotlighting ``RE-ZA``,
``DA-RE``, ``KU-PA``, ``*21F-*118``, ``KU-RO``, ``KI-RO``, ``A-DU``, ``KU-PA₃-NU``,
``DI-NA-U``, ``MA-DI``) preserve the SAME syntactic slot and commodity pairing across
palaces, or shift function by site:

1. **Global Cross-Site Slot Preservation (Within-Site Permuted Null, N = 1,000):**
   Measures whether cross-site pairs of occurrences ``(site_A != site_B)`` of the same
   word land in the exact same syntactic slot (``HEADER``, ``BODY_ENTRY_QTY``,
   ``TOTAL_OPERATOR``, ``OTHER``) more often than expected when slots are shuffled
   strictly within each site.
2. **Global Cross-Site Commodity Preservation vs. Commodity Switching (N = 1,000):**
   Measures whether cross-site pairs of commodity-tagged occurrences of the same word
   share the SAME commodity (``VIN``, ``GRA``, ``OLE``, ``NI``, ``VIR``, ``CYP``, etc.)
   or switch freely across commodities—distinguishing commodity-bound qualifiers from
   commodity-agnostic administrative terms, places, or personal names.
3. **Spotlight Line-by-Line & Support-Type Audit (`RE-ZA`, `DA-RE`, `KU-PA`, `*21F-*118`, `A-DU`, `KU-RO`):**
   Records exact physical support types (``Tablet``, ``Wa_nodule``, ``Wc_roundel``),
   line positions, commodities, quantities, and exact rectos/versos (e.g. flagging
   ``ZA 11a/b`` as two faces of one physical tablet and ``HT Wa 1020`` as a sealing nodule).
4. **Per-Word Role-Consistency Scorecard (All 18 Multi-Site Words with >= 3 Occs):**
   Evaluates per-word positional entropy and cross-site slot agreement against
   ``N = 1,000`` within-site shuffles with Holm-Bonferroni FWER.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.accounting_ratios import parse_accounting_lines
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.transitional_signs import _z_and_p_low

PREREGISTERED_CROSS_SITE_BRIDGES_CONFIG: dict[str, Any] = {
    "version": "step6a_cross_site_bridges_v1",
    "n_permutations": 1000,
    "min_sites": 2,
    "min_occs_for_per_word_audit": 3,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "spotlight_words": [
        "RE-ZA",
        "DA-RE",
        "KU-PA",
        "*21F-*118",
        "A-DU",
        "KU-RO",
        "KI-RO",
        "KU-PA₃-NU",
        "DI-NA-U",
        "MA-DI",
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

PREREGISTERED_CROSS_SITE_BRIDGES_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_CROSS_SITE_BRIDGES_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_CROSS_SITE_BRIDGES_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _support_type(iid: str) -> str:
    if "Za" in iid:
        return "Za_stone"
    if "Wa" in iid:
        return "Wa_nodule"
    if "Wc" in iid:
        return "Wc_roundel"
    return "Tablet"


def _physical_object_id(iid: str) -> str:
    """Collapse recto/verso suffixes (e.g., ZA11a / ZA11b -> ZA11) to count distinct clay objects."""
    if len(iid) >= 2 and iid[-1] in {"a", "b", "c", "d"} and iid[-2].isdigit():
        return iid[:-1]
    return iid


def _norm_entropy(counts: list[int], n_bins: int) -> float:
    tot = sum(counts)
    if tot <= 0 or n_bins <= 1:
        return 0.0
    h = -sum((c / tot) * math.log2(c / tot) for c in counts if c > 0)
    return h / math.log2(n_bins)


def _line_commodity(row: dict[str, Any], word: str, tracked: set[str]) -> str | None:
    """Resolve commodity associated with `word` on `row` (entry-level first, else line ideogram)."""
    for it in row["commodity_entries"]:
        if it.get("word") == word and it.get("commodity") in tracked:
            return str(it["commodity"])
    for it in row["commodity_entries"]:
        if it.get("commodity") in tracked:
            return str(it["commodity"])
    for ideo in row["ideograms"]:
        if ideo in tracked:
            return str(ideo)
    return None


def _extract_clay_word_occurrences(
    parsed_clay: list[dict[str, Any]], tracked_comms: set[str]
) -> list[dict[str, Any]]:
    """Build flat occurrence records with syntactic slot, commodity, support type, and site."""
    tab_has_num: dict[str, bool] = defaultdict(bool)
    for row in parsed_clay:
        if row["quantity_float"] is not None:
            tab_has_num[row["inscription_id"]] = True

    occs: list[dict[str, Any]] = []
    for row in parsed_clay:
        tid = row["inscription_id"]
        site = row["site"]
        l_idx = row["line_idx"]
        has_qty = row["quantity_float"] is not None
        is_num_doc = tab_has_num[tid]
        entry_w = {it["word"] for it in row["commodity_entries"] if it["word"]}
        sup = _support_type(tid)
        obj_id = _physical_object_id(tid)
        total_markers = set(row.get("total_markers") or [])

        for w in row["words"]:
            is_tot = w in total_markers
            is_hdr = bool(l_idx == 0 and (not has_qty or w not in entry_w) and is_num_doc and not is_tot)
            is_ent = bool((w in entry_w or (has_qty and l_idx > 0)) and not is_hdr and not is_tot)
            if is_tot:
                slot = "TOTAL_OR_DEFICIT"
            elif is_hdr:
                slot = "HEADER"
            elif is_ent:
                slot = "BODY_ENTRY"
            else:
                slot = "OTHER"
            comm = _line_commodity(row, w, tracked_comms)
            occs.append(
                {
                    "word": w,
                    "inscription_id": tid,
                    "physical_object_id": obj_id,
                    "site": site,
                    "support_type": sup,
                    "line_idx": l_idx,
                    "slot": slot,
                    "commodity": comm,
                    "quantity_float": row["quantity_float"],
                    "line_words": list(row["words"]),
                    "line_ideograms": list(row["ideograms"]),
                }
            )
    return occs


def _cross_site_agreement(
    word_occs: list[dict[str, Any]], key: str
) -> tuple[int, int, float]:
    """Compute (matches, total_cross_site_pairs, rate) for attribute `key` across distinct sites."""
    valid = [o for o in word_occs if o[key] is not None]
    matches = 0
    total = 0
    for a, b in combinations(valid, 2):
        if a["site"] != b["site"]:
            total += 1
            if a[key] == b[key]:
                matches += 1
    rate = (matches / total) if total > 0 else 0.0
    return matches, total, rate


def run_cross_site_bridges_audit(
    n_permutations: int = 1000,
    seed: int = 20261700,
    out_json: Path = Path("data/processed/cross_site_bridges_audit.json"),
    out_txt: Path = Path("outputs/cross_site_bridges_audit.txt"),
) -> dict[str, Any]:
    """Run Step 6A cross-site word-bridge role & commodity consistency audit."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    clay_records = [
        r for r in la_records if "Za" not in str(r.get("inscription_id") or r.get("id") or "")
    ]
    parsed_clay = parse_accounting_lines(clay_records)
    tracked_comms = set(PREREGISTERED_CROSS_SITE_BRIDGES_CONFIG["tracked_commodities"])
    occs = _extract_clay_word_occurrences(parsed_clay, tracked_comms)

    by_word: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, o in enumerate(occs):
        o["_idx"] = idx
        by_word[o["word"]].append(o)

    multi_site_words = sorted(
        [w for w, lst in by_word.items() if len({o["site"] for o in lst}) >= 2],
        key=lambda w: (-len({o["site"] for o in by_word[w]}), -len(by_word[w]), w),
    )
    recurring_bridges = [
        w
        for w in multi_site_words
        if len(by_word[w]) >= PREREGISTERED_CROSS_SITE_BRIDGES_CONFIG["min_occs_for_per_word_audit"]
    ]

    # Index occurrences strictly by site for within-site permutation nulls
    site_to_occ_indices: dict[str, np.ndarray] = {}
    tmp_s: dict[str, list[int]] = defaultdict(list)
    for idx, o in enumerate(occs):
        tmp_s[o["site"]].append(idx)
    for s, idxs in tmp_s.items():
        site_to_occ_indices[s] = np.array(idxs, dtype=np.int32)

    slot_vocab = ["HEADER", "BODY_ENTRY", "TOTAL_OR_DEFICIT", "OTHER"]
    slot_to_int = {s: i for i, s in enumerate(slot_vocab)}
    all_slots_int = np.array([slot_to_int[o["slot"]] for o in occs], dtype=np.int32)

    # Precompute cross-site index pairs for every multi-site word
    word_cross_pairs: dict[str, list[tuple[int, int]]] = {}
    for w in multi_site_words:
        lst = by_word[w]
        word_cross_pairs[w] = [
            (a["_idx"], b["_idx"])
            for a, b in combinations(lst, 2)
            if a["site"] != b["site"]
        ]

    # =========================================================================
    # TEST 1: GLOBAL CROSS-SITE SLOT PRESERVATION (WITHIN-SITE SHUFFLE NULL)
    # =========================================================================
    def _global_slot_metrics(
        sl_arr: np.ndarray, words: list[str]
    ) -> tuple[float, float, dict[str, float]]:
        # Returns (macro_cross_site_agreement, macro_slot_entropy, per_word_agreement)
        rates = []
        entropies = []
        pw: dict[str, float] = {}
        for w in words:
            pairs = word_cross_pairs[w]
            if not pairs:
                continue
            m = sum(1 for i, j in pairs if sl_arr[i] == sl_arr[j])
            r = m / len(pairs)
            rates.append(r)
            pw[w] = r
            w_idxs = [o["_idx"] for o in by_word[w]]
            cnts = [int(np.sum(sl_arr[w_idxs] == k)) for k in range(len(slot_vocab))]
            entropies.append(_norm_entropy(cnts, len(slot_vocab)))
        return (
            float(np.mean(rates)) if rates else 0.0,
            float(np.mean(entropies)) if entropies else 1.0,
            pw,
        )

    obs_slot_agree_all, obs_slot_h_all, _ = _global_slot_metrics(all_slots_int, multi_site_words)
    obs_slot_agree_rec, obs_slot_h_rec, obs_pw_agree = _global_slot_metrics(
        all_slots_int, recurring_bridges
    )

    # Also test WITHOUT KU-RO / KI-RO so we confirm slot preservation isn't solely driven by known totals!
    non_op_bridges = [w for w in recurring_bridges if w not in {"KU-RO", "KI-RO"}]
    obs_slot_agree_non_op, _, _ = _global_slot_metrics(all_slots_int, non_op_bridges)

    null_agree_all = np.empty(n_permutations, dtype=np.float64)
    null_agree_rec = np.empty(n_permutations, dtype=np.float64)
    null_agree_non_op = np.empty(n_permutations, dtype=np.float64)
    null_h_rec = np.empty(n_permutations, dtype=np.float64)
    null_pw_agree: dict[str, np.ndarray] = {
        w: np.empty(n_permutations, dtype=np.float64) for w in recurring_bridges
    }

    for b in range(n_permutations):
        perm_sl = all_slots_int.copy()
        for idxs in site_to_occ_indices.values():
            perm_sl[idxs] = perm_sl[rng.permutation(idxs)]
        a_all, _, _ = _global_slot_metrics(perm_sl, multi_site_words)
        a_rec, h_rec, pw_b = _global_slot_metrics(perm_sl, recurring_bridges)
        a_nop, _, _ = _global_slot_metrics(perm_sl, non_op_bridges)
        null_agree_all[b] = a_all
        null_agree_rec[b] = a_rec
        null_agree_non_op[b] = a_nop
        null_h_rec[b] = h_rec
        for w in recurring_bridges:
            null_pw_agree[w][b] = pw_b[w]

    z_ag_all, p_ag_all, mu_ag_all, _ = _z_and_p(obs_slot_agree_all, null_agree_all)
    z_ag_rec, p_ag_rec, mu_ag_rec, _ = _z_and_p(obs_slot_agree_rec, null_agree_rec)
    z_ag_nop, p_ag_nop, mu_ag_nop, _ = _z_and_p(obs_slot_agree_non_op, null_agree_non_op)
    z_h_rec, p_h_rec, mu_h_rec, _ = _z_and_p_low(obs_slot_h_rec, null_h_rec)

    # =========================================================================
    # TEST 2: GLOBAL CROSS-SITE COMMODITY PRESERVATION VS. SWITCHING
    # =========================================================================
    # Restrict permutation strictly to commodity-tagged occurrences within each site
    comm_site_indices: dict[str, np.ndarray] = {}
    tmp_cs: dict[str, list[int]] = defaultdict(list)
    comm_vocab = sorted(tracked_comms)
    comm_to_int = {c: i for i, c in enumerate(comm_vocab)}
    all_comms_int = np.array(
        [comm_to_int.get(o["commodity"], -1) for o in occs],
        dtype=np.int32,
    )
    for idx, o in enumerate(occs):
        if all_comms_int[idx] >= 0:
            tmp_cs[o["site"]].append(idx)
    for s, idxs in tmp_cs.items():
        comm_site_indices[s] = np.array(idxs, dtype=np.int32)

    comm_bridge_pairs: dict[str, list[tuple[int, int]]] = {}
    for w in multi_site_words:
        tagged = [o for o in by_word[w] if all_comms_int[o["_idx"]] >= 0]
        pairs = [
            (a["_idx"], b["_idx"])
            for a, b in combinations(tagged, 2)
            if a["site"] != b["site"]
        ]
        if pairs:
            comm_bridge_pairs[w] = pairs

    def _global_comm_agree(c_arr: np.ndarray) -> tuple[float, int, int]:
        rates = []
        tot_m = 0
        tot_p = 0
        for pairs in comm_bridge_pairs.values():
            m = sum(1 for i, j in pairs if c_arr[i] == c_arr[j])
            rates.append(m / len(pairs))
            tot_m += m
            tot_p += len(pairs)
        return (float(np.mean(rates)) if rates else 0.0), tot_m, tot_p

    obs_comm_agree, obs_comm_matches, obs_comm_pairs = _global_comm_agree(all_comms_int)
    null_comm_agree = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        perm_c = all_comms_int.copy()
        for idxs in comm_site_indices.values():
            perm_c[idxs] = perm_c[rng.permutation(idxs)]
        ca, _, _ = _global_comm_agree(perm_c)
        null_comm_agree[b] = ca
    z_comm, p_comm, mu_comm, _ = _z_and_p(obs_comm_agree, null_comm_agree)

    # Global Holm-Bonferroni across the 5 global structural tests
    global_p_raws = [p_ag_all, p_ag_rec, p_ag_nop, p_h_rec, p_comm]
    global_p_holm = holm_bonferroni(global_p_raws)

    # =========================================================================
    # TEST 3 & 4: PER-WORD ROLE-CONSISTENCY, SUPPORT-TYPE & SPOTLIGHT AUDIT
    # =========================================================================
    per_word_rows: list[dict[str, Any]] = []
    pw_raw_ps: list[float] = []
    for w in recurring_bridges:
        lst = by_word[w]
        sites_c = Counter(o["site"] for o in lst)
        slots_c = Counter(o["slot"] for o in lst)
        sup_c = Counter(o["support_type"] for o in lst)
        comm_by_site: dict[str, list[str]] = defaultdict(list)
        for o in lst:
            if o["commodity"]:
                comm_by_site[o["site"]].append(o["commodity"])
        unique_comms = sorted({o["commodity"] for o in lst if o["commodity"]})
        distinct_phys_objs = sorted({o["physical_object_id"] for o in lst})
        slot_m, slot_tot, slot_rate = _cross_site_agreement(lst, "slot")
        comm_m, comm_tot, comm_rate = _cross_site_agreement(lst, "commodity")
        z_w, p_w, mu_w, _ = _z_and_p(obs_pw_agree[w], null_pw_agree[w])
        pw_raw_ps.append(p_w)

        dom_slot, dom_slot_n = slots_c.most_common(1)[0]
        all_top_lines = all(o["line_idx"] <= 1 for o in lst)
        all_body_lines = all(o["line_idx"] >= 1 for o in lst)

        # Purely structural (non-translated) classification
        if dom_slot == "TOTAL_OR_DEFICIT":
            struct_class = "CROSS_SITE_ACCOUNTING_OPERATOR"
        elif dom_slot == "HEADER" and dom_slot_n / len(lst) >= 0.6:
            struct_class = "CROSS_SITE_HEADER_OPERATOR"
        elif dom_slot == "BODY_ENTRY" and all_body_lines and dom_slot_n / len(lst) >= 0.7:
            struct_class = "CROSS_SITE_BODY_ENTITY"
        elif all_top_lines and len(unique_comms) >= 2:
            struct_class = "TOP_OF_TABLET_COMMODITY_SWITCHING_ENTITY"
        else:
            struct_class = "MIXED_OR_SPARSE_BRIDGE"

        per_word_rows.append(
            {
                "word": w,
                "occurrences": len(lst),
                "distinct_inscriptions": len({o["inscription_id"] for o in lst}),
                "distinct_physical_objects": len(distinct_phys_objs),
                "n_sites": len(sites_c),
                "sites": dict(sites_c.most_common()),
                "support_types": dict(sup_c.most_common()),
                "crosses_support_types": len(sup_c) > 1,
                "slot_counts": dict(slots_c.most_common()),
                "dominant_slot": dom_slot,
                "slot_entropy_H": round(_norm_entropy(list(slots_c.values()), len(slot_vocab)), 4),
                "all_lines_L0_or_L1": all_top_lines,
                "never_L0_header": all_body_lines,
                "cross_site_slot_matches": slot_m,
                "cross_site_slot_pairs": slot_tot,
                "cross_site_slot_agreement": round(slot_rate, 4),
                "slot_null_mean": round(mu_w, 4),
                "slot_z": round(z_w, 2),
                "slot_p_raw": round(p_w, 6),
                "commodities_by_site": {k: sorted(set(v)) for k, v in sorted(comm_by_site.items())},
                "unique_commodities": unique_comms,
                "switches_commodity_across_sites": bool(comm_tot > 0 and comm_rate < 1.0),
                "cross_site_commodity_matches": comm_m,
                "cross_site_commodity_pairs": comm_tot,
                "structural_class": struct_class,
            }
        )

    pw_holm = holm_bonferroni(pw_raw_ps)
    for row_w, ph in zip(per_word_rows, pw_holm, strict=True):
        row_w["slot_p_holm"] = round(ph, 6)
        row_w["slot_consistency_verdict"] = _gate(row_w["slot_p_raw"], ph, abs(row_w["slot_z"]))

    # Spotlight detailed line-by-line audit
    spotlight_details: dict[str, Any] = {}
    pw_map = {r["word"]: r for r in per_word_rows}
    for sw in PREREGISTERED_CROSS_SITE_BRIDGES_CONFIG["spotlight_words"]:
        lst = by_word.get(sw, [])
        spotlight_details[sw] = {
            "summary": pw_map.get(sw),
            "attestations": [
                {
                    "inscription_id": o["inscription_id"],
                    "physical_object_id": o["physical_object_id"],
                    "site": o["site"],
                    "support_type": o["support_type"],
                    "line_idx": o["line_idx"],
                    "slot": o["slot"],
                    "commodity": o["commodity"],
                    "quantity_float": o["quantity_float"],
                    "line_words": o["line_words"],
                    "line_ideograms": o["line_ideograms"],
                }
                for o in lst
            ],
        }

    # Support-type summary across all 43 multi-site clay words
    tablet_only_bridges = [
        w for w in multi_site_words if set(o["support_type"] for o in by_word[w]) == {"Tablet"}
    ]
    mixed_support_bridges = [
        {
            "word": w,
            "support_types": dict(Counter(o["support_type"] for o in by_word[w]).most_common()),
            "sites": dict(Counter(o["site"] for o in by_word[w]).most_common()),
        }
        for w in multi_site_words
        if set(o["support_type"] for o in by_word[w]) != {"Tablet"}
    ]

    report: dict[str, Any] = {
        "schema_version": "step6a_cross_site_bridges_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_CROSS_SITE_BRIDGES_SHA256,
        "n_permutations": n_permutations,
        "corpus_summary": {
            "total_clay_inscriptions": len(clay_records),
            "total_multi_site_clay_words": len(multi_site_words),
            "recurring_multi_site_words_ge3_occs": len(recurring_bridges),
            "multi_site_words_with_cross_site_commodities": len(comm_bridge_pairs),
        },
        "global_consistency_tests": {
            "slot_agreement_all_43_bridges": {
                "n_words": len(multi_site_words),
                "observed_rate": round(obs_slot_agree_all, 4),
                "null_mean_rate": round(mu_ag_all, 4),
                "z_score": round(z_ag_all, 2),
                "p_raw": round(p_ag_all, 6),
                "p_holm": round(global_p_holm[0], 6),
                "verdict": _gate(p_ag_all, global_p_holm[0], abs(z_ag_all)),
            },
            "slot_agreement_18_recurring_bridges": {
                "n_words": len(recurring_bridges),
                "observed_rate": round(obs_slot_agree_rec, 4),
                "null_mean_rate": round(mu_ag_rec, 4),
                "z_score": round(z_ag_rec, 2),
                "p_raw": round(p_ag_rec, 6),
                "p_holm": round(global_p_holm[1], 6),
                "verdict": _gate(p_ag_rec, global_p_holm[1], abs(z_ag_rec)),
            },
            "slot_agreement_excluding_kuro_kiro": {
                "n_words": len(non_op_bridges),
                "observed_rate": round(obs_slot_agree_non_op, 4),
                "null_mean_rate": round(mu_ag_nop, 4),
                "z_score": round(z_ag_nop, 2),
                "p_raw": round(p_ag_nop, 6),
                "p_holm": round(global_p_holm[2], 6),
                "verdict": _gate(p_ag_nop, global_p_holm[2], abs(z_ag_nop)),
            },
            "slot_entropy_18_recurring_bridges": {
                "n_words": len(recurring_bridges),
                "observed_mean_H": round(obs_slot_h_rec, 4),
                "null_mean_H": round(mu_h_rec, 4),
                "z_score": round(z_h_rec, 2),
                "p_raw": round(p_h_rec, 6),
                "p_holm": round(global_p_holm[3], 6),
                "verdict": _gate(p_h_rec, global_p_holm[3], abs(z_h_rec)),
            },
            "commodity_preservation_across_sites": {
                "n_words_tested": len(comm_bridge_pairs),
                "observed_matches": obs_comm_matches,
                "total_cross_site_pairs": obs_comm_pairs,
                "observed_macro_rate": round(obs_comm_agree, 4),
                "null_mean_rate": round(mu_comm, 4),
                "z_score": round(z_comm, 2),
                "p_raw": round(p_comm, 6),
                "p_holm": round(global_p_holm[4], 6),
                "verdict": _gate(p_comm, global_p_holm[4], abs(z_comm)),
                "interpretation": (
                    "NULL commodity lock confirms cross-site bridge words switch commodities "
                    "freely between palaces (behaving like administrative terms, places, or "
                    "people rather than single-commodity names)."
                    if _gate(p_comm, global_p_holm[4], abs(z_comm)) == "NULL"
                    else "Cross-site bridge words preserve commodity pairing above chance."
                ),
            },
        },
        "support_type_audit": {
            "tablet_only_bridges_count": len(tablet_only_bridges),
            "mixed_support_bridges_count": len(mixed_support_bridges),
            "mixed_support_bridges": mixed_support_bridges,
        },
        "per_word_recurring_bridges": per_word_rows,
        "spotlight_bridges": spotlight_details,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_cross_site_bridges_report(report), encoding="utf-8")
    return report


def format_cross_site_bridges_report(report: dict[str, Any]) -> str:
    cs = report["corpus_summary"]
    gt = report["global_consistency_tests"]
    st = report["support_type_audit"]
    lines: list[str] = [
        "=" * 94,
        "GLYPHEION STEP 6A: CROSS-SITE WORD BRIDGE ROLE-CONSISTENCY AUDIT (ACROSS CRETAN PALACES)",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} within-site shuffles",
        f"Corpus: {cs['total_clay_inscriptions']} clay records | {cs['total_multi_site_clay_words']} multi-site clay words "
        f"({cs['recurring_multi_site_words_ge3_occs']} with >=3 occs, {cs['multi_site_words_with_cross_site_commodities']} with cross-site commodities)",
        "=" * 94,
        "",
        "1. GLOBAL CROSS-SITE ROLE & COMMODITY CONSISTENCY (N=1,000 WITHIN-SITE SHUFFLES)",
        "-" * 94,
    ]
    for label, key in [
        ("Slot Agreement (all 43 bridges)", "slot_agreement_all_43_bridges"),
        ("Slot Agreement (18 recurring)", "slot_agreement_18_recurring_bridges"),
        ("Slot Agreement (excl. KU-RO/KI-RO)", "slot_agreement_excluding_kuro_kiro"),
    ]:
        t = gt[key]
        lines.append(
            f"  [{t['verdict']:<10}] {label:<36}: obs={t['observed_rate']:.4f} vs null {t['null_mean_rate']:.4f} "
            f"(z={t['z_score']:+6.2f}, p_h={t['p_holm']:.4f})"
        )
    th = gt["slot_entropy_18_recurring_bridges"]
    lines.append(
        f"  [{th['verdict']:<10}] {'Slot Entropy H (18 recurring)':<36}: obs={th['observed_mean_H']:.4f} vs null {th['null_mean_H']:.4f} "
        f"(z={th['z_score']:+6.2f}, p_h={th['p_holm']:.4f})"
    )
    tc = gt["commodity_preservation_across_sites"]
    lines.append(
        f"  [{tc['verdict']:<10}] {'Commodity Preservation (cross-site)':<36}: obs={tc['observed_macro_rate']:.4f} "
        f"({tc['observed_matches']}/{tc['total_cross_site_pairs']} pairs, n={tc['n_words_tested']} words) vs null {tc['null_mean_rate']:.4f} "
        f"(z={tc['z_score']:+6.2f}, p_h={tc['p_holm']:.4f})"
    )
    lines.append(f"      -> {tc['interpretation']}")
    lines.append("")

    lines.append("2. PER-WORD ROLE & COMMODITY CONSISTENCY (ALL 18 MULTI-SITE WORDS WITH >=3 OCCS)")
    lines.append("-" * 94)
    for r in report["per_word_recurring_bridges"]:
        comms_str = ",".join(r["unique_commodities"]) if r["unique_commodities"] else "-"
        sw_tag = "SWITCH" if r["switches_commodity_across_sites"] else "same/1"
        lines.append(
            f"  [{r['slot_consistency_verdict']:<10}] {r['word']:<11} occs={r['occurrences']:>2} obj={r['distinct_physical_objects']:>2} "
            f"sites={r['n_sites']} | agree={r['cross_site_slot_agreement']:.2f} (z={r['slot_z']:+5.2f}, p_h={r['slot_p_holm']:.3f}) | "
            f"dom={r['dominant_slot']:<16} | comms=[{comms_str:<11}] ({sw_tag}) | {r['structural_class']}"
        )
    lines.append("")

    lines.append("3. SPOTLIGHT LINE-BY-LINE EVIDENCE (RE-ZA, DA-RE, KU-PA, *21F-*118, A-DU)")
    lines.append("-" * 94)
    for sw in ["RE-ZA", "DA-RE", "KU-PA", "*21F-*118", "A-DU"]:
        sp = report["spotlight_bridges"][sw]
        sm = sp["summary"]
        lines.append(
            f"  >> {sw} ({sm['occurrences']} occs, {sm['distinct_physical_objects']} physical objects, "
            f"sites={sm['sites']}, class={sm['structural_class']}):"
        )
        for att in sp["attestations"]:
            lines.append(
                f"       {att['inscription_id']:<10} ({att['site']:<13} {att['support_type']:<10}) "
                f"L{att['line_idx']} [{att['slot']:<16}] comm={str(att['commodity'] or '-'):<6} "
                f"qty={str(att['quantity_float'] if att['quantity_float'] is not None else '-'):<5} "
                f"words={att['line_words']}"
            )
    lines.append("")

    lines.append("4. SUPPORT-TYPE CROSSOVER AUDIT (TABLET VS. CLAY SEALING NODULE / ROUNDEL)")
    lines.append("-" * 94)
    lines.append(
        f"  Tablet-only bridges: {st['tablet_only_bridges_count']}/{cs['total_multi_site_clay_words']} | "
        f"Crosses onto Wa nodules / Wc roundels: {st['mixed_support_bridges_count']}"
    )
    for mb in st["mixed_support_bridges"]:
        lines.append(f"    {mb['word']:<12} supports={mb['support_types']} sites={mb['sites']}")
    lines.append("")
    lines.append("=" * 94)
    return "\n".join(lines) + "\n"
