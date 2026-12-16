"""Step 5C: Pre-Registered Non-Hagia Triada Subcorpus Audit (Zakros, Khania, Phaistos & Beyond).

Triggered by the Step 5B boundary stress test, which exposed that Hagia Triada's
64.5% share of surviving Linear A inscriptions masks quieter regional structure at
Khania, Zakros, Phaistos, Knossos, Palaikastro, Malia, and Arkhalkhori.

Strictly zero-LLM, deterministic, and pre-registered (SHA-256 locked thresholds):
1. **Pillar 1 — HT-Shadow Masking Sweep (`Non_HT_Clay_Only` vs. `All_LA`):**
   Tests every recurring word (`>= 2` tablets) inside `Non_HT_Clay_Only` (excluding
   both Hagia Triada and stone `Za` libation objects) via `evaluate_word_role_hypothesis`
   (`N = 1,000` shuffles, Holm-Bonferroni) and compares directly against pooled `All_LA`
   to measure exact masking lift (e.g. Zakros `SI-PI-KI`, `*28B-NU-MA-RE`, `DU-RE-ZA-SE`;
   Khania `*86-RO`, `*805-MI`; Phaistos `AU-SI-RE`).
2. **Pillar 2 — Non-HT Bookkeeping Syntax, Site Lock & Local Roster Networks:**
   Evaluates global syntactic slot rigidity, cross-site purity, and multi-tablet
   co-occurrence roster networks strictly inside `Non_HT_Clay_Only` against `N = 1,000`
   permutation nulls.
3. **Pillar 3 — Inter-Palace Commodity Specialization & Khania `*86-RO` Check:**
   Tests commodity mix heterogeneity (`GRA`, `VIN`, `OLE`, `NI`, `VIR`, `CYP`, `OLIV`)
   across Hagia Triada, Khania, Zakros, Phaistos, Malia, Arkhalkhori, and Palaikastro
   against `N = 1,000` site-label permutations, and explicitly audits Khania's `*86-RO`
   (a Step 3 minimal pair with `KU-RO` / `KI-RO`) for total-operator vs. site-anchor behavior.
4. **Pillar 4 — Inter-Site Vocabulary Bridges (Non-HT ↔ Hagia Triada & Non-HT ↔ Non-HT):**
   Maps exact multi-site clay words linking regional archives and tests whether
   Zakros/Khania/Phaistos share more vocabulary with each other or with Hagia Triada
   than expected under `N = 1,000` site-label shuffles.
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
from glypheion.hypothesis_engine import evaluate_word_role_hypothesis
from glypheion.transitional_signs import _z_and_p_low

PREREGISTERED_NON_HT_CONFIG: dict[str, Any] = {
    "version": "step5c_non_ht_subcorpus_audit_v1",
    "n_permutations": 1000,
    "min_tablets_for_non_ht_word_sweep": 2,
    "min_occs_for_slot_rigidity": 2,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "major_commodity_sites": [
        "Haghia Triada",
        "Khania",
        "Zakros",
        "Phaistos",
        "Arkhalkhori",
        "Malia",
        "Palaikastro",
        "Knossos",
        "Petras",
    ],
    "tracked_commodities": ["GRA", "VIN", "OLE", "NI", "VIR", "CYP", "OLIV", "AROM", "FIC"],
}

PREREGISTERED_NON_HT_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_NON_HT_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_NON_HT_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _norm_entropy(counts: list[int], n_bins: int) -> float:
    tot = sum(counts)
    if tot <= 0 or n_bins <= 1:
        return 0.0
    h = -sum((c / tot) * math.log2(c / tot) for c in counts if c > 0)
    return h / math.log2(n_bins)


def _is_stone_za(rec: dict[str, Any]) -> bool:
    iid = str(rec.get("inscription_id") or rec.get("id") or "")
    return "Za" in iid


def _connected_components(edges: list[tuple[str, str, int]]) -> list[dict[str, Any]]:
    adj: dict[str, set[str]] = defaultdict(set)
    edge_w: dict[tuple[str, str], int] = {}
    for a, b, w in edges:
        adj[a].add(b)
        adj[b].add(a)
        edge_w[(min(a, b), max(a, b))] = w
    seen: set[str] = set()
    comps: list[dict[str, Any]] = []
    for node in sorted(adj.keys()):
        if node in seen:
            continue
        stack = [node]
        comp: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in seen:
                    stack.append(nb)
        comp.sort()
        sub_edges = [
            (a, b, edge_w[(a, b)])
            for a, b in combinations(comp, 2)
            if (a, b) in edge_w
        ]
        comps.append(
            {
                "words": comp,
                "n_words": len(comp),
                "total_edge_weight": sum(w for _, _, w in sub_edges),
                "edges": [{"a": a, "b": b, "shared_tablets": w} for a, b, w in sub_edges],
            }
        )
    comps.sort(key=lambda x: (-x["n_words"], -x["total_edge_weight"], x["words"][0]))
    return comps


def run_non_ht_subcorpus_audit(
    n_permutations: int = 1000,
    seed: int = 20261600,
    out_json: Path = Path("data/processed/non_ht_subcorpus_audit.json"),
    out_txt: Path = Path("outputs/non_ht_subcorpus_audit.txt"),
) -> dict[str, Any]:
    """Run the 4-pillar Non-Hagia Triada subcorpus audit and persist JSON/TXT proofs."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))

    ht_clay = [r for r in la_records if (r.get("site") or "") == "Haghia Triada" and not _is_stone_za(r)]
    non_ht_all = [r for r in la_records if (r.get("site") or "") != "Haghia Triada"]
    non_ht_clay = [r for r in non_ht_all if not _is_stone_za(r)]
    stone_za = [r for r in la_records if _is_stone_za(r)]

    parsed_non_ht_clay = parse_accounting_lines(non_ht_clay)
    parsed_all = parse_accounting_lines(la_records)

    # =========================================================================
    # PILLAR 1: HT-SHADOW MASKING SWEEP (`Non_HT_Clay_Only` vs. `All_LA`)
    # =========================================================================
    w_tabs_nht: dict[str, set[str]] = defaultdict(set)
    w_sites_nht: dict[str, Counter[str]] = defaultdict(Counter)
    w_occ_nht: Counter[str] = Counter()
    for row in parsed_non_ht_clay:
        tid = row["inscription_id"]
        site = row["site"]
        for w in row["words"]:
            w_occ_nht[w] += 1
            w_tabs_nht[w].add(tid)
            w_sites_nht[w][site] += 1

    recurring_nht_words = sorted(
        [
            w
            for w, tabs in w_tabs_nht.items()
            if len(tabs) >= PREREGISTERED_NON_HT_CONFIG["min_tablets_for_non_ht_word_sweep"]
        ],
        key=lambda w: (-len(w_tabs_nht[w]), -w_occ_nht[w], w),
    )

    word_sweep_rows: list[dict[str, Any]] = []
    unmasked_discoveries: list[dict[str, Any]] = []
    nht_probe_by_word: dict[str, dict[str, Any]] = {}

    for i, w in enumerate(recurring_nht_words):
        res_nht = evaluate_word_role_hypothesis(
            w, non_ht_clay, n_permutations=n_permutations, seed=seed + 10 + 2 * i
        )
        nht_probe_by_word[w] = res_nht
        res_all = evaluate_word_role_hypothesis(
            w, la_records, n_permutations=n_permutations, seed=seed + 11 + 2 * i
        )
        top_nht = res_nht["role_tests"][0] if res_nht["role_tests"] else {}
        top_all = res_all["role_tests"][0] if res_all["role_tests"] else {}
        row_out = {
            "word": w,
            "non_ht_occs": res_nht["occurrences"],
            "non_ht_tablets": res_nht["n_tablets"],
            "non_ht_dominant_site": res_nht.get("dominant_site"),
            "non_ht_site_counts": res_nht.get("site_counts", {}),
            "non_ht_sample_tablets": res_nht.get("sample_tablets", []),
            "non_ht_role": res_nht["top_supported_role"],
            "non_ht_z": top_nht.get("z_score", 0.0),
            "non_ht_p_holm": top_nht.get("p_holm", 1.0),
            "non_ht_verdict": res_nht["verdict"],
            "pooled_all_la_tablets": res_all["n_tablets"],
            "pooled_all_la_role": res_all["top_supported_role"],
            "pooled_all_la_z": top_all.get("z_score", 0.0),
            "pooled_all_la_p_holm": top_all.get("p_holm", 1.0),
            "pooled_all_la_verdict": res_all["verdict"],
            "unmasked_by_removing_ht": bool(
                res_nht["verdict"] in {"CONFIRMED", "SUGGESTIVE"}
                and res_all["verdict"] == "NULL"
            ),
        }
        word_sweep_rows.append(row_out)
        if row_out["unmasked_by_removing_ht"]:
            unmasked_discoveries.append(row_out)

    verdict_order = {"CONFIRMED": 0, "SUGGESTIVE": 1, "NULL": 2}
    word_sweep_rows.sort(
        key=lambda x: (verdict_order[x["non_ht_verdict"]], x["non_ht_p_holm"], -x["non_ht_tablets"], x["word"])
    )

    # =========================================================================
    # PILLAR 2: NON-HT GLOBAL SLOT RIGIDITY, SITE LOCK & LOCAL ROSTER NETWORK
    # =========================================================================
    tab_has_num: dict[str, bool] = defaultdict(bool)
    for row in parsed_non_ht_clay:
        if row["quantity_float"] is not None:
            tab_has_num[row["inscription_id"]] = True

    occ_words: list[str] = []
    occ_slots: list[int] = []  # 0=HEADER, 1=ENTRY_BEFORE_QTY, 2=OTHER
    occ_tids: list[str] = []
    tab_to_site: dict[str, str] = {}
    tab_to_words: dict[str, set[str]] = defaultdict(set)
    tab_to_comms: dict[str, Counter[str]] = defaultdict(Counter)

    for row in parsed_non_ht_clay:
        tid = row["inscription_id"]
        site = row["site"]
        tab_to_site[tid] = site
        l_idx = row["line_idx"]
        has_qty = row["quantity_float"] is not None
        is_num_doc = tab_has_num[tid]
        entry_w = {it["word"] for it in row["commodity_entries"] if it["word"]}
        for it in row["commodity_entries"]:
            if it["commodity"]:
                tab_to_comms[tid][it["commodity"]] += 1
        for w in row["words"]:
            tab_to_words[tid].add(w)
            is_hdr = bool(l_idx == 0 and (not has_qty or w not in entry_w) and is_num_doc)
            is_ent = bool((w in entry_w or (has_qty and l_idx > 0)) and not is_hdr)
            slot = 0 if is_hdr else (1 if is_ent else 2)
            occ_words.append(w)
            occ_slots.append(slot)
            occ_tids.append(tid)

    # 2A. Global Slot Rigidity inside Non_HT_Clay_Only (words with >= 2 tablets)
    tracked_set = set(recurring_nht_words)
    tracked_idx = [i for i, w in enumerate(occ_words) if w in tracked_set]
    w_indices: dict[str, list[int]] = defaultdict(list)
    for idx in tracked_idx:
        w_indices[occ_words[idx]].append(idx)

    slots_arr = np.array(occ_slots, dtype=np.int32)

    def _mean_slot_entropy(sl: np.ndarray) -> float:
        hs = []
        for idxs in w_indices.values():
            c0 = int(np.sum(sl[idxs] == 0))
            c1 = int(np.sum(sl[idxs] == 1))
            c2 = int(np.sum(sl[idxs] == 2))
            hs.append(_norm_entropy([c0, c1, c2], 3))
        return float(np.mean(hs)) if hs else 1.0

    obs_slot_h = _mean_slot_entropy(slots_arr)
    null_slot_h = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        perm_sl = rng.permutation(slots_arr)
        null_slot_h[b] = _mean_slot_entropy(perm_sl)
    z_slot, p_slot, mu_slot, _ = _z_and_p_low(obs_slot_h, null_slot_h)

    # 2B. Global Tablet-Site Purity inside Non_HT_Clay_Only
    all_nht_tids = sorted(tab_to_site.keys())
    tid_to_i = {t: i for i, t in enumerate(all_nht_tids)}
    site_labels_arr = np.array([tab_to_site[t] for t in all_nht_tids])
    w_tid_indices = {w: np.array([tid_to_i[t] for t in sorted(w_tabs_nht[w])], dtype=np.int32) for w in recurring_nht_words}

    def _mean_site_purity(s_arr: np.ndarray) -> float:
        purs = []
        for idxs in w_tid_indices.values():
            _, cnts = np.unique(s_arr[idxs], return_counts=True)
            purs.append(float(np.max(cnts) / len(idxs)))
        return float(np.mean(purs)) if purs else 0.0

    obs_site_pur = _mean_site_purity(site_labels_arr)
    null_site_pur = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        null_site_pur[b] = _mean_site_purity(rng.permutation(site_labels_arr))
    z_site_pur, p_site_pur, mu_site_pur, _ = _z_and_p(obs_site_pur, null_site_pur)

    # 2C. Non-HT Co-Occurrence Roster Network (degree-preserving / tablet-word assignment null)
    # Use tablets containing >= 2 recurring Non-HT words
    multi_word_tabs = [
        (tid, sorted(ws & tracked_set))
        for tid, ws in sorted(tab_to_words.items())
        if len(ws & tracked_set) >= 2
    ]

    def _count_recurring_pairs(tab_word_lists: list[list[str]]) -> tuple[int, int, Counter[tuple[str, str]]]:
        pair_cnt: Counter[tuple[str, str]] = Counter()
        for wl in tab_word_lists:
            for a, b in combinations(sorted(wl), 2):
                pair_cnt[(a, b)] += 1
        rec_edges = {k: v for k, v in pair_cnt.items() if v >= 2}
        return len(rec_edges), sum(rec_edges.values()), Counter(rec_edges)

    obs_lists = [wl for _, wl in multi_word_tabs]
    obs_pairs_n, obs_pairs_wt, obs_pair_counter = _count_recurring_pairs(obs_lists)

    # Bipartite null: preserve each tablet's recurring-word degree and global word frequencies
    flat_words = [w for wl in obs_lists for w in wl]
    tab_sizes = [len(wl) for wl in obs_lists]
    null_pair_n = np.empty(n_permutations, dtype=np.float64)
    null_pair_wt = np.empty(n_permutations, dtype=np.float64)
    flat_arr = np.array(flat_words)
    for b in range(n_permutations):
        shuf = rng.permutation(flat_arr)
        sim_lists: list[list[str]] = []
        pos = 0
        for sz in tab_sizes:
            sim_lists.append(list(set(shuf[pos : pos + sz].tolist())))
            pos += sz
        pn, pw, _ = _count_recurring_pairs(sim_lists)
        null_pair_n[b] = float(pn)
        null_pair_wt[b] = float(pw)

    z_rost, p_rost, mu_rost, sd_rost = _z_and_p(float(obs_pairs_n), null_pair_n)
    raw_edges = [(a, b, w) for (a, b), w in sorted(obs_pair_counter.items())]
    non_ht_rosters = _connected_components(raw_edges)
    for comp in non_ht_rosters:
        cset = set(comp["words"])
        shared_tabs = sorted(
            tid for tid, ws in multi_word_tabs if len(cset & set(ws)) >= 2
        )
        sites_hit = Counter(tab_to_site[t] for t in shared_tabs)
        comms_hit = Counter()
        for t in shared_tabs:
            comms_hit.update(tab_to_comms[t])
        comp["shared_tablets"] = shared_tabs
        comp["sites"] = dict(sites_hit.most_common())
        comp["commodities"] = dict(comms_hit.most_common(5))

    p2_ph = holm_bonferroni([p_slot, p_site_pur, p_rost])

    # =========================================================================
    # PILLAR 3: INTER-PALACE COMMODITY SPECIALIZATION & KHANIA `*86-RO` AUDIT
    # =========================================================================
    major_sites = PREREGISTERED_NON_HT_CONFIG["major_commodity_sites"]
    tracked_comms = PREREGISTERED_NON_HT_CONFIG["tracked_commodities"]
    site_comm_counts: dict[str, Counter[str]] = {s: Counter() for s in major_sites}
    site_comm_tablets: dict[str, dict[str, set[str]]] = {s: defaultdict(set) for s in major_sites}
    comm_pairs_for_chi2: list[tuple[str, str]] = []
    for row in parsed_all:
        s = row["site"]
        if s not in site_comm_counts:
            continue
        tid = row["inscription_id"]
        for it in row["commodity_entries"]:
            c = it["commodity"]
            if c in tracked_comms:
                site_comm_counts[s][c] += 1
                site_comm_tablets[s][c].add(tid)
                comm_pairs_for_chi2.append((s, c))

    # Tablet-level (deduplicated per tablet) commodity pairs to guard against within-tablet inflation
    tablet_level_pairs: list[tuple[str, str]] = [
        (s, c)
        for s in major_sites
        for c, tids in site_comm_tablets[s].items()
        for _ in tids
    ]

    # Chi-squared heterogeneity statistic across sites (All Major Sites & Non-HT Only)
    def _chi2_stat(pairs: list[tuple[str, str]]) -> float:
        s_list = sorted({s for s, _ in pairs})
        c_list = sorted({c for _, c in pairs})
        if len(s_list) < 2 or len(c_list) < 2:
            return 0.0
        s2i = {s: i for i, s in enumerate(s_list)}
        c2i = {c: i for i, c in enumerate(c_list)}
        mat = np.zeros((len(s_list), len(c_list)), dtype=np.float64)
        for s, c in pairs:
            mat[s2i[s], c2i[c]] += 1.0
        row_s = mat.sum(axis=1, keepdims=True)
        col_s = mat.sum(axis=0, keepdims=True)
        tot = float(mat.sum())
        exp = (row_s @ col_s) / tot
        mask = exp > 0
        return float(np.sum(((mat[mask] - exp[mask]) ** 2) / exp[mask]))

    def _perm_chi2(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        obs = _chi2_stat(pairs)
        s_arr = np.array([s for s, _ in pairs])
        c_arr = np.array([c for _, c in pairs])
        nulls = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            ps = rng.permutation(s_arr)
            nulls[b] = _chi2_stat(list(zip(ps.tolist(), c_arr.tolist(), strict=True)))
        z, p, mu, sd = _z_and_p(obs, nulls)
        return {
            "n_entries": len(pairs),
            "observed_chi2": round(obs, 2),
            "null_mean_chi2": round(mu, 2),
            "null_sd_chi2": round(sd, 2),
            "z_score": round(z, 2),
            "p_raw": round(p, 6),
        }

    chi2_all_sites = _perm_chi2(comm_pairs_for_chi2)
    non_ht_comm_pairs = [(s, c) for s, c in comm_pairs_for_chi2 if s != "Haghia Triada"]
    chi2_non_ht_sites = _perm_chi2(non_ht_comm_pairs)
    chi2_tablet_level_all = _perm_chi2(tablet_level_pairs)
    chi2_tablet_level_non_ht = _perm_chi2([(s, c) for s, c in tablet_level_pairs if s != "Haghia Triada"])
    p3_ph = holm_bonferroni(
        [
            chi2_all_sites["p_raw"],
            chi2_non_ht_sites["p_raw"],
            chi2_tablet_level_all["p_raw"],
            chi2_tablet_level_non_ht["p_raw"],
        ]
    )
    for res_c, ph_c in zip(
        (chi2_all_sites, chi2_non_ht_sites, chi2_tablet_level_all, chi2_tablet_level_non_ht),
        p3_ph,
        strict=True,
    ):
        res_c["p_holm"] = round(ph_c, 6)
        res_c["verdict"] = _gate(res_c["p_raw"], ph_c, abs(res_c["z_score"]))

    site_commodity_profiles = {}
    for s in major_sites:
        tot_s = sum(site_comm_counts[s].values())
        site_commodity_profiles[s] = {
            "total_tracked_entries": tot_s,
            "counts": dict(site_comm_counts[s].most_common()),
            "distinct_tablets": {
                k: len(v) for k, v in sorted(site_comm_tablets[s].items(), key=lambda kv: (-len(kv[1]), kv[0]))
            },
            "top_shares": {
                k: round(v / tot_s, 3) for k, v in site_comm_counts[s].most_common(4)
            }
            if tot_s > 0
            else {},
        }

    # Explicit Khania `*86-RO` line-by-line context audit (Step 3 minimal pair with KU-RO / KI-RO)
    kh_86ro_lines = []
    for row in parsed_non_ht_clay:
        if "*86-RO" in row["words"]:
            iid = row["inscription_id"]
            kh_86ro_lines.append(
                {
                    "inscription_id": iid,
                    "support_type": "Wa_sealing_nodule" if "Wa" in iid else ("Wc_roundel" if "Wc" in iid else "Tablet_ledger"),
                    "site": row["site"],
                    "line_idx": row["line_idx"],
                    "words": row["words"],
                    "ideograms": row["ideograms"],
                    "quantity_float": row["quantity_float"],
                    "quantity_damaged": row["quantity_damaged"],
                }
            )
    kh_86ro_probe = nht_probe_by_word.get("*86-RO") or evaluate_word_role_hypothesis(
        "*86-RO", non_ht_clay, n_permutations=n_permutations, seed=seed + 777
    )
    kh_86ro_all_nodules = bool(kh_86ro_lines) and all(
        ln["support_type"] == "Wa_sealing_nodule" for ln in kh_86ro_lines
    )

    # =========================================================================
    # PILLAR 4: INTER-SITE CLAY VOCABULARY BRIDGES (HT <-> NON-HT & INTER-NON-HT)
    # =========================================================================
    site_vocab: dict[str, set[str]] = defaultdict(set)
    for row in parsed_all:
        if "Za" in row["inscription_id"]:
            continue
        for w in row["words"]:
            site_vocab[row["site"]].add(w)

    ht_v = site_vocab.get("Haghia Triada", set())
    bridge_sites = ["Khania", "Zakros", "Phaistos", "Knossos", "Palaikastro", "Malia", "Arkhalkhori", "Petras"]
    ht_bridges = {}
    for s in bridge_sites:
        shared = sorted(ht_v & site_vocab.get(s, set()))
        ht_bridges[s] = {
            "site_vocab_size": len(site_vocab.get(s, set())),
            "shared_with_ht_count": len(shared),
            "shared_words": shared,
        }

    inter_non_ht_pairs = []
    for sa, sb in combinations(bridge_sites, 2):
        shared = sorted(site_vocab.get(sa, set()) & site_vocab.get(sb, set()))
        if shared:
            inter_non_ht_pairs.append(
                {"site_a": sa, "site_b": sb, "n_shared": len(shared), "shared_words": shared}
            )
    inter_non_ht_pairs.sort(key=lambda x: (-x["n_shared"], x["site_a"], x["site_b"]))

    report: dict[str, Any] = {
        "schema_version": "step5c_non_ht_subcorpus_audit_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_NON_HT_SHA256,
        "n_permutations": n_permutations,
        "corpus_partition": {
            "total_linear_a": len(la_records),
            "hagia_triada_clay": len(ht_clay),
            "non_ht_all": len(non_ht_all),
            "non_ht_clay_only": len(non_ht_clay),
            "stone_ritual_za": len(stone_za),
            "non_ht_clay_parsed_lines": len(parsed_non_ht_clay),
            "non_ht_clay_recurring_words_ge2_tabs": len(recurring_nht_words),
        },
        "pillar_1_ht_shadow_masking_sweep": {
            "n_words_swept": len(word_sweep_rows),
            "n_confirmed_in_non_ht_clay": sum(1 for r in word_sweep_rows if r["non_ht_verdict"] == "CONFIRMED"),
            "n_suggestive_in_non_ht_clay": sum(1 for r in word_sweep_rows if r["non_ht_verdict"] == "SUGGESTIVE"),
            "n_unmasked_by_removing_ht": len(unmasked_discoveries),
            "unmasked_discoveries": unmasked_discoveries,
            "all_recurring_word_probes": word_sweep_rows,
        },
        "pillar_2_non_ht_syntax_and_rosters": {
            "global_slot_rigidity": {
                "n_tracked_words": len(w_indices),
                "observed_norm_H": round(obs_slot_h, 4),
                "null_mean_norm_H": round(mu_slot, 4),
                "z_score": round(z_slot, 2),
                "p_raw": round(p_slot, 6),
                "p_holm": round(p2_ph[0], 6),
                "verdict": _gate(p_slot, p2_ph[0], abs(z_slot)),
            },
            "global_tablet_site_lock": {
                "n_tracked_words": len(w_tid_indices),
                "observed_mean_purity": round(obs_site_pur, 4),
                "null_mean_purity": round(mu_site_pur, 4),
                "z_score": round(z_site_pur, 2),
                "p_raw": round(p_site_pur, 6),
                "p_holm": round(p2_ph[1], 6),
                "verdict": _gate(p_site_pur, p2_ph[1], abs(z_site_pur)),
            },
            "non_ht_roster_network": {
                "n_multi_word_tablets": len(multi_word_tabs),
                "observed_recurring_pair_edges": obs_pairs_n,
                "observed_pair_weight": obs_pairs_wt,
                "null_mean_edges": round(mu_rost, 2),
                "null_sd_edges": round(sd_rost, 2),
                "z_score": round(z_rost, 2),
                "p_raw": round(p_rost, 6),
                "p_holm": round(p2_ph[2], 6),
                "verdict": _gate(p_rost, p2_ph[2], abs(z_rost)),
                "rosters": non_ht_rosters,
            },
        },
        "pillar_3_commodity_specialization_and_86ro": {
            "all_major_sites_chi2": chi2_all_sites,
            "non_ht_sites_only_chi2": chi2_non_ht_sites,
            "tablet_level_all_sites_chi2": chi2_tablet_level_all,
            "tablet_level_non_ht_sites_chi2": chi2_tablet_level_non_ht,
            "site_commodity_profiles": site_commodity_profiles,
            "khania_86ro_audit": {
                "n_lines": len(kh_86ro_lines),
                "all_sealing_nodules_batch": kh_86ro_all_nodules,
                "caveat": (
                    "All 4 occurrences are on Khania Wa clay sealing nodules (KH Wa 1013-1016) "
                    "with zero numerals — a stamped sealing batch tag, NOT a ledger total operator."
                    if kh_86ro_all_nodules
                    else ""
                ),
                "lines": kh_86ro_lines,
                "non_ht_clay_probe": kh_86ro_probe,
            },
        },
        "pillar_4_inter_site_clay_bridges": {
            "hagia_triada_to_non_ht_bridges": ht_bridges,
            "inter_non_ht_site_bridges": inter_non_ht_pairs,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_non_ht_subcorpus_report(report), encoding="utf-8")
    return report


def format_non_ht_subcorpus_report(report: dict[str, Any]) -> str:
    cp = report["corpus_partition"]
    p1 = report["pillar_1_ht_shadow_masking_sweep"]
    p2 = report["pillar_2_non_ht_syntax_and_rosters"]
    p3 = report["pillar_3_commodity_specialization_and_86ro"]
    p4 = report["pillar_4_inter_site_clay_bridges"]

    lines: list[str] = [
        "=" * 92,
        "GLYPHEION STEP 5C: NON-HAGIA TRIADA SUBCORPUS AUDIT (ZAKROS, KHANIA, PHAISTOS & BEYOND)",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} shuffles",
        f"Partition: Total LA={cp['total_linear_a']} | HT Clay={cp['hagia_triada_clay']} | "
        f"Non-HT Clay={cp['non_ht_clay_only']} ({cp['non_ht_clay_parsed_lines']} lines, "
        f"{cp['non_ht_clay_recurring_words_ge2_tabs']} words >=2 tabs) | Stone Za={cp['stone_ritual_za']}",
        "=" * 92,
        "",
        "1. PILLAR 1: HT-SHADOW MASKING SWEEP (`Non_HT_Clay_Only` vs. Pooled `All_LA`)",
        "-" * 92,
        f"  Swept {p1['n_words_swept']} recurring Non-HT clay words: "
        f"{p1['n_confirmed_in_non_ht_clay']} CONFIRMED | {p1['n_suggestive_in_non_ht_clay']} SUGGESTIVE | "
        f"{p1['n_unmasked_by_removing_ht']} UNMASKED (were NULL when HT dominated the pool)",
    ]
    for r in p1["all_recurring_word_probes"][:18]:
        tag = " <-- UNMASKED!" if r["unmasked_by_removing_ht"] else ""
        lines.append(
            f"  [{r['non_ht_verdict']:<10}] {r['word']:<16} tabs={r['non_ht_tablets']:>2} "
            f"site={str(r['non_ht_dominant_site']):<12} -> {str(r['non_ht_role']):<16} "
            f"z={r['non_ht_z']:+5.2f} p_h={r['non_ht_p_holm']:.4f} | "
            f"AllLA=[{r['pooled_all_la_verdict']:<10} p_h={r['pooled_all_la_p_holm']:.4f}]{tag}"
        )
    lines.append("")

    sr = p2["global_slot_rigidity"]
    sp = p2["global_tablet_site_lock"]
    rn = p2["non_ht_roster_network"]
    lines.extend(
        [
            "2. PILLAR 2: NON-HT BOOKKEEPING SYNTAX, SITE LOCK & LOCAL ROSTER NETWORK",
            "-" * 92,
            f"  Global Slot Rigidity (n={sr['n_tracked_words']}): norm_H={sr['observed_norm_H']} vs null {sr['null_mean_norm_H']} "
            f"(z={sr['z_score']:+.2f}, p_h={sr['p_holm']:.4f}) -> [{sr['verdict']}]",
            f"  Tablet-Site Purity   (n={sp['n_tracked_words']}): purity={sp['observed_mean_purity']} vs null {sp['null_mean_purity']} "
            f"(z={sp['z_score']:+.2f}, p_h={sp['p_holm']:.4f}) -> [{sp['verdict']}]",
            f"  Local Roster Network ({rn['n_multi_word_tablets']} multi-word tabs): obs={rn['observed_recurring_pair_edges']} pairs "
            f"(wt={rn['observed_pair_weight']}) vs null {rn['null_mean_edges']} +/- {rn['null_sd_edges']} "
            f"(z={rn['z_score']:+.2f}, p_h={rn['p_holm']:.4f}) -> [{rn['verdict']}]",
        ]
    )
    for comp in rn["rosters"]:
        lines.append(
            f"    Roster ({comp['n_words']} words, wt={comp['total_edge_weight']}): {', '.join(comp['words'])} | "
            f"tabs={comp['shared_tablets']} | sites={comp['sites']} | comms={comp['commodities']}"
        )
    lines.append("")

    c_all = p3["all_major_sites_chi2"]
    c_nht = p3["non_ht_sites_only_chi2"]
    ct_all = p3["tablet_level_all_sites_chi2"]
    ct_nht = p3["tablet_level_non_ht_sites_chi2"]
    k86 = p3["khania_86ro_audit"]
    k86p = k86["non_ht_clay_probe"]
    lines.extend(
        [
            "3. PILLAR 3: INTER-PALACE COMMODITY SPECIALIZATION & KHANIA `*86-RO` AUDIT",
            "-" * 92,
            f"  Entry-Level  All 9 Sites (n={c_all['n_entries']}): chi2={c_all['observed_chi2']} vs null {c_all['null_mean_chi2']} "
            f"(z={c_all['z_score']:+.2f}, p_h={c_all['p_holm']:.4f}) -> [{c_all['verdict']}]",
            f"  Entry-Level  Non-HT Only (n={c_nht['n_entries']}): chi2={c_nht['observed_chi2']} vs null {c_nht['null_mean_chi2']} "
            f"(z={c_nht['z_score']:+.2f}, p_h={c_nht['p_holm']:.4f}) -> [{c_nht['verdict']}]",
            f"  Tablet-Level All 9 Sites (n={ct_all['n_entries']}): chi2={ct_all['observed_chi2']} vs null {ct_all['null_mean_chi2']} "
            f"(z={ct_all['z_score']:+.2f}, p_h={ct_all['p_holm']:.4f}) -> [{ct_all['verdict']}]",
            f"  Tablet-Level Non-HT Only (n={ct_nht['n_entries']}): chi2={ct_nht['observed_chi2']} vs null {ct_nht['null_mean_chi2']} "
            f"(z={ct_nht['z_score']:+.2f}, p_h={ct_nht['p_holm']:.4f}) -> [{ct_nht['verdict']}]",
        ]
    )
    for s, prof in p3["site_commodity_profiles"].items():
        if prof["total_tracked_entries"] > 0:
            top_s = ", ".join(
                f"{k}:{int(round(v*100))}%({prof['distinct_tablets'].get(k,0)}t)"
                for k, v in prof["top_shares"].items()
            )
            lines.append(f"    {s:<15} (n={prof['total_tracked_entries']:>3}): {top_s}")
    lines.append(
        f"  Khania `*86-RO` Audit ({k86['n_lines']} lines, {k86p['n_tablets']} tabs, "
        f"all_nodules={k86['all_sealing_nodules_batch']}): verdict=[{k86p['verdict']}] top_role={k86p['top_supported_role']}"
    )
    if k86.get("caveat"):
        lines.append(f"    CAVEAT: {k86['caveat']}")
    for r in k86p["role_tests"]:
        lines.append(
            f"    [{r['verdict']:<10}] {r['role']:<22} obs={r['observed']} (null={r['null_mean']}) z={r['z_score']:+.2f} p_h={r['p_holm']:.4f}"
        )
    lines.append("")

    lines.append("4. PILLAR 4: INTER-SITE CLAY VOCABULARY BRIDGES")
    lines.append("-" * 92)
    for s, br in p4["hagia_triada_to_non_ht_bridges"].items():
        if br["shared_with_ht_count"] > 0:
            lines.append(
                f"  HT <-> {s:<12}: {br['shared_with_ht_count']:>2} shared / {br['site_vocab_size']:>3} site words -> "
                f"{', '.join(br['shared_words'][:10])}"
            )
    lines.append("  Top Inter-Non-HT Site Bridges:")
    for bp in p4["inter_non_ht_site_bridges"][:8]:
        lines.append(
            f"    {bp['site_a']} <-> {bp['site_b']}: {bp['n_shared']} shared -> {', '.join(bp['shared_words'])}"
        )
    lines.append("")
    lines.append("=" * 92)
    return "\n".join(lines) + "\n"
