"""Step 7C: Hidden Accounting Graph — Clay Sealing (Wa/Wb/Wc) <-> Ledger Tablet Reconciliation.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds) mapping how
Minoan clay hanging nodules (``Wa``, n=886), clay sealings (``Wb``, n=12), and clay
roundels (``Wc``, n=150) connect to clay accounting tablets (``Tablet``, n=464):

1. **Pillar 1 — Regional Archival Sealing-Technology Split (`Wa` vs. `Wc` vs. `Tablet`):**
   Tests whether Minoan palaces used distinct sealing instruments (e.g. Hagia Triada's
   ``Wa`` nodule dominance vs. Khania's ``Wc`` roundel dominance) against ``N = 1,000``
   site-label shuffles.
2. **Pillar 2 — `Wa` Single-Sign Countermarks <-> Standalone Tablet Transaction Signs:**
   Tests rank correlation (Spearman ``rho``) and top-10 overlap between the 9 dominant
   ``Wa`` hanging-nodule countermarks (``*301, KU, KA, SI, RO, ZE, TE, I, TA``) and
   standalone single-sign tokens inside Hagia Triada accounting tablets (``N = 1,000``
   sign-label shuffles).
3. **Pillar 3 — `Wa`/`Wb`/`Wc` <-> `Tablet` Lexical & Ligature Bridge Audit:**
   Maps every multi-sign word and ligatured/commodity ideogram crossing between sealings
   and tablets, testing:
   (a) whether ``Wc`` roundels carry higher multi-sign / logogram density and tablet
       overlap than ``Wa`` nodules (``N = 1,000`` shuffles);
   (b) whether sealing-to-tablet bridge words disproportionately occupy ``L0`` header
       positions on tablets compared to non-sealing recurring tablet words (``N = 1,000``).
4. **Pillar 4 — Same-Site Bipartite Reconciliation Graph & Batch-Count Match Audit:**
   Constructs exact same-site edges ``(Sealing Object) <-> (Shared Term/Ligature) <-> (Tablet)``,
   and checks whether any same-site sealing batch count (``n`` identical sealings) matches
   an exact numeral on a same-site tablet carrying the same sign/word.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.accounting_ratios import parse_accounting_lines
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.metrology_audit import _chi2_stat, _parse_line_exact_fraction

PREREGISTERED_SEALING_GRAPH_CONFIG: dict[str, Any] = {
    "version": "step7c_sealing_accounting_graph_v1",
    "n_permutations": 1000,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "major_sealing_sites": ["Haghia Triada", "Khania", "Phaistos", "Knossos", "Zakros", "Gournia", "Malia"],
}

PREREGISTERED_SEALING_GRAPH_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_SEALING_GRAPH_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()

SUPPORT_RE = re.compile(r"(Wa|Wb|Wc|Wd|We|Za|Zb|Zc|Zd|Ze|Zf|Zg)")
SINGLE_SIGN_RE = re.compile(r"^(?:\*\d+[A-Za-z]?|[A-Z]{1,3}[₂₃₄234]?)$")
EXCLUDED_META_TOKENS = {"[DAMAGED]", "—", "double mina", "E"}


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_SEALING_GRAPH_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _support_code(iid: str) -> str:
    m = SUPPORT_RE.search(iid)
    return m.group(1) if m else "Tablet"


def _is_clean_word(tok: str) -> bool:
    if not tok or tok in EXCLUDED_META_TOKENS or "[" in tok or "+" in tok or "⁄" in tok or "/" in tok:
        return False
    if tok.isdigit() or "-VS" in tok:
        return False
    return "-" in tok


def _is_standalone_single_sign(tok: str) -> bool:
    if not tok or tok in EXCLUDED_META_TOKENS or "-" in tok or "+" in tok or "[" in tok:
        return False
    if tok.isdigit() or "⁄" in tok or "/" in tok:
        return False
    if tok in {"GRA", "VIN", "OLE", "NI", "CYP", "OLIV", "VIR", "CAP", "BOS", "OVIS", "FIC", "AROM", "VESSEL"}:
        return False
    return bool(SINGLE_SIGN_RE.match(tok))


def _is_commodity_or_ligature(tok: str) -> bool:
    if not tok or "[" in tok:
        return False
    if "+" in tok or "-VS" in tok:
        return True
    return tok in {"GRA", "VIN", "OLE", "NI", "CYP", "OLIV", "VIR", "CAP", "BOS", "OVIS", "FIC", "AROM", "VESSEL"}


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (midranks) with proper tie handling."""
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c) if not np.isnan(c) else 0.0


def run_sealing_accounting_graph_audit(
    n_permutations: int = 1000,
    seed: int = 20262300,
    out_json: Path = Path("data/processed/step7c_sealing_accounting_graph.json"),
    out_txt: Path = Path("outputs/step7c_sealing_accounting_graph.txt"),
) -> dict[str, Any]:
    """Run Step 7C Hidden Accounting Graph (Wa/Wb/Wc Sealings <-> Clay Tablets)."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))

    by_sup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in la_records:
        by_sup[_support_code(r["inscription_id"])].append(r)

    wa_recs = by_sup["Wa"]
    wb_recs = by_sup["Wb"]
    wc_recs = by_sup["Wc"]
    wd_recs = by_sup["Wd"]
    tab_recs = by_sup["Tablet"]
    sealing_recs = wa_recs + wb_recs + wc_recs + wd_recs

    # =========================================================================
    # PILLAR 1: REGIONAL ARCHIVAL SEALING-TECHNOLOGY SPLIT (Wa vs Wc vs Tablet)
    # =========================================================================
    major_sites = set(PREREGISTERED_SEALING_GRAPH_CONFIG["major_sealing_sites"])
    site_sup_pairs: list[tuple[str, str]] = []
    site_sup_table: dict[str, Counter[str]] = defaultdict(Counter)
    for sup_name in ("Wa", "Wc", "Wb", "Tablet"):
        for r in by_sup[sup_name]:
            s = str(r.get("site") or "UNKNOWN")
            if s in major_sites:
                site_sup_table[s][sup_name] += 1
                if sup_name in {"Wa", "Wc", "Tablet"}:
                    site_sup_pairs.append((s, sup_name))

    obs_chi2_sup = _chi2_stat(site_sup_pairs)
    s_arr = np.array([s for s, _ in site_sup_pairs])
    u_arr = np.array([u for _, u in site_sup_pairs])
    null_chi2_sup = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        ps = rng.permutation(s_arr)
        null_chi2_sup[b] = _chi2_stat(list(zip(ps.tolist(), u_arr.tolist(), strict=True)))
    z_sup, p_sup, mu_sup, _ = _z_and_p(obs_chi2_sup, null_chi2_sup)

    # Also Wa vs Wc directly (excluding tablets)
    wa_wc_pairs = [(s, u) for s, u in site_sup_pairs if u in {"Wa", "Wc"}]
    obs_chi2_wawc = _chi2_stat(wa_wc_pairs)
    ww_s = np.array([s for s, _ in wa_wc_pairs])
    ww_u = np.array([u for _, u in wa_wc_pairs])
    null_chi2_wawc = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        ps = rng.permutation(ww_s)
        null_chi2_wawc[b] = _chi2_stat(list(zip(ps.tolist(), ww_u.tolist(), strict=True)))
    z_wawc, p_wawc, mu_wawc, _ = _z_and_p(obs_chi2_wawc, null_chi2_wawc)

    # =========================================================================
    # PILLAR 2: `Wa` SINGLE-SIGN COUNTERMARKS <-> STANDALONE TABLET SIGNS
    # =========================================================================
    wa_single: Counter[str] = Counter()
    tab_single: Counter[str] = Counter()
    ht_wa_single: Counter[str] = Counter()
    ht_tab_single: Counter[str] = Counter()

    for r in wa_recs:
        is_ht = r.get("site") == "Haghia Triada"
        for ln in r.get("lines") or []:
            for t in ln:
                st = str(t).strip()
                if _is_standalone_single_sign(st):
                    wa_single[st] += 1
                    if is_ht:
                        ht_wa_single[st] += 1

    for r in tab_recs:
        is_ht = r.get("site") == "Haghia Triada"
        for ln in r.get("lines") or []:
            for t in ln:
                st = str(t).strip()
                if _is_standalone_single_sign(st):
                    tab_single[st] += 1
                    if is_ht:
                        ht_tab_single[st] += 1

    shared_single_vocab = sorted(set(ht_wa_single.keys()) | set(ht_tab_single.keys()))
    wa_vec = np.array([float(ht_wa_single[s]) for s in shared_single_vocab], dtype=np.float64)
    tab_vec = np.array([float(ht_tab_single[s]) for s in shared_single_vocab], dtype=np.float64)
    obs_rho_single = _spearman_rho(wa_vec, tab_vec)

    top10_wa = {s for s, _ in ht_wa_single.most_common(10)}
    top10_tab = {s for s, _ in ht_tab_single.most_common(10)}
    obs_top10_overlap = len(top10_wa & top10_tab)

    null_rho_single = np.empty(n_permutations, dtype=np.float64)
    null_top10_ov = np.empty(n_permutations, dtype=np.float64)
    n_sv = len(shared_single_vocab)
    top10_idx_tab = set(np.argsort(-tab_vec)[:10].tolist())
    for b in range(n_permutations):
        perm_wa = rng.permutation(wa_vec)
        null_rho_single[b] = _spearman_rho(perm_wa, tab_vec)
        top10_p = set(np.argsort(-perm_wa)[:10].tolist())
        null_top10_ov[b] = float(len(top10_p & top10_idx_tab))
    z_rho, p_rho, mu_rho, _ = _z_and_p(obs_rho_single, null_rho_single)
    z_t10, p_t10, mu_t10, _ = _z_and_p(float(obs_top10_overlap), null_top10_ov)

    top_wa_countermarks = [
        {
            "sign": s,
            "ht_wa_nodules": ht_wa_single[s],
            "ht_tablet_standalone": ht_tab_single[s],
            "in_ht_tablet_top10": s in top10_tab,
        }
        for s, _ in ht_wa_single.most_common(12)
    ]

    # =========================================================================
    # PILLAR 3: MULTI-SIGN WORD & LIGATURE BRIDGE (Wa/Wb/Wc <-> Tablet)
    # =========================================================================
    def _extract_doc_terms(recs: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
        words_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        ligs_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            iid = r["inscription_id"]
            site = str(r.get("site") or "UNKNOWN")
            sup = _support_code(iid)
            for l_idx, ln in enumerate(r.get("lines") or []):
                toks = [str(t).strip() for t in ln if str(t).strip()]
                q, hf, _ = _parse_line_exact_fraction(toks)
                rec_info = {
                    "inscription_id": iid,
                    "site": site,
                    "support": sup,
                    "line_idx": l_idx,
                    "qty": float(q) if q is not None else None,
                    "has_frac": hf,
                    "line_tokens": toks,
                }
                for tok in toks:
                    if _is_clean_word(tok):
                        words_map[tok].append(rec_info)
                    elif _is_commodity_or_ligature(tok):
                        ligs_map[tok].append(rec_info)
        return words_map, ligs_map

    wa_words, wa_ligs = _extract_doc_terms(wa_recs)
    wc_words, wc_ligs = _extract_doc_terms(wc_recs)
    seal_words, seal_ligs = _extract_doc_terms(sealing_recs)
    tab_words, tab_ligs = _extract_doc_terms(tab_recs)

    # 3A. Compare Wc vs Wa multi-sign/logogram richness (record-level proportion carrying >=1 word or ligature)
    wa_rich_flags = [
        1.0
        if any(_is_clean_word(str(t).strip()) or _is_commodity_or_ligature(str(t).strip()) for ln in (r.get("lines") or []) for t in ln)
        else 0.0
        for r in wa_recs
    ]
    wc_rich_flags = [
        1.0
        if any(_is_clean_word(str(t).strip()) or _is_commodity_or_ligature(str(t).strip()) for ln in (r.get("lines") or []) for t in ln)
        else 0.0
        for r in wc_recs
    ]
    obs_rich_gap = float(np.mean(wc_rich_flags) - np.mean(wa_rich_flags))
    comb_rich = np.array(wc_rich_flags + wa_rich_flags, dtype=np.float64)
    n_wc = len(wc_rich_flags)
    null_rich = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(comb_rich)
        null_rich[b] = float(np.mean(pv[:n_wc]) - np.mean(pv[n_wc:]))
    z_rich, p_rich, mu_rich, _ = _z_and_p(obs_rich_gap, null_rich)

    # 3B. Role enrichment on tablets for multi-sign words crossing onto Wa/Wb/Wc sealings!
    shared_multi_words = sorted(set(seal_words.keys()) & set(tab_words.keys()))
    shared_ligs = sorted(set(seal_ligs.keys()) & set(tab_ligs.keys()))

    parsed_tabs = parse_accounting_lines(tab_recs)
    tab_word_l0_rates: dict[str, list[float]] = defaultdict(list)
    for row in parsed_tabs:
        l_idx = row["line_idx"]
        for w in row["words"]:
            tab_word_l0_rates[w].append(1.0 if l_idx == 0 else 0.0)

    all_tab_words_list = sorted(tab_word_l0_rates.keys())
    word_mean_l0 = {w: float(np.mean(v)) for w, v in tab_word_l0_rates.items()}
    shared_in_parsed = [w for w in shared_multi_words if w in word_mean_l0]
    non_shared_in_parsed = [w for w in all_tab_words_list if w not in set(shared_in_parsed)]

    obs_bridge_l0 = float(np.mean([word_mean_l0[w] for w in shared_in_parsed])) if shared_in_parsed else 0.0
    obs_nonbridge_l0 = float(np.mean([word_mean_l0[w] for w in non_shared_in_parsed])) if non_shared_in_parsed else 0.0
    obs_l0_diff = obs_bridge_l0 - obs_nonbridge_l0

    all_l0_arr = np.array([word_mean_l0[w] for w in shared_in_parsed + non_shared_in_parsed], dtype=np.float64)
    n_sh = len(shared_in_parsed)
    null_l0 = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        pv = rng.permutation(all_l0_arr)
        null_l0[b] = float(np.mean(pv[:n_sh]) - np.mean(pv[n_sh:])) if n_sh > 0 else 0.0
    z_l0, p_l0, mu_l0, _ = _z_and_p(obs_l0_diff, null_l0)

    # =========================================================================
    # PILLAR 4: SAME-SITE BIPARTITE RECONCILIATION GRAPH & BATCH-COUNT MATCHES
    # =========================================================================
    same_site_word_bridges: list[dict[str, Any]] = []
    exact_batch_qty_matches: list[dict[str, Any]] = []

    for w in shared_multi_words:
        s_occ = seal_words[w]
        t_occ = tab_words[w]
        s_sites = Counter(o["site"] for o in s_occ)
        t_sites = Counter(o["site"] for o in t_occ)
        common_sites = sorted(set(s_sites.keys()) & set(t_sites.keys()))
        s_sups = Counter(o["support"] for o in s_occ)
        t_qtys = [o["qty"] for o in t_occ if o["qty"] is not None]
        l0_r = round(word_mean_l0.get(w, 0.0), 3)

        # Check exact batch-count match within any common site:
        # Does count(sealings with w at site S) == any exact numeral on a tablet with w at site S?
        batch_hits = []
        for cs in common_sites:
            n_seal_at_s = s_sites[cs]
            for to in t_occ:
                if to["site"] == cs and to["qty"] is not None and abs(to["qty"] - n_seal_at_s) <= 1e-9:
                    batch_hits.append(
                        {
                            "site": cs,
                            "sealing_batch_count": n_seal_at_s,
                            "tablet_id": to["inscription_id"],
                            "tablet_qty": to["qty"],
                            "tablet_line": to["line_tokens"],
                        }
                    )
        if batch_hits:
            exact_batch_qty_matches.extend([{"term": w, "kind": "word", **bh} for bh in batch_hits])

        same_site_word_bridges.append(
            {
                "word": w,
                "sealing_count": len(s_occ),
                "sealing_supports": dict(s_sups.most_common()),
                "sealing_sites": dict(s_sites.most_common()),
                "sealing_ids": [o["inscription_id"] for o in s_occ[:6]],
                "tablet_count": len(t_occ),
                "tablet_sites": dict(t_sites.most_common()),
                "tablet_ids": sorted({o["inscription_id"] for o in t_occ})[:6],
                "tablet_l0_rate": l0_r,
                "tablet_quantities": t_qtys[:6],
                "common_sites": common_sites,
                "same_site_reconciled": bool(common_sites),
                "exact_batch_qty_matches": batch_hits,
            }
        )
    same_site_word_bridges.sort(
        key=lambda x: (-int(x["same_site_reconciled"]), -(x["sealing_count"] + x["tablet_count"]), x["word"])
    )

    same_site_lig_bridges: list[dict[str, Any]] = []
    for lg in shared_ligs:
        s_occ = seal_ligs[lg]
        t_occ = tab_ligs[lg]
        s_sites = Counter(o["site"] for o in s_occ)
        t_sites = Counter(o["site"] for o in t_occ)
        common_sites = sorted(set(s_sites.keys()) & set(t_sites.keys()))
        s_sups = Counter(o["support"] for o in s_occ)
        same_site_lig_bridges.append(
            {
                "ligature_or_ideogram": lg,
                "sealing_count": len(s_occ),
                "sealing_supports": dict(s_sups.most_common()),
                "sealing_sites": dict(s_sites.most_common()),
                "tablet_count": len(t_occ),
                "tablet_sites": dict(t_sites.most_common()),
                "common_sites": common_sites,
                "same_site_reconciled": bool(common_sites),
            }
        )
    same_site_lig_bridges.sort(
        key=lambda x: (-int(x["same_site_reconciled"]), -(x["sealing_count"] + x["tablet_count"]), x["ligature_or_ideogram"])
    )

    # Check whether the 4 famous Wa sealing-nodule batches (I-RA₂, SI-KA, DA-KA, *86-RO) EVER appear on tablets
    famous_nodule_batches = {}
    for w in ("I-RA₂", "SI-KA", "DA-KA", "*86-RO"):
        famous_nodule_batches[w] = {
            "wa_nodule_count": len(wa_words.get(w, [])),
            "wc_roundel_count": len(wc_words.get(w, [])),
            "tablet_count": len(tab_words.get(w, [])),
            "completely_isolated_from_tablets": len(tab_words.get(w, [])) == 0,
        }

    # Global Holm-Bonferroni across the 6 main statistical tests
    global_ps = [p_sup, p_wawc, p_rho, p_t10, p_rich, p_l0]
    global_phs = holm_bonferroni(global_ps)

    report: dict[str, Any] = {
        "schema_version": "step7c_sealing_accounting_graph_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_SEALING_GRAPH_SHA256,
        "n_permutations": n_permutations,
        "corpus_support_counts": {k: len(v) for k, v in sorted(by_sup.items(), key=lambda kv: -len(kv[1]))},
        "pillar_1_regional_sealing_architecture": {
            "site_by_support_counts": {k: dict(v) for k, v in sorted(site_sup_table.items())},
            "all_3_supports_chi2": {
                "n_objects": len(site_sup_pairs),
                "observed_chi2": round(obs_chi2_sup, 2),
                "null_mean_chi2": round(mu_sup, 2),
                "z_score": round(z_sup, 2),
                "p_raw": round(p_sup, 6),
                "p_holm": round(global_phs[0], 6),
                "verdict": _gate(p_sup, global_phs[0], abs(z_sup)),
            },
            "wa_vs_wc_only_chi2": {
                "n_objects": len(wa_wc_pairs),
                "observed_chi2": round(obs_chi2_wawc, 2),
                "null_mean_chi2": round(mu_wawc, 2),
                "z_score": round(z_wawc, 2),
                "p_raw": round(p_wawc, 6),
                "p_holm": round(global_phs[1], 6),
                "verdict": _gate(p_wawc, global_phs[1], abs(z_wawc)),
            },
        },
        "pillar_2_wa_countermarks_vs_tablets": {
            "n_shared_single_sign_vocab_ht": n_sv,
            "spearman_rank_correlation": {
                "observed_rho": round(obs_rho_single, 4),
                "null_mean_rho": round(mu_rho, 4),
                "z_score": round(z_rho, 2),
                "p_raw": round(p_rho, 6),
                "p_holm": round(global_phs[2], 6),
                "verdict": _gate(p_rho, global_phs[2], abs(z_rho)),
            },
            "top10_countermark_overlap": {
                "observed_overlap": obs_top10_overlap,
                "shared_top10_signs": sorted(top10_wa & top10_tab),
                "null_mean_overlap": round(mu_t10, 2),
                "z_score": round(z_t10, 2),
                "p_raw": round(p_t10, 6),
                "p_holm": round(global_phs[3], 6),
                "verdict": _gate(p_t10, global_phs[3], abs(z_t10)),
            },
            "top_ht_wa_countermarks": top_wa_countermarks,
        },
        "pillar_3_sealing_to_tablet_bridges": {
            "wc_vs_wa_lexical_logogram_richness": {
                "wc_rich_rate": round(float(np.mean(wc_rich_flags)), 4),
                "wa_rich_rate": round(float(np.mean(wa_rich_flags)), 4),
                "observed_gap": round(obs_rich_gap, 4),
                "null_mean_gap": round(mu_rich, 4),
                "z_score": round(z_rich, 2),
                "p_raw": round(p_rich, 6),
                "p_holm": round(global_phs[4], 6),
                "verdict": _gate(p_rich, global_phs[4], abs(z_rich)),
            },
            "bridge_word_tablet_l0_header_enrichment": {
                "n_bridge_words": len(shared_in_parsed),
                "bridge_mean_l0_rate": round(obs_bridge_l0, 4),
                "non_bridge_mean_l0_rate": round(obs_nonbridge_l0, 4),
                "observed_diff": round(obs_l0_diff, 4),
                "null_mean_diff": round(mu_l0, 4),
                "z_score": round(z_l0, 2),
                "p_raw": round(p_l0, 6),
                "p_holm": round(global_phs[5], 6),
                "verdict": _gate(p_l0, global_phs[5], abs(z_l0)),
            },
            "n_shared_multi_sign_words": len(shared_multi_words),
            "n_same_site_word_bridges": sum(1 for x in same_site_word_bridges if x["same_site_reconciled"]),
            "n_shared_ligatures_and_ideograms": len(shared_ligs),
            "n_same_site_ligature_bridges": sum(1 for x in same_site_lig_bridges if x["same_site_reconciled"]),
        },
        "pillar_4_bipartite_reconciliation_graph": {
            "famous_nodule_batch_isolation_check": famous_nodule_batches,
            "exact_batch_count_matches": exact_batch_qty_matches,
            "word_bridges": same_site_word_bridges,
            "ligature_bridges": same_site_lig_bridges,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_sealing_graph_report(report), encoding="utf-8")
    return report


def format_sealing_graph_report(report: dict[str, Any]) -> str:
    p1 = report["pillar_1_regional_sealing_architecture"]
    p2 = report["pillar_2_wa_countermarks_vs_tablets"]
    p3 = report["pillar_3_sealing_to_tablet_bridges"]
    p4 = report["pillar_4_bipartite_reconciliation_graph"]

    lines: list[str] = [
        "=" * 94,
        "GLYPHEION STEP 7C: HIDDEN ACCOUNTING GRAPH (Wa/Wb/Wc SEALINGS <-> CLAY TABLETS)",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} shuffles",
        f"Support counts: {report['corpus_support_counts']}",
        "=" * 94,
        "",
        "1. PILLAR 1: REGIONAL ARCHIVAL SEALING-TECHNOLOGY SPLIT",
        "-" * 94,
    ]
    c3 = p1["all_3_supports_chi2"]
    cw = p1["wa_vs_wc_only_chi2"]
    lines.append(
        f"  [{c3['verdict']:<10}] Site x Support (Wa/Wc/Tablet, n={c3['n_objects']}): chi2={c3['observed_chi2']} vs null {c3['null_mean_chi2']} "
        f"(z={c3['z_score']:+.2f}, p_h={c3['p_holm']:.4f})"
    )
    lines.append(
        f"  [{cw['verdict']:<10}] Site x Sealing Type (Wa vs Wc, n={cw['n_objects']}): chi2={cw['observed_chi2']} vs null {cw['null_mean_chi2']} "
        f"(z={cw['z_score']:+.2f}, p_h={cw['p_holm']:.4f})"
    )
    for s, cnts in p1["site_by_support_counts"].items():
        lines.append(f"    {s:<15}: {cnts}")
    lines.append("")

    rho = p2["spearman_rank_correlation"]
    t10 = p2["top10_countermark_overlap"]
    lines.extend(
        [
            "2. PILLAR 2: `Wa` SINGLE-SIGN COUNTERMARKS <-> STANDALONE HAGIA TRIADA TABLET SIGNS",
            "-" * 94,
            f"  [{rho['verdict']:<10}] Spearman Rank Corr (n={p2['n_shared_single_sign_vocab_ht']} signs): "
            f"rho={rho['observed_rho']:+.4f} vs null {rho['null_mean_rho']:+.4f} (z={rho['z_score']:+.2f}, p_h={rho['p_holm']:.4f})",
            f"  [{t10['verdict']:<10}] Top-10 Countermark Overlap: obs={t10['observed_overlap']}/10 vs null {t10['null_mean_overlap']} "
            f"(z={t10['z_score']:+.2f}, p_h={t10['p_holm']:.4f}) -> {t10['shared_top10_signs']}",
        ]
    )
    for cm in p2["top_ht_wa_countermarks"][:10]:
        lines.append(
            f"    {cm['sign']:<6}: HT_Wa={cm['ht_wa_nodules']:>3} | HT_Tablet_Standalone={cm['ht_tablet_standalone']:>2} "
            f"| top10_tab={cm['in_ht_tablet_top10']}"
        )
    lines.append("")

    rr = p3["wc_vs_wa_lexical_logogram_richness"]
    l0 = p3["bridge_word_tablet_l0_header_enrichment"]
    lines.extend(
        [
            "3. PILLAR 3: SEALING <-> TABLET LEXICAL & LIGATURE BRIDGES",
            "-" * 94,
            f"  [{rr['verdict']:<10}] Wc vs Wa Word/Logogram Richness: Wc={100*rr['wc_rich_rate']:.1f}% vs Wa={100*rr['wa_rich_rate']:.1f}% "
            f"(z={rr['z_score']:+.2f}, p_h={rr['p_holm']:.4f})",
            f"  [{l0['verdict']:<10}] Bridge Word Tablet L0-Header Enrichment (n={l0['n_bridge_words']}): "
            f"bridge={100*l0['bridge_mean_l0_rate']:.1f}% vs other={100*l0['non_bridge_mean_l0_rate']:.1f}% "
            f"(z={l0['z_score']:+.2f}, p_h={l0['p_holm']:.4f})",
            f"  Shared multi-sign words: {p3['n_shared_multi_sign_words']} ({p3['n_same_site_word_bridges']} same-site) | "
            f"Shared ligatures/ideograms: {p3['n_shared_ligatures_and_ideograms']} ({p3['n_same_site_ligature_bridges']} same-site)",
            "",
            "4. PILLAR 4: SAME-SITE BIPARTITE RECONCILIATION GRAPH & NODULE BATCH ISOLATION",
            "-" * 94,
            "  Famous Nodule Batches (I-RA₂, SI-KA, DA-KA, *86-RO) vs. Tablets:",
        ]
    )
    for w, info in p4["famous_nodule_batch_isolation_check"].items():
        lines.append(
            f"    {w:<8}: Wa={info['wa_nodule_count']} | Wc={info['wc_roundel_count']} | Tablet={info['tablet_count']} "
            f"| isolated_from_tablets={info['completely_isolated_from_tablets']}"
        )
    lines.append("  Same-Site Word Bridges (Sealing <-> Tablet):")
    for wb in p4["word_bridges"]:
        if wb["same_site_reconciled"]:
            lines.append(
                f"    {wb['word']:<12} | Sealings={wb['sealing_count']} {wb['sealing_supports']} ({wb['sealing_ids'][:3]}) "
                f"<-> Tablets={wb['tablet_count']} ({wb['tablet_ids'][:3]}) | L0={wb['tablet_l0_rate']:.2f} | qtys={wb['tablet_quantities']}"
            )
    lines.append("  Top Same-Site Ligature/Ideogram Bridges (Sealing <-> Tablet):")
    for lb in p4["ligature_bridges"][:10]:
        if lb["same_site_reconciled"]:
            lines.append(
                f"    {lb['ligature_or_ideogram']:<12} | Sealings={lb['sealing_count']} {lb['sealing_supports']} "
                f"<-> Tablets={lb['tablet_count']} | sites={lb['common_sites']}"
            )
    lines.append(f"  Exact Same-Site Sealing-Batch-Count == Tablet-Qty Matches: {len(p4['exact_batch_count_matches'])}")
    for bm in p4["exact_batch_count_matches"]:
        lines.append(
            f"    {bm['term']} @ {bm['site']}: batch={bm['sealing_batch_count']} == {bm['tablet_id']} qty={bm['tablet_qty']} ({bm['tablet_line']})"
        )
    lines.append("")
    lines.append("=" * 94)
    return "\n".join(lines) + "\n"
