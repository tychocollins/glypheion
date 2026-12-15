"""Phase 10: Ideogram/Commodity Slot Analysis, Structural Motifs & Damaged-Tablet Restoration.

Zero-LLM, strictly empirical statistical & structural investigation of the Linear A
corpus (1,721 inscriptions). Every distributional claim is gated by N=2,000 Monte Carlo
permutation nulls with Holm-Bonferroni multiple-comparison correction and labeled
explicitly as CONFIRMED, SUGGESTIVE, or NULL:

1. Ideogram & Commodity Slot Analysis (`analyze_ideogram_slots`):
   - Measures word, prefix (word-initial sign), and suffix (word-final sign) enrichment
     around major commodity/entity logograms (`VIN`, `OLE`, `GRA`, `NI`, `VIR`, `VESSEL`)
     and accounting markers (`KU-RO`, `KI-RO`, `TOTAL_DEFICIT`), both at tablet level
     and in immediate ±2-token local windows.
   - Tests global vocabulary-to-logogram mutual information AND individual pair enrichments
     against 2,000 shuffled-label / shuffled-slot nulls with Holm-Bonferroni FWER.

2. Scribal / Structural Grouping & Cross-Tablet Sequence Motifs (`analyze_structural_motifs`):
   - Fingerprints inscriptions by formatting/structural features (length, lines, numeral/fraction/
     logogram density, header/footer layout), runs deterministic k-means clustering, and tests
     cluster alignment against archaeological supports & find-sites (N=2,000 permutations).
   - Evaluates scribe-hand sign-inventory distinctiveness on attributed Hagia Triada hands.
   - Tests whether recurring multi-sign sequences and 2-word motifs concentrate within specific
     support types or sites beyond 2,000 shuffled-label nulls (Holm-Bonferroni).

3. Broken-Clay / Edge Restoration Candidates Beyond the Showcase Set (`analyze_edge_restorations`):
   - Runs our SigLA-masked Bidirectional Markov + Skip-Frame sequence model alongside exact
     rational ledger algebra (`fractions.Fraction`) on damaged Linear A tablets beyond the
     initial showcase set (`HT 13`, `HT 123+124a`, `ZA 26a`, `KH 26`, `ARKH 6`).
   - Explicitly flags uncertainty (Shannon entropy, probability margin, Top-3 alternatives)
     and documents how each candidate restoration affects `KU-RO` / `KI-RO` reconciliation.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.data.sigla import DEFAULT_SIGLA_PATH, load_sigla_index
from glypheion.engine.accounting import (
    parse_minoan_number,
    solve_tablet_ledger,
)
from glypheion.engine.inpaint import (
    SPECIAL_TOKENS,
    BidirectionalMarkovInpainter,
    _format_context_tokens,
    _tokenize_record_to_signs,
)

NUMERAL_RE = re.compile(r"^[\d.,⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁄/½¼¾⅓⅔⅕⅙⅛]+$")
VESSEL_RE = re.compile(r"^\*4\d\d(?:-?VS|VAS|\+|$)")

SHOWCASE_EXCLUDED_IDS: frozenset[str] = frozenset(
    {"HT13", "HT123+124a", "HT123", "ZA26a", "KH26", "ARKH6"}
)

SLOT_ORDER: tuple[str, ...] = (
    "VIN",
    "OLE",
    "GRA",
    "NI",
    "VIR",
    "VESSEL",
    "KU-RO",
    "KI-RO",
    "TOTAL_DEFICIT",
)

SLOT_PLAIN_NAMES: dict[str, str] = {
    "VIN": "Wine (VIN)",
    "OLE": "Olive oil (OLE)",
    "GRA": "Grain (GRA)",
    "NI": "Figs (NI)",
    "VIR": "People / personnel (VIR)",
    "VESSEL": "Vessel ideograms (*4xx VAS/VS)",
    "KU-RO": "Total marker (KU-RO / PO-TO-KU-RO)",
    "KI-RO": "Deficit / owed marker (KI-RO)",
    "TOTAL_DEFICIT": "Accounting totals & deficits (KU-RO / KI-RO)",
}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni FWER-adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        factor = m - rank
        adj = min(1.0, max(running_max, float(pval) * factor))
        running_max = adj
        adjusted[orig_idx] = adj
    return adjusted


def classify_verdict(p_raw: float, p_holm: float, z_score: float) -> str:
    """Strict uniform verdict gate: CONFIRMED, SUGGESTIVE, or NULL."""
    if p_holm < 0.01 and z_score >= 3.0:
        return "CONFIRMED"
    if p_holm < 0.05 or (p_raw < 0.01 and z_score >= 2.0):
        return "SUGGESTIVE"
    return "NULL"


def classify_logogram_slot(token: str) -> list[str]:
    """Map a transliterated token to its canonical logogram/accounting slot(s)."""
    t = token.strip().strip("[]()?,.;:𐝫")
    if not t:
        return []
    slots: list[str] = []
    if "PO-TO-KU-RO" in t or t == "KU-RO":
        slots.extend(["KU-RO", "TOTAL_DEFICIT"])
    elif t == "KI-RO":
        slots.extend(["KI-RO", "TOTAL_DEFICIT"])
    elif re.match(r"^VIN[a-z]?(\+|$)", t):
        slots.append("VIN")
    elif re.match(r"^OLE[a-z]?(\+|$)", t):
        slots.append("OLE")
    elif re.match(r"^GRA[a-z]?(\+|$)", t):
        slots.append("GRA")
    elif re.match(r"^NI(\+|$)", t) or re.match(r"^FIC(\+|$)", t):
        slots.append("NI")
    elif re.match(r"^VIR(\+|$)", t):
        slots.append("VIR")
    elif VESSEL_RE.match(t) or "VAS" in t or t.endswith("-VS"):
        slots.append("VESSEL")
    return slots


def is_clean_lexical_word(token: str) -> str | None:
    """Return normalized multi-sign lexical word if clean (not numeral, damaged, or logogram)."""
    t = token.strip()
    if not t or t == "[DAMAGED]" or "?" in t or "…" in t:
        return None
    t_clean = t.strip("[]().,;:𐝫")
    if not t_clean or NUMERAL_RE.match(t_clean):
        return None
    if classify_logogram_slot(t_clean):
        return None
    # Exclude pure single logograms/ligatures with '+' or '*' singletons
    if "+" in t_clean:
        return None
    parts = [p.strip() for p in t_clean.split("-") if p.strip()]
    if len(parts) < 2:
        return None
    if any(p in {"?", "…", "lacuna"} for p in parts):
        return None
    return "-".join(parts)


def _extract_word_affixes(word: str) -> tuple[str, str]:
    """Return (word-initial sign, word-final sign) for a hyphenated Linear A word."""
    parts = word.split("-")
    return parts[0], parts[-1]


def _mutual_information_from_contingency(mat: np.ndarray) -> float:
    """Compute empirical Mutual Information (in bits) of a 2D non-negative count matrix."""
    total = float(mat.sum())
    if total <= 0.0:
        return 0.0
    p_xy = mat / total
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    denom = p_x @ p_y
    mask = (p_xy > 0.0) & (denom > 0.0)
    return float(np.sum(p_xy[mask] * np.log2(p_xy[mask] / denom[mask])))


# =============================================================================
# PILLAR 1: IDEOGRAM & COMMODITY SLOT ANALYSIS
# =============================================================================


def analyze_ideogram_slots(
    records: list[dict[str, Any]],
    n_permutations: int = 2000,
    seed: int = 20261215,
    min_word_doc_freq: int = 3,
    min_affix_doc_freq: int = 6,
) -> dict[str, Any]:
    """Analyze word, prefix, and suffix enrichment around Linear A logograms & accounting slots.

    Permutation null design:
    - Tablet-level tests: permute tablet-level slot indicator vectors across accounting tablets
      (preserving each tablet's word bag AND each logogram's exact tablet frequency), N=2,000.
    - Local-window (±2 tokens) tests: permute slot identities across all observed slot
      occurrences within accounting tablets (preserving exact local window counts and slot
      totals), N=2,000.
    """
    rng = np.random.default_rng(seed)

    # Identify inscriptions carrying at least one target logogram/accounting slot
    acct_docs: list[dict[str, Any]] = []
    window_events: list[tuple[str, list[str]]] = []  # (slot, neighbor_words)

    for rec in records:
        toks = rec.get("transliterated_tokens") or []
        doc_slots: set[str] = set()
        doc_words: set[str] = set()

        parsed_toks: list[tuple[list[str], str | None]] = []
        for tok in toks:
            s_list = classify_logogram_slot(tok)
            w = is_clean_lexical_word(tok)
            parsed_toks.append((s_list, w))
            doc_slots.update(s_list)
            if w is not None:
                doc_words.add(w)

        if doc_slots and doc_words:
            acct_docs.append(
                {
                    "id": rec.get("inscription_id", ""),
                    "site": rec.get("site", ""),
                    "slots": doc_slots,
                    "words": doc_words,
                }
            )
            # Extract local ±2 token windows around every slot occurrence
            for idx, (s_list, _) in enumerate(parsed_toks):
                if not s_list:
                    continue
                lo = max(0, idx - 2)
                hi = min(len(parsed_toks), idx + 3)
                neigh = [
                    parsed_toks[j][1]
                    for j in range(lo, hi)
                    if j != idx and parsed_toks[j][1] is not None
                ]
                if neigh:
                    for sl in s_list:
                        window_events.append((sl, neigh))

    n_docs = len(acct_docs)
    slot_doc_counts = Counter()
    word_doc_counts = Counter()
    prefix_doc_counts = Counter()
    suffix_doc_counts = Counter()

    for d in acct_docs:
        for sl in d["slots"]:
            slot_doc_counts[sl] += 1
        doc_pref = set()
        doc_suff = set()
        for w in d["words"]:
            word_doc_counts[w] += 1
            pr, sf = _extract_word_affixes(w)
            doc_pref.add(pr)
            doc_suff.add(sf)
        for pr in doc_pref:
            prefix_doc_counts[pr] += 1
        for sf in doc_suff:
            suffix_doc_counts[sf] += 1

    active_slots = [s for s in SLOT_ORDER if slot_doc_counts[s] >= 4]
    active_words = sorted(w for w, c in word_doc_counts.items() if c >= min_word_doc_freq)
    active_prefixes = sorted(p for p, c in prefix_doc_counts.items() if c >= min_affix_doc_freq)
    active_suffixes = sorted(s for s, c in suffix_doc_counts.items() if c >= min_affix_doc_freq)

    # Build binary document matrices for ultra-fast vectorized permutation testing
    # S_mat: (n_docs, n_slots), W_mat: (n_docs, n_words), P_mat: (n_docs, n_pref), F_mat: (n_docs, n_suff)
    s_idx = {s: i for i, s in enumerate(active_slots)}
    w_idx = {w: i for i, w in enumerate(active_words)}
    p_idx = {p: i for i, p in enumerate(active_prefixes)}
    f_idx = {f: i for i, f in enumerate(active_suffixes)}

    S_mat = np.zeros((n_docs, len(active_slots)), dtype=np.float64)
    W_mat = np.zeros((n_docs, len(active_words)), dtype=np.float64)
    P_mat = np.zeros((n_docs, len(active_prefixes)), dtype=np.float64)
    F_mat = np.zeros((n_docs, len(active_suffixes)), dtype=np.float64)

    for row, d in enumerate(acct_docs):
        for sl in d["slots"]:
            if sl in s_idx:
                S_mat[row, s_idx[sl]] = 1.0
        for w in d["words"]:
            if w in w_idx:
                W_mat[row, w_idx[w]] = 1.0
            pr, sf = _extract_word_affixes(w)
            if pr in p_idx:
                P_mat[row, p_idx[pr]] = 1.0
            if sf in f_idx:
                F_mat[row, f_idx[sf]] = 1.0

    # 1A. Global Mutual Information across core disjoint commodity slots (excluding TOTAL_DEFICIT aggregate)
    core_slots = [s for s in ("VIN", "OLE", "GRA", "NI", "VIR", "VESSEL", "KU-RO", "KI-RO") if s in s_idx]
    core_cols = [s_idx[s] for s in core_slots]
    S_core = S_mat[:, core_cols]

    obs_word_slot = W_mat.T @ S_mat  # (n_words, n_slots)
    obs_pref_slot = P_mat.T @ S_mat  # (n_pref, n_slots)
    obs_suff_slot = F_mat.T @ S_mat  # (n_suff, n_slots)

    obs_mi_words = _mutual_information_from_contingency(W_mat.T @ S_core)
    obs_mi_pref = _mutual_information_from_contingency(P_mat.T @ S_core)
    obs_mi_suff = _mutual_information_from_contingency(F_mat.T @ S_core)

    # Vectorized N=2,000 permutation test (permuting rows of S_mat simultaneously preserves
    # slot co-occurrence structure while breaking all tablet-to-vocabulary links!)
    ge_word = np.zeros_like(obs_word_slot, dtype=np.int64)
    sum_word = np.zeros_like(obs_word_slot, dtype=np.float64)
    sumsq_word = np.zeros_like(obs_word_slot, dtype=np.float64)

    ge_pref = np.zeros_like(obs_pref_slot, dtype=np.int64)
    sum_pref = np.zeros_like(obs_pref_slot, dtype=np.float64)
    sumsq_pref = np.zeros_like(obs_pref_slot, dtype=np.float64)

    ge_suff = np.zeros_like(obs_suff_slot, dtype=np.int64)
    sum_suff = np.zeros_like(obs_suff_slot, dtype=np.float64)
    sumsq_suff = np.zeros_like(obs_suff_slot, dtype=np.float64)

    null_mi_words = np.empty(n_permutations, dtype=np.float64)
    null_mi_pref = np.empty(n_permutations, dtype=np.float64)
    null_mi_suff = np.empty(n_permutations, dtype=np.float64)

    for b in range(n_permutations):
        perm = rng.permutation(n_docs)
        S_perm = S_mat[perm]
        S_core_perm = S_perm[:, core_cols]

        cw = W_mat.T @ S_perm
        ge_word += (cw >= obs_word_slot).astype(np.int64)
        sum_word += cw
        sumsq_word += cw * cw
        null_mi_words[b] = _mutual_information_from_contingency(W_mat.T @ S_core_perm)

        cp = P_mat.T @ S_perm
        ge_pref += (cp >= obs_pref_slot).astype(np.int64)
        sum_pref += cp
        sumsq_pref += cp * cp
        null_mi_pref[b] = _mutual_information_from_contingency(P_mat.T @ S_core_perm)

        cf = F_mat.T @ S_perm
        ge_suff += (cf >= obs_suff_slot).astype(np.int64)
        sum_suff += cf
        sumsq_suff += cf * cf
        null_mi_suff[b] = _mutual_information_from_contingency(F_mat.T @ S_core_perm)

    def _summarize_global_mi(name: str, obs: float, nulls: np.ndarray) -> dict[str, Any]:
        mean_n = float(nulls.mean())
        std_n = float(nulls.std(ddof=1)) if len(nulls) > 1 else 0.0
        z = (obs - mean_n) / max(std_n, 1e-9)
        p = float((int(np.sum(nulls >= obs)) + 1) / (n_permutations + 1))
        return {
            "metric": name,
            "observed_bits": round(obs, 5),
            "null_mean_bits": round(mean_n, 5),
            "null_std_bits": round(std_n, 5),
            "z_score": round(float(z), 2),
            "p_raw": round(p, 6),
        }

    global_tests = [
        _summarize_global_mi("tablet_word_x_logogram_MI", obs_mi_words, null_mi_words),
        _summarize_global_mi("tablet_prefix_x_logogram_MI", obs_mi_pref, null_mi_pref),
        _summarize_global_mi("tablet_suffix_x_logogram_MI", obs_mi_suff, null_mi_suff),
    ]
    g_holm = holm_bonferroni([t["p_raw"] for t in global_tests])
    for t, ph in zip(global_tests, g_holm, strict=True):
        t["p_holm"] = round(ph, 6)
        t["verdict"] = classify_verdict(t["p_raw"], ph, t["z_score"])

    # Helper to extract Holm-corrected pair enrichment records
    def _build_pair_table(
        items: list[str],
        obs_mat: np.ndarray,
        ge_mat: np.ndarray,
        sum_mat: np.ndarray,
        sumsq_mat: np.ndarray,
        item_totals: Counter[str],
        min_cooc: int = 2,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            for j, sl in enumerate(active_slots):
                obs_c = int(obs_mat[i, j])
                if obs_c < min_cooc:
                    continue
                mu = float(sum_mat[i, j] / n_permutations)
                var = max(0.0, float(sumsq_mat[i, j] / n_permutations - mu * mu))
                sd = math.sqrt(var)
                z = (obs_c - mu) / max(sd, 1e-9)
                p_raw = float((int(ge_mat[i, j]) + 1) / (n_permutations + 1))
                # Log2 lift (effect size)
                lift = obs_c / max(mu, 1e-9)
                rows.append(
                    {
                        "feature": item,
                        "slot": sl,
                        "slot_name": SLOT_PLAIN_NAMES.get(sl, sl),
                        "co_occurrences": obs_c,
                        "feature_doc_freq": int(item_totals[item]),
                        "slot_doc_freq": int(slot_doc_counts[sl]),
                        "expected_null": round(mu, 3),
                        "lift": round(lift, 2),
                        "z_score": round(z, 2),
                        "p_raw": round(p_raw, 6),
                    }
                )
        if not rows:
            return []
        p_adj = holm_bonferroni([r["p_raw"] for r in rows])
        for r, ph in zip(rows, p_adj, strict=True):
            r["p_holm"] = round(ph, 6)
            r["verdict"] = classify_verdict(r["p_raw"], ph, r["z_score"])
        rows.sort(key=lambda r: (r["p_holm"], r["p_raw"], -r["z_score"]))
        return rows

    word_slot_pairs = _build_pair_table(
        active_words, obs_word_slot, ge_word, sum_word, sumsq_word, word_doc_counts, min_cooc=2
    )
    prefix_slot_pairs = _build_pair_table(
        active_prefixes, obs_pref_slot, ge_pref, sum_pref, sumsq_pref, prefix_doc_counts, min_cooc=3
    )
    suffix_slot_pairs = _build_pair_table(
        active_suffixes, obs_suff_slot, ge_suff, sum_suff, sumsq_suff, suffix_doc_counts, min_cooc=3
    )

    # 1D. Local ±2-token window permutation check (tests tight syntactic adjacency vs. mere same-tablet presence)
    win_slots = [sl for sl, _ in window_events if sl in s_idx]
    win_words_list = [ws for sl, ws in window_events if sl in s_idx]
    n_win = len(win_slots)
    local_window_summary: dict[str, Any] = {
        "n_window_events": n_win,
        "confirmed_local_pairs": [],
        "suggestive_local_pairs": [],
        "global_local_mi": None,
    }
    if n_win >= 20:
        win_w_counts = Counter(w for ws in win_words_list for w in set(ws))
        win_active_words = sorted(w for w, c in win_w_counts.items() if c >= 2)
        ww_idx = {w: i for i, w in enumerate(win_active_words)}
        W_win = np.zeros((n_win, len(win_active_words)), dtype=np.float64)
        S_win = np.zeros((n_win, len(active_slots)), dtype=np.float64)
        for row_i, (sl, ws) in enumerate(zip(win_slots, win_words_list, strict=True)):
            S_win[row_i, s_idx[sl]] = 1.0
            for w in set(ws):
                if w in ww_idx:
                    W_win[row_i, ww_idx[w]] = 1.0

        obs_w_win = W_win.T @ S_win
        obs_mi_loc = _mutual_information_from_contingency(W_win.T @ S_win[:, core_cols])
        ge_loc = np.zeros_like(obs_w_win, dtype=np.int64)
        sum_loc = np.zeros_like(obs_w_win, dtype=np.float64)
        sumsq_loc = np.zeros_like(obs_w_win, dtype=np.float64)
        null_mi_loc = np.empty(n_permutations, dtype=np.float64)

        for b in range(n_permutations):
            perm = rng.permutation(n_win)
            S_p = S_win[perm]
            cw = W_win.T @ S_p
            ge_loc += (cw >= obs_w_win).astype(np.int64)
            sum_loc += cw
            sumsq_loc += cw * cw
            null_mi_loc[b] = _mutual_information_from_contingency(W_win.T @ S_p[:, core_cols])

        loc_mi_rec = _summarize_global_mi("local_window_word_x_logogram_MI", obs_mi_loc, null_mi_loc)
        loc_mi_rec["p_holm"] = loc_mi_rec["p_raw"]
        loc_mi_rec["verdict"] = classify_verdict(loc_mi_rec["p_raw"], loc_mi_rec["p_raw"], loc_mi_rec["z_score"])
        local_window_summary["global_local_mi"] = loc_mi_rec

        loc_pairs = _build_pair_table(
            win_active_words, obs_w_win, ge_loc, sum_loc, sumsq_loc, win_w_counts, min_cooc=2
        )
        local_window_summary["n_pairs_tested"] = len(loc_pairs)
        local_window_summary["confirmed_local_pairs"] = [r for r in loc_pairs if r["verdict"] == "CONFIRMED"][:20]
        local_window_summary["suggestive_local_pairs"] = [r for r in loc_pairs if r["verdict"] == "SUGGESTIVE"][:20]
        local_window_summary["top_local_pairs"] = loc_pairs[:15]

    return {
        "n_permutations": n_permutations,
        "accounting_inscriptions_analyzed": n_docs,
        "slot_document_counts": {s: int(slot_doc_counts[s]) for s in active_slots},
        "global_concentration_tests": global_tests,
        "word_slot_enrichment": {
            "n_pairs_tested": len(word_slot_pairs),
            "n_confirmed": sum(1 for r in word_slot_pairs if r["verdict"] == "CONFIRMED"),
            "n_suggestive": sum(1 for r in word_slot_pairs if r["verdict"] == "SUGGESTIVE"),
            "top_pairs": word_slot_pairs[:25],
        },
        "prefix_slot_enrichment": {
            "n_pairs_tested": len(prefix_slot_pairs),
            "n_confirmed": sum(1 for r in prefix_slot_pairs if r["verdict"] == "CONFIRMED"),
            "n_suggestive": sum(1 for r in prefix_slot_pairs if r["verdict"] == "SUGGESTIVE"),
            "top_pairs": prefix_slot_pairs[:20],
        },
        "suffix_slot_enrichment": {
            "n_pairs_tested": len(suffix_slot_pairs),
            "n_confirmed": sum(1 for r in suffix_slot_pairs if r["verdict"] == "CONFIRMED"),
            "n_suggestive": sum(1 for r in suffix_slot_pairs if r["verdict"] == "SUGGESTIVE"),
            "top_pairs": suffix_slot_pairs[:20],
        },
        "local_window_analysis": local_window_summary,
    }


# =============================================================================
# PILLAR 2: SCRIBAL / STRUCTURAL GROUPING & CROSS-TABLET SEQUENCE MOTIFS
# =============================================================================


def _compute_hhi(counts: Counter[str]) -> float:
    """Herfindahl-Hirschman concentration index in [0, 1]."""
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return float(sum((c / tot) ** 2 for c in counts.values()))


def analyze_structural_motifs(
    records: list[dict[str, Any]],
    n_permutations: int = 2000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Cluster inscriptions by structural fingerprints, test scribe-hand consistency,
    and run permutation-gated cross-tablet motif concentration tests across supports and sites.
    """
    rng = np.random.default_rng(seed + 101)

    # 2A. Structural feature matrix on non-trivial inscriptions (>= 3 tokens)
    feat_rows: list[list[float]] = []
    meta_rows: list[dict[str, Any]] = []

    for rec in records:
        toks = rec.get("transliterated_tokens") or []
        if len(toks) < 3:
            continue
        lines = rec.get("lines") or []
        n_tok = len(toks)
        n_lines = max(1, len(lines))
        n_num = 0
        n_frac = 0
        n_logo = 0
        n_words = 0
        has_kuro = 0.0
        has_kiro = 0.0
        first_logo_pos = -1
        first_word_pos = -1
        signs_in_doc: set[str] = set()

        for idx, tok in enumerate(toks):
            t = tok.strip().strip("[]()?,.;:𐝫")
            if not t or tok == "[DAMAGED]":
                continue
            num = parse_minoan_number(t)
            if num is not None:
                n_num += 1
                if num.denominator > 1:
                    n_frac += 1
                continue
            slots = classify_logogram_slot(t)
            if slots:
                n_logo += 1
                if first_logo_pos < 0:
                    first_logo_pos = idx
                if "KU-RO" in slots:
                    has_kuro = 1.0
                if "KI-RO" in slots:
                    has_kiro = 1.0
                continue
            w = is_clean_lexical_word(tok)
            if w is not None:
                n_words += 1
                if first_word_pos < 0:
                    first_word_pos = idx
                signs_in_doc.update(w.split("-"))
            else:
                signs_in_doc.add(t)

        header_before_logo = 1.0 if (first_word_pos >= 0 and first_logo_pos > first_word_pos) else 0.0
        feat_rows.append(
            [
                math.log1p(n_tok),
                math.log1p(n_lines),
                n_num / n_tok,
                n_frac / max(n_num, 1),
                n_logo / n_tok,
                n_words / n_tok,
                header_before_logo,
                has_kuro,
                has_kiro,
                len(signs_in_doc) / n_tok,
            ]
        )
        meta_rows.append(
            {
                "id": rec.get("inscription_id", ""),
                "site": rec.get("site") or "Unknown",
                "support": (rec.get("metadata") or {}).get("support") or "Unknown",
                "scribe_hand": (rec.get("scribe_hand") or "").strip(),
                "signs": signs_in_doc,
            }
        )

    X_raw = np.array(feat_rows, dtype=np.float64)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    # Sweep k cleanly up to the number of distinct feature vectors
    n_distinct = len(np.unique(X, axis=0))
    candidate_ks = [k for k in (2, 3, 4, 5, 6) if k <= n_distinct and (n_distinct <= 2 or k >= 3)]
    if not candidate_ks:
        candidate_ks = [max(2, min(2, n_distinct))]
    best_k = candidate_ks[0]
    best_sil = -1.0
    best_labels = np.zeros(len(X), dtype=int)
    k_sweep: list[dict[str, Any]] = []
    for k in candidate_ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed)
        lbls = km.fit_predict(X)
        sil = float(silhouette_score(X, lbls)) if len(set(lbls)) > 1 else 0.0
        k_sweep.append({"k": k, "silhouette": round(sil, 4)})
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = lbls

    # Test cluster alignment vs. archaeological supports & find-sites (N=2,000 permutations)
    support_labels = np.array([m["support"] for m in meta_rows])
    site_labels = np.array([m["site"] for m in meta_rows])

    obs_ami_support = float(adjusted_mutual_info_score(support_labels, best_labels))
    obs_ami_site = float(adjusted_mutual_info_score(site_labels, best_labels))

    null_ami_sup = np.empty(n_permutations, dtype=np.float64)
    null_ami_site = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        perm = rng.permutation(len(best_labels))
        null_ami_sup[b] = adjusted_mutual_info_score(support_labels, best_labels[perm])
        null_ami_site[b] = adjusted_mutual_info_score(site_labels, best_labels[perm])

    def _ami_record(name: str, obs: float, nulls: np.ndarray) -> dict[str, Any]:
        mu = float(nulls.mean())
        sd = float(nulls.std(ddof=1))
        z = (obs - mu) / max(sd, 1e-9)
        p = float((int(np.sum(nulls >= obs)) + 1) / (n_permutations + 1))
        return {
            "alignment_target": name,
            "observed_ami": round(obs, 4),
            "null_mean_ami": round(mu, 4),
            "null_std_ami": round(sd, 4),
            "z_score": round(float(z), 2),
            "p_raw": round(p, 6),
        }

    cluster_tests = [
        _ami_record("structural_clusters_vs_archaeological_support", obs_ami_support, null_ami_sup),
        _ami_record("structural_clusters_vs_find_site", obs_ami_site, null_ami_site),
    ]
    ct_holm = holm_bonferroni([t["p_raw"] for t in cluster_tests])
    for t, ph in zip(cluster_tests, ct_holm, strict=True):
        t["p_holm"] = round(ph, 6)
        t["verdict"] = classify_verdict(t["p_raw"], ph, t["z_score"])

    # Profile each discovered structural cluster empirically (zero invented labels)
    cluster_profiles: list[dict[str, Any]] = []
    for c_id in range(best_k):
        idx = np.where(best_labels == c_id)[0]
        if len(idx) == 0:
            continue
        sub_raw = X_raw[idx]
        sup_cnt = Counter(meta_rows[i]["support"] for i in idx)
        site_cnt = Counter(meta_rows[i]["site"] for i in idx)
        cluster_profiles.append(
            {
                "cluster_id": int(c_id),
                "n_inscriptions": int(len(idx)),
                "mean_tokens": round(float(np.expm1(sub_raw[:, 0]).mean()), 1),
                "mean_numeral_density": round(float(sub_raw[:, 2].mean()), 3),
                "mean_logogram_density": round(float(sub_raw[:, 4].mean()), 3),
                "pct_with_kuro": round(float(sub_raw[:, 7].mean() * 100.0), 1),
                "pct_with_kiro": round(float(sub_raw[:, 8].mean() * 100.0), 1),
                "top_supports": sup_cnt.most_common(3),
                "top_sites": site_cnt.most_common(3),
                "example_ids": [meta_rows[i]["id"] for i in idx[:5]],
            }
        )

    # 2B. Scribe-hand sign-inventory distinctiveness (inscriptions with >= 2 docs per scribe)
    scribe_counts = Counter(m["scribe_hand"] for m in meta_rows if m["scribe_hand"])
    valid_scribes = {s for s, c in scribe_counts.items() if c >= 2}
    scribe_docs = [m for m in meta_rows if m["scribe_hand"] in valid_scribes and len(m["signs"]) >= 3]

    scribe_result: dict[str, Any] = {
        "n_inscriptions_with_scribe": len(scribe_docs),
        "n_distinct_scribes": len({m["scribe_hand"] for m in scribe_docs}),
        "verdict": "NULL",
    }
    if len(scribe_docs) >= 10 and scribe_result["n_distinct_scribes"] >= 3:
        # Pairwise Jaccard similarity matrix across attributed inscriptions
        n_sd = len(scribe_docs)
        jacc = np.zeros((n_sd, n_sd), dtype=np.float64)
        for i in range(n_sd):
            si = scribe_docs[i]["signs"]
            for j in range(i + 1, n_sd):
                sj = scribe_docs[j]["signs"]
                u = len(si | sj)
                val = (len(si & sj) / u) if u > 0 else 0.0
                jacc[i, j] = jacc[j, i] = val
        tri_i, tri_j = np.triu_indices(n_sd, k=1)
        pair_sims = jacc[tri_i, tri_j]
        s_arr = np.array([m["scribe_hand"] for m in scribe_docs])

        same_mask = s_arr[tri_i] == s_arr[tri_j]
        obs_delta = float(pair_sims[same_mask].mean() - pair_sims[~same_mask].mean())

        null_deltas = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            sp = rng.permutation(s_arr)
            sm = sp[tri_i] == sp[tri_j]
            null_deltas[b] = float(pair_sims[sm].mean() - pair_sims[~sm].mean())

        mu = float(null_deltas.mean())
        sd = float(null_deltas.std(ddof=1))
        z = (obs_delta - mu) / max(sd, 1e-9)
        p_raw = float((int(np.sum(null_deltas >= obs_delta)) + 1) / (n_permutations + 1))
        scribe_result.update(
            {
                "within_scribe_mean_jaccard": round(float(pair_sims[same_mask].mean()), 4),
                "between_scribe_mean_jaccard": round(float(pair_sims[~same_mask].mean()), 4),
                "observed_delta": round(obs_delta, 4),
                "null_mean_delta": round(mu, 4),
                "z_score": round(float(z), 2),
                "p_raw": round(p_raw, 6),
                "p_holm": round(p_raw, 6),
                "verdict": classify_verdict(p_raw, p_raw, float(z)),
            }
        )

    # 2C. Cross-tablet multi-sign sequence motifs (2-sign & 3-sign sequences + 2-word bigrams)
    # Test concentration across archaeological support types AND find-sites vs. N=2,000 shuffles!
    motif_docs: dict[str, list[int]] = defaultdict(list)
    motif_kind: dict[str, str] = {}
    doc_supports: list[str] = []
    doc_sites: list[str] = []

    for doc_i, rec in enumerate(records):
        doc_supports.append((rec.get("metadata") or {}).get("support") or "Unknown")
        doc_sites.append(rec.get("site") or "Unknown")
        toks = rec.get("transliterated_tokens") or []
        words = [w for tok in toks if (w := is_clean_lexical_word(tok)) is not None]

        seen_motifs: set[str] = set()
        # 2-sign and 3-sign contiguous stems inside clean words
        for w in words:
            parts = w.split("-")
            if len(parts) >= 3:
                for k_len in (3,):
                    for s0 in range(len(parts) - k_len + 1):
                        m_str = "-".join(parts[s0 : s0 + k_len])
                        if m_str not in seen_motifs:
                            seen_motifs.add(m_str)
                            motif_docs[m_str].append(doc_i)
                            motif_kind[m_str] = "3-sign_sequence"
        # Consecutive 2-word motifs across clean words
        for w_i in range(len(words) - 1):
            bw = f"{words[w_i]} · {words[w_i + 1]}"
            if bw not in seen_motifs:
                seen_motifs.add(bw)
                motif_docs[bw].append(doc_i)
                motif_kind[bw] = "2-word_motif"

    # Restrict to motifs appearing on >= 3 distinct inscriptions
    cand_motifs = sorted(m for m, idxs in motif_docs.items() if len(idxs) >= 3)
    sup_arr = np.array(doc_supports)
    site_arr = np.array(doc_sites)

    # Pre-encode support & site labels as integers for fast HHI calculation across 2,000 shuffles
    uniq_sup, sup_codes = np.unique(sup_arr, return_inverse=True)
    uniq_site, site_codes = np.unique(site_arr, return_inverse=True)
    n_sup = len(uniq_sup)
    n_site = len(uniq_site)

    motif_idx_arrays = [np.array(motif_docs[m], dtype=np.int64) for m in cand_motifs]

    obs_hhi_sup = np.zeros(len(cand_motifs), dtype=np.float64)
    obs_hhi_site = np.zeros(len(cand_motifs), dtype=np.float64)
    top_sup_info: list[tuple[str, int]] = []
    top_site_info: list[tuple[str, int]] = []

    for mi, idxs in enumerate(motif_idx_arrays):
        sc = np.bincount(sup_codes[idxs], minlength=n_sup)
        obs_hhi_sup[mi] = float(np.sum((sc / len(idxs)) ** 2))
        best_s = int(np.argmax(sc))
        top_sup_info.append((str(uniq_sup[best_s]), int(sc[best_s])))

        lc = np.bincount(site_codes[idxs], minlength=n_site)
        obs_hhi_site[mi] = float(np.sum((lc / len(idxs)) ** 2))
        best_l = int(np.argmax(lc))
        top_site_info.append((str(uniq_site[best_l]), int(lc[best_l])))

    ge_ms = np.zeros(len(cand_motifs), dtype=np.int64)
    sum_ms = np.zeros(len(cand_motifs), dtype=np.float64)
    sumsq_ms = np.zeros(len(cand_motifs), dtype=np.float64)

    ge_ml = np.zeros(len(cand_motifs), dtype=np.int64)
    sum_ml = np.zeros(len(cand_motifs), dtype=np.float64)
    sumsq_ml = np.zeros(len(cand_motifs), dtype=np.float64)

    if cand_motifs:
        # Restrict permutation pool to inscriptions that actually contain >=1 clean multi-sign word
        # (prevents trivial null inflation from 1-sign nodules with zero multi-sign words!)
        lexical_doc_mask = np.array(
            [any(is_clean_lexical_word(t) is not None for t in (r.get("transliterated_tokens") or [])) for r in records]
        )
        lex_indices = np.where(lexical_doc_mask)[0]
        sup_pool_base = sup_codes.copy()
        site_pool_base = site_codes.copy()

        for _ in range(n_permutations):
            perm_lex = rng.permutation(lex_indices)
            sup_perm = sup_pool_base.copy()
            sup_perm[lex_indices] = sup_pool_base[perm_lex]
            site_perm = site_pool_base.copy()
            site_perm[lex_indices] = site_pool_base[perm_lex]

            for mi, idxs in enumerate(motif_idx_arrays):
                n_m = float(len(idxs))
                sc = np.bincount(sup_perm[idxs], minlength=n_sup)
                hs = float(np.sum((sc / n_m) ** 2))
                if hs >= obs_hhi_sup[mi] - 1e-12:
                    ge_ms[mi] += 1
                sum_ms[mi] += hs
                sumsq_ms[mi] += hs * hs

                lc = np.bincount(site_perm[idxs], minlength=n_site)
                hl = float(np.sum((lc / n_m) ** 2))
                if hl >= obs_hhi_site[mi] - 1e-12:
                    ge_ml[mi] += 1
                sum_ml[mi] += hl
                sumsq_ml[mi] += hl * hl

    def _build_motif_rows(
        obs_arr: np.ndarray,
        ge_arr: np.ndarray,
        sum_arr: np.ndarray,
        sumsq_arr: np.ndarray,
        top_info: list[tuple[str, int]],
        axis_name: str,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for mi, m_str in enumerate(cand_motifs):
            n_m = len(motif_idx_arrays[mi])
            mu = float(sum_arr[mi] / n_permutations)
            var = max(0.0, float(sumsq_arr[mi] / n_permutations - mu * mu))
            sd = math.sqrt(var)
            z = (float(obs_arr[mi]) - mu) / max(sd, 1e-9)
            p_raw = float((int(ge_arr[mi]) + 1) / (n_permutations + 1))
            dom_label, dom_cnt = top_info[mi]
            rows.append(
                {
                    "motif": m_str,
                    "kind": motif_kind[m_str],
                    "axis": axis_name,
                    "n_inscriptions": n_m,
                    "dominant_group": dom_label,
                    "dominant_count": dom_cnt,
                    "observed_hhi": round(float(obs_arr[mi]), 4),
                    "null_mean_hhi": round(mu, 4),
                    "z_score": round(z, 2),
                    "p_raw": round(p_raw, 6),
                }
            )
        p_adj = holm_bonferroni([r["p_raw"] for r in rows])
        for r, ph in zip(rows, p_adj, strict=True):
            r["p_holm"] = round(ph, 6)
            r["verdict"] = classify_verdict(r["p_raw"], ph, r["z_score"])
        rows.sort(key=lambda r: (r["p_holm"], r["p_raw"], -r["z_score"]))
        return rows

    motif_support_rows = _build_motif_rows(obs_hhi_sup, ge_ms, sum_ms, sumsq_ms, top_sup_info, "support")
    motif_site_rows = _build_motif_rows(obs_hhi_site, ge_ml, sum_ml, sumsq_ml, top_site_info, "site")

    return {
        "n_permutations": n_permutations,
        "structural_clustering": {
            "inscriptions_clustered": len(meta_rows),
            "selected_k": best_k,
            "silhouette_score": round(best_sil, 4),
            "k_sweep": k_sweep,
            "alignment_tests": cluster_tests,
            "cluster_profiles": cluster_profiles,
        },
        "scribe_hand_distinctiveness": scribe_result,
        "cross_tablet_motifs": {
            "n_motifs_tested": len(cand_motifs),
            "support_concentration": {
                "n_confirmed": sum(1 for r in motif_support_rows if r["verdict"] == "CONFIRMED"),
                "n_suggestive": sum(1 for r in motif_support_rows if r["verdict"] == "SUGGESTIVE"),
                "top_motifs": motif_support_rows[:20],
            },
            "site_concentration": {
                "n_confirmed": sum(1 for r in motif_site_rows if r["verdict"] == "CONFIRMED"),
                "n_suggestive": sum(1 for r in motif_site_rows if r["verdict"] == "SUGGESTIVE"),
                "top_motifs": motif_site_rows[:20],
            },
        },
    }


# =============================================================================
# PILLAR 3: BROKEN-CLAY / EDGE RESTORATION CANDIDATES BEYOND SHOWCASE SET
# =============================================================================


def _entropy_bits(probs: np.ndarray) -> float:
    """Shannon entropy (bits) of a probability vector."""
    p = probs[probs > 1e-12]
    return float(-np.sum(p * np.log2(p)))


def analyze_edge_restorations(
    records: list[dict[str, Any]],
    sigla_index: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply exact ledger reconciliation + SigLA-masked Bidirectional Markov sequence model
    to damaged/edge-broken Linear A inscriptions beyond the initial showcase set.
    """
    sigla_idx = sigla_index or {}

    # 3A. Fit SigLA-masked Bidirectional Markov + Skip-Frame sequence model on ALL intact signs
    tokenized_records: list[tuple[dict[str, Any], list[str], dict[int, str]]] = []
    vocab_counter: Counter[str] = Counter()

    for rec in records:
        doc_id = str(rec.get("inscription_id", ""))
        sdoc = sigla_idx.get(doc_id)
        seq, slot_kinds, _ = _tokenize_record_to_signs(rec, sigla_doc=sdoc)
        tokenized_records.append((rec, seq, slot_kinds))
        for tok in seq:
            if tok not in SPECIAL_TOKENS:
                vocab_counter[tok] += 1

    vocab = list(SPECIAL_TOKENS) + sorted(s for s, c in vocab_counter.items() if c >= 2)
    v2i = {s: i for i, s in enumerate(vocab)}
    unk_id = v2i["<UNK>"]

    encoded_seqs: list[list[int]] = [
        [v2i.get(tok, unk_id) for tok in seq] for _, seq, _ in tokenized_records
    ]
    model = BidirectionalMarkovInpainter(vocab)
    model.fit(encoded_seqs)

    # 3B. Ledger-reconciled damaged tablets BEYOND the showcase set
    ledger_restorations: list[dict[str, Any]] = []
    excluded_ledger_count = 0

    for (rec, seq, slot_kinds), enc in zip(tokenized_records, encoded_seqs, strict=True):
        doc_id = str(rec.get("inscription_id", ""))
        norm_id = doc_id.replace(" ", "")
        ledger = solve_tablet_ledger(rec)
        if not ledger:
            continue
        if norm_id in SHOWCASE_EXCLUDED_IDS:
            excluded_ledger_count += 1
            continue

        # Examine every KU-RO / PO-TO-KU-RO equation on this tablet
        eqs = ledger.get("equations") or []
        kiro_entries = ledger.get("kiro_entries") or []
        has_dmg_slot = bool(slot_kinds) or any(
            e.get("status")
            in {
                "uniquely_solved",
                "underdetermined_bounded",
                "solved_missing_total",
                "scribal_discrepancy",
                "overdetermined_conflict",
                "unverified",
            }
            for e in eqs
        )
        if not has_dmg_slot:
            continue

        # Also run sequence-model restoration on any damaged sign slots inside this ledger tablet
        sign_candidates: list[dict[str, Any]] = []
        for pos, kind in sorted(slot_kinds.items()):
            probs = model.predict_proba(enc, pos)
            top_ids = np.argsort(probs)[::-1][:3]
            top3 = [
                {"sign": vocab[int(k)], "prob": round(float(probs[int(k)]), 4)}
                for k in top_ids
            ]
            p1 = float(probs[int(top_ids[0])])
            p2 = float(probs[int(top_ids[1])])
            ent = _entropy_bits(probs)
            ctx_left = _format_context_tokens(seq[max(0, pos - 4) : pos])
            ctx_right = _format_context_tokens(seq[pos + 1 : min(len(seq), pos + 5)])
            sign_candidates.append(
                {
                    "slot_kind": kind,
                    "context": f"{ctx_left} [?] {ctx_right}".strip(),
                    "top3_alternatives": top3,
                    "margin_p1_minus_p2": round(p1 - p2, 4),
                    "entropy_bits": round(ent, 2),
                    "uncertainty_flag": (
                        "SHARP" if (p1 >= 0.45 and ent < 2.8) else ("MODERATE" if p1 >= 0.22 else "HIGH_UNCERTAINTY")
                    ),
                }
            )

        for eq in eqs:
            status = str(eq.get("status", ""))
            if status == "exact_match":
                continue

            solved_list = eq.get("solved_entries") or []
            s0 = solved_list[0] if solved_list else {}
            dmg_labels = [
                str(e.get("label") or f"line_{e.get('line_index')}")
                for e in (eq.get("entries") or [])
                if e.get("damaged")
            ]

            # Map arithmetic reconciliation status to honest verdict & impact statement
            if status == "uniquely_solved":
                verdict = "CONFIRMED"
                solved_val = s0.get("solved_exact_value")
                eq_str = s0.get("equation", "")
                lbl = s0.get("label") or (", ".join(dmg_labels) if dmg_labels else "damaged entry")
                ep_read = s0.get("epigraphic_reading", "[DAMAGED]")
                reconcil_impact = (
                    f"Exact algebraic reconciliation: {eq_str}; assigning {solved_val} to damaged entry "
                    f"'{lbl}' (epigraphic reading: {ep_read}) balances {eq.get('marker')} = {eq.get('target_total')} cleanly."
                )
                uncertainty_note = "Unique exact rational solution assuming intact KU-RO and intact sibling rows."
                solved_or_res = solved_val
            elif status == "solved_missing_total":
                verdict = "CONFIRMED"
                solved_val = s0.get("solved_exact_value")
                reconcil_impact = (
                    f"Exact total reconstruction: summing intact entries gives "
                    f"{eq.get('marker')} = {solved_val} (assuming no lost lines across the break)."
                )
                uncertainty_note = "Exact if no additional rows were lost at the chipped edge; strict lower bound otherwise."
                solved_or_res = solved_val
            elif status == "underdetermined_bounded":
                verdict = "SUGGESTIVE"
                sum_con = s0.get("sum_constraint")
                eq_str = s0.get("equation", "")
                n_dmg = eq.get("num_damaged_entries", len(dmg_labels))
                reconcil_impact = (
                    f"Bounded reconciliation ({n_dmg} damaged slots): {eq_str} "
                    f"(intact sum {eq.get('intact_sum')} vs. {eq.get('marker')} = {eq.get('target_total')})."
                )
                uncertainty_note = "Underdetermined system: multiple partitions sum to the residual; individual rows cannot be uniquely pinned."
                solved_or_res = sum_con
            elif status == "scribal_discrepancy":
                verdict = "NULL"
                disc = eq.get("observed_discrepancy")
                reconcil_impact = (
                    f"Unreconciled residual ({disc}): observed entries sum to {eq.get('observed_sum')} "
                    f"vs. recorded {eq.get('marker')} = {eq.get('target_total')} with no flagged missing slot."
                )
                uncertainty_note = "Likely hidden edge damage, multi-column sub-block, or original scribal slip."
                solved_or_res = disc
            else:
                verdict = "NULL"
                disc = eq.get("observed_discrepancy")
                reconcil_impact = (
                    f"Unverified / incomplete ledger ({status}): intact sum {eq.get('intact_sum')} "
                    f"vs. {eq.get('marker')} = {eq.get('target_total')}."
                )
                uncertainty_note = "Too much edge damage (both total and entries compromised) for algebraic reconciliation."
                solved_or_res = disc

            # Note whether restoring a KU-RO / KI-RO marker appears among top sign candidates
            marker_hits = [
                sc["context"]
                for sc in sign_candidates
                if any(a["sign"] in {"KU", "RO", "KI"} for a in sc["top3_alternatives"])
            ]

            ledger_restorations.append(
                {
                    "inscription_id": doc_id,
                    "site": rec.get("site", ""),
                    "marker": eq.get("marker", "KU-RO"),
                    "arithmetic_status": status,
                    "verdict": verdict,
                    "intact_sum": eq.get("intact_sum"),
                    "observed_sum": eq.get("observed_sum"),
                    "target_total": eq.get("target_total"),
                    "solved_or_residual": solved_or_res,
                    "equation": s0.get("equation"),
                    "damaged_entry_labels": dmg_labels,
                    "has_kiro_deficit": bool(kiro_entries),
                    "kiro_count": len(kiro_entries),
                    "reconciliation_impact": reconcil_impact,
                    "uncertainty_note": uncertainty_note,
                    "damaged_sign_restorations": sign_candidates[:4],
                    "marker_restoration_relevant": bool(marker_hits),
                }
            )

    # Sort ledger restorations: CONFIRMED unique solves first, then SUGGESTIVE underdetermined, then NULL
    rank_map = {"CONFIRMED": 0, "SUGGESTIVE": 1, "NULL": 2}
    ledger_restorations.sort(key=lambda r: (rank_map.get(r["verdict"], 3), r["inscription_id"]))

    # 3C. Edge-broken sign restoration candidates across ALL non-showcase inscriptions
    edge_sign_candidates: list[dict[str, Any]] = []
    for (rec, seq, slot_kinds), enc in zip(tokenized_records, encoded_seqs, strict=True):
        doc_id = str(rec.get("inscription_id", ""))
        if doc_id.replace(" ", "") in SHOWCASE_EXCLUDED_IDS:
            continue
        if not slot_kinds:
            continue

        toks = rec.get("transliterated_tokens") or []
        has_kuro_kiro = any(("KU-RO" in t or "KI-RO" in t) for t in toks)

        for pos, kind in sorted(slot_kinds.items()):
            # Require at least one non-special flanking sign (avoid pure [?] with zero context)
            left_ok = pos >= 1 and seq[pos - 1] not in SPECIAL_TOKENS
            right_ok = pos + 1 < len(seq) and seq[pos + 1] not in SPECIAL_TOKENS
            if not (left_ok or right_ok):
                continue

            probs = model.predict_proba(enc, pos)
            top_ids = np.argsort(probs)[::-1][:3]
            top3 = [
                {"sign": vocab[int(k)], "prob": round(float(probs[int(k)]), 4)}
                for k in top_ids
            ]
            p1 = float(probs[int(top_ids[0])])
            p2 = float(probs[int(top_ids[1])])
            margin = p1 - p2
            ent = _entropy_bits(probs)

            # Statistical sign restorations are NEVER "CONFIRMED" without independent algebraic proof
            verdict = "SUGGESTIVE" if (p1 >= 0.35 and margin >= 0.15) else "NULL"
            uncertainty_flag = (
                "SHARP_CANDIDATE"
                if (p1 >= 0.45 and ent < 3.0)
                else ("MODERATE_UNCERTAINTY" if p1 >= 0.25 else "HIGH_UNCERTAINTY")
            )

            ctx_left = _format_context_tokens(seq[max(0, pos - 4) : pos])
            ctx_right = _format_context_tokens(seq[pos + 1 : min(len(seq), pos + 5)])
            edge_sign_candidates.append(
                {
                    "inscription_id": doc_id,
                    "site": rec.get("site", ""),
                    "support": (rec.get("metadata") or {}).get("support", ""),
                    "slot_kind": kind,
                    "context": f"{ctx_left} [?] {ctx_right}".strip(),
                    "top_sign": top3[0]["sign"],
                    "top_prob": top3[0]["prob"],
                    "margin_p1_minus_p2": round(margin, 4),
                    "entropy_bits": round(ent, 2),
                    "top3_alternatives": top3,
                    "uncertainty_flag": uncertainty_flag,
                    "on_kuro_kiro_tablet": has_kuro_kiro,
                    "verdict": verdict,
                }
            )

    edge_sign_candidates.sort(key=lambda r: (-r["top_prob"], -r["margin_p1_minus_p2"], r["entropy_bits"]))

    return {
        "showcase_excluded_ids": sorted(SHOWCASE_EXCLUDED_IDS),
        "showcase_ledgers_excluded_count": excluded_ledger_count,
        "ledger_reconciliation_candidates": {
            "total_beyond_showcase": len(ledger_restorations),
            "n_confirmed_algebraic": sum(1 for r in ledger_restorations if r["verdict"] == "CONFIRMED"),
            "n_suggestive_bounded": sum(1 for r in ledger_restorations if r["verdict"] == "SUGGESTIVE"),
            "n_null_unreconciled": sum(1 for r in ledger_restorations if r["verdict"] == "NULL"),
            "tablets": ledger_restorations,
        },
        "edge_sign_restoration_candidates": {
            "total_contextual_damaged_slots": len(edge_sign_candidates),
            "n_suggestive": sum(1 for r in edge_sign_candidates if r["verdict"] == "SUGGESTIVE"),
            "n_high_uncertainty_null": sum(1 for r in edge_sign_candidates if r["verdict"] == "NULL"),
            "top_candidates": edge_sign_candidates[:30],
        },
    }


# =============================================================================
# ORCHESTRATOR & PLAIN-TEXT REPORT FORMATTER
# =============================================================================


def run_structural_slot_investigation(
    corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    sigla_path: Path = DEFAULT_SIGLA_PATH,
    output_json: Path = Path("data/processed/structural_slots_report.json"),
    output_txt: Path = Path("outputs/structural_slots_report.txt"),
    n_permutations: int = 2000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Run the full Phase 10 zero-LLM statistical & structural investigation."""
    records = load_corpus_jsonl(corpus_path)
    sigla_payload = load_sigla_index(sigla_path) if sigla_path.exists() else {}
    sigla_docs = sigla_payload.get("doc_by_corpus_id", {}) if isinstance(sigla_payload, dict) else {}

    pillar1 = analyze_ideogram_slots(records, n_permutations=n_permutations, seed=seed)
    pillar2 = analyze_structural_motifs(records, n_permutations=n_permutations, seed=seed)
    pillar3 = analyze_edge_restorations(records, sigla_index=sigla_docs)

    # Assemble executive verdict ledger across all pillars
    verdict_ledger: list[dict[str, str]] = []
    for gt in pillar1["global_concentration_tests"]:
        verdict_ledger.append(
            {
                "pillar": "1. Ideogram & Commodity Slots",
                "finding": gt["metric"],
                "verdict": gt["verdict"],
                "stats": f"MI={gt['observed_bits']:.4f}b vs null {gt['null_mean_bits']:.4f}b (z={gt['z_score']:+.2f}σ, p_holm={gt['p_holm']:.4f})",
            }
        )
    loc_mi = pillar1["local_window_analysis"].get("global_local_mi")
    if loc_mi:
        verdict_ledger.append(
            {
                "pillar": "1. Ideogram & Commodity Slots (±2 Window)",
                "finding": loc_mi["metric"],
                "verdict": loc_mi["verdict"],
                "stats": f"MI={loc_mi['observed_bits']:.4f}b vs null {loc_mi['null_mean_bits']:.4f}b (z={loc_mi['z_score']:+.2f}σ, p={loc_mi['p_raw']:.4f})",
            }
        )
    for ct in pillar2["structural_clustering"]["alignment_tests"]:
        verdict_ledger.append(
            {
                "pillar": "2. Structural Grouping",
                "finding": ct["alignment_target"],
                "verdict": ct["verdict"],
                "stats": f"AMI={ct['observed_ami']:.4f} vs null {ct['null_mean_ami']:.4f} (z={ct['z_score']:+.2f}σ, p_holm={ct['p_holm']:.4f})",
            }
        )
    sh = pillar2["scribe_hand_distinctiveness"]
    if "z_score" in sh:
        verdict_ledger.append(
            {
                "pillar": "2. Scribe-Hand Distinctiveness",
                "finding": "within_vs_between_scribe_sign_jaccard",
                "verdict": sh["verdict"],
                "stats": f"ΔJaccard={sh['observed_delta']:+.4f} (z={sh['z_score']:+.2f}σ, p={sh['p_raw']:.4f}, n={sh['n_inscriptions_with_scribe']} docs / {sh['n_distinct_scribes']} hands)",
            }
        )
    verdict_ledger.append(
        {
            "pillar": "2. Cross-Tablet Sequence Motifs",
            "finding": "support_and_site_motif_concentration",
            "verdict": (
                "CONFIRMED"
                if (
                    pillar2["cross_tablet_motifs"]["support_concentration"]["n_confirmed"] > 0
                    or pillar2["cross_tablet_motifs"]["site_concentration"]["n_confirmed"] > 0
                )
                else (
                    "SUGGESTIVE"
                    if (
                        pillar2["cross_tablet_motifs"]["support_concentration"]["n_suggestive"] > 0
                        or pillar2["cross_tablet_motifs"]["site_concentration"]["n_suggestive"] > 0
                    )
                    else "NULL"
                )
            ),
            "stats": (
                f"{pillar2['cross_tablet_motifs']['support_concentration']['n_confirmed']} CONFIRMED / "
                f"{pillar2['cross_tablet_motifs']['support_concentration']['n_suggestive']} SUGGESTIVE by support; "
                f"{pillar2['cross_tablet_motifs']['site_concentration']['n_confirmed']} CONFIRMED / "
                f"{pillar2['cross_tablet_motifs']['site_concentration']['n_suggestive']} SUGGESTIVE by site "
                f"(out of {pillar2['cross_tablet_motifs']['n_motifs_tested']} motifs)"
            ),
        }
    )
    lrc = pillar3["ledger_reconciliation_candidates"]
    verdict_ledger.append(
        {
            "pillar": "3. Damaged Ledger Reconciliation (Non-Showcase)",
            "finding": "exact_algebraic_vs_bounded_ku_ro_tablets",
            "verdict": "CONFIRMED" if lrc["n_confirmed_algebraic"] > 0 else "NULL",
            "stats": (
                f"{lrc['n_confirmed_algebraic']} CONFIRMED exact algebraic, "
                f"{lrc['n_suggestive_bounded']} SUGGESTIVE bounded, "
                f"{lrc['n_null_unreconciled']} NULL unreconciled (excluding showcase set)"
            ),
        }
    )
    esc = pillar3["edge_sign_restoration_candidates"]
    verdict_ledger.append(
        {
            "pillar": "3. Edge-Broken Sign Restorations (Non-Showcase)",
            "finding": "sigla_masked_markov_candidates",
            "verdict": "SUGGESTIVE" if esc["n_suggestive"] > 0 else "NULL",
            "stats": (
                f"{esc['n_suggestive']} SUGGESTIVE candidates (p1>=0.35, margin>=0.15), "
                f"{esc['n_high_uncertainty_null']} NULL/high-uncertainty (never marked CONFIRMED without independent proof)"
            ),
        }
    )

    report: dict[str, Any] = {
        "metadata": {
            "module": "glypheion.engine.structural_slots",
            "zero_llm_verified": True,
            "corpus_path": str(corpus_path),
            "inscriptions_loaded": len(records),
            "sigla_documents_loaded": len(sigla_docs),
            "n_permutations": n_permutations,
            "seed": seed,
            "fwer_correction": "Holm-Bonferroni",
            "verdict_gate": {
                "CONFIRMED": "p_holm < 0.01 and z >= 3.0 (or exact zero-free-parameter rational algebra)",
                "SUGGESTIVE": "p_holm < 0.05 or (p_raw < 0.01 and z >= 2.0), or sharp probabilistic restoration",
                "NULL": "does not clear statistical gate or remains high-uncertainty/unreconciled",
            },
        },
        "verdict_ledger": verdict_ledger,
        "pillar_1_ideogram_slots": pillar1,
        "pillar_2_structural_motifs": pillar2,
        "pillar_3_edge_restorations": pillar3,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text(format_structural_report(report), encoding="utf-8")

    return report


def format_structural_report(report: dict[str, Any]) -> str:
    """Render a clear, human-readable plain-text report with explicit CONFIRMED/SUGGESTIVE/NULL labels."""
    meta = report["metadata"]
    p1 = report["pillar_1_ideogram_slots"]
    p2 = report["pillar_2_structural_motifs"]
    p3 = report["pillar_3_edge_restorations"]

    lines: list[str] = [
        "=" * 86,
        "GLYPHEION PHASE 10: IDEOGRAM SLOTS, STRUCTURAL MOTIFS & BROKEN-CLAY RESTORATIONS",
        "=" * 86,
        f"Corpus: {meta['inscriptions_loaded']} Linear A inscriptions | SigLA docs: {meta['sigla_documents_loaded']}",
        f"Null Gate: N = {meta['n_permutations']:,} permutations | Correction: {meta['fwer_correction']} | Zero LLMs",
        "",
        "EXECUTIVE VERDICT LEDGER",
        "-" * 86,
    ]
    for v in report["verdict_ledger"]:
        lines.append(f"  [{v['verdict']:10s}] {v['pillar']} :: {v['finding']}")
        lines.append(f"               {v['stats']}")

    lines.extend(
        [
            "",
            "1. IDEOGRAM & COMMODITY SLOT ANALYSIS (N = 2,000 SHUFFLES, HOLM-BONFERRONI)",
            "-" * 86,
            f"Accounting inscriptions with >=1 target logogram & clean word: {p1['accounting_inscriptions_analyzed']}",
            "Slot document counts: "
            + ", ".join(f"{k}={v}" for k, v in p1["slot_document_counts"].items()),
            "",
            "1A. Global Vocabulary-to-Logogram Mutual Information:",
        ]
    )
    for gt in p1["global_concentration_tests"]:
        lines.append(
            f"  [{gt['verdict']:10s}] {gt['metric']}: {gt['observed_bits']:.4f} bits "
            f"(null {gt['null_mean_bits']:.4f} ± {gt['null_std_bits']:.4f}, "
            f"z={gt['z_score']:+.2f}σ, p_raw={gt['p_raw']:.4f}, p_holm={gt['p_holm']:.4f})"
        )
    loc_mi = p1["local_window_analysis"].get("global_local_mi")
    if loc_mi:
        lines.append(
            f"  [{loc_mi['verdict']:10s}] {loc_mi['metric']}: {loc_mi['observed_bits']:.4f} bits "
            f"(null {loc_mi['null_mean_bits']:.4f} ± {loc_mi['null_std_bits']:.4f}, "
            f"z={loc_mi['z_score']:+.2f}σ, p={loc_mi['p_raw']:.4f}) across {p1['local_window_analysis']['n_window_events']} ±2-token windows"
        )

    wse = p1["word_slot_enrichment"]
    lines.append(
        f"\n1B. Top Word × Logogram Enrichments ({wse['n_pairs_tested']} pairs tested; "
        f"{wse['n_confirmed']} CONFIRMED, {wse['n_suggestive']} SUGGESTIVE):"
    )
    for r in wse["top_pairs"][:12]:
        lines.append(
            f"  [{r['verdict']:10s}] {r['feature']:16s} <-> {r['slot']:13s} "
            f"obs={r['co_occurrences']:2d} (null={r['expected_null']:.2f}, lift={r['lift']:.2f}x, "
            f"z={r['z_score']:+.2f}σ, p_raw={r['p_raw']:.4f}, p_holm={r['p_holm']:.4f})"
        )

    pse = p1["prefix_slot_enrichment"]
    lines.append(
        f"\n1C. Top Word-Initial Sign (Prefix) × Logogram Enrichments ({pse['n_pairs_tested']} pairs; "
        f"{pse['n_confirmed']} CONFIRMED, {pse['n_suggestive']} SUGGESTIVE):"
    )
    for r in pse["top_pairs"][:8]:
        lines.append(
            f"  [{r['verdict']:10s}] {r['feature'] + '-':10s} <-> {r['slot']:13s} "
            f"obs={r['co_occurrences']:2d} (null={r['expected_null']:.2f}, lift={r['lift']:.2f}x, "
            f"z={r['z_score']:+.2f}σ, p_raw={r['p_raw']:.4f}, p_holm={r['p_holm']:.4f})"
        )

    sse = p1["suffix_slot_enrichment"]
    lines.append(
        f"\n1D. Top Word-Final Sign (Suffix) × Logogram Enrichments ({sse['n_pairs_tested']} pairs; "
        f"{sse['n_confirmed']} CONFIRMED, {sse['n_suggestive']} SUGGESTIVE):"
    )
    for r in sse["top_pairs"][:8]:
        lines.append(
            f"  [{r['verdict']:10s}] {'-' + r['feature']:10s} <-> {r['slot']:13s} "
            f"obs={r['co_occurrences']:2d} (null={r['expected_null']:.2f}, lift={r['lift']:.2f}x, "
            f"z={r['z_score']:+.2f}σ, p_raw={r['p_raw']:.4f}, p_holm={r['p_holm']:.4f})"
        )

    sc = p2["structural_clustering"]
    lines.extend(
        [
            "",
            "2. SCRIBAL / STRUCTURAL GROUPING & CROSS-TABLET SEQUENCE MOTIFS",
            "-" * 86,
            f"Clustered {sc['inscriptions_clustered']} inscriptions (>=3 tokens) into k={sc['selected_k']} structural clusters "
            f"(silhouette={sc['silhouette_score']:.4f}):",
        ]
    )
    for ct in sc["alignment_tests"]:
        lines.append(
            f"  [{ct['verdict']:10s}] {ct['alignment_target']}: AMI={ct['observed_ami']:.4f} "
            f"(null {ct['null_mean_ami']:.4f} ± {ct['null_std_ami']:.4f}, z={ct['z_score']:+.2f}σ, p_holm={ct['p_holm']:.4f})"
        )
    for cp in sc["cluster_profiles"]:
        top_sup = ", ".join(f"{k}({v})" for k, v in cp["top_supports"])
        lines.append(
            f"    Cluster {cp['cluster_id']}: n={cp['n_inscriptions']:3d} | mean_tok={cp['mean_tokens']:4.1f} | "
            f"num={cp['mean_numeral_density']:.2f} | logo={cp['mean_logogram_density']:.2f} | "
            f"KU-RO={cp['pct_with_kuro']:4.1f}% | supports: {top_sup}"
        )

    sh = p2["scribe_hand_distinctiveness"]
    lines.append("\n2B. Attributed Scribe-Hand Sign-Inventory Distinctiveness:")
    if "z_score" in sh:
        lines.append(
            f"  [{sh['verdict']:10s}] {sh['n_inscriptions_with_scribe']} inscriptions across {sh['n_distinct_scribes']} hands | "
            f"within-hand Jaccard={sh['within_scribe_mean_jaccard']:.4f} vs between={sh['between_scribe_mean_jaccard']:.4f} "
            f"(Δ={sh['observed_delta']:+.4f}, z={sh['z_score']:+.2f}σ, p={sh['p_raw']:.4f})"
        )
    else:
        lines.append("  [NULL      ] Insufficient attributed scribe hands for permutation test.")

    cm = p2["cross_tablet_motifs"]
    lines.append(
        f"\n2C. Cross-Tablet Sequence Motifs ({cm['n_motifs_tested']} recurring >=3-doc motifs tested):"
    )
    lines.append(
        f"  By archaeological support: {cm['support_concentration']['n_confirmed']} CONFIRMED, "
        f"{cm['support_concentration']['n_suggestive']} SUGGESTIVE"
    )
    for r in cm["support_concentration"]["top_motifs"][:8]:
        lines.append(
            f"    [{r['verdict']:10s}] {r['motif']:24s} ({r['kind']:15s}) n={r['n_inscriptions']:2d} | "
            f"top={r['dominant_group']}({r['dominant_count']}) | HHI={r['observed_hhi']:.3f} "
            f"(null={r['null_mean_hhi']:.3f}, z={r['z_score']:+.2f}σ, p_holm={r['p_holm']:.4f})"
        )
    lines.append(
        f"  By find-site: {cm['site_concentration']['n_confirmed']} CONFIRMED, "
        f"{cm['site_concentration']['n_suggestive']} SUGGESTIVE"
    )
    for r in cm["site_concentration"]["top_motifs"][:8]:
        lines.append(
            f"    [{r['verdict']:10s}] {r['motif']:24s} ({r['kind']:15s}) n={r['n_inscriptions']:2d} | "
            f"top={r['dominant_group']}({r['dominant_count']}) | HHI={r['observed_hhi']:.3f} "
            f"(null={r['null_mean_hhi']:.3f}, z={r['z_score']:+.2f}σ, p_holm={r['p_holm']:.4f})"
        )

    lrc = p3["ledger_reconciliation_candidates"]
    esc = p3["edge_sign_restoration_candidates"]
    lines.extend(
        [
            "",
            "3. BROKEN-CLAY / EDGE RESTORATION CANDIDATES (BEYOND SHOWCASE SET)",
            "-" * 86,
            f"Excluded showcase IDs: {', '.join(p3['showcase_excluded_ids'])}",
            f"Damaged KU-RO / KI-RO ledgers beyond showcase: {lrc['total_beyond_showcase']} "
            f"({lrc['n_confirmed_algebraic']} CONFIRMED exact algebraic, "
            f"{lrc['n_suggestive_bounded']} SUGGESTIVE bounded, {lrc['n_null_unreconciled']} NULL unreconciled):",
        ]
    )
    for r in lrc["tablets"][:15]:
        lines.append(
            f"  [{r['verdict']:10s}] {r['inscription_id']:10s} ({r['site']}) | {r['arithmetic_status']}"
        )
        lines.append(f"               Impact: {r['reconciliation_impact']}")
        lines.append(f"               Uncertainty: {r['uncertainty_note']}")

    lines.append(
        f"\nTop Edge-Broken Sign Restoration Candidates Beyond Showcase "
        f"({esc['total_contextual_damaged_slots']} contextual slots; "
        f"{esc['n_suggestive']} SUGGESTIVE, {esc['n_high_uncertainty_null']} NULL/high-uncertainty):"
    )
    for r in esc["top_candidates"][:12]:
        alts = ", ".join(f"{a['sign']}({a['prob']:.0%})" for a in r["top3_alternatives"])
        lines.append(
            f"  [{r['verdict']:10s}] {r['inscription_id']:10s} [{r['slot_kind']:15s}] {r['context']}"
        )
        lines.append(
            f"               Top-3: {alts} | margin={r['margin_p1_minus_p2']:.2f} | "
            f"H={r['entropy_bits']:.2f}b | {r['uncertainty_flag']} | KU-RO/KI-RO tablet={r['on_kuro_kiro_tablet']}"
        )

    lines.append("=" * 86)
    return "\n".join(lines) + "\n"
