"""Pre-Registered Methodological Audit of Phase 11 (Stone-vs-Clay & Word-Role Results).

Strictly zero-LLM, pre-registered audit testing five potential confounders and
robustness threats to Phase 11 (`internal_structure.py`). Thresholds are locked in
``PREREGISTERED_AUDIT_THRESHOLDS`` (with SHA-256 lock hash) before executing any
statistical test and are never altered post hoc.

Audit Suite:
1. OVERLAP NULL:
   - 1,000 random splits of all Linear A inscriptions into groups sized 90 / 322
     (proportional site-stratified null AND observed-site-matched confounding check)
     comparing expected shared-word count vs. observed 3.
   - Data-hygiene audit exposing the Phase 11 ``"za" in iid.lower()`` bug that
     misclassified 52 Zakros (``ZA*``) clay tablets/objects as ``stone_ritual``,
     and re-running the exact overlap null on the corrected true-support split.
   - Linear B reference benchmark: Mycenaean religious offering series
     (``Fp``, ``Fs``, ``Fr``, ``Gg``, ``Tn``) vs. administrative tablets, both at
     full corpus size and downsampled to Linear A's 90 / 322 tablet scale.
2. LENGTH:
   - Mean & median syllables per UNIQUE word (types, not tokens), plus token-weighted
     comparison, both with all words and excluding Minoan libation-formula words.
   - Two-sided & one-sided Mann-Whitney U test + 2,000-shuffle permutation test.
3. AFFIX TEST:
   - Re-run stone prefix & suffix productivity (2,000 within-word sign shuffles)
     excluding libation-formula words and collapsing ``JA-`` / ``A-`` orthographic/
     prefix variants (both stem-twin collapse and removing the ``JA-``/``A-`` class).
4. ROLE CLUSTERS:
   - 20% site-stratified holdout (train on 80%, evaluate holdout silhouette vs.
     shuffled null + train-vs-holdout word-role ARI on overlapping words).
   - Cluster stability via Adjusted Rand Index (ARI) across 100 inscription
     bootstraps (and 100 word bootstraps).
   - Shuffled feature-column null (1,000 column-permuted matrices).
   - Feature ablation dropping support-defining flags (``stone_ritual_rate``,
     ``clay_tablet_rate``, ``nodule_roundel_rate``) and strict text-only ablation
     (also dropping ``numeral_free_doc_rate``) to check which roles survive.
   - Verdict: ``CONFIRMED`` ONLY if holdout + stability + shuffle null ALL pass;
     else ``SUGGESTIVE`` (or ``NULL`` if shuffle null fails).
5. COVERAGE:
   - Exact count and percentage of all 958 clean lexical words that receive a
     confident role assignment under pre-registered recurrence, bootstrap consensus,
     and centroid-margin gates.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.deep_decipher import LIBATION_SLOTS, _slot_match_score
from glypheion.engine.internal_structure import (
    COMMODITY_KEYS,
    FEATURE_NAMES,
    _extract_word_for_role,
    _is_numeral_token,
    _record_has_numerals,
    _subcorpus_affix_productivity,
    _support_bucket,
    _z_and_p,
)
from glypheion.engine.structural_slots import classify_logogram_slot

# =============================================================================
# PRE-REGISTERED AUDIT THRESHOLDS (LOCKED BEFORE EXECUTION — DO NOT ALTER)
# =============================================================================

PREREGISTERED_AUDIT_THRESHOLDS: dict[str, Any] = {
    "version": "phase11_audit_v1",
    "overlap_null": {
        "n_splits": 1000,
        "confirmed_p_low_lt": 0.01,
        "confirmed_z_le": -3.0,
        "require_site_matched_pass_for_register_confirmed": True,
        "linear_b_religious_series": ["Fp", "Fs", "Fr", "Gg", "Tn"],
    },
    "length_test": {
        "n_permutations": 2000,
        "confirmed_mw_p_lt": 0.01,
        "confirmed_perm_p_lt": 0.01,
        "confirmed_z_ge": 3.0,
        "require_non_formula_pass_for_confirmed": True,
    },
    "affix_test": {
        "n_permutations": 2000,
        "confirmed_p_lt": 0.01,
        "confirmed_z_ge": 3.0,
        "require_strict_non_formula_ja_a_collapsed_pass": True,
    },
    "role_clusters": {
        "n_clusters": 5,
        "min_recurring_freq": 2,
        "holdout_fraction": 0.20,
        "holdout_sil_p_lt": 0.01,
        "holdout_sil_z_ge": 3.0,
        "holdout_overlap_ari_ge": 0.30,
        "holdout_overlap_ari_p_lt": 0.01,
        "n_bootstraps": 100,
        "stability_mean_ari_ge": 0.50,
        "stability_p05_ari_ge": 0.30,
        "n_shuffle_nulls": 1000,
        "shuffle_sil_p_lt": 0.01,
        "shuffle_sil_z_ge": 3.0,
        "support_flag_features_dropped": [
            "stone_ritual_rate",
            "clay_tablet_rate",
            "nodule_roundel_rate",
        ],
        "strict_text_only_extra_dropped": ["numeral_free_doc_rate"],
    },
    "coverage": {
        "min_word_count": 2,
        "min_bootstraps_seen": 20,
        "min_bootstrap_consensus": 0.80,
        "min_centroid_margin": 0.50,
    },
}

PREREGISTERED_THRESHOLDS_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_AUDIT_THRESHOLDS, sort_keys=True).encode("utf-8")
).hexdigest()

# Pre-registered Linear B clean multi-sign syllabic word regex (lowercase syllabograms, excludes UPPERCASE ideograms)
LB_WORD_RE = re.compile(r"^[a-z0-9*₂₃₄]+(?:-[a-z0-9*₂₃₄]+)+$")
LB_SERIES_RE = re.compile(r"^[A-Z]{2}\s+([A-Z][a-z]{0,2})(?:\(|$|\s|\d)")

# Core Minoan libation formula motifs (from Phase 6 LIBATION_SLOTS + canonical stems)
LIBATION_MOTIFS: tuple[tuple[str, ...], ...] = (
    ("A", "TA", "I"),
    ("*301", "WA"),
    ("TA", "NA", "I"),
    ("A", "NA", "TI"),
    ("DI", "KI"),
    ("I", "DA"),
    ("JA", "SU", "MA"),
    ("TU", "RU", "SA"),
    ("SA", "SA", "RA"),
    ("SA", "RA", "ME"),
    ("SA", "SA"),
    ("KA", "NA"),
    ("U", "NA"),
    ("RU", "KA"),
    ("I", "PI"),
    ("PI", "NA"),
    ("NA", "MA"),
    ("NA", "MI"),
    ("SI", "RU"),
    ("RU", "TE"),
    ("U", "TI", "NU"),
)


def _support_bucket_legacy_pre_audit(rec: dict[str, Any]) -> str:
    """Pre-audit Phase 11 classifier retained strictly to reproduce and document the Zakros ZA bug."""
    meta = rec.get("metadata") or {}
    sup = str(meta.get("support") or "").strip().lower()
    iid = str(rec.get("inscription_id") or "")
    if "stone" in sup or "za" in iid.lower():
        return "stone_ritual"
    if "tablet" in sup or "lames" in sup or "bar" in sup:
        return "clay_tablet"
    if "nodule" in sup or "roundel" in sup or "sealing" in sup:
        return "nodule_roundel"
    return "other"


def _support_bucket_corrected(rec: dict[str, Any]) -> str:
    """Corrected physical support classifier (now live in `internal_structure._support_bucket`)."""
    return _support_bucket(rec)


def is_libation_formula_word(word: str) -> bool:
    """Deterministic predicate identifying Minoan stone libation-formula words & variants.

    Uses Phase 6 ``LIBATION_SLOTS`` (fixed slots S1, S2, S4, S5, S6, S7) plus the
    contiguous core libation motifs. Zero manual post-hoc cherry-picking.
    """
    parts = tuple(word.split("-"))
    if len(parts) < 2:
        return False
    # 1. Exact contiguous core libation motif
    for motif in LIBATION_MOTIFS:
        ml = len(motif)
        if any(parts[i : i + ml] == motif for i in range(len(parts) - ml + 1)):
            return True
    # 2. Phase 6 Needleman-Wunsch fixed-slot emission match (excluding variable donor slot S3)
    for s_idx in range(len(LIBATION_SLOTS)):
        if s_idx == 2:
            continue
        if _slot_match_score(parts, s_idx) >= 0.75:
            return True
    return False


def _extract_linear_a_doc_words(records: list[dict[str, Any]]) -> list[list[str]]:
    out: list[list[str]] = []
    for rec in records:
        seq = [
            w
            for tok in (rec.get("transliterated_tokens") or [])
            if (w := _extract_word_for_role(tok)) is not None
        ]
        out.append(seq)
    return out


def _extract_linear_b_doc_words(records: list[dict[str, Any]]) -> list[list[str]]:
    out: list[list[str]] = []
    for rec in records:
        seq: list[str] = []
        for tok in rec.get("transliterated_tokens") or []:
            t = str(tok).strip().strip("[]().,;:•⟦⟧")
            if t and LB_WORD_RE.match(t):
                seq.append(t)
        out.append(seq)
    return out


def _allocate_proportional_counts(site_totals: dict[str, int], target_total: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of ``target_total`` across sites."""
    grand = sum(site_totals.values())
    if grand == 0 or target_total == 0:
        return {s: 0 for s in site_totals}
    raw = {s: (cnt * target_total) / grand for s, cnt in site_totals.items()}
    floors = {s: min(site_totals[s], int(np.floor(v))) for s, v in raw.items()}
    rem = target_total - sum(floors.values())
    order = sorted(site_totals.keys(), key=lambda s: (-(raw[s] - floors[s]), s))
    for s in order:
        if rem <= 0:
            break
        if floors[s] < site_totals[s]:
            floors[s] += 1
            rem -= 1
    return floors


def _z_and_p_low(obs: float, null_vals: np.ndarray) -> tuple[float, float, float, float]:
    """Return (z_score, p_one_sided_le, null_mean, null_std) for testing obs <= null."""
    mu = float(np.mean(null_vals))
    sd = float(np.std(null_vals, ddof=1)) if len(null_vals) > 1 else 0.0
    z = (obs - mu) / sd if sd > 1e-12 else (0.0 if abs(obs - mu) < 1e-12 else float(np.sign(obs - mu) * 50.0))
    p_low = float((np.sum(null_vals <= obs + 1e-12) + 1) / (len(null_vals) + 1))
    return float(z), p_low, mu, sd


# =============================================================================
# AUDIT 1: OVERLAP NULL (1,000 SITE-STRATIFIED SPLITS + LINEAR B REFERENCE)
# =============================================================================


def _run_site_stratified_overlap_null(
    doc_word_sets: list[set[str]],
    doc_sites: list[str],
    n_a: int,
    n_b: int,
    obs_shared: int,
    n_splits: int,
    rng: np.random.Generator,
    matched_site_counts_a: Counter[str] | None = None,
    matched_site_counts_b: Counter[str] | None = None,
) -> dict[str, Any]:
    """Run ``n_splits`` disjoint draws of sizes (n_a, n_b) stratified by site."""
    site_to_indices: dict[str, np.ndarray] = {}
    tmp: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(doc_sites):
        tmp[s].append(i)
    for s, idxs in tmp.items():
        site_to_indices[s] = np.array(idxs, dtype=np.int32)

    site_totals = {s: len(idxs) for s, idxs in site_to_indices.items()}

    if matched_site_counts_a is not None and matched_site_counts_b is not None:
        # Observed-site-matched draw: preserve exact site mix of Group A and Group B
        counts_a = {s: int(matched_site_counts_a.get(s, 0)) for s in site_totals}
        counts_b = {s: int(matched_site_counts_b.get(s, 0)) for s in site_totals}
        mode = "observed_site_matched"
    else:
        # Proportional site-stratified draw: allocate n_a + n_b proportionally, then split proportionally
        tot_ab = _allocate_proportional_counts(site_totals, n_a + n_b)
        counts_a = _allocate_proportional_counts(tot_ab, n_a)
        counts_b = {s: tot_ab[s] - counts_a[s] for s in site_totals}
        mode = "proportional_site_stratified"

    # Pre-filter active sites
    active_sites = [s for s in sorted(site_totals.keys()) if counts_a[s] > 0 or counts_b[s] > 0]
    null_shared = np.empty(n_splits, dtype=np.float64)
    null_jaccard = np.empty(n_splits, dtype=np.float64)
    null_a_vocab = np.empty(n_splits, dtype=np.float64)
    null_b_vocab = np.empty(n_splits, dtype=np.float64)

    for b in range(n_splits):
        vocab_a: set[str] = set()
        vocab_b: set[str] = set()
        for s in active_sites:
            ka = counts_a[s]
            kb = counts_b[s]
            idxs = site_to_indices[s]
            n_s = len(idxs)
            need = ka + kb
            if need <= n_s:
                chosen = rng.choice(idxs, size=need, replace=False)
                a_sel = chosen[:ka]
                b_sel = chosen[ka:]
            else:
                # Fallback only if a site's requested a+b exceeds total docs (should not occur)
                a_sel = rng.choice(idxs, size=min(ka, n_s), replace=False)
                b_sel = rng.choice(idxs, size=min(kb, n_s), replace=False)
            for idx in a_sel:
                vocab_a.update(doc_word_sets[int(idx)])
            for idx in b_sel:
                vocab_b.update(doc_word_sets[int(idx)])
        inter = len(vocab_a & vocab_b)
        union = len(vocab_a | vocab_b)
        null_shared[b] = float(inter)
        null_jaccard[b] = float(inter / max(1, union))
        null_a_vocab[b] = float(len(vocab_a))
        null_b_vocab[b] = float(len(vocab_b))

    z_val, p_low, mu, sd = _z_and_p_low(float(obs_shared), null_shared)
    q025, q50, q975 = np.quantile(null_shared, [0.025, 0.50, 0.975])
    return {
        "mode": mode,
        "n_splits": n_splits,
        "group_sizes": [int(n_a), int(n_b)],
        "observed_shared_words": int(obs_shared),
        "expected_shared_mean": round(mu, 2),
        "expected_shared_std": round(sd, 2),
        "expected_shared_median": round(float(q50), 2),
        "expected_shared_95pct_interval": [round(float(q025), 2), round(float(q975), 2)],
        "expected_jaccard_mean": round(float(np.mean(null_jaccard)), 4),
        "expected_group_a_vocab_mean": round(float(np.mean(null_a_vocab)), 1),
        "expected_group_b_vocab_mean": round(float(np.mean(null_b_vocab)), 1),
        "z_score": round(z_val, 2),
        "p_one_sided_le": round(p_low, 6),
    }


def audit_overlap_null(
    la_records: list[dict[str, Any]],
    lb_records: list[dict[str, Any]],
    n_splits: int = 1000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Audit 1: 1,000 site-stratified overlap nulls on Linear A + Linear B religious/admin reference."""
    rng = np.random.default_rng(seed)
    cfg = PREREGISTERED_AUDIT_THRESHOLDS["overlap_null"]

    la_doc_words = _extract_linear_a_doc_words(la_records)
    la_doc_sets = [set(seq) for seq in la_doc_words]
    la_doc_sites = [str(r.get("site") or "Unknown") for r in la_records]

    def _eval_la_split(bucket_fn: Any, label: str) -> dict[str, Any]:
        st_idx = [
            i
            for i, r in enumerate(la_records)
            if bucket_fn(r) == "stone_ritual" and not _record_has_numerals(r)
        ]
        cl_idx = [
            i
            for i, r in enumerate(la_records)
            if bucket_fn(r) == "clay_tablet" and _record_has_numerals(r)
        ]
        st_vocab = set().union(*(la_doc_sets[i] for i in st_idx)) if st_idx else set()
        cl_vocab = set().union(*(la_doc_sets[i] for i in cl_idx)) if cl_idx else set()
        shared = sorted(st_vocab & cl_vocab)
        union_n = len(st_vocab | cl_vocab)
        st_sites = Counter(la_doc_sites[i] for i in st_idx)
        cl_sites = Counter(la_doc_sites[i] for i in cl_idx)
        shared_sites = sorted(set(st_sites.keys()) & set(cl_sites.keys()))

        prop_null = _run_site_stratified_overlap_null(
            la_doc_sets,
            la_doc_sites,
            n_a=len(st_idx),
            n_b=len(cl_idx),
            obs_shared=len(shared),
            n_splits=n_splits,
            rng=rng,
        )
        matched_null = _run_site_stratified_overlap_null(
            la_doc_sets,
            la_doc_sites,
            n_a=len(st_idx),
            n_b=len(cl_idx),
            obs_shared=len(shared),
            n_splits=n_splits,
            rng=rng,
            matched_site_counts_a=st_sites,
            matched_site_counts_b=cl_sites,
        )

        # Also evaluate overlap strictly within sites that contain BOTH stone and clay
        both_sites_set = set(shared_sites)
        st_shared_site_vocab = (
            set().union(*(la_doc_sets[i] for i in st_idx if la_doc_sites[i] in both_sites_set))
            if both_sites_set
            else set()
        )
        cl_shared_site_vocab = (
            set().union(*(la_doc_sets[i] for i in cl_idx if la_doc_sites[i] in both_sites_set))
            if both_sites_set
            else set()
        )

        prop_pass = (
            prop_null["p_one_sided_le"] < cfg["confirmed_p_low_lt"]
            and prop_null["z_score"] <= cfg["confirmed_z_le"]
        )
        matched_pass = (
            matched_null["p_one_sided_le"] < cfg["confirmed_p_low_lt"]
            and matched_null["z_score"] <= cfg["confirmed_z_le"]
        )
        if prop_pass and matched_pass:
            verdict = "CONFIRMED"
            interpretation = "Significantly lower than both proportional site-stratified null and site-matched null."
        elif prop_pass:
            verdict = "SUGGESTIVE"
            interpretation = (
                "Lower than proportional site-stratified splits, but largely explained by "
                "near-disjoint site geography when matching actual stone vs. clay site counts."
            )
        else:
            verdict = "NULL"
            interpretation = "Observed shared-word count does not fall significantly below site-stratified random splits."

        return {
            "label": label,
            "n_stone_docs": len(st_idx),
            "n_clay_docs": len(cl_idx),
            "stone_unique_words": len(st_vocab),
            "clay_unique_words": len(cl_vocab),
            "observed_shared_words": len(shared),
            "shared_words": shared,
            "observed_jaccard": round(len(shared) / max(1, union_n), 4),
            "stone_site_count": len(st_sites),
            "clay_site_count": len(cl_sites),
            "overlapping_sites": shared_sites,
            "overlapping_site_vocab_counts": {
                "stone_words_in_shared_sites": len(st_shared_site_vocab),
                "clay_words_in_shared_sites": len(cl_shared_site_vocab),
                "shared_words_in_shared_sites": sorted(st_shared_site_vocab & cl_shared_site_vocab),
            },
            "proportional_site_stratified_null": prop_null,
            "observed_site_matched_null": matched_null,
            "proportional_gate_passed": prop_pass,
            "site_matched_gate_passed": matched_pass,
            "verdict": verdict,
            "interpretation": interpretation,
        }

    la_published = _eval_la_split(_support_bucket_legacy_pre_audit, "published_phase11_90_vs_322")
    la_corrected = _eval_la_split(_support_bucket_corrected, "corrected_true_support_no_zakros_bug")

    # Document exact Zakros ZA* bug inventory
    zakros_misclassified = [
        {
            "inscription_id": str(r.get("inscription_id") or ""),
            "site": str(r.get("site") or ""),
            "support": str((r.get("metadata") or {}).get("support") or ""),
            "has_numerals": _record_has_numerals(r),
        }
        for r in la_records
        if _support_bucket_legacy_pre_audit(r) == "stone_ritual"
        and _support_bucket_corrected(r) != "stone_ritual"
    ]

    # Linear B Reference: Religious offering series (Fp, Fs, Fr, Gg, Tn) vs. Administrative tablets
    rel_series = set(cfg["linear_b_religious_series"])
    lb_doc_words = _extract_linear_b_doc_words(lb_records)
    lb_doc_sets = [set(seq) for seq in lb_doc_words]
    lb_doc_sites = [str(r.get("site") or "Unknown") for r in lb_records]

    lb_rel_idx: list[int] = []
    lb_admin_idx: list[int] = []
    for i, r in enumerate(lb_records):
        lbl = str((r.get("metadata") or {}).get("label") or "")
        m = LB_SERIES_RE.match(lbl)
        ser = m.group(1) if m else ""
        if ser in rel_series:
            lb_rel_idx.append(i)
        elif ser not in {"", "X", "Xd", "Xn", "Z"}:
            # Exclude unclassified fragments (X/Xd/Xn) and stirrup-jar painted labels (Z)
            lb_admin_idx.append(i)

    lb_rel_vocab = set().union(*(lb_doc_sets[i] for i in lb_rel_idx))
    lb_admin_vocab = set().union(*(lb_doc_sets[i] for i in lb_admin_idx))
    lb_shared_full = sorted(lb_rel_vocab & lb_admin_vocab)
    lb_rel_sites = Counter(lb_doc_sites[i] for i in lb_rel_idx)
    lb_admin_sites = Counter(lb_doc_sites[i] for i in lb_admin_idx)

    # Linear B downsampled to Linear A's EXACT 90 / 322 tablet scale (100 random subsamples of real LB rel/admin)
    lb_ds_shared = np.empty(100, dtype=np.float64)
    lb_ds_jaccard = np.empty(100, dtype=np.float64)
    lb_ds_rel_v = np.empty(100, dtype=np.float64)
    lb_ds_adm_v = np.empty(100, dtype=np.float64)
    lb_rel_arr = np.array(lb_rel_idx, dtype=np.int32)
    lb_adm_arr = np.array(lb_admin_idx, dtype=np.int32)
    for k in range(100):
        sel_r = rng.choice(lb_rel_arr, size=min(90, len(lb_rel_arr)), replace=False)
        sel_a = rng.choice(lb_adm_arr, size=min(322, len(lb_adm_arr)), replace=False)
        vr = set().union(*(lb_doc_sets[int(i)] for i in sel_r))
        va = set().union(*(lb_doc_sets[int(i)] for i in sel_a))
        inter = len(vr & va)
        lb_ds_shared[k] = float(inter)
        lb_ds_jaccard[k] = float(inter / max(1, len(vr | va)))
        lb_ds_rel_v[k] = float(len(vr))
        lb_ds_adm_v[k] = float(len(va))

    # Linear B 1,000 site-stratified random splits at BOTH full size (116/3989) and Linear A scale (90/322)
    # Use the union pool of classified LB tablets (religious + administrative)
    lb_pool_idx = lb_rel_idx + lb_admin_idx
    lb_pool_sets = [lb_doc_sets[i] for i in lb_pool_idx]
    lb_pool_sites = [lb_doc_sites[i] for i in lb_pool_idx]

    lb_null_90_322_prop = _run_site_stratified_overlap_null(
        lb_pool_sets,
        lb_pool_sites,
        n_a=90,
        n_b=322,
        obs_shared=int(round(float(np.mean(lb_ds_shared)))),
        n_splits=n_splits,
        rng=rng,
    )
    lb_null_full_matched = _run_site_stratified_overlap_null(
        lb_pool_sets,
        lb_pool_sites,
        n_a=len(lb_rel_idx),
        n_b=len(lb_admin_idx),
        obs_shared=len(lb_shared_full),
        n_splits=n_splits,
        rng=rng,
        matched_site_counts_a=lb_rel_sites,
        matched_site_counts_b=lb_admin_sites,
    )

    return {
        "n_splits": n_splits,
        "zakros_support_bug_finding": {
            "n_misclassified_zakros_records": len(zakros_misclassified),
            "n_numeral_free_dumped_into_stone_90": sum(1 for x in zakros_misclassified if not x["has_numerals"]),
            "n_with_numerals_excluded_from_clay_322": sum(1 for x in zakros_misclassified if x["has_numerals"]),
            "explanation": (
                "Phase 11's `_support_bucket` used `'za' in iid.lower()`, which matched the Zakros site "
                "prefix `ZA` (52 clay tablets/nodules/labels) instead of case-sensitive `Za` stone libation tables."
            ),
            "sample_records": zakros_misclassified[:10],
        },
        "linear_a_published_90_322": la_published,
        "linear_a_corrected_true_support": la_corrected,
        "linear_b_reference": {
            "religious_series": sorted(rel_series),
            "n_religious_tablets": len(lb_rel_idx),
            "n_administrative_tablets": len(lb_admin_idx),
            "religious_sites": dict(lb_rel_sites.most_common()),
            "religious_unique_words": len(lb_rel_vocab),
            "administrative_unique_words": len(lb_admin_vocab),
            "full_observed_shared_words": len(lb_shared_full),
            "full_observed_jaccard": round(
                len(lb_shared_full) / max(1, len(lb_rel_vocab | lb_admin_vocab)), 4
            ),
            "full_site_matched_null": lb_null_full_matched,
            "downsampled_90_322_observed": {
                "n_subsamples": 100,
                "mean_shared_words": round(float(np.mean(lb_ds_shared)), 2),
                "std_shared_words": round(float(np.std(lb_ds_shared, ddof=1)), 2),
                "mean_jaccard": round(float(np.mean(lb_ds_jaccard)), 4),
                "mean_rel_vocab": round(float(np.mean(lb_ds_rel_v)), 1),
                "mean_admin_vocab": round(float(np.mean(lb_ds_adm_v)), 1),
            },
            "downsampled_90_322_proportional_site_null": lb_null_90_322_prop,
            "sample_shared_words": lb_shared_full[:20],
        },
    }


# =============================================================================
# AUDIT 2: WORD LENGTH (UNIQUE TYPES + EXCLUDING LIBATION-FORMULA WORDS)
# =============================================================================


def _compare_word_lengths(
    stone_words: list[str],
    clay_words: list[str],
    n_permutations: int,
    rng: np.random.Generator,
    label: str,
) -> dict[str, Any]:
    """Compare unique word-type syllable lengths with Mann-Whitney U + permutation test."""
    st_lens = np.array([len(w.split("-")) for w in stone_words], dtype=np.float64)
    cl_lens = np.array([len(w.split("-")) for w in clay_words], dtype=np.float64)
    if len(st_lens) == 0 or len(cl_lens) == 0:
        return {"label": label, "n_stone_types": len(st_lens), "n_clay_types": len(cl_lens), "verdict": "NULL"}

    mw_two = mannwhitneyu(st_lens, cl_lens, alternative="two-sided")
    mw_gt = mannwhitneyu(st_lens, cl_lens, alternative="greater")

    obs_diff = float(np.mean(st_lens) - np.mean(cl_lens))
    combined = np.concatenate([st_lens, cl_lens])
    n_st = len(st_lens)
    null_diffs = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        perm = rng.permutation(len(combined))
        null_diffs[b] = float(np.mean(combined[perm[:n_st]]) - np.mean(combined[perm[n_st:]]))

    perm_z, perm_p_gt, null_mu, null_sd = _z_and_p(obs_diff, null_diffs)
    perm_p_two = float((np.sum(np.abs(null_diffs) >= abs(obs_diff) - 1e-12) + 1) / (n_permutations + 1))

    cfg = PREREGISTERED_AUDIT_THRESHOLDS["length_test"]
    passed = (
        float(mw_two.pvalue) < cfg["confirmed_mw_p_lt"]
        and perm_p_two < cfg["confirmed_perm_p_lt"]
        and perm_z >= cfg["confirmed_z_ge"]
    )
    return {
        "label": label,
        "n_stone_types": int(len(st_lens)),
        "n_clay_types": int(len(cl_lens)),
        "stone_mean_syllables": round(float(np.mean(st_lens)), 3),
        "stone_median_syllables": round(float(np.median(st_lens)), 2),
        "clay_mean_syllables": round(float(np.mean(cl_lens)), 3),
        "clay_median_syllables": round(float(np.median(cl_lens)), 2),
        "diff_stone_minus_clay": round(obs_diff, 3),
        "mann_whitney_u": round(float(mw_two.statistic), 1),
        "mann_whitney_p_two_sided": float(f"{mw_two.pvalue:.6g}"),
        "mann_whitney_p_one_sided_gt": float(f"{mw_gt.pvalue:.6g}"),
        "perm_null_mean": round(null_mu, 4),
        "perm_null_std": round(null_sd, 4),
        "perm_z": round(perm_z, 2),
        "perm_p_one_sided_gt": round(perm_p_gt, 6),
        "perm_p_two_sided": round(perm_p_two, 6),
        "gate_passed": passed,
    }


def audit_word_length(
    la_records: list[dict[str, Any]],
    n_permutations: int = 2000,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Audit 2: Unique word-type syllable lengths, all words vs. excluding libation-formula words."""
    rng = np.random.default_rng(seed)
    la_doc_words = _extract_linear_a_doc_words(la_records)

    def _run_for_bucket(bucket_fn: Any, tag: str) -> dict[str, Any]:
        st_tokens: list[str] = []
        cl_tokens: list[str] = []
        for r, seq in zip(la_records, la_doc_words, strict=True):
            b = bucket_fn(r)
            hn = _record_has_numerals(r)
            if b == "stone_ritual" and not hn:
                st_tokens.extend(seq)
            elif b == "clay_tablet" and hn:
                cl_tokens.extend(seq)

        st_types = sorted(set(st_tokens))
        cl_types = sorted(set(cl_tokens))
        formula_excluded = sorted(w for w in st_types if is_libation_formula_word(w))
        st_types_no_formula = sorted(w for w in st_types if not is_libation_formula_word(w))
        cl_types_no_formula = sorted(w for w in cl_types if not is_libation_formula_word(w))

        res_all = _compare_word_lengths(st_types, cl_types, n_permutations, rng, f"{tag}_all_unique_types")
        res_no_form = _compare_word_lengths(
            st_types_no_formula, cl_types_no_formula, n_permutations, rng, f"{tag}_excluding_libation_formula"
        )

        # Token-weighted comparison for full transparency
        st_tok_mean = float(np.mean([len(w.split("-")) for w in st_tokens])) if st_tokens else 0.0
        cl_tok_mean = float(np.mean([len(w.split("-")) for w in cl_tokens])) if cl_tokens else 0.0

        if res_all["gate_passed"] and res_no_form["gate_passed"]:
            verdict = "CONFIRMED"
        elif res_all["gate_passed"]:
            verdict = "SUGGESTIVE"
        else:
            verdict = "NULL"

        return {
            "split": tag,
            "note_phase11_unit": "Phase 11 `analyze_ritual_vs_clay_grammar` already computed syllable lengths on unique word types (not tokens).",
            "token_weighted_reference": {
                "stone_token_count": len(st_tokens),
                "stone_token_mean_syllables": round(st_tok_mean, 3),
                "clay_token_count": len(cl_tokens),
                "clay_token_mean_syllables": round(cl_tok_mean, 3),
            },
            "all_unique_types": res_all,
            "excluding_libation_formula_types": res_no_form,
            "n_stone_formula_types_excluded": len(formula_excluded),
            "excluded_formula_words_sample": formula_excluded[:30],
            "verdict": verdict,
        }

    return {
        "n_permutations": n_permutations,
        "published_90_322": _run_for_bucket(_support_bucket_legacy_pre_audit, "published_90_322"),
        "corrected_true_support": _run_for_bucket(_support_bucket_corrected, "corrected_true_support"),
    }


# =============================================================================
# AUDIT 3: STONE AFFIX TEST (EXCLUDING FORMULA WORDS + COLLAPSING JA-/A- VARIANTS)
# =============================================================================


def _collapse_ja_a_variants(words: list[str]) -> tuple[list[str], list[dict[str, Any]]]:
    """Collapse orthographic/prefix JA-/A- variants onto one canonical type per stem.

    Two words belong to the same JA-/A- variant family if stripping a leading ``JA-``
    or ``A-`` yields an identical stem of >=2 signs (e.g. ``JA-SA-SA-RA-ME`` /
    ``A-SA-SA-RA-ME`` / ``SA-SA-RA-ME``; ``JA-DI-KI-TU`` / ``A-DI-KI-TU``;
    ``JA-TA-I-*301-WA-JA`` / ``A-TA-I-*301-WA-JA``). Also normalizes any remaining
    ``JA-``/``A-`` prefix pair sharing the same stem to a single representative.
    """
    stem_groups: dict[str, list[str]] = defaultdict(list)
    for w in sorted(set(words)):
        parts = w.split("-")
        stem = "-".join(parts[1:]) if len(parts) >= 3 and parts[0] in {"JA", "A"} else w
        stem_groups[stem].append(w)

    collapsed: list[str] = []
    merged_groups: list[dict[str, Any]] = []
    for stem, members in sorted(stem_groups.items()):
        # Choose bare stem if attested, else deterministic shortest / lexicographically first member
        rep = stem if stem in members else sorted(members, key=lambda x: (len(x.split("-")), x))[0]
        collapsed.append(rep)
        if len(members) > 1:
            merged_groups.append({"canonical": rep, "collapsed_variants": sorted(members)})
    return sorted(set(collapsed)), merged_groups


def audit_stone_affixes(
    la_records: list[dict[str, Any]],
    n_permutations: int = 2000,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Audit 3: Stone prefix/suffix productivity excluding formula words & collapsing JA-/A- variants."""
    rng = np.random.default_rng(seed)
    cfg = PREREGISTERED_AUDIT_THRESHOLDS["affix_test"]
    la_doc_words = _extract_linear_a_doc_words(la_records)

    def _run_suite(bucket_fn: Any, tag: str) -> dict[str, Any]:
        st_vocab = sorted(
            {
                w
                for r, seq in zip(la_records, la_doc_words, strict=True)
                if bucket_fn(r) == "stone_ritual" and not _record_has_numerals(r)
                for w in seq
            }
        )
        no_formula = sorted(w for w in st_vocab if not is_libation_formula_word(w))
        ja_a_collapsed, merged_all = _collapse_ja_a_variants(st_vocab)
        strict_both, merged_no_form = _collapse_ja_a_variants(no_formula)
        # Also test dropping all JA-/A- initial words from the non-formula set to see if ANY other prefix drives signal
        strict_no_ja_a_class = [w for w in strict_both if w.split("-")[0] not in {"JA", "A"}]

        r_base = _subcorpus_affix_productivity(st_vocab, n_permutations=n_permutations, rng=rng)
        r_no_form = _subcorpus_affix_productivity(no_formula, n_permutations=n_permutations, rng=rng)
        r_ja_a = _subcorpus_affix_productivity(ja_a_collapsed, n_permutations=n_permutations, rng=rng)
        r_strict = _subcorpus_affix_productivity(strict_both, n_permutations=n_permutations, rng=rng)
        r_no_ja_a_cls = _subcorpus_affix_productivity(strict_no_ja_a_class, n_permutations=n_permutations, rng=rng)

        def _passes_prefix(res: dict[str, Any]) -> bool:
            return res["prefix_p_raw"] < cfg["confirmed_p_lt"] and res["prefix_z"] >= cfg["confirmed_z_ge"]

        base_pass = _passes_prefix(r_base)
        strict_pass = _passes_prefix(r_strict)
        if base_pass and strict_pass:
            verdict = "CONFIRMED"
        elif base_pass and (r_strict["prefix_p_raw"] < 0.05 or _passes_prefix(r_ja_a) or _passes_prefix(r_no_form)):
            verdict = "SUGGESTIVE"
        elif base_pass:
            verdict = "NULL"
        else:
            verdict = "NULL"

        return {
            "split": tag,
            "baseline_all_stone": r_base,
            "excluding_formula_words": r_no_form,
            "collapsing_ja_a_variants": {
                **r_ja_a,
                "n_variant_families_collapsed": len(merged_all),
                "collapsed_families": merged_all,
            },
            "strict_excluding_formula_and_collapsing_ja_a": {
                **r_strict,
                "n_variant_families_collapsed": len(merged_no_form),
                "collapsed_families": merged_no_form,
            },
            "strict_plus_excluding_all_ja_a_initials": r_no_ja_a_cls,
            "baseline_prefix_passed": base_pass,
            "strict_prefix_passed": strict_pass,
            "verdict": verdict,
        }

    return {
        "n_permutations": n_permutations,
        "published_90_322": _run_suite(_support_bucket_legacy_pre_audit, "published_90_322"),
        "corrected_true_support": _run_suite(_support_bucket_corrected, "corrected_true_support"),
    }


# =============================================================================
# AUDIT 4 & 5: ROLE CLUSTERS (HOLDOUT, 100-BOOTSTRAP ARI, SHUFFLE NULL, ABLATION)
#              & COVERAGE OF THE 958 CLEAN LEXICAL WORDS
# =============================================================================


def _build_word_feature_table(
    records: list[dict[str, Any]],
    bucket_fn: Any,
) -> tuple[dict[str, np.ndarray], Counter[str]]:
    """Compute per-word mean feature vectors (all 19 FEATURE_NAMES) from a given list of records."""
    word_counts: Counter[str] = Counter()
    word_feat_sums: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(FEATURE_NAMES), dtype=np.float64))

    for rec in records:
        bucket = bucket_fn(rec)
        has_num = _record_has_numerals(rec)
        tokens = rec.get("transliterated_tokens") or []
        lines = rec.get("lines") or ([tokens] if tokens else [])

        doc_slots: set[str] = set()
        for tok in tokens:
            for sl in classify_logogram_slot(tok):
                doc_slots.add(sl)

        flat: list[tuple[str, int, int, int]] = []
        for l_idx, line_toks in enumerate(lines):
            llen = len(line_toks)
            for p_idx, tok in enumerate(line_toks):
                flat.append((tok, l_idx, p_idx, llen))

        n_flat = len(flat)
        for idx, (tok, l_idx, p_idx, llen) in enumerate(flat):
            w = _extract_word_for_role(tok)
            if w is None:
                continue
            word_counts[w] += 1

            line_initial = 1.0 if p_idx == 0 else 0.0
            line_final = 1.0 if (llen > 1 and p_idx == llen - 1) else 0.0
            line_medial = 1.0 if (not line_initial and not line_final) else 0.0
            tablet_header = 1.0 if (l_idx == 0 and p_idx <= 1) else 0.0

            foll_num = 1.0 if any(
                _is_numeral_token(flat[j][0]) for j in range(idx + 1, min(n_flat, idx + 3))
            ) else 0.0
            prec_num = 1.0 if any(
                _is_numeral_token(flat[j][0]) for j in range(max(0, idx - 2), idx)
            ) else 0.0

            num_free = 0.0 if has_num else 1.0
            is_stone = 1.0 if bucket == "stone_ritual" else 0.0
            is_clay = 1.0 if bucket == "clay_tablet" else 0.0
            is_nod = 1.0 if bucket == "nodule_roundel" else 0.0

            local_slots: set[str] = set()
            for j in range(max(0, idx - 3), min(n_flat, idx + 4)):
                if j == idx:
                    continue
                for sl in classify_logogram_slot(flat[j][0]):
                    local_slots.add(sl)

            co_vec = [
                1.0 if (k in local_slots) else (0.5 if k in doc_slots else 0.0)
                for k in COMMODITY_KEYS
            ]
            n_syl = float(len(w.split("-")))

            vec = np.array(
                [
                    line_initial,
                    line_medial,
                    line_final,
                    tablet_header,
                    foll_num,
                    prec_num,
                    num_free,
                    is_stone,
                    is_clay,
                    is_nod,
                    *co_vec,
                    n_syl,
                ],
                dtype=np.float64,
            )
            word_feat_sums[w] += vec

    word_means = {w: word_feat_sums[w] / c for w, c in word_counts.items()}
    return word_means, word_counts


def _precompute_record_word_sums(
    records: list[dict[str, Any]],
    bucket_fn: Any,
) -> tuple[list[dict[str, tuple[int, np.ndarray]]], list[str], dict[str, int]]:
    """Precompute per-record word (count, feature_sum) dicts for ultra-fast 100x inscription bootstrapping."""
    per_doc: list[dict[str, tuple[int, np.ndarray]]] = []
    vocab_set: set[str] = set()

    for rec in records:
        bucket = bucket_fn(rec)
        has_num = _record_has_numerals(rec)
        tokens = rec.get("transliterated_tokens") or []
        lines = rec.get("lines") or ([tokens] if tokens else [])

        doc_slots: set[str] = set()
        for tok in tokens:
            for sl in classify_logogram_slot(tok):
                doc_slots.add(sl)

        flat: list[tuple[str, int, int, int]] = []
        for l_idx, line_toks in enumerate(lines):
            llen = len(line_toks)
            for p_idx, tok in enumerate(line_toks):
                flat.append((tok, l_idx, p_idx, llen))

        n_flat = len(flat)
        doc_map: dict[str, list[Any]] = {}
        for idx, (tok, l_idx, p_idx, llen) in enumerate(flat):
            w = _extract_word_for_role(tok)
            if w is None:
                continue
            vocab_set.add(w)
            line_initial = 1.0 if p_idx == 0 else 0.0
            line_final = 1.0 if (llen > 1 and p_idx == llen - 1) else 0.0
            line_medial = 1.0 if (not line_initial and not line_final) else 0.0
            tablet_header = 1.0 if (l_idx == 0 and p_idx <= 1) else 0.0
            foll_num = 1.0 if any(
                _is_numeral_token(flat[j][0]) for j in range(idx + 1, min(n_flat, idx + 3))
            ) else 0.0
            prec_num = 1.0 if any(
                _is_numeral_token(flat[j][0]) for j in range(max(0, idx - 2), idx)
            ) else 0.0
            num_free = 0.0 if has_num else 1.0
            is_stone = 1.0 if bucket == "stone_ritual" else 0.0
            is_clay = 1.0 if bucket == "clay_tablet" else 0.0
            is_nod = 1.0 if bucket == "nodule_roundel" else 0.0

            local_slots: set[str] = set()
            for j in range(max(0, idx - 3), min(n_flat, idx + 4)):
                if j == idx:
                    continue
                for sl in classify_logogram_slot(flat[j][0]):
                    local_slots.add(sl)
            co_vec = [
                1.0 if (k in local_slots) else (0.5 if k in doc_slots else 0.0)
                for k in COMMODITY_KEYS
            ]
            n_syl = float(len(w.split("-")))
            vec = np.array(
                [
                    line_initial,
                    line_medial,
                    line_final,
                    tablet_header,
                    foll_num,
                    prec_num,
                    num_free,
                    is_stone,
                    is_clay,
                    is_nod,
                    *co_vec,
                    n_syl,
                ],
                dtype=np.float64,
            )
            if w not in doc_map:
                doc_map[w] = [1, vec]
            else:
                doc_map[w][0] += 1
                doc_map[w][1] = doc_map[w][1] + vec
        per_doc.append({w: (c, v) for w, (c, v) in doc_map.items()})

    vocab = sorted(vocab_set)
    w2i = {w: i for i, w in enumerate(vocab)}
    return per_doc, vocab, w2i


def _site_stratified_holdout_split(
    records: list[dict[str, Any]],
    holdout_fraction: float,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Split record indices into (train_idx, holdout_idx) stratified by archaeological site."""
    site_groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        site_groups[str(r.get("site") or "Unknown")].append(i)

    train_idx: list[int] = []
    holdout_idx: list[int] = []
    small_pool: list[int] = []

    for site in sorted(site_groups.keys()):
        idxs = list(site_groups[site])
        rng.shuffle(idxs)
        if len(idxs) >= 5:
            n_h = max(1, int(round(len(idxs) * holdout_fraction)))
            holdout_idx.extend(idxs[:n_h])
            train_idx.extend(idxs[n_h:])
        else:
            small_pool.extend(idxs)

    # Split tiny sites (<5 inscriptions) proportionally to preserve exact 20% holdout size
    if small_pool:
        rng.shuffle(small_pool)
        n_h_small = int(round(len(small_pool) * holdout_fraction))
        holdout_idx.extend(small_pool[:n_h_small])
        train_idx.extend(small_pool[n_h_small:])

    return sorted(train_idx), sorted(holdout_idx)


def _hungarian_align_labels(ref_labels: np.ndarray, cand_labels: np.ndarray, k: int) -> np.ndarray:
    """Relabel ``cand_labels`` to maximally agree with ``ref_labels`` via linear_sum_assignment."""
    cm = np.zeros((k, k), dtype=np.int64)
    for r, c in zip(ref_labels, cand_labels, strict=True):
        cm[int(r), int(c)] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {int(col): int(row) for row, col in zip(row_ind, col_ind, strict=True)}
    return np.array([mapping.get(int(c), int(c)) for c in cand_labels], dtype=np.int32)


def _evaluate_clustering_config(
    records: list[dict[str, Any]],
    bucket_fn: Any,
    feature_indices: list[int],
    feature_names_used: list[str],
    train_idx: list[int],
    holdout_idx: list[int],
    config_name: str,
    rng: np.random.Generator,
    n_clusters: int = 5,
    min_recurring_freq: int = 2,
    n_bootstraps: int = 100,
    n_shuffle_nulls: int = 1000,
    reference_labels_for_ablation: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Run Holdout + 100-Bootstrap ARI + Shuffled-Column Null + Coverage on one feature configuration."""
    cfg_r = PREREGISTERED_AUDIT_THRESHOLDS["role_clusters"]
    cfg_c = PREREGISTERED_AUDIT_THRESHOLDS["coverage"]

    # 1. Full-corpus reference fit
    per_doc, all_vocab, w2i = _precompute_record_word_sums(records, bucket_fn)
    n_docs = len(records)
    n_vocab = len(all_vocab)
    n_feat_all = len(FEATURE_NAMES)

    # Dense per-doc accumulation helper (fast)
    full_counts = np.zeros(n_vocab, dtype=np.int32)
    full_sums = np.zeros((n_vocab, n_feat_all), dtype=np.float64)
    for d_map in per_doc:
        for w, (c, v) in d_map.items():
            wi = w2i[w]
            full_counts[wi] += c
            full_sums[wi] += v

    rec_mask = full_counts >= min_recurring_freq
    rec_word_ids = np.where(rec_mask)[0]
    rec_words = [all_vocab[int(i)] for i in rec_word_ids]
    n_rec = len(rec_words)

    X_all_raw = (full_sums / np.maximum(full_counts[:, None], 1))[:, feature_indices]
    X_rec_raw = X_all_raw[rec_word_ids]

    scaler_full = StandardScaler()
    X_rec_std = scaler_full.fit_transform(X_rec_raw)
    km_full = KMeans(n_clusters=n_clusters, n_init=30, random_state=int(rng.integers(0, 2**31 - 1)))
    ref_labels = km_full.fit_predict(X_rec_std)
    obs_sil = float(silhouette_score(X_rec_std, ref_labels))

    ref_word_to_label = {rec_words[i]: int(ref_labels[i]) for i in range(n_rec)}

    # Full-vocab projection & centroid margins
    X_all_std = scaler_full.transform(X_all_raw)
    dists_all = km_full.transform(X_all_std)
    nearest_all = np.argmin(dists_all, axis=1)
    sorted_d = np.sort(dists_all, axis=1)
    margins_all = sorted_d[:, 1] - sorted_d[:, 0]

    # 2. Shuffled feature-column null (N=1,000)
    null_sils = np.empty(n_shuffle_nulls, dtype=np.float64)
    n_f = X_rec_std.shape[1]
    for b in range(n_shuffle_nulls):
        X_shuf = np.empty_like(X_rec_std)
        for j in range(n_f):
            X_shuf[:, j] = X_rec_std[rng.permutation(n_rec), j]
        km_n = KMeans(
            n_clusters=n_clusters, n_init=3, max_iter=60, random_state=int(rng.integers(0, 2**31 - 1))
        )
        lbl_n = km_n.fit_predict(X_shuf)
        null_sils[b] = float(silhouette_score(X_shuf, lbl_n)) if len(set(lbl_n)) >= 2 else 0.0
    shuf_z, shuf_p, shuf_mu, shuf_sd = _z_and_p(obs_sil, null_sils)
    shuffle_null_passed = (
        shuf_p < cfg_r["shuffle_sil_p_lt"] and shuf_z >= cfg_r["shuffle_sil_z_ge"]
    )

    # 3. 20% Site-Stratified Holdout Validation
    tr_counts = np.zeros(n_vocab, dtype=np.int32)
    tr_sums = np.zeros((n_vocab, n_feat_all), dtype=np.float64)
    for di in train_idx:
        for w, (c, v) in per_doc[di].items():
            wi = w2i[w]
            tr_counts[wi] += c
            tr_sums[wi] += v

    ho_counts = np.zeros(n_vocab, dtype=np.int32)
    ho_sums = np.zeros((n_vocab, n_feat_all), dtype=np.float64)
    for di in holdout_idx:
        for w, (c, v) in per_doc[di].items():
            wi = w2i[w]
            ho_counts[wi] += c
            ho_sums[wi] += v

    tr_rec_ids = np.where(tr_counts >= min_recurring_freq)[0]
    ho_any_ids = np.where(ho_counts >= 1)[0]
    ho_rec_ids = np.where(ho_counts >= min_recurring_freq)[0]
    overlap_ids = np.intersect1d(tr_rec_ids, ho_any_ids)
    overlap_rec_ids = np.intersect1d(tr_rec_ids, ho_rec_ids)

    X_tr_rec = (tr_sums[tr_rec_ids] / tr_counts[tr_rec_ids, None])[:, feature_indices]
    scaler_tr = StandardScaler()
    X_tr_std = scaler_tr.fit_transform(X_tr_rec)
    km_tr = KMeans(n_clusters=n_clusters, n_init=30, random_state=int(rng.integers(0, 2**31 - 1)))
    tr_labels = km_tr.fit_predict(X_tr_std)
    tr_id_to_lbl = {int(tr_rec_ids[i]): int(tr_labels[i]) for i in range(len(tr_rec_ids))}

    # Project holdout words (all holdout words & recurring holdout words) onto train centroids
    X_ho_all = (ho_sums[ho_any_ids] / ho_counts[ho_any_ids, None])[:, feature_indices]
    X_ho_all_std = scaler_tr.transform(X_ho_all)
    ho_all_pred = km_tr.predict(X_ho_all_std)
    ho_all_sil = float(silhouette_score(X_ho_all_std, ho_all_pred)) if len(set(ho_all_pred)) >= 2 else 0.0

    # Shuffled-column null for holdout silhouette (using frozen train centroids)
    ho_null_sils = np.empty(n_shuffle_nulls, dtype=np.float64)
    n_ho = len(ho_any_ids)
    for b in range(n_shuffle_nulls):
        X_hs = np.empty_like(X_ho_all_std)
        for j in range(n_f):
            X_hs[:, j] = X_ho_all_std[rng.permutation(n_ho), j]
        p_hs = km_tr.predict(X_hs)
        ho_null_sils[b] = float(silhouette_score(X_hs, p_hs)) if len(set(p_hs)) >= 2 else 0.0
    ho_sil_z, ho_sil_p, ho_sil_mu, ho_sil_sd = _z_and_p(ho_all_sil, ho_null_sils)

    # Cross-split role agreement (ARI) on words attested in BOTH train (count>=2) and holdout (count>=1)
    ho_id_to_pos = {int(wid): idx for idx, wid in enumerate(ho_any_ids)}
    ov_tr_lbls = np.array([tr_id_to_lbl[int(wid)] for wid in overlap_ids], dtype=np.int32)
    ov_ho_pred = np.array([ho_all_pred[ho_id_to_pos[int(wid)]] for wid in overlap_ids], dtype=np.int32)
    ho_overlap_ari = float(adjusted_rand_score(ov_tr_lbls, ov_ho_pred)) if len(overlap_ids) >= 5 else 0.0
    ho_exact_match_rate = float(np.mean(ov_tr_lbls == ov_ho_pred)) if len(overlap_ids) > 0 else 0.0

    # Permutation p-value for cross-split overlap ARI
    ov_null_aris = np.empty(1000, dtype=np.float64)
    for b in range(1000):
        ov_null_aris[b] = float(adjusted_rand_score(ov_tr_lbls, rng.permutation(ov_ho_pred)))
    ho_ari_z, ho_ari_p, ho_ari_mu, ho_ari_sd = _z_and_p(ho_overlap_ari, ov_null_aris)

    # Also compute overlap ARI strictly on words recurring >=2 in holdout too
    if len(overlap_rec_ids) >= 5:
        ov2_tr = np.array([tr_id_to_lbl[int(wid)] for wid in overlap_rec_ids], dtype=np.int32)
        ov2_ho = np.array([ho_all_pred[ho_id_to_pos[int(wid)]] for wid in overlap_rec_ids], dtype=np.int32)
        ho_overlap_rec_ari = float(adjusted_rand_score(ov2_tr, ov2_ho))
        ho_overlap_rec_match = float(np.mean(ov2_tr == ov2_ho))
    else:
        ho_overlap_rec_ari = 0.0
        ho_overlap_rec_match = 0.0

    holdout_passed = (
        ho_sil_p < cfg_r["holdout_sil_p_lt"]
        and ho_sil_z >= cfg_r["holdout_sil_z_ge"]
        and ho_overlap_ari >= cfg_r["holdout_overlap_ari_ge"]
        and ho_ari_p < cfg_r["holdout_overlap_ari_p_lt"]
    )

    # 4. Cluster Stability: 100 Inscription Bootstraps (ARI vs. Reference + Per-Word Consensus)
    boot_aris = np.empty(n_bootstraps, dtype=np.float64)
    word_boot_votes = np.zeros((n_vocab, n_clusters), dtype=np.int32)
    word_boot_seen = np.zeros(n_vocab, dtype=np.int32)

    rec_id_to_ref_lbl = {int(rec_word_ids[i]): int(ref_labels[i]) for i in range(n_rec)}

    for b in range(n_bootstraps):
        sample_docs = rng.integers(0, n_docs, size=n_docs)
        doc_mult = np.bincount(sample_docs, minlength=n_docs)
        b_counts = np.zeros(n_vocab, dtype=np.int32)
        b_sums = np.zeros((n_vocab, n_feat_all), dtype=np.float64)
        nz_docs = np.where(doc_mult > 0)[0]
        for di in nz_docs:
            mult = int(doc_mult[di])
            for w, (c, v) in per_doc[int(di)].items():
                wi = w2i[w]
                b_counts[wi] += c * mult
                b_sums[wi] += v * mult

        b_rec_ids = np.where(b_counts >= min_recurring_freq)[0]
        X_b_rec = (b_sums[b_rec_ids] / b_counts[b_rec_ids, None])[:, feature_indices]
        sc_b = StandardScaler()
        X_b_std = sc_b.fit_transform(X_b_rec)
        km_b = KMeans(n_clusters=n_clusters, n_init=10, random_state=int(rng.integers(0, 2**31 - 1)))
        b_lbls = km_b.fit_predict(X_b_std)

        # Overlap with full-corpus recurring words for ARI and Hungarian label alignment
        b_id_to_pos = {int(wid): pos for pos, wid in enumerate(b_rec_ids)}
        shared_ids = [int(wid) for wid in b_rec_ids if int(wid) in rec_id_to_ref_lbl]
        ref_sub = np.array([rec_id_to_ref_lbl[wid] for wid in shared_ids], dtype=np.int32)
        b_sub = np.array([b_lbls[b_id_to_pos[wid]] for wid in shared_ids], dtype=np.int32)
        boot_aris[b] = float(adjusted_rand_score(ref_sub, b_sub)) if len(shared_ids) >= 5 else 0.0

        # Align bootstrap cluster IDs to reference cluster IDs via Hungarian matching on shared recurring words
        cm = np.zeros((n_clusters, n_clusters), dtype=np.int64)
        for r_l, c_l in zip(ref_sub, b_sub, strict=True):
            cm[int(r_l), int(c_l)] += 1
        row_ind, col_ind = linear_sum_assignment(-cm)
        b_to_ref = {int(col): int(row) for row, col in zip(row_ind, col_ind, strict=True)}

        # Record aligned bootstrap votes for all words attested in this bootstrap
        b_seen_ids = np.where(b_counts >= 1)[0]
        X_b_seen = (b_sums[b_seen_ids] / b_counts[b_seen_ids, None])[:, feature_indices]
        b_seen_pred = km_b.predict(sc_b.transform(X_b_seen))
        for wid, raw_c in zip(b_seen_ids, b_seen_pred, strict=True):
            aligned_c = b_to_ref.get(int(raw_c), int(raw_c))
            word_boot_votes[int(wid), aligned_c] += 1
            word_boot_seen[int(wid)] += 1

    # Also compute 100 word-level bootstraps (resampling the 153 recurring words with replacement)
    word_boot_aris = np.empty(n_bootstraps, dtype=np.float64)
    for b in range(n_bootstraps):
        idx_w = rng.integers(0, n_rec, size=n_rec)
        uniq_w = np.unique(idx_w)
        X_wb = X_rec_std[idx_w]
        km_wb = KMeans(n_clusters=n_clusters, n_init=10, random_state=int(rng.integers(0, 2**31 - 1)))
        km_wb.fit(X_wb)
        pred_u = km_wb.predict(X_rec_std[uniq_w])
        word_boot_aris[b] = float(adjusted_rand_score(ref_labels[uniq_w], pred_u))

    boot_mean_ari = float(np.mean(boot_aris))
    boot_std_ari = float(np.std(boot_aris, ddof=1))
    boot_p05, boot_p50, boot_p95 = [float(x) for x in np.quantile(boot_aris, [0.05, 0.50, 0.95])]
    stability_passed = (
        boot_mean_ari >= cfg_r["stability_mean_ari_ge"]
        and boot_p05 >= cfg_r["stability_p05_ari_ge"]
    )

    # 5. Overall Verdict (Pre-registered: CONFIRMED only if ALL THREE pass!)
    if holdout_passed and stability_passed and shuffle_null_passed:
        verdict = "CONFIRMED"
    elif shuffle_null_passed:
        verdict = "SUGGESTIVE"
    else:
        verdict = "NULL"

    # 6. Coverage across all 958 clean lexical words
    confident_words: list[dict[str, Any]] = []
    n_recurring_ge2 = int(np.sum(full_counts >= 2))
    n_recurring_ge3 = int(np.sum(full_counts >= 3))
    n_hapax = int(np.sum(full_counts == 1))
    n_conf_ge2_cons80 = 0
    n_conf_ge2_cons70 = 0
    n_conf_ge3_strict = 0
    n_conf_with_holdout_match = 0
    n_conf_in_holdout = 0
    confident_by_cluster: Counter[int] = Counter()

    for wi in range(n_vocab):
        cnt = int(full_counts[wi])
        seen = int(word_boot_seen[wi])
        ref_c = int(nearest_all[wi])
        cons = float(word_boot_votes[wi, ref_c] / seen) if seen > 0 else 0.0
        marg = float(margins_all[wi])

        if cnt >= 2 and seen >= cfg_c["min_bootstraps_seen"] and cons >= 0.80:
            n_conf_ge2_cons80 += 1
        if cnt >= 2 and seen >= cfg_c["min_bootstraps_seen"] and cons >= 0.70 and marg >= cfg_c["min_centroid_margin"]:
            n_conf_ge2_cons70 += 1

        is_confident = (
            cnt >= cfg_c["min_word_count"]
            and seen >= cfg_c["min_bootstraps_seen"]
            and cons >= cfg_c["min_bootstrap_consensus"]
            and marg >= cfg_c["min_centroid_margin"]
        )
        if is_confident:
            confident_by_cluster[ref_c] += 1
            if cnt >= 3:
                n_conf_ge3_strict += 1
            in_ho = wi in ho_id_to_pos and wi in tr_id_to_lbl
            ho_match = None
            if in_ho:
                n_conf_in_holdout += 1
                ho_match = bool(tr_id_to_lbl[wi] == ho_all_pred[ho_id_to_pos[wi]])
                if ho_match:
                    n_conf_with_holdout_match += 1
            confident_words.append(
                {
                    "word": all_vocab[wi],
                    "count": cnt,
                    "cluster_id": ref_c,
                    "bootstrap_consensus": round(cons, 3),
                    "bootstraps_seen": seen,
                    "centroid_margin": round(marg, 3),
                    "holdout_consistent": ho_match,
                }
            )
    confident_words.sort(key=lambda x: (-x["count"], -x["bootstrap_consensus"], x["word"]))

    # 7. Feature profile per cluster (to inspect which roles survive after ablation!)
    feat_pos = {name: idx for idx, name in enumerate(FEATURE_NAMES)}
    cluster_summaries: list[dict[str, Any]] = []
    for c in range(n_clusters):
        c_wids = [int(rec_word_ids[i]) for i in range(n_rec) if ref_labels[i] == c]
        c_mat = (full_sums[c_wids] / full_counts[c_wids, None]) if c_wids else np.zeros((1, n_feat_all))
        top_w = sorted([all_vocab[wid] for wid in c_wids], key=lambda w: (-int(full_counts[w2i[w]]), w))[:8]
        cluster_summaries.append(
            {
                "cluster_id": c,
                "n_recurring_words": len(c_wids),
                "n_confident_words": int(confident_by_cluster[c]),
                "stone_ritual_rate_mean": round(float(c_mat[:, feat_pos["stone_ritual_rate"]].mean()), 3),
                "clay_tablet_rate_mean": round(float(c_mat[:, feat_pos["clay_tablet_rate"]].mean()), 3),
                "nodule_roundel_rate_mean": round(float(c_mat[:, feat_pos["nodule_roundel_rate"]].mean()), 3),
                "tablet_header_rate_mean": round(float(c_mat[:, feat_pos["tablet_header_rate"]].mean()), 3),
                "followed_by_num_rate_mean": round(float(c_mat[:, feat_pos["followed_by_num_rate"]].mean()), 3),
                "numeral_free_doc_rate_mean": round(float(c_mat[:, feat_pos["numeral_free_doc_rate"]].mean()), 3),
                "co_KURO_mean": round(float(c_mat[:, feat_pos["co_KURO"]].mean()), 3),
                "syllable_length_mean": round(float(c_mat[:, feat_pos["syllable_length"]].mean()), 2),
                "top_words": top_w,
            }
        )

    # Optional alignment comparison vs. full-feature reference (for ablation survival analysis)
    ablation_alignment: dict[str, Any] | None = None
    if reference_labels_for_ablation is not None:
        common_w = sorted(set(ref_word_to_label.keys()) & set(reference_labels_for_ablation.keys()))
        r_vec = np.array([reference_labels_for_ablation[w] for w in common_w], dtype=np.int32)
        c_vec = np.array([ref_word_to_label[w] for w in common_w], dtype=np.int32)
        aligned_c = _hungarian_align_labels(r_vec, c_vec, n_clusters)
        per_ref_cluster_recall: dict[str, float] = {}
        for c in range(n_clusters):
            mask = r_vec == c
            if np.any(mask):
                per_ref_cluster_recall[f"ref_cluster_{c}"] = round(float(np.mean(aligned_c[mask] == c)), 3)
        ablation_alignment = {
            "n_common_recurring_words": len(common_w),
            "ari_vs_full_features": round(float(adjusted_rand_score(r_vec, c_vec)), 4),
            "hungarian_agreement_rate": round(float(np.mean(aligned_c == r_vec)), 4),
            "per_reference_cluster_recovery": per_ref_cluster_recall,
        }

    result = {
        "config_name": config_name,
        "n_features": len(feature_indices),
        "features_used": feature_names_used,
        "n_total_clean_words": n_vocab,
        "n_recurring_words_ge2": n_rec,
        "shuffle_null_gate": {
            "observed_silhouette": round(obs_sil, 4),
            "null_mean_silhouette": round(shuf_mu, 4),
            "null_std_silhouette": round(shuf_sd, 4),
            "z_score": round(shuf_z, 2),
            "p_raw": round(shuf_p, 6),
            "passed": shuffle_null_passed,
        },
        "holdout_gate": {
            "n_train_inscriptions": len(train_idx),
            "n_holdout_inscriptions": len(holdout_idx),
            "n_train_recurring_words": int(len(tr_rec_ids)),
            "n_holdout_words_evaluated": int(len(ho_any_ids)),
            "n_overlap_words_train_ge2_holdout_ge1": int(len(overlap_ids)),
            "n_overlap_words_both_ge2": int(len(overlap_rec_ids)),
            "holdout_silhouette": round(ho_all_sil, 4),
            "holdout_null_mean_silhouette": round(ho_sil_mu, 4),
            "holdout_null_std_silhouette": round(ho_sil_sd, 4),
            "holdout_sil_z": round(ho_sil_z, 2),
            "holdout_sil_p": round(ho_sil_p, 6),
            "train_vs_holdout_overlap_ari": round(ho_overlap_ari, 4),
            "train_vs_holdout_overlap_ari_z": round(ho_ari_z, 2),
            "train_vs_holdout_overlap_ari_p": round(ho_ari_p, 6),
            "train_vs_holdout_exact_match_rate": round(ho_exact_match_rate, 4),
            "train_vs_holdout_both_ge2_ari": round(ho_overlap_rec_ari, 4),
            "train_vs_holdout_both_ge2_exact_match": round(ho_overlap_rec_match, 4),
            "passed": holdout_passed,
        },
        "stability_gate": {
            "n_bootstraps": n_bootstraps,
            "inscription_bootstrap_ari_mean": round(boot_mean_ari, 4),
            "inscription_bootstrap_ari_std": round(boot_std_ari, 4),
            "inscription_bootstrap_ari_p05": round(boot_p05, 4),
            "inscription_bootstrap_ari_median": round(boot_p50, 4),
            "inscription_bootstrap_ari_p95": round(boot_p95, 4),
            "word_bootstrap_ari_mean": round(float(np.mean(word_boot_aris)), 4),
            "word_bootstrap_ari_p05": round(float(np.quantile(word_boot_aris, 0.05)), 4),
            "passed": stability_passed,
        },
        "all_three_gates_passed": bool(holdout_passed and stability_passed and shuffle_null_passed),
        "verdict": verdict,
        "ablation_alignment_vs_full": ablation_alignment,
        "cluster_profiles": sorted(cluster_summaries, key=lambda c: -c["n_recurring_words"]),
        "coverage": {
            "total_clean_lexical_words": n_vocab,
            "hapax_words_count1_unreliable": n_hapax,
            "hapax_pct": round(100.0 * n_hapax / max(1, n_vocab), 2),
            "recurring_words_ge2": n_recurring_ge2,
            "recurring_ge2_pct": round(100.0 * n_recurring_ge2 / max(1, n_vocab), 2),
            "recurring_words_ge3": n_recurring_ge3,
            "confident_role_words_strict": len(confident_words),
            "confident_role_pct_of_958": round(100.0 * len(confident_words) / max(1, n_vocab), 2),
            "confident_role_pct_of_recurring_ge2": round(
                100.0 * len(confident_words) / max(1, n_recurring_ge2), 2
            ),
            "sensitivity_ge2_cons80_no_margin": n_conf_ge2_cons80,
            "sensitivity_ge2_cons70_margin050": n_conf_ge2_cons70,
            "sensitivity_ge3_strict": n_conf_ge3_strict,
            "confident_words_attested_in_holdout": n_conf_in_holdout,
            "confident_words_holdout_consistent": n_conf_with_holdout_match,
            "confident_holdout_consistency_rate": round(
                n_conf_with_holdout_match / max(1, n_conf_in_holdout), 4
            ),
            "top_confident_words": confident_words[:25],
        },
    }
    return result, ref_word_to_label


def audit_role_clusters_and_coverage(
    la_records: list[dict[str, Any]],
    seed: int = 20261219,
    n_bootstraps: int = 100,
    n_shuffle_nulls: int = 1000,
) -> dict[str, Any]:
    """Audits 4 & 5: Holdout, 100-bootstrap ARI, shuffled-column null, feature ablation, & 958-word coverage."""
    rng = np.random.default_rng(seed)
    cfg = PREREGISTERED_AUDIT_THRESHOLDS["role_clusters"]

    train_idx, holdout_idx = _site_stratified_holdout_split(
        la_records, holdout_fraction=cfg["holdout_fraction"], rng=rng
    )

    all_idx = list(range(len(FEATURE_NAMES)))
    drop_support = set(cfg["support_flag_features_dropped"])
    drop_strict = drop_support | set(cfg["strict_text_only_extra_dropped"])

    no_support_idx = [i for i, name in enumerate(FEATURE_NAMES) if name not in drop_support]
    text_only_idx = [i for i, name in enumerate(FEATURE_NAMES) if name not in drop_strict]

    res_pub_full, pub_ref_labels = _evaluate_clustering_config(
        la_records,
        _support_bucket_legacy_pre_audit,
        all_idx,
        list(FEATURE_NAMES),
        train_idx,
        holdout_idx,
        "published_19feat_with_support_flags",
        rng,
        n_clusters=cfg["n_clusters"],
        min_recurring_freq=cfg["min_recurring_freq"],
        n_bootstraps=n_bootstraps,
        n_shuffle_nulls=n_shuffle_nulls,
    )
    res_corr_full, corr_ref_labels = _evaluate_clustering_config(
        la_records,
        _support_bucket_corrected,
        all_idx,
        list(FEATURE_NAMES),
        train_idx,
        holdout_idx,
        "corrected_19feat_with_support_flags",
        rng,
        n_clusters=cfg["n_clusters"],
        min_recurring_freq=cfg["min_recurring_freq"],
        n_bootstraps=n_bootstraps,
        n_shuffle_nulls=n_shuffle_nulls,
        reference_labels_for_ablation=pub_ref_labels,
    )
    res_no_support, _ = _evaluate_clustering_config(
        la_records,
        _support_bucket_corrected,
        no_support_idx,
        [FEATURE_NAMES[i] for i in no_support_idx],
        train_idx,
        holdout_idx,
        "ablated_16feat_no_support_flags",
        rng,
        n_clusters=cfg["n_clusters"],
        min_recurring_freq=cfg["min_recurring_freq"],
        n_bootstraps=n_bootstraps,
        n_shuffle_nulls=n_shuffle_nulls,
        reference_labels_for_ablation=corr_ref_labels,
    )
    res_text_only, _ = _evaluate_clustering_config(
        la_records,
        _support_bucket_corrected,
        text_only_idx,
        [FEATURE_NAMES[i] for i in text_only_idx],
        train_idx,
        holdout_idx,
        "strict_15feat_text_only_no_support_or_numfree",
        rng,
        n_clusters=cfg["n_clusters"],
        min_recurring_freq=cfg["min_recurring_freq"],
        n_bootstraps=n_bootstraps,
        n_shuffle_nulls=n_shuffle_nulls,
        reference_labels_for_ablation=corr_ref_labels,
    )

    return {
        "site_stratified_holdout_split": {
            "holdout_fraction_target": cfg["holdout_fraction"],
            "n_train": len(train_idx),
            "n_holdout": len(holdout_idx),
            "actual_holdout_fraction": round(len(holdout_idx) / max(1, len(la_records)), 4),
        },
        "published_19feat_with_support_flags": res_pub_full,
        "corrected_19feat_with_support_flags": res_corr_full,
        "ablated_16feat_no_support_flags": res_no_support,
        "strict_15feat_text_only_no_support_or_numfree": res_text_only,
    }


# =============================================================================
# REPORT FORMATTER & RUNNER
# =============================================================================


def format_internal_structure_audit_report(report: dict[str, Any]) -> str:
    """Format a clear, honest, plain-English + statistical Phase 11 audit report."""
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("GLYPHEION PHASE 11 METHODOLOGICAL AUDIT (PRE-REGISTERED, ZERO-LLM)")
    lines.append(f"Pre-Registered Thresholds SHA-256: {report['preregistered_thresholds_sha256']}")
    lines.append("=" * 84)
    lines.append("")

    # Section 0: Data hygiene bug found
    ov = report["audit_1_overlap_null"]
    bug = ov["zakros_support_bug_finding"]
    lines.append("0. DATA-HYGIENE AUDIT FINDING (ZAKROS `ZA` vs. STONE `Za` BUG)")
    lines.append("-" * 84)
    lines.append(
        f"  Misclassified Zakros records: {bug['n_misclassified_zakros_records']} "
        f"({bug['n_numeral_free_dumped_into_stone_90']} dumped into Phase 11's 90 'stone' set; "
        f"{bug['n_with_numerals_excluded_from_clay_322']} excluded from Phase 11's 322 'clay' set)."
    )
    lines.append(f"  Cause: {bug['explanation']}")
    lines.append("")

    # Section 1: Overlap null
    lines.append("1. OVERLAP NULL (1,000 SITE-STRATIFIED SPLITS + LINEAR B REFERENCE)")
    lines.append("-" * 84)
    for key in ("linear_a_published_90_322", "linear_a_corrected_true_support"):
        d = ov[key]
        p = d["proportional_site_stratified_null"]
        m = d["observed_site_matched_null"]
        lines.append(
            f"  [{d['label']}] Stone={d['n_stone_docs']} ({d['stone_unique_words']} words) vs. "
            f"Clay={d['n_clay_docs']} ({d['clay_unique_words']} words)"
        )
        lines.append(
            f"    Observed shared words: {d['observed_shared_words']} "
            f"(Jaccard={d['observed_jaccard']:.4f}; words={d['shared_words']})"
        )
        lines.append(
            f"    Proportional site-stratified null: expected {p['expected_shared_mean']} +/- {p['expected_shared_std']} "
            f"(95% [{p['expected_shared_95pct_interval'][0]}, {p['expected_shared_95pct_interval'][1]}]) -> "
            f"z={p['z_score']:+.2f}, p_le={p['p_one_sided_le']:.6f}"
        )
        lines.append(
            f"    Observed-site-matched null:        expected {m['expected_shared_mean']} +/- {m['expected_shared_std']} "
            f"(95% [{m['expected_shared_95pct_interval'][0]}, {m['expected_shared_95pct_interval'][1]}]) -> "
            f"z={m['z_score']:+.2f}, p_le={m['p_one_sided_le']:.6f}"
        )
        lines.append(f"    Verdict: [{d['verdict']}] {d['interpretation']}")
    lb = ov["linear_b_reference"]
    lb_ds = lb["downsampled_90_322_observed"]
    lb_p = lb["downsampled_90_322_proportional_site_null"]
    lb_fm = lb["full_site_matched_null"]
    lines.append(
        f"  [Linear B Reference: {', '.join(lb['religious_series'])} ({lb['n_religious_tablets']} rel) "
        f"vs. {lb['n_administrative_tablets']} admin]"
    )
    lines.append(
        f"    Full LB: observed {lb['full_observed_shared_words']} shared (Jaccard={lb['full_observed_jaccard']:.4f}) "
        f"vs. site-matched null {lb_fm['expected_shared_mean']} +/- {lb_fm['expected_shared_std']} "
        f"(z={lb_fm['z_score']:+.2f}, p_le={lb_fm['p_one_sided_le']:.6f})"
    )
    lines.append(
        f"    LB at 90/322 scale: observed {lb_ds['mean_shared_words']} +/- {lb_ds['std_shared_words']} shared "
        f"(Jaccard={lb_ds['mean_jaccard']:.4f}) vs. proportional site-stratified null "
        f"{lb_p['expected_shared_mean']} +/- {lb_p['expected_shared_std']} "
        f"(z={lb_p['z_score']:+.2f}, p_le={lb_p['p_one_sided_le']:.6f})"
    )
    lines.append("")

    # Section 2: Word length
    ln = report["audit_2_word_length"]
    lines.append("2. WORD LENGTH (UNIQUE WORD TYPES + EXCLUDING LIBATION FORMULA)")
    lines.append("-" * 84)
    for key in ("published_90_322", "corrected_true_support"):
        d = ln[key]
        a = d["all_unique_types"]
        nf = d["excluding_libation_formula_types"]
        lines.append(f"  [{key}] Verdict: [{d['verdict']}] (excluded {d['n_stone_formula_types_excluded']} formula types)")
        lines.append(
            f"    All unique types:        Stone {a['stone_mean_syllables']:.3f} ({a['n_stone_types']}) vs. "
            f"Clay {a['clay_mean_syllables']:.3f} ({a['n_clay_types']}) | diff={a['diff_stone_minus_clay']:+.3f} | "
            f"MW p={a['mann_whitney_p_two_sided']:.4g} | perm z={a['perm_z']:+.2f}, p={a['perm_p_two_sided']:.6f}"
        )
        lines.append(
            f"    Excl. libation formula:  Stone {nf['stone_mean_syllables']:.3f} ({nf['n_stone_types']}) vs. "
            f"Clay {nf['clay_mean_syllables']:.3f} ({nf['n_clay_types']}) | diff={nf['diff_stone_minus_clay']:+.3f} | "
            f"MW p={nf['mann_whitney_p_two_sided']:.4g} | perm z={nf['perm_z']:+.2f}, p={nf['perm_p_two_sided']:.6f}"
        )
    lines.append("")

    # Section 3: Affix test
    af = report["audit_3_stone_affixes"]
    lines.append("3. STONE AFFIX TEST (EXCLUDING FORMULA WORDS + COLLAPSING JA-/A- VARIANTS)")
    lines.append("-" * 84)
    for key in ("published_90_322", "corrected_true_support"):
        d = af[key]
        lines.append(f"  [{key}] Verdict: [{d['verdict']}]")
        for sub_k, sub_lbl in (
            ("baseline_all_stone", "All stone types"),
            ("excluding_formula_words", "Excl. formula words"),
            ("collapsing_ja_a_variants", "Collapse JA-/A- stems"),
            ("strict_excluding_formula_and_collapsing_ja_a", "Excl. formula + collapse JA-/A-"),
            ("strict_plus_excluding_all_ja_a_initials", "Strict + drop all JA-/A- initials"),
        ):
            s = d[sub_k]
            lines.append(
                f"    {sub_lbl:<34} (n={s['n_unique_words']:>3}): "
                f"prefix z={s['prefix_z']:+6.2f} (p={s['prefix_p_raw']:.5f}) | "
                f"suffix z={s['suffix_z']:+6.2f} (p={s['suffix_p_raw']:.5f})"
            )
    lines.append("")

    # Section 4 & 5: Role clusters & coverage
    rc = report["audit_4_and_5_role_clusters_and_coverage"]
    lines.append("4 & 5. ROLE CLUSTERS (HOLDOUT, 100-BOOTSTRAP ARI, SHUFFLE NULL, ABLATION) & COVERAGE")
    lines.append("-" * 84)
    for key in (
        "published_19feat_with_support_flags",
        "corrected_19feat_with_support_flags",
        "ablated_16feat_no_support_flags",
        "strict_15feat_text_only_no_support_or_numfree",
    ):
        c = rc[key]
        sh = c["shuffle_null_gate"]
        ho = c["holdout_gate"]
        st = c["stability_gate"]
        cv = c["coverage"]
        lines.append(f"  [{key}] ({c['n_features']} features) -> Verdict: [{c['verdict']}]")
        lines.append(
            f"    Shuffle null ({'PASS' if sh['passed'] else 'FAIL'}): "
            f"sil={sh['observed_silhouette']:.4f} vs null {sh['null_mean_silhouette']:.4f} +/- {sh['null_std_silhouette']:.4f} "
            f"(z={sh['z_score']:+.2f}, p={sh['p_raw']:.5f})"
        )
        lines.append(
            f"    20% Holdout  ({'PASS' if ho['passed'] else 'FAIL'}): "
            f"sil={ho['holdout_silhouette']:.4f} (z={ho['holdout_sil_z']:+.2f}, p={ho['holdout_sil_p']:.5f}) | "
            f"overlap ARI={ho['train_vs_holdout_overlap_ari']:.4f} (n={ho['n_overlap_words_train_ge2_holdout_ge1']}, "
            f"p={ho['train_vs_holdout_overlap_ari_p']:.5f}, match={100*ho['train_vs_holdout_exact_match_rate']:.1f}%)"
        )
        lines.append(
            f"    100x BootARI ({'PASS' if st['passed'] else 'FAIL'}): "
            f"inscr ARI={st['inscription_bootstrap_ari_mean']:.4f} +/- {st['inscription_bootstrap_ari_std']:.4f} "
            f"(p05={st['inscription_bootstrap_ari_p05']:.4f}) | word ARI={st['word_bootstrap_ari_mean']:.4f}"
        )
        if c["ablation_alignment_vs_full"]:
            al = c["ablation_alignment_vs_full"]
            lines.append(
                f"    vs. Full 19f: ARI={al['ari_vs_full_features']:.4f}, "
                f"Hungarian agreement={100*al['hungarian_agreement_rate']:.1f}%, "
                f"per-cluster recall={al['per_reference_cluster_recovery']}"
            )
        lines.append(
            f"    Coverage (of {cv['total_clean_lexical_words']} words): "
            f"CONFIDENT = {cv['confident_role_words_strict']}/{cv['total_clean_lexical_words']} "
            f"({cv['confident_role_pct_of_958']:.1f}%) | "
            f"recurring >=2: {cv['recurring_words_ge2']} ({cv['recurring_ge2_pct']:.1f}%) | "
            f"hapax (count=1, unassignable): {cv['hapax_words_count1_unreliable']} ({cv['hapax_pct']:.1f}%)"
        )
    lines.append("")
    lines.append("=" * 84)
    return "\n".join(lines) + "\n"


def run_internal_structure_audit(
    la_corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    lb_corpus_path: Path = Path("data/processed/linear_b.jsonl"),
    out_json: Path = Path("data/processed/internal_structure_audit_report.json"),
    out_txt: Path = Path("outputs/internal_structure_audit_report.txt"),
    n_overlap_splits: int = 1000,
    n_permutations: int = 2000,
    n_bootstraps: int = 100,
    n_shuffle_nulls: int = 1000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Run the full 5-part pre-registered audit of Phase 11 and persist JSON + text reports."""
    la_records = load_corpus_jsonl(la_corpus_path)
    lb_records = load_corpus_jsonl(lb_corpus_path)

    a1 = audit_overlap_null(la_records, lb_records, n_splits=n_overlap_splits, seed=seed)
    a2 = audit_word_length(la_records, n_permutations=n_permutations, seed=seed + 1)
    a3 = audit_stone_affixes(la_records, n_permutations=n_permutations, seed=seed + 2)
    a45 = audit_role_clusters_and_coverage(
        la_records, seed=seed + 3, n_bootstraps=n_bootstraps, n_shuffle_nulls=n_shuffle_nulls
    )

    report: dict[str, Any] = {
        "schema_version": "phase11_audit_v1",
        "zero_llm_verified": True,
        "thresholds_locked_before_run": True,
        "preregistered_thresholds_sha256": PREREGISTERED_THRESHOLDS_SHA256,
        "preregistered_thresholds": PREREGISTERED_AUDIT_THRESHOLDS,
        "seed": seed,
        "audit_1_overlap_null": a1,
        "audit_2_word_length": a2,
        "audit_3_stone_affixes": a3,
        "audit_4_and_5_role_clusters_and_coverage": a45,
        "summary_verdicts": {
            "overlap_published_90_322": a1["linear_a_published_90_322"]["verdict"],
            "overlap_corrected_true_support": a1["linear_a_corrected_true_support"]["verdict"],
            "word_length_published_90_322": a2["published_90_322"]["verdict"],
            "word_length_corrected_true_support": a2["corrected_true_support"]["verdict"],
            "stone_affixes_published_90_322": a3["published_90_322"]["verdict"],
            "stone_affixes_corrected_true_support": a3["corrected_true_support"]["verdict"],
            "role_clusters_published_19feat": a45["published_19feat_with_support_flags"]["verdict"],
            "role_clusters_corrected_19feat": a45["corrected_19feat_with_support_flags"]["verdict"],
            "role_clusters_ablated_16feat_no_support": a45["ablated_16feat_no_support_flags"]["verdict"],
            "role_clusters_strict_15feat_text_only": a45["strict_15feat_text_only_no_support_or_numfree"]["verdict"],
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_internal_structure_audit_report(report), encoding="utf-8")
    return report
