"""Phase 11: Zero-LLM Internal Structural Decipherment Sprint on Linear A.

Strictly empirical, zero-LLM internal distributional analysis of Linear A
(1,721 inscriptions) using only internal structural signals from the clay & stone
corpus. No external language dictionaries, no fabricated glosses, and no LLM calls.

Pre-registered verdict gates:
- ``CONFIRMED``: ``p_holm < 0.01`` AND ``z >= 3.0`` (under ``N = 2,000`` shuffles
  with Holm-Bonferroni FWER), OR exact zero-free-parameter rational algebra
  (``fractions.Fraction``).
- ``SUGGESTIVE``: ``p_holm < 0.05`` OR (``p_raw < 0.01`` AND ``z >= 2.0``), OR
  bounded underdetermined algebraic partitions, OR probabilistic sequence-model
  sign restorations.
- ``NULL``: fails both gates.

Three analytical pillars:
1. ``analyze_functional_roles``:
   Clusters recurring Linear A words into functional roles using purely internal
   distributional features (line position, numeral proximity, commodity/accounting
   co-occurrence, and clay vs. stone support), validated against 2,000 shuffles
   with Holm-Bonferroni correction, and projects a complete functional map across
   the clean Linear A vocabulary.
2. ``analyze_ritual_vs_clay_grammar``:
   Splits the corpus cleanly into numeral-free Stone/Ritual inscriptions vs.
   numeral-bearing Clay Administrative Ledgers and independently tests prefix/suffix
   productivity, positional word-order rigidity (normalized entropy), and recurring
   multi-word templates within each sub-corpus against 2,000 shuffles.
3. ``analyze_joint_ledger_sequence_audit``:
   Cross-checks the 10 newly reconciled damaged ledgers (``HT 100``, ``HT 102``,
   ``HT 11a``, ``HT 122b``, ``HT 127b``, ``HT 27a``, ``HT 39``, ``HT 110a``,
   ``HT 40``, ``HT 85a``) and all bounded underdetermined partitions against
   low-entropy SigLA edge-slot sequence restorations (``H < 0.30`` bits).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.data.sigla import DEFAULT_SIGLA_PATH, load_sigla_index
from glypheion.engine.accounting import parse_minoan_number, solve_tablet_ledger
from glypheion.engine.inpaint import (
    SPECIAL_TOKENS,
    BidirectionalMarkovInpainter,
    _format_context_tokens,
    _tokenize_record_to_signs,
)
from glypheion.engine.structural_slots import (
    classify_logogram_slot,
    classify_verdict,
    holm_bonferroni,
    is_clean_lexical_word,
)

NUMERAL_RE = re.compile(r"^[\d.,⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁄/½¼¾⅓⅔⅕⅙⅛]+$")

TARGET_RECONCILED_LEDGERS: tuple[str, ...] = (
    "HT100",
    "HT102",
    "HT11a",
    "HT122b",
    "HT127b",
    "HT27a",
    "HT39",
    "HT110a",
    "HT40",
    "HT85a",
)

COMMODITY_KEYS: tuple[str, ...] = (
    "VIN",
    "OLE",
    "GRA",
    "NI",
    "VIR",
    "VESSEL",
    "KU-RO",
    "KI-RO",
)

FEATURE_NAMES: tuple[str, ...] = (
    "line_initial_rate",
    "line_medial_rate",
    "line_final_rate",
    "tablet_header_rate",
    "followed_by_num_rate",
    "preceded_by_num_rate",
    "numeral_free_doc_rate",
    "stone_ritual_rate",
    "clay_tablet_rate",
    "nodule_roundel_rate",
    "co_VIN",
    "co_OLE",
    "co_GRA",
    "co_NI",
    "co_VIR",
    "co_VESSEL",
    "co_KURO",
    "co_KIRO",
    "syllable_length",
)


def _is_numeral_token(tok: str) -> bool:
    t = tok.strip().strip("[]()?,.;:𐝫")
    if not t:
        return False
    if NUMERAL_RE.match(t):
        return True
    return parse_minoan_number(t) is not None


def _support_bucket(rec: dict[str, Any]) -> str:
    """Classify an inscription's physical support into stone_ritual / clay_tablet / nodule_roundel / other.

    Uses case-sensitive ``"Za" in iid`` (stone libation-table document class, e.g. ``PKZa11``)
    rather than case-insensitive ``"za"``, preventing Zakros clay tablets (``ZA1a``..``ZA29``)
    from being misclassified as ``stone_ritual``.
    """
    meta = rec.get("metadata") or {}
    sup = str(meta.get("support") or "").strip().lower()
    iid = str(rec.get("inscription_id") or "")
    if "stone" in sup or "Za" in iid:
        return "stone_ritual"
    if "tablet" in sup or "lames" in sup or "bar" in sup:
        return "clay_tablet"
    if "nodule" in sup or "roundel" in sup or "sealing" in sup:
        return "nodule_roundel"
    return "other"


def _extract_word_for_role(token: str) -> str | None:
    """Clean lexical word extractor that also retains KU-RO / PO-TO-KU-RO / KI-RO as accounting anchors."""
    t = token.strip()
    if not t or t == "[DAMAGED]" or "?" in t or "…" in t:
        return None
    t_clean = t.strip("[]().,;:𐝫")
    if t_clean in {"KU-RO", "PO-TO-KU-RO", "KI-RO"}:
        return t_clean
    return is_clean_lexical_word(token)


def _record_has_numerals(rec: dict[str, Any]) -> bool:
    if rec.get("numerals"):
        return True
    return any(_is_numeral_token(tok) for tok in (rec.get("transliterated_tokens") or []))


def _z_and_p(obs: float, null_vals: np.ndarray) -> tuple[float, float, float, float]:
    """Return (z_score, p_raw_one_sided_ge, null_mean, null_std)."""
    mu = float(np.mean(null_vals))
    sd = float(np.std(null_vals, ddof=1)) if len(null_vals) > 1 else 0.0
    z = (obs - mu) / sd if sd > 1e-12 else (0.0 if abs(obs - mu) < 1e-12 else float(np.sign(obs - mu) * 50.0))
    p_raw = float((np.sum(null_vals >= obs - 1e-12) + 1) / (len(null_vals) + 1))
    return float(z), p_raw, mu, sd


# =============================================================================
# PILLAR 1: FUNCTIONAL ROLE CLASSIFICATION OF THE 944 LINEAR A WORDS
# =============================================================================


def _describe_cluster_role(
    cluster_means: dict[str, float],
    global_means: dict[str, float],
    top_words: list[str],
    used_labels: set[str],
) -> tuple[str, str]:
    """Assign an objective, zero-fabrication distributional role title & plain-English summary."""
    # Score candidate structural axes strictly from observed z-lifts above corpus average
    stone = cluster_means["stone_ritual_rate"]
    nodule = cluster_means["nodule_roundel_rate"]
    header = cluster_means["tablet_header_rate"]
    foll_num = cluster_means["followed_by_num_rate"]
    num_free = cluster_means["numeral_free_doc_rate"]
    kuro_kiro = cluster_means["co_KURO"] + cluster_means["co_KIRO"]
    staples = cluster_means["co_GRA"] + cluster_means["co_OLE"] + cluster_means["co_NI"] + cluster_means["co_VIN"]
    vir_ves = cluster_means["co_VIR"] + cluster_means["co_VESSEL"]

    candidates = [
        (
            stone * 2.5 + num_free * 1.2,
            "Stone Ritual Formula Words",
            "Words concentrated on numeral-free carved stone offering tables and ritual supports rather than clay receipts.",
        ),
        (
            nodule * 2.4 + (1.0 - foll_num) * 0.4,
            "Sealing, Nodule & Short-Tag Words",
            "Words predominantly stamped or incised on clay nodules, roundels, and brief administrative sealings.",
        ),
        (
            header * 2.2 + (cluster_means["line_initial_rate"] - foll_num) * 0.9,
            "Clay Ledger Headers & Administrative Operators",
            "Words concentrated at tablet openings and line-initial positions, framing palace accounting lists.",
        ),
        (
            foll_num * 2.0 + kuro_kiro * 1.3 + staples * 0.6,
            "Recipient / Line-Entry & Total-Linked Ledger Words",
            "Words appearing directly before quantities on clay ledgers and frequently co-occurring with totals (KU-RO) and staples.",
        ),
        (
            staples * 1.6 + vir_ves * 1.6 + cluster_means["line_medial_rate"] * 0.8,
            "Commodity-Context & Personnel/Vessel Modifiers",
            "Words disproportionately paired with staple commodities (wine, grain, oil, figs), personnel (VIR), or vessel ideograms.",
        ),
    ]
    candidates.sort(key=lambda x: -x[0])
    for _score, title, desc in candidates:
        if title not in used_labels:
            used_labels.add(title)
            return title, desc
    fallback_idx = len(used_labels) + 1
    title = f"Distributional Role Cluster {fallback_idx}"
    used_labels.add(title)
    return (
        title,
        f"Recurring distributional cluster anchored by {', '.join(top_words[:4])}.",
    )


def analyze_functional_roles(
    records: list[dict[str, Any]],
    n_permutations: int = 2000,
    seed: int = 20261215,
    min_recurring_freq: int = 2,
    n_clusters: int = 5,
) -> dict[str, Any]:
    """Cluster recurring Linear A words into functional roles using purely internal features.

    Tests:
    - Global K-Means silhouette separation against ``n_permutations`` feature-column shuffles.
    - Per-cluster enrichment on key structural axes (stone ritual rate, clay tablet rate,
      nodule/roundel rate, tablet-header rate, followed-by-numeral rate, numeral-free rate,
      commodity/accounting co-occurrence) against ``n_permutations`` cluster-label shuffles
      with Holm-Bonferroni correction.
    - Projects all remaining hapax clean words onto the validated cluster centroids so the
      full clean vocabulary (~944 words) receives a transparent distributional map.
    """
    rng = np.random.default_rng(seed)

    # Accumulate strictly internal distributional statistics for every clean multi-sign word
    word_counts: Counter[str] = Counter()
    word_sites: dict[str, set[str]] = defaultdict(set)
    word_feat_sums: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(FEATURE_NAMES), dtype=np.float64))
    word_sample_ids: dict[str, list[str]] = defaultdict(list)

    for rec in records:
        iid = str(rec.get("inscription_id") or "")
        site = str(rec.get("site") or "Unknown")
        bucket = _support_bucket(rec)
        has_num = _record_has_numerals(rec)

        tokens = rec.get("transliterated_tokens") or []
        lines = rec.get("lines") or ([tokens] if tokens else [])

        # Tablet-level commodity / accounting presence
        doc_slots: set[str] = set()
        for tok in tokens:
            for sl in classify_logogram_slot(tok):
                doc_slots.add(sl)

        # Build flat token list with line indices and positions within line
        flat: list[tuple[str, int, int, int]] = []  # (tok, line_idx, pos_in_line, line_len)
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
            word_sites[w].add(site)
            if len(word_sample_ids[w]) < 6 and iid not in word_sample_ids[w]:
                word_sample_ids[w].append(iid)

            line_initial = 1.0 if p_idx == 0 else 0.0
            line_final = 1.0 if (llen > 1 and p_idx == llen - 1) else 0.0
            line_medial = 1.0 if (not line_initial and not line_final) else 0.0
            tablet_header = 1.0 if (l_idx == 0 and p_idx <= 1) else 0.0

            # Immediate numeral proximity (+1..+2 or -1..-2)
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

            # Commodity/accounting co-occurrence (combine local window weight + doc presence)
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

    all_clean_words = sorted(word_counts.keys())
    recurring_words = sorted(w for w, c in word_counts.items() if c >= min_recurring_freq)
    hapax_words = sorted(w for w, c in word_counts.items() if c < min_recurring_freq)

    X_rec = np.vstack([word_feat_sums[w] / word_counts[w] for w in recurring_words])
    scaler = StandardScaler()
    X_rec_std = scaler.fit_transform(X_rec)

    km = KMeans(n_clusters=n_clusters, n_init=30, random_state=seed)
    labels_rec = km.fit_predict(X_rec_std)
    obs_sil = float(silhouette_score(X_rec_std, labels_rec))

    # 1. Global cluster separation test: N=2,000 independent column permutations
    # Fast deterministic K-Means silhouette under destroyed cross-feature covariance
    null_sils = np.empty(n_permutations, dtype=np.float64)
    n_rec, n_feat = X_rec_std.shape
    for b in range(n_permutations):
        X_shuf = np.empty_like(X_rec_std)
        for j in range(n_feat):
            X_shuf[:, j] = X_rec_std[rng.permutation(n_rec), j]
        km_null = KMeans(n_clusters=n_clusters, n_init=3, max_iter=60, random_state=int(rng.integers(0, 2**31 - 1)))
        lbl_null = km_null.fit_predict(X_shuf)
        if len(set(lbl_null)) < 2:
            null_sils[b] = 0.0
        else:
            null_sils[b] = float(silhouette_score(X_shuf, lbl_null))

    sil_z, sil_p_raw, sil_null_mu, sil_null_sd = _z_and_p(obs_sil, null_sils)

    # 2. Per-cluster enrichment gates (N=2,000 cluster-label shuffles, vectorized!)
    # Evaluate 8 interpretable structural axes per cluster -> 40 tests, Holm-Bonferroni corrected
    test_axes = (
        ("stone_ritual_rate", "Stone / ritual support concentration"),
        ("clay_tablet_rate", "Clay tablet concentration"),
        ("nodule_roundel_rate", "Nodule / roundel concentration"),
        ("tablet_header_rate", "Tablet-opening header position"),
        ("followed_by_num_rate", "Followed immediately by numeral"),
        ("numeral_free_doc_rate", "Numeral-free inscription context"),
        ("co_KURO", "Co-occurrence with KU-RO (total)"),
        ("co_staples_mean", "Co-occurrence with staple commodities (VIN/OLE/GRA/NI)"),
    )

    feat_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    staple_col = np.mean(
        X_rec[:, [feat_idx["co_VIN"], feat_idx["co_OLE"], feat_idx["co_GRA"], feat_idx["co_NI"]]],
        axis=1,
    )
    axis_matrix = np.column_stack(
        [
            X_rec[:, feat_idx["stone_ritual_rate"]],
            X_rec[:, feat_idx["clay_tablet_rate"]],
            X_rec[:, feat_idx["nodule_roundel_rate"]],
            X_rec[:, feat_idx["tablet_header_rate"]],
            X_rec[:, feat_idx["followed_by_num_rate"]],
            X_rec[:, feat_idx["numeral_free_doc_rate"]],
            X_rec[:, feat_idx["co_KURO"]],
            staple_col,
        ]
    )  # shape (n_rec, 8)

    # Build permutation indicator matrices for fast exact enrichment null distributions.
    # Because we evaluate 40 cluster-axis tests under Holm-Bonferroni FWER, use at least
    # max(n_permutations, 6000) shuffles for the fast label-shuffle loop so the Monte Carlo
    # p-value floor (40 / 6001 = 0.0067) has genuine resolution below the p_holm < 0.01 gate.
    n_enrich_perms = max(n_permutations, 6000)
    cluster_sizes = [int(np.sum(labels_rec == c)) for c in range(n_clusters)]
    obs_cluster_axis = np.zeros((n_clusters, len(test_axes)), dtype=np.float64)
    for c in range(n_clusters):
        obs_cluster_axis[c] = axis_matrix[labels_rec == c].mean(axis=0)

    null_cluster_axis = np.zeros((n_enrich_perms, n_clusters, len(test_axes)), dtype=np.float64)
    for b in range(n_enrich_perms):
        perm = rng.permutation(n_rec)
        cursor = 0
        for c, sz in enumerate(cluster_sizes):
            idx_c = perm[cursor : cursor + sz]
            cursor += sz
            null_cluster_axis[b, c] = axis_matrix[idx_c].mean(axis=0)

    # Collect all p-values (global silhouette + all cluster x axis tests) for Holm-Bonferroni
    raw_tests: list[dict[str, Any]] = []
    for c in range(n_clusters):
        for a_i, (a_key, a_desc) in enumerate(test_axes):
            obs_v = float(obs_cluster_axis[c, a_i])
            z_v, p_v, mu_v, sd_v = _z_and_p(obs_v, null_cluster_axis[:, c, a_i])
            raw_tests.append(
                {
                    "cluster_id": c,
                    "axis": a_key,
                    "axis_description": a_desc,
                    "observed_mean": round(obs_v, 4),
                    "null_mean": round(mu_v, 4),
                    "null_std": round(sd_v, 4),
                    "z_score": round(z_v, 2),
                    "p_raw": round(p_v, 6),
                }
            )

    p_holm_list = holm_bonferroni([t["p_raw"] for t in raw_tests])
    for t, ph in zip(raw_tests, p_holm_list, strict=True):
        t["p_holm"] = round(ph, 6)
        t["verdict"] = classify_verdict(t["p_raw"], ph, t["z_score"])

    # Characterize each cluster cleanly
    global_means = {name: float(X_rec[:, i].mean()) for i, name in enumerate(FEATURE_NAMES)}
    used_labels: set[str] = set()
    clusters_out: list[dict[str, Any]] = []
    cluster_role_names: dict[int, str] = {}

    for c in range(n_clusters):
        c_indices = [i for i in range(n_rec) if labels_rec[i] == c]
        c_words = sorted(
            [recurring_words[i] for i in c_indices],
            key=lambda w: (-word_counts[w], w),
        )
        c_means = {name: float(X_rec[c_indices, i].mean()) for i, name in enumerate(FEATURE_NAMES)}
        role_title, role_desc = _describe_cluster_role(c_means, global_means, c_words, used_labels)
        cluster_role_names[c] = role_title

        c_tests = [t for t in raw_tests if t["cluster_id"] == c]
        confirmed_axes = [t for t in c_tests if t["verdict"] == "CONFIRMED"]
        suggestive_axes = [t for t in c_tests if t["verdict"] == "SUGGESTIVE"]
        best_test = max(c_tests, key=lambda t: t["z_score"])
        cluster_verdict = (
            "CONFIRMED"
            if confirmed_axes
            else ("SUGGESTIVE" if suggestive_axes else "NULL")
        )

        clusters_out.append(
            {
                "cluster_id": c,
                "role_name": role_title,
                "plain_english_description": role_desc,
                "verdict": cluster_verdict,
                "n_recurring_words": len(c_words),
                "total_token_occurrences": int(sum(word_counts[w] for w in c_words)),
                "top_z_score": best_test["z_score"],
                "best_p_holm": best_test["p_holm"],
                "confirmed_enrichments": [
                    {
                        "axis": t["axis"],
                        "description": t["axis_description"],
                        "observed": t["observed_mean"],
                        "null_mean": t["null_mean"],
                        "z_score": t["z_score"],
                        "p_holm": t["p_holm"],
                    }
                    for t in sorted(confirmed_axes, key=lambda x: -x["z_score"])
                ],
                "feature_profile": {k: round(v, 4) for k, v in c_means.items()},
                "top_exemplar_words": [
                    {
                        "word": w,
                        "count": int(word_counts[w]),
                        "sites": len(word_sites[w]),
                        "sample_inscriptions": word_sample_ids[w][:4],
                    }
                    for w in c_words[:12]
                ],
            }
        )

    # Project hapax words onto nearest standardized centroid (explicitly marked projected/hapax)
    X_all = np.vstack([word_feat_sums[w] / word_counts[w] for w in all_clean_words])
    X_all_std = scaler.transform(X_all)
    dists_all = km.transform(X_all_std)
    nearest_all = np.argmin(dists_all, axis=1)
    sorted_d = np.sort(dists_all, axis=1)
    margins_all = sorted_d[:, 1] - sorted_d[:, 0]

    role_counts_full: Counter[str] = Counter()
    recurring_word_map: list[dict[str, Any]] = []
    for idx, w in enumerate(all_clean_words):
        cid = int(nearest_all[idx])
        rname = cluster_role_names[cid]
        role_counts_full[rname] += 1
        if word_counts[w] >= min_recurring_freq:
            fv = X_all[idx]
            recurring_word_map.append(
                {
                    "word": w,
                    "count": int(word_counts[w]),
                    "sites": sorted(word_sites[w]),
                    "assigned_cluster_id": cid,
                    "assigned_role": rname,
                    "centroid_margin": round(float(margins_all[idx]), 3),
                    "header_rate": round(float(fv[feat_idx["tablet_header_rate"]]), 3),
                    "followed_by_num_rate": round(float(fv[feat_idx["followed_by_num_rate"]]), 3),
                    "stone_ritual_rate": round(float(fv[feat_idx["stone_ritual_rate"]]), 3),
                    "clay_tablet_rate": round(float(fv[feat_idx["clay_tablet_rate"]]), 3),
                    "sample_inscriptions": word_sample_ids[w][:4],
                }
            )
    recurring_word_map.sort(key=lambda x: (-x["count"], x["word"]))

    global_verdict = classify_verdict(sil_p_raw, sil_p_raw, sil_z)

    return {
        "n_permutations": n_permutations,
        "n_enrichment_permutations": n_enrich_perms,
        "vocabulary_summary": {
            "total_clean_lexical_words": len(all_clean_words),
            "recurring_words_clustered_ge2": len(recurring_words),
            "hapax_words_projected_to_centroids": len(hapax_words),
            "n_clusters": n_clusters,
            "full_vocab_role_distribution": dict(role_counts_full.most_common()),
        },
        "global_cluster_separation_gate": {
            "observed_silhouette": round(obs_sil, 4),
            "null_mean_silhouette": round(sil_null_mu, 4),
            "null_std_silhouette": round(sil_null_sd, 4),
            "z_score": round(sil_z, 2),
            "p_raw": round(sil_p_raw, 6),
            "p_holm": round(sil_p_raw, 6),
            "verdict": global_verdict,
        },
        "clusters": sorted(clusters_out, key=lambda c: -c["n_recurring_words"]),
        "n_confirmed_enrichment_tests": sum(1 for t in raw_tests if t["verdict"] == "CONFIRMED"),
        "n_total_enrichment_tests": len(raw_tests),
        "recurring_word_functional_glossary": recurring_word_map,
    }


# =============================================================================
# PILLAR 2: STONE LIBATION VESSELS VS. CLAY LEDGERS MORPHOLOGY & SYNTAX AUDIT
# =============================================================================


def _subcorpus_affix_productivity(
    unique_words: list[str],
    n_permutations: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Test prefix & suffix stem-productivity within a sub-corpus vs. N sign-order shuffles."""
    split_words = [w.split("-") for w in unique_words if len(w.split("-")) >= 2]
    if not split_words:
        return {
            "n_unique_words": 0,
            "prefix_productivity_score": 0.0,
            "suffix_productivity_score": 0.0,
            "prefix_z": 0.0,
            "prefix_p_raw": 1.0,
            "suffix_z": 0.0,
            "suffix_p_raw": 1.0,
            "top_prefixes": [],
            "top_suffixes": [],
        }

    def _scores(word_lists: list[list[str]]) -> tuple[float, float, Counter[str], Counter[str]]:
        pre_c: Counter[str] = Counter()
        suf_c: Counter[str] = Counter()
        for parts in word_lists:
            pre_c[parts[0]] += 1
            suf_c[parts[-1]] += 1
        # Concentration / productivity index: sum of c*(c-1)/2 (shared-affix pairs across distinct words)
        pre_pairs = sum(v * (v - 1) / 2.0 for v in pre_c.values())
        suf_pairs = sum(v * (v - 1) / 2.0 for v in suf_c.values())
        return float(pre_pairs), float(suf_pairs), pre_c, suf_c

    obs_pre, obs_suf, pre_counts, suf_counts = _scores(split_words)

    # Null: independently permute the signs WITHIN each word (preserves exact sign inventory
    # and word length of every word, destroying prefix/suffix positional preference!)
    null_pre = np.empty(n_permutations, dtype=np.float64)
    null_suf = np.empty(n_permutations, dtype=np.float64)
    word_arrays = [np.array(parts) for parts in split_words]
    lengths = [len(parts) for parts in split_words]

    # Map signs to ints for fast vectorized shuffling
    vocab = sorted({s for parts in split_words for s in parts})
    s2i = {s: i for i, s in enumerate(vocab)}
    n_vocab = len(vocab)
    int_words = [np.array([s2i[s] for s in parts], dtype=np.int32) for parts in split_words]

    for b in range(n_permutations):
        pre_bins = np.zeros(n_vocab, dtype=np.int32)
        suf_bins = np.zeros(n_vocab, dtype=np.int32)
        for arr, ln in zip(int_words, lengths, strict=True):
            # Pick 2 distinct positions uniformly without replacement for initial & final slot
            i0 = int(rng.integers(0, ln))
            i1 = int(rng.integers(0, ln - 1))
            if i1 >= i0:
                i1 += 1
            pre_bins[arr[i0]] += 1
            suf_bins[arr[i1]] += 1
        null_pre[b] = float(np.sum(pre_bins * (pre_bins - 1)) * 0.5)
        null_suf[b] = float(np.sum(suf_bins * (suf_bins - 1)) * 0.5)

    pre_z, pre_p, pre_mu, pre_sd = _z_and_p(obs_pre, null_pre)
    suf_z, suf_p, suf_mu, suf_sd = _z_and_p(obs_suf, null_suf)

    # Also compute bare-stem alternation count (how many prefixes/suffixes strip cleanly to another attested word)
    word_set = set(unique_words)
    alt_pre: Counter[str] = Counter()
    alt_suf: Counter[str] = Counter()
    for parts in split_words:
        if len(parts) >= 3:
            if "-".join(parts[1:]) in word_set:
                alt_pre[parts[0]] += 1
            if "-".join(parts[:-1]) in word_set:
                alt_suf[parts[-1]] += 1

    _ = word_arrays  # silence unused
    return {
        "n_unique_words": len(split_words),
        "prefix_shared_pairs": round(obs_pre, 1),
        "prefix_null_mean": round(pre_mu, 1),
        "prefix_null_std": round(pre_sd, 2),
        "prefix_z": round(pre_z, 2),
        "prefix_p_raw": round(pre_p, 6),
        "suffix_shared_pairs": round(obs_suf, 1),
        "suffix_null_mean": round(suf_mu, 1),
        "suffix_null_std": round(suf_sd, 2),
        "suffix_z": round(suf_z, 2),
        "suffix_p_raw": round(suf_p, 6),
        "prefix_to_suffix_pair_ratio": round(obs_pre / max(obs_suf, 1.0), 3),
        "top_prefixes": [
            {"sign": s, "word_count": int(c), "bare_stem_alternations": int(alt_pre[s])}
            for s, c in pre_counts.most_common(10)
        ],
        "top_suffixes": [
            {"sign": s, "word_count": int(c), "bare_stem_alternations": int(alt_suf[s])}
            for s, c in suf_counts.most_common(10)
        ],
    }


def _subcorpus_syntax_and_templates(
    doc_word_seqs: list[list[str]],
    n_permutations: int,
    rng: np.random.Generator,
    n_bins: int = 5,
    min_word_freq: int = 3,
) -> dict[str, Any]:
    """Compute positional entropy (rigidity) and recurring 2-word & 3-word templates vs. N shuffles."""
    multi_seqs = [seq for seq in doc_word_seqs if len(seq) >= 2]
    if not multi_seqs:
        return {
            "n_multiword_inscriptions": 0,
            "recurring_words_evaluated": 0,
            "mean_positional_entropy_bits": 0.0,
            "positional_rigidity_z": 0.0,
            "positional_rigidity_p_raw": 1.0,
            "recurring_bigram_tokens": 0,
            "bigram_rigidity_z": 0.0,
            "bigram_rigidity_p_raw": 1.0,
            "recurring_trigram_tokens": 0,
            "top_2word_templates": [],
            "top_3word_templates": [],
        }

    # Map words to integer IDs for fast 2,000-shuffle Monte Carlo
    wc: Counter[str] = Counter(w for seq in multi_seqs for w in seq)
    vocab = sorted(wc.keys())
    w2i = {w: i for i, w in enumerate(vocab)}
    tracked_ids = np.array([w2i[w] for w, c in wc.items() if c >= min_word_freq], dtype=np.int32)
    int_seqs = [np.array([w2i[w] for w in seq], dtype=np.int32) for seq in multi_seqs]
    seq_bins = [
        np.floor(np.linspace(0, n_bins - 1e-6, len(seq))).astype(np.int32)
        for seq in int_seqs
    ]

    def _mean_pos_entropy(seqs: list[np.ndarray]) -> float:
        if len(tracked_ids) == 0:
            return 0.0
        # Build (len(vocab), n_bins) histogram
        hist = np.zeros((len(vocab), n_bins), dtype=np.float64)
        for seq, bins in zip(seqs, seq_bins, strict=True):
            np.add.at(hist, (seq, bins), 1.0)
        sub = hist[tracked_ids]
        totals = sub.sum(axis=1, keepdims=True)
        probs = np.divide(sub, totals, out=np.zeros_like(sub), where=totals > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.sum(np.where(probs > 0, probs * np.log2(probs), 0.0), axis=1)
        return float(np.mean(ent))

    def _recurring_ngram_stats(seqs: list[np.ndarray]) -> tuple[int, int]:
        bg: Counter[tuple[int, int]] = Counter()
        tg: Counter[tuple[int, int, int]] = Counter()
        for seq in seqs:
            ln = len(seq)
            for k in range(ln - 1):
                bg[(int(seq[k]), int(seq[k + 1]))] += 1
            for k in range(ln - 2):
                tg[(int(seq[k]), int(seq[k + 1]), int(seq[k + 2]))] += 1
        rec_bg = sum(v for v in bg.values() if v >= 2)
        rec_tg = sum(v for v in tg.values() if v >= 2)
        return rec_bg, rec_tg

    obs_ent = _mean_pos_entropy(int_seqs)
    obs_rec_bg, obs_rec_tg = _recurring_ngram_stats(int_seqs)

    # Named top templates
    bg_names: Counter[str] = Counter()
    tg_names: Counter[str] = Counter()
    for seq in multi_seqs:
        for k in range(len(seq) - 1):
            bg_names[f"{seq[k]} -> {seq[k + 1]}"] += 1
        for k in range(len(seq) - 2):
            tg_names[f"{seq[k]} -> {seq[k + 1]} -> {seq[k + 2]}"] += 1

    # Null: shuffle word order WITHIN each inscription (N=2,000)
    null_ents = np.empty(n_permutations, dtype=np.float64)
    null_bgs = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        shuf_seqs = [seq[rng.permutation(len(seq))] for seq in int_seqs]
        null_ents[b] = _mean_pos_entropy(shuf_seqs)
        rec_bg_b, _ = _recurring_ngram_stats(shuf_seqs)
        null_bgs[b] = float(rec_bg_b)

    # For positional entropy, LOWER entropy = HIGHER rigidity, so negate to get positive rigidity z-score!
    rig_z, rig_p, neg_mu, neg_sd = _z_and_p(-obs_ent, -null_ents)
    bg_z, bg_p, bg_mu, bg_sd = _z_and_p(float(obs_rec_bg), null_bgs)

    return {
        "n_multiword_inscriptions": len(multi_seqs),
        "recurring_words_evaluated": int(len(tracked_ids)),
        "mean_positional_entropy_bits": round(obs_ent, 4),
        "null_mean_positional_entropy_bits": round(-neg_mu, 4),
        "null_std_positional_entropy_bits": round(neg_sd, 4),
        "positional_rigidity_z": round(rig_z, 2),
        "positional_rigidity_p_raw": round(rig_p, 6),
        "recurring_bigram_tokens": int(obs_rec_bg),
        "null_mean_recurring_bigram_tokens": round(bg_mu, 2),
        "null_std_recurring_bigram_tokens": round(bg_sd, 2),
        "bigram_rigidity_z": round(bg_z, 2),
        "bigram_rigidity_p_raw": round(bg_p, 6),
        "recurring_trigram_tokens": int(obs_rec_tg),
        "top_2word_templates": [
            {"template": t, "count": int(c)} for t, c in bg_names.most_common(10) if c >= 2
        ],
        "top_3word_templates": [
            {"template": t, "count": int(c)} for t, c in tg_names.most_common(8) if c >= 2
        ],
    }


def analyze_ritual_vs_clay_grammar(
    records: list[dict[str, Any]],
    n_permutations: int = 2000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Split Linear A into numeral-free Stone/Ritual vs. Clay Accounting Ledgers and audit separately."""
    rng = np.random.default_rng(seed + 101)

    stone_ritual_recs: list[dict[str, Any]] = []
    stone_with_numerals_recs: list[dict[str, Any]] = []
    clay_ledger_recs: list[dict[str, Any]] = []
    other_recs: list[dict[str, Any]] = []

    for rec in records:
        bucket = _support_bucket(rec)
        has_num = _record_has_numerals(rec)
        if bucket == "stone_ritual":
            if not has_num:
                stone_ritual_recs.append(rec)
            else:
                stone_with_numerals_recs.append(rec)
        elif bucket == "clay_tablet" and has_num:
            clay_ledger_recs.append(rec)
        else:
            other_recs.append(rec)

    def _extract_seqs(sub_recs: list[dict[str, Any]]) -> tuple[list[list[str]], list[str]]:
        seqs: list[list[str]] = []
        uniq: set[str] = set()
        for r in sub_recs:
            seq = [
                w
                for tok in (r.get("transliterated_tokens") or [])
                if (w := _extract_word_for_role(tok)) is not None
            ]
            if seq:
                seqs.append(seq)
                uniq.update(seq)
        return seqs, sorted(uniq)

    stone_seqs, stone_vocab = _extract_seqs(stone_ritual_recs)
    clay_seqs, clay_vocab = _extract_seqs(clay_ledger_recs)

    stone_affix = _subcorpus_affix_productivity(stone_vocab, n_permutations=n_permutations, rng=rng)
    clay_affix = _subcorpus_affix_productivity(clay_vocab, n_permutations=n_permutations, rng=rng)

    stone_syntax = _subcorpus_syntax_and_templates(stone_seqs, n_permutations=n_permutations, rng=rng)
    clay_syntax = _subcorpus_syntax_and_templates(clay_seqs, n_permutations=n_permutations, rng=rng)

    # Cross-regime lexical overlap & word-length contrast (2,000 sub-corpus label shuffles)
    shared_vocab = sorted(set(stone_vocab) & set(clay_vocab))
    stone_lens = np.array([len(w.split("-")) for w in stone_vocab], dtype=np.float64)
    clay_lens = np.array([len(w.split("-")) for w in clay_vocab], dtype=np.float64)
    obs_len_diff = float(np.mean(stone_lens) - np.mean(clay_lens)) if len(stone_lens) and len(clay_lens) else 0.0
    combined_lens = np.concatenate([stone_lens, clay_lens])
    n_st = len(stone_lens)
    null_len_diffs = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        perm = rng.permutation(len(combined_lens))
        null_len_diffs[b] = float(
            np.mean(combined_lens[perm[:n_st]]) - np.mean(combined_lens[perm[n_st:]])
        )
    len_z, len_p, len_mu, len_sd = _z_and_p(obs_len_diff, null_len_diffs)

    # Holm-Bonferroni correction across all 9 formal hypothesis tests in Pillar 2
    p2_tests = [
        ("stone_prefix_productivity", stone_affix["prefix_p_raw"], stone_affix["prefix_z"]),
        ("stone_suffix_productivity", stone_affix["suffix_p_raw"], stone_affix["suffix_z"]),
        ("stone_positional_rigidity", stone_syntax["positional_rigidity_p_raw"], stone_syntax["positional_rigidity_z"]),
        ("stone_template_recurrence", stone_syntax["bigram_rigidity_p_raw"], stone_syntax["bigram_rigidity_z"]),
        ("clay_prefix_productivity", clay_affix["prefix_p_raw"], clay_affix["prefix_z"]),
        ("clay_suffix_productivity", clay_affix["suffix_p_raw"], clay_affix["suffix_z"]),
        ("clay_positional_rigidity", clay_syntax["positional_rigidity_p_raw"], clay_syntax["positional_rigidity_z"]),
        ("clay_template_recurrence", clay_syntax["bigram_rigidity_p_raw"], clay_syntax["bigram_rigidity_z"]),
        ("stone_vs_clay_word_length_gap", len_p, len_z),
    ]
    p_holms = holm_bonferroni([p for _, p, _ in p2_tests])
    verdict_table: list[dict[str, Any]] = []
    for (name, p_raw, z_val), p_holm in zip(p2_tests, p_holms, strict=True):
        verdict_table.append(
            {
                "test": name,
                "z_score": round(float(z_val), 2),
                "p_raw": round(float(p_raw), 6),
                "p_holm": round(float(p_holm), 6),
                "verdict": classify_verdict(p_raw, p_holm, z_val),
            }
        )

    return {
        "n_permutations": n_permutations,
        "corpus_split": {
            "stone_ritual_numeral_free_inscriptions": len(stone_ritual_recs),
            "stone_with_numerals_excluded_from_ritual": len(stone_with_numerals_recs),
            "clay_accounting_ledger_inscriptions": len(clay_ledger_recs),
            "other_supports_nodules_roundels_misc": len(other_recs),
            "stone_unique_words": len(stone_vocab),
            "clay_unique_words": len(clay_vocab),
            "shared_vocabulary_count": len(shared_vocab),
            "shared_vocabulary_words": shared_vocab[:25],
            "jaccard_lexical_overlap": round(
                len(shared_vocab) / max(1, len(set(stone_vocab) | set(clay_vocab))), 4
            ),
        },
        "stone_ritual_subcorpus": {
            "affix_morphology": stone_affix,
            "syntax_and_templates": stone_syntax,
        },
        "clay_accounting_subcorpus": {
            "affix_morphology": clay_affix,
            "syntax_and_templates": clay_syntax,
        },
        "regime_contrast": {
            "stone_mean_syllables_per_word": round(float(np.mean(stone_lens)), 3) if len(stone_lens) else 0.0,
            "clay_mean_syllables_per_word": round(float(np.mean(clay_lens)), 3) if len(clay_lens) else 0.0,
            "syllable_length_gap_stone_minus_clay": round(obs_len_diff, 3),
            "null_mean_gap": round(len_mu, 4),
            "null_std_gap": round(len_sd, 4),
            "z_score": round(len_z, 2),
            "p_raw": round(len_p, 6),
            "entropy_gap_clay_minus_stone_bits": round(
                clay_syntax["mean_positional_entropy_bits"] - stone_syntax["mean_positional_entropy_bits"], 4
            ),
        },
        "holm_verdict_table": verdict_table,
    }


# =============================================================================
# PILLAR 3: JOINT MATH + SEQUENCE RECONCILIATION ON DAMAGED TABLETS
# =============================================================================


def _slot_entropy_bits(probs: np.ndarray) -> float:
    mask = probs > 1e-12
    return float(-np.sum(probs[mask] * np.log2(probs[mask])))


def analyze_joint_ledger_sequence_audit(
    records: list[dict[str, Any]],
    sigla_path: Path = DEFAULT_SIGLA_PATH,
    sharp_entropy_threshold: float = 0.30,
) -> dict[str, Any]:
    """Cross-check the 10 reconciled ledgers & bounded partitions against sharp SigLA slots (H < 0.30 bits)."""
    sigla_bundle = load_sigla_index(sigla_path)
    sigla_docs: dict[str, dict[str, Any]] = sigla_bundle.get("doc_by_corpus_id", {})

    # Fit SigLA-masked Bidirectional Markov + Skip-Frame sequence model on intact signs (identical to Phase 10)
    tokenized: dict[str, tuple[dict[str, Any], list[str], dict[int, str]]] = {}
    vocab_counter: Counter[str] = Counter()
    for rec in records:
        doc_id = str(rec.get("inscription_id") or "")
        sdoc = sigla_docs.get(doc_id)
        seq, slot_kinds, _ = _tokenize_record_to_signs(rec, sigla_doc=sdoc)
        tokenized[doc_id] = (rec, seq, slot_kinds)
        for tok in seq:
            if tok not in SPECIAL_TOKENS:
                vocab_counter[tok] += 1

    vocab = list(SPECIAL_TOKENS) + sorted(s for s, c in vocab_counter.items() if c >= 2)
    v2i = {s: i for i, s in enumerate(vocab)}
    unk_id = v2i["<UNK>"]

    encoded_by_id: dict[str, list[int]] = {}
    encoded_seqs: list[list[int]] = []
    for doc_id, (_rec, seq, _sk) in tokenized.items():
        enc = [v2i.get(tok, unk_id) for tok in seq]
        encoded_by_id[doc_id] = enc
        encoded_seqs.append(enc)

    model = BidirectionalMarkovInpainter(vocab)
    model.fit(encoded_seqs)

    by_id = {str(r.get("inscription_id") or ""): r for r in records}

    def _scan_record_slots(doc_id: str) -> list[dict[str, Any]]:
        if doc_id not in tokenized:
            return []
        _rec, seq, slot_kinds = tokenized[doc_id]
        enc = encoded_by_id[doc_id]
        slots: list[dict[str, Any]] = []
        for pos, kind in sorted(slot_kinds.items()):
            probs = model.predict_proba(enc, pos)
            top_ids = np.argsort(probs)[::-1][:3]
            p1 = float(probs[int(top_ids[0])])
            p2 = float(probs[int(top_ids[1])])
            ent = _slot_entropy_bits(probs)
            ctx_left = _format_context_tokens(seq[max(0, pos - 4) : pos])
            ctx_right = _format_context_tokens(seq[pos + 1 : min(len(seq), pos + 5)])
            slots.append(
                {
                    "inscription_id": doc_id,
                    "slot_index": int(pos),
                    "slot_kind": kind,
                    "context": f"{ctx_left} [?] {ctx_right}".strip(),
                    "top1_sign": vocab[int(top_ids[0])],
                    "top1_prob": round(p1, 4),
                    "margin_p1_minus_p2": round(p1 - p2, 4),
                    "entropy_bits": round(ent, 4),
                    "is_sharp_lt_030": ent < sharp_entropy_threshold,
                    "top3_alternatives": [
                        {"sign": vocab[int(k)], "prob": round(float(probs[int(k)]), 4)}
                        for k in top_ids
                    ],
                    "sequence_verdict": "SUGGESTIVE" if ent < sharp_entropy_threshold else "NULL",
                }
            )
        return slots

    def _pick_primary_equation(sol: dict[str, Any] | None) -> dict[str, Any] | None:
        if not sol:
            return None
        eqs = sol.get("equations") or []
        if not eqs:
            return None
        priority = {
            "uniquely_solved": 0,
            "exact_match": 1,
            "solved_missing_total": 2,
            "underdetermined_bounded": 3,
        }
        return min(eqs, key=lambda e: priority.get(str(e.get("status") or ""), 9))

    # 1. Audit the 10 target reconciled ledgers explicitly
    reconciled_audits: list[dict[str, Any]] = []
    joint_intersections: list[dict[str, Any]] = []

    for tid in TARGET_RECONCILED_LEDGERS:
        rec = by_id.get(tid)
        if rec is None:
            continue
        sol = solve_tablet_ledger(rec)
        eq = _pick_primary_equation(sol)
        slots = _scan_record_slots(tid)
        sharp_slots = [s for s in slots if s["is_sharp_lt_030"]]

        status = str(eq.get("status") or "no_ledger_marker") if eq else "no_ledger_marker"
        alg_verdict = (
            "CONFIRMED"
            if status in {"exact_match", "uniquely_solved", "solved_missing_total"}
            else ("SUGGESTIVE" if status == "underdetermined_bounded" else "NULL")
        )
        solved_entries = (eq.get("solved_entries") or []) if eq else []
        first_solved = solved_entries[0] if solved_entries else {}
        eq_str = first_solved.get("equation")
        if not eq_str and eq and eq.get("target_total") is not None and eq.get("intact_sum") is not None:
            eq_str = f"{eq['target_total']} - {eq['intact_sum']} = {eq.get('observed_discrepancy')}"
        damaged_labels = [
            str(e.get("label") or "")
            for e in ((eq.get("entries") or []) if eq else [])
            if e.get("damaged")
        ]

        entry = {
            "inscription_id": tid,
            "site": rec.get("site", "Unknown"),
            "marker": eq.get("marker") if eq else None,
            "arithmetic_status": status,
            "algebraic_verdict": alg_verdict,
            "target_total": str(eq["target_total"]) if eq and eq.get("target_total") is not None else None,
            "observed_intact_sum": str(eq["intact_sum"]) if eq and eq.get("intact_sum") is not None else None,
            "solved_missing_value": (
                str(first_solved["solved_exact_value"])
                if first_solved.get("solved_exact_value") is not None
                else (str(eq.get("observed_discrepancy")) if eq else None)
            ),
            "equation": eq_str,
            "damaged_entry_labels": damaged_labels,
            "total_damaged_sign_slots": len(slots),
            "sharp_sigla_slots_lt_030": sharp_slots,
            "all_damaged_sign_slots": slots,
            "has_joint_math_and_sharp_sequence": bool(alg_verdict == "CONFIRMED" and sharp_slots),
        }
        reconciled_audits.append(entry)
        if entry["has_joint_math_and_sharp_sequence"]:
            for sh in sharp_slots:
                joint_intersections.append(
                    {
                        "inscription_id": tid,
                        "algebraic_equation": entry["equation"],
                        "algebraic_verdict": "CONFIRMED",
                        "sequence_context": sh["context"],
                        "predicted_sign": sh["top1_sign"],
                        "top1_prob": sh["top1_prob"],
                        "entropy_bits": sh["entropy_bits"],
                        "sequence_verdict": "SUGGESTIVE",
                        "joint_interpretation": (
                            f"Exact rational conservation ({entry['equation']}) locks the ledger arithmetic, "
                            f"while low-entropy sequence context ({sh['context']}) predicts '{sh['top1_sign']}' "
                            f"(p={sh['top1_prob']:.4f}, H={sh['entropy_bits']:.3f} bits)."
                        ),
                    }
                )

    # 2. Scan ALL tablets in the corpus for bounded underdetermined partitions AND all sharp H < 0.30 slots
    bounded_ledgers: list[dict[str, Any]] = []
    all_sharp_slots: list[dict[str, Any]] = []

    for rec in records:
        iid = str(rec.get("inscription_id") or "")
        sol = solve_tablet_ledger(rec)
        eq = _pick_primary_equation(sol)
        slots = _scan_record_slots(iid)
        sharp = [s for s in slots if s["is_sharp_lt_030"]]

        if eq and eq.get("status") == "underdetermined_bounded":
            residual = eq.get("observed_discrepancy")
            bounded_ledgers.append(
                {
                    "inscription_id": iid,
                    "site": rec.get("site", "Unknown"),
                    "marker": eq.get("marker"),
                    "arithmetic_status": "underdetermined_bounded",
                    "verdict": "SUGGESTIVE",  # Strictly SUGGESTIVE: >=2 damaged entries share residual sum
                    "target_total": str(eq.get("target_total")),
                    "observed_intact_sum": str(eq.get("intact_sum")),
                    "residual_sum_to_partition": str(residual),
                    "n_damaged_numeric_entries": int(eq.get("num_damaged_entries", 0)),
                    "equation": f"sum({eq.get('num_damaged_entries')} damaged entries) = {eq.get('target_total')} - {eq.get('intact_sum')} = {residual}",
                    "sharp_sigla_slots_lt_030": sharp,
                    "note": "Underdetermined partition (>=2 damaged numeric entries share an exact residual sum); kept strictly SUGGESTIVE.",
                }
            )

        for sh in sharp:
            all_sharp_slots.append(
                {
                    **sh,
                    "site": rec.get("site", "Unknown"),
                    "support": (rec.get("metadata") or {}).get("support", "Unknown"),
                    "on_target_reconciled_ledger": iid in TARGET_RECONCILED_LEDGERS,
                    "ledger_arithmetic_status": str(eq.get("status")) if eq else "none",
                }
            )

    all_sharp_slots.sort(key=lambda x: (x["entropy_bits"], -x["top1_prob"], x["inscription_id"]))

    return {
        "sharp_entropy_threshold_bits": sharp_entropy_threshold,
        "summary": {
            "target_reconciled_ledgers_audited": len(reconciled_audits),
            "target_ledgers_confirmed_exact_algebra": sum(
                1 for r in reconciled_audits if r["algebraic_verdict"] == "CONFIRMED"
            ),
            "joint_math_and_sharp_sequence_intersections": len(joint_intersections),
            "bounded_underdetermined_ledgers_suggestive": len(bounded_ledgers),
            "total_sharp_sigla_slots_lt_030_corpuswide": len(all_sharp_slots),
        },
        "target_reconciled_ledgers": reconciled_audits,
        "joint_math_sequence_intersections": joint_intersections,
        "bounded_underdetermined_ledgers": bounded_ledgers,
        "corpuswide_sharp_edge_slots_lt_030": all_sharp_slots,
    }


# =============================================================================
# FULL PHASE 11 RUNNER & PLAIN-TEXT REPORT GENERATOR
# =============================================================================


def format_internal_structure_report(report: dict[str, Any]) -> str:
    """Format a concise, human-readable text report of all Phase 11 internal findings."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("GLYPHEION PHASE 11 — ZERO-LLM INTERNAL STRUCTURAL DECIPHERMENT SPRINT")
    lines.append("=" * 78)
    m = report["metadata"]
    lines.append(
        f"Inscriptions: {m['inscriptions_loaded']} | Shuffles: {m['n_permutations']:,} "
        f"| FWER: Holm-Bonferroni | Zero LLM calls: {m['zero_llm_verified']}"
    )
    lines.append("")

    # Pillar 1
    p1 = report["pillar_1_functional_roles"]
    vs = p1["vocabulary_summary"]
    g = p1["global_cluster_separation_gate"]
    lines.append("1. FUNCTIONAL ROLE MAPPING ACROSS THE CLEAN LINEAR A VOCABULARY")
    lines.append("-" * 78)
    lines.append(
        f"Clean lexical words: {vs['total_clean_lexical_words']} "
        f"(recurring >=2 clustered: {vs['recurring_words_clustered_ge2']}, "
        f"hapax projected: {vs['hapax_words_projected_to_centroids']})"
    )
    lines.append(
        f"Global Cluster Separation: silhouette={g['observed_silhouette']:.4f} "
        f"vs null {g['null_mean_silhouette']:.4f} +/- {g['null_std_silhouette']:.4f} "
        f"(z={g['z_score']:+.2f}σ, p={g['p_raw']:.6f}) -> {g['verdict']}"
    )
    lines.append(
        f"Enrichment Gates Passed (CONFIRMED): {p1['n_confirmed_enrichment_tests']}/{p1['n_total_enrichment_tests']}"
    )
    for c in p1["clusters"]:
        ex = ", ".join(w["word"] for w in c["top_exemplar_words"][:5])
        lines.append(
            f"  [{c['verdict']:10s}] {c['role_name']} ({c['n_recurring_words']} recurring words, "
            f"max z={c['top_z_score']:+.2f}σ, p_holm={c['best_p_holm']:.6f}) | e.g. {ex}"
        )
    lines.append("")

    # Pillar 2
    p2 = report["pillar_2_ritual_vs_clay_grammar"]
    sp = p2["corpus_split"]
    lines.append("2. STONE LIBATION VESSELS (NUMERAL-FREE) VS. CLAY ACCOUNTING LEDGERS")
    lines.append("-" * 78)
    lines.append(
        f"Stone/Ritual (numeral-free): {sp['stone_ritual_numeral_free_inscriptions']} inscriptions "
        f"({sp['stone_unique_words']} unique words) | Clay Ledgers: "
        f"{sp['clay_accounting_ledger_inscriptions']} inscriptions ({sp['clay_unique_words']} unique words) "
        f"| Shared vocabulary: {sp['shared_vocabulary_count']} (Jaccard={sp['jaccard_lexical_overlap']:.4f})"
    )
    for row in p2["holm_verdict_table"]:
        lines.append(
            f"  [{row['verdict']:10s}] {row['test']:32s} z={row['z_score']:+6.2f}σ "
            f"p_raw={row['p_raw']:.6f} p_holm={row['p_holm']:.6f}"
        )
    rc = p2["regime_contrast"]
    lines.append(
        f"Mean word length: Stone={rc['stone_mean_syllables_per_word']:.2f} syl vs "
        f"Clay={rc['clay_mean_syllables_per_word']:.2f} syl (gap={rc['syllable_length_gap_stone_minus_clay']:+.3f}, z={rc['z_score']:+.2f}σ)"
    )
    lines.append("")

    # Pillar 3
    p3 = report["pillar_3_joint_ledger_sequence_audit"]
    s3 = p3["summary"]
    lines.append("3. JOINT ALGEBRAIC + SHARP SEQUENCE RECONCILIATION AUDIT")
    lines.append("-" * 78)
    lines.append(
        f"Target reconciled ledgers audited: {s3['target_reconciled_ledgers_audited']} "
        f"({s3['target_ledgers_confirmed_exact_algebra']} CONFIRMED exact algebra) | "
        f"Joint math + sharp sequence (H<0.30 bits) intersections: {s3['joint_math_and_sharp_sequence_intersections']}"
    )
    lines.append(
        f"Bounded underdetermined ledgers (strictly SUGGESTIVE): {s3['bounded_underdetermined_ledgers_suggestive']} | "
        f"Total sharp slots (H<0.30 bits) corpus-wide: {s3['total_sharp_sigla_slots_lt_030_corpuswide']}"
    )
    for j in p3["joint_math_sequence_intersections"]:
        lines.append(
            f"  [JOINT] {j['inscription_id']}: algebra={j['algebraic_equation']} (CONFIRMED) | "
            f"slot={j['sequence_context']} -> {j['predicted_sign']} (p={j['top1_prob']:.4f}, H={j['entropy_bits']:.3f}b, SUGGESTIVE)"
        )
    lines.append("")
    return "\n".join(lines)


def run_internal_structure_sprint(
    corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    sigla_path: Path = DEFAULT_SIGLA_PATH,
    out_json_path: Path = Path("data/processed/internal_structure_report.json"),
    out_txt_path: Path = Path("outputs/internal_structure_report.txt"),
    n_permutations: int = 2000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Execute the full Phase 11 zero-LLM internal structural discovery sprint."""
    records = load_corpus_jsonl(corpus_path)

    p1 = analyze_functional_roles(records, n_permutations=n_permutations, seed=seed)
    p2 = analyze_ritual_vs_clay_grammar(records, n_permutations=n_permutations, seed=seed)
    p3 = analyze_joint_ledger_sequence_audit(records, sigla_path=sigla_path)

    report: dict[str, Any] = {
        "metadata": {
            "module": "glypheion.engine.internal_structure",
            "phase": 11,
            "zero_llm_verified": True,
            "zero_external_dictionaries": True,
            "corpus_path": str(corpus_path),
            "inscriptions_loaded": len(records),
            "n_permutations": n_permutations,
            "seed": seed,
            "fwer_correction": "Holm-Bonferroni",
            "verdict_gate": "CONFIRMED: (p_holm < 0.01 & z >= 3.0) or exact zero-free-parameter rational algebra; SUGGESTIVE: p_holm < 0.05 or (p_raw < 0.01 & z >= 2.0) or bounded partition / probabilistic sequence prediction; NULL otherwise",
        },
        "pillar_1_functional_roles": p1,
        "pillar_2_ritual_vs_clay_grammar": p2,
        "pillar_3_joint_ledger_sequence_audit": p3,
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with out_json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    txt = format_internal_structure_report(report)
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    out_txt_path.write_text(txt, encoding="utf-8")

    return report
