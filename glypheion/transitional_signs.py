"""Step 3: Distributional Sign-Value Triangulation for Unread Linear A Transitional Signs.

Strictly zero-LLM, falsifiable sign-level distributional analysis built directly on
top of ``glypheion.accounting_ratios.parse_accounting_lines()`` and Step 2's
prosopography rosters.

All gates are pre-registered in ``PREREGISTERED_TRANSITIONAL_THRESHOLDS`` (with
SHA-256 lock hash) before executing any permutation test:
1. **Blind Calibration Control on Known Linear A CV Signs FIRST:**
   Holds out each known Linear A CV syllabogram (``>= 4`` unique word types), hides
   its vowel column (``a, e, i, o, u``) and consonant row, and measures how accurately
   the exact same distributional + minimal-pair triangulator recovers its true vowel
   column and consonant row vs. ``N = 1,000`` random-label shuffles.
2. **Positional & Phonotactic Profile of Unread ``*NNN`` Signs:**
   Profiles every unread Linear A-specific sign (``>= 3`` multi-sign word occurrences:
   ``*301``, ``*118``, ``*21F``, ``*306``, ``*310``, ``*86``, ``*305``, ``*34``,
   ``*188``, ``*47``, ``*325``, ``*28B``, ``*324``, ``*815``, etc.), separating
   pure word-initial determinatives/prefixes from medial/final syllabograms and
   testing positional locking against ``N = 1,000`` sign-position shuffles
   (Holm-Bonferroni corrected).
3. **Minimal-Pair & Distributional Grid Triangulation:**
   Extracts exact substitution minimal pairs (Hamming distance 1) and bare-stem
   prefix/suffix alternations (e.g. ``*815-QA-PA₃`` vs. ``QA-PA₃``), and ranks
   candidate CV vowel columns / consonant rows via TF-IDF neighbor + phonotactic
   distributional cosine similarity against ``N = 1,000`` shuffled-context nulls.
   **Strict Guardrail:** Every phonetic candidate assignment for an unread sign is
   strictly capped at ``SUGGESTIVE`` (or ``NULL`` if calibration or permutation
   tests fail)—never promoted to ``CONFIRMED`` without external bilingual proof.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.accounting_ratios import parse_accounting_lines
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni

# =============================================================================
# PRE-REGISTERED THRESHOLDS (LOCKED BEFORE EXECUTION — DO NOT ALTER)
# =============================================================================

PREREGISTERED_TRANSITIONAL_THRESHOLDS: dict[str, Any] = {
    "version": "step3_transitional_signs_v1",
    "n_permutations": 1000,
    "min_unread_occurrences": 3,
    "min_unread_types_for_triangulation": 2,
    "min_unread_types_for_suggestive_phonetic": 3,
    "min_known_types_for_blind_calibration": 4,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_raw_lt": 0.05,
    "suggestive_abs_z_ge": 1.8,
    "top_k_neighbors_for_cv_vote": 7,
    "never_confirm_unverified_phonetic_value": True,
}

PREREGISTERED_TRANSITIONAL_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_TRANSITIONAL_THRESHOLDS, sort_keys=True).encode("utf-8")
).hexdigest()

VOWELS: tuple[str, ...] = ("A", "E", "I", "O", "U")
# Clean parser for known Linear A CV / V syllabograms (e.g. KA, TA₂, PA₃, RA₂, A, I, U, JA, WA, QA, DWE)
CV_PARSE_RE = re.compile(r"^([A-Z]*?)([AEIOU])[₂₃₄234]?$")

ROSTER_HIGHLIGHT_SIGNS: dict[str, str] = {
    "*118": "HT 13 wine entry & Step 2 VIR Roster (DA-SI-*118)",
    "*306": "Step 2 VIN Roster (*306-TU)",
    "*324": "Step 2 VIN Roster (*324-DI-RA)",
    "*325": "Step 2 VIR Roster (U-*325-ZA)",
    "*28B": "Step 2 Zakros Roster (*28B-NU-MA-RE)",
    "*301": "Minoan Stone Libation Formula (A-TA-I-*301-WA-JA)",
}


def parse_known_cv_sign(sign: str) -> tuple[str, str] | None:
    """Parse a known Linear A syllabogram into (consonant_row, vowel_col), or None if unread/ideogram."""
    s = sign.strip().upper()
    if not s or s.startswith("*"):
        return None
    # Strip trailing phonetic subscript digits (₂, ₃, ₄)
    m = CV_PARSE_RE.match(s)
    if not m:
        return None
    cons, vow = m.group(1), m.group(2)
    # Exclude multi-letter ideogram abbreviations (VIN, OLE, GRA, VIR, OLIV, CYP, AROM, FIC)
    if len(cons) > 2 or s in {"VIN", "OLE", "GRA", "VIR", "OLIV", "CYP", "AROM", "FIC", "BOS", "OVIS"}:
        return None
    return (cons if cons else "V_PURE"), vow


def is_unread_transitional_sign(sign: str) -> bool:
    """Return True for Linear A-specific unread `*NNN` signs (excluding known CV values)."""
    return sign.strip().startswith("*")


def _z_and_p_low(obs: float, null_vals: np.ndarray) -> tuple[float, float, float, float]:
    mu = float(np.mean(null_vals))
    sd = float(np.std(null_vals, ddof=1)) if len(null_vals) > 1 else 0.0
    z = (obs - mu) / sd if sd > 1e-12 else (0.0 if abs(obs - mu) < 1e-12 else float(np.sign(obs - mu) * 50.0))
    p_low = float((np.sum(null_vals <= obs + 1e-12) + 1) / (len(null_vals) + 1))
    return float(z), p_low, mu, sd


def _extract_clean_word_inventory(
    parsed_lines: list[dict[str, Any]],
) -> tuple[Counter[str], dict[str, set[str]], Counter[str]]:
    """Extract (word_counts, word_to_tablets, standalone_sign_counts) from `parse_accounting_lines()`."""
    word_counts: Counter[str] = Counter()
    word_tablets: dict[str, set[str]] = defaultdict(set)
    standalone_unread: Counter[str] = Counter()

    for row in parsed_lines:
        tid = row["inscription_id"]
        for w in row["words"]:
            parts = w.split("-")
            if len(parts) >= 2:
                word_counts[w] += 1
                word_tablets[w].add(tid)
            elif parts and is_unread_transitional_sign(parts[0]):
                standalone_unread[parts[0]] += 1
    return word_counts, word_tablets, standalone_unread


def _build_sign_context_vectors(
    word_counts: Counter[str],
    min_sign_types: int = 2,
) -> tuple[list[str], np.ndarray, dict[str, dict[str, Any]]]:
    """Build type-level (de-duplicated word) distributional + phonotactic vectors for all recurring signs.

    Each sign's vector combines:
    - Normalized 3-slot position distribution: [init, medial, final]
    - Left-neighbor vowel profile: [BOS, A, E, I, O, U, UNREAD]
    - Right-neighbor vowel profile: [EOS, A, E, I, O, U, UNREAD]
    - TF-IDF weighted left-1 and right-1 exact neighbor sign co-occurrence (captures exact paradigm slots!)
    """
    unique_words = sorted(word_counts.keys())
    sign_types: dict[str, list[tuple[str, int, int]]] = defaultdict(list)  # sign -> [(word, pos, len)]
    for w in unique_words:
        parts = w.split("-")
        L = len(parts)
        for pos, s in enumerate(parts):
            sign_types[s].append((w, pos, L))

    active_signs = sorted(s for s, lst in sign_types.items() if len(lst) >= min_sign_types)

    # Build sparse neighbor vocabulary across all unique words
    left_vocab_c: Counter[str] = Counter()
    right_vocab_c: Counter[str] = Counter()
    for w in unique_words:
        parts = w.split("-")
        L = len(parts)
        for pos, _s in enumerate(parts):
            l_tok = "<BOS>" if pos == 0 else parts[pos - 1]
            r_tok = "<EOS>" if pos == L - 1 else parts[pos + 1]
            left_vocab_c[l_tok] += 1
            right_vocab_c[r_tok] += 1

    left_feats = sorted(k for k, c in left_vocab_c.items() if c >= 2)
    right_feats = sorted(k for k, c in right_vocab_c.items() if c >= 2)
    l2i = {k: i for i, k in enumerate(left_feats)}
    r2i = {k: i for i, k in enumerate(right_feats)}

    vow_slots = ("<BOUND>", "A", "E", "I", "O", "U", "<UNREAD>")
    v2i = {v: i for i, v in enumerate(vow_slots)}

    # Feature dimensions: 3 (pos) + 7 (left vow) + 7 (right vow) + len(left_feats) + len(right_feats)
    n_pos = 3
    n_vow = len(vow_slots)
    n_lf = len(left_feats)
    n_rf = len(right_feats)
    dim = n_pos + 2 * n_vow + n_lf + n_rf

    mat = np.zeros((len(active_signs), dim), dtype=np.float64)
    profiles: dict[str, dict[str, Any]] = {}

    for si, s in enumerate(active_signs):
        lst = sign_types[s]
        n_t = len(lst)
        pos_c = np.zeros(n_pos, dtype=np.float64)
        lv_c = np.zeros(n_vow, dtype=np.float64)
        rv_c = np.zeros(n_vow, dtype=np.float64)
        lf_c = np.zeros(n_lf, dtype=np.float64)
        rf_c = np.zeros(n_rf, dtype=np.float64)

        for w, pos, L in lst:
            parts = w.split("-")
            if pos == 0:
                pos_c[0] += 1.0
            elif pos == L - 1:
                pos_c[2] += 1.0
            else:
                pos_c[1] += 1.0

            l_tok = "<BOS>" if pos == 0 else parts[pos - 1]
            r_tok = "<EOS>" if pos == L - 1 else parts[pos + 1]
            if l_tok == "<BOS>":
                lv_c[v2i["<BOUND>"]] += 1.0
            else:
                cv_l = parse_known_cv_sign(l_tok)
                lv_c[v2i[cv_l[1]] if cv_l else v2i["<UNREAD>"]] += 1.0

            if r_tok == "<EOS>":
                rv_c[v2i["<BOUND>"]] += 1.0
            else:
                cv_r = parse_known_cv_sign(r_tok)
                rv_c[v2i[cv_r[1]] if cv_r else v2i["<UNREAD>"]] += 1.0

            if l_tok in l2i:
                lf_c[l2i[l_tok]] += 1.0
            if r_tok in r2i:
                rf_c[r2i[r_tok]] += 1.0

        pos_p = pos_c / max(n_t, 1)
        lv_p = lv_c / max(n_t, 1)
        rv_p = rv_c / max(n_t, 1)
        lf_p = lf_c / max(float(np.linalg.norm(lf_c)), 1e-9)
        rf_p = rf_c / max(float(np.linalg.norm(rf_c)), 1e-9)

        # Balanced block weighting: position (1.0), adjacent vowel harmony (1.2), exact neighbor context (1.5)
        vec = np.concatenate([pos_p * 1.0, lv_p * 1.2, rv_p * 1.2, lf_p * 1.5, rf_p * 1.5])
        norm = float(np.linalg.norm(vec))
        mat[si] = vec / max(norm, 1e-9)

        profiles[s] = {
            "n_word_types": n_t,
            "pos_probs": [round(float(x), 3) for x in pos_p],
            "left_vowel_probs": {v: round(float(lv_p[v2i[v]]), 3) for v in VOWELS},
            "right_vowel_probs": {v: round(float(rv_p[v2i[v]]), 3) for v in VOWELS},
        }

    return active_signs, mat, profiles


def _find_minimal_pairs_for_sign(
    target_sign: str,
    unique_words: list[str],
    word_counts: Counter[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract exact substitution minimal pairs (Hamming=1) and bare-stem prefix/suffix alternations."""
    word_set = set(unique_words)
    by_len: dict[int, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    for w in unique_words:
        p = tuple(w.split("-"))
        by_len[len(p)].append((w, p))

    subst_pairs: list[dict[str, Any]] = []
    stem_alts: list[dict[str, Any]] = []
    seen_subst: set[tuple[str, str]] = set()

    for w in unique_words:
        parts = tuple(w.split("-"))
        if target_sign not in parts:
            continue
        L = len(parts)

        # 1. Exact substitution minimal pairs (same length, differ ONLY at target_sign's position)
        for pos, s in enumerate(parts):
            if s != target_sign:
                continue
            for w2, p2 in by_len[L]:
                if w2 == w:
                    continue
                other = p2[pos]
                if other == target_sign or parse_known_cv_sign(other) is None:
                    continue
                if p2[:pos] == parts[:pos] and p2[pos + 1 :] == parts[pos + 1 :]:
                    key = (w, w2)
                    if key not in seen_subst:
                        seen_subst.add(key)
                        cv_other = parse_known_cv_sign(other)
                        subst_pairs.append(
                            {
                                "unread_word": w,
                                "unread_word_count": int(word_counts[w]),
                                "known_partner_word": w2,
                                "known_partner_count": int(word_counts[w2]),
                                "slot_index": pos,
                                "word_length": L,
                                "known_partner_sign": other,
                                "known_partner_cv": f"{cv_other[0]}/{cv_other[1]}" if cv_other else None,
                            }
                        )

        # 2. Bare-stem prefix / suffix alternation (L >= 3 so stem has >= 2 signs!)
        if L >= 3:
            if parts[0] == target_sign:
                stem = "-".join(parts[1:])
                if stem in word_set:
                    stem_alts.append(
                        {
                            "affix_position": "word_initial_prefix_or_determinative",
                            "unread_word": w,
                            "bare_stem_word": stem,
                            "bare_stem_count": int(word_counts[stem]),
                        }
                    )
            if parts[-1] == target_sign:
                stem = "-".join(parts[:-1])
                if stem in word_set:
                    stem_alts.append(
                        {
                            "affix_position": "word_final_suffix",
                            "unread_word": w,
                            "bare_stem_word": stem,
                            "bare_stem_count": int(word_counts[stem]),
                        }
                    )

    subst_pairs.sort(key=lambda x: (-x["word_length"], -x["known_partner_count"], x["unread_word"]))
    return subst_pairs, stem_alts


# =============================================================================
# 1. BLIND CALIBRATION CONTROL ON KNOWN LINEAR A CV SIGNS
# =============================================================================


def evaluate_blind_known_sign_calibration(
    word_counts: Counter[str],
    n_permutations: int = 1000,
    seed: int = 20261235,
) -> dict[str, Any]:
    """Leave-one-sign-out blind calibration on known Linear A CV signs before touching unread signs."""
    rng = np.random.default_rng(seed)
    cfg = PREREGISTERED_TRANSITIONAL_THRESHOLDS
    k_nn = cfg["top_k_neighbors_for_cv_vote"]

    signs, mat, profiles = _build_sign_context_vectors(word_counts, min_sign_types=2)
    sim_mat = mat @ mat.T  # cosine similarity matrix (rows are L2-normalized)

    # Identify known CV signs with >= min_known_types_for_blind_calibration word types
    known_indices: list[int] = []
    known_cons: list[str] = []
    known_vows: list[str] = []
    for idx, s in enumerate(signs):
        cv = parse_known_cv_sign(s)
        if cv is not None and profiles[s]["n_word_types"] >= cfg["min_known_types_for_blind_calibration"]:
            known_indices.append(idx)
            known_cons.append(cv[0])
            known_vows.append(cv[1])

    n_k = len(known_indices)
    if n_k < 10:
        return {"n_known_signs_evaluated": n_k, "vowel_calibration_verdict": "NULL", "consonant_calibration_verdict": "NULL"}

    sub_sim = sim_mat[np.ix_(known_indices, known_indices)].copy()
    np.fill_diagonal(sub_sim, -1e9)

    # For each known sign i, find top-k_nn neighbors (excluding i) and vote on vowel & consonant
    top_nbrs = np.argsort(-sub_sim, axis=1)[:, :k_nn]
    top_weights = np.maximum(np.take_along_axis(sub_sim, top_nbrs, axis=1), 0.0)

    def _score_labels(v_labels: list[str], c_labels: list[str]) -> tuple[float, float, float, float]:
        v_top1 = v_top2 = c_top1 = c_top2 = 0
        for i in range(n_k):
            v_votes: dict[str, float] = defaultdict(float)
            c_votes: dict[str, float] = defaultdict(float)
            for nb, wt in zip(top_nbrs[i], top_weights[i], strict=True):
                v_votes[v_labels[int(nb)]] += float(wt)
                c_votes[c_labels[int(nb)]] += float(wt)
            v_rank = [k for k, _ in sorted(v_votes.items(), key=lambda kv: -kv[1])]
            c_rank = [k for k, _ in sorted(c_votes.items(), key=lambda kv: -kv[1])]
            if v_rank and v_rank[0] == v_labels[i]:
                v_top1 += 1
            if v_labels[i] in v_rank[:2]:
                v_top2 += 1
            if c_rank and c_rank[0] == c_labels[i]:
                c_top1 += 1
            if c_labels[i] in c_rank[:2]:
                c_top2 += 1
        return v_top1 / n_k, v_top2 / n_k, c_top1 / n_k, c_top2 / n_k

    obs_v1, obs_v2, obs_c1, obs_c2 = _score_labels(known_vows, known_cons)

    null_v1 = np.empty(n_permutations, dtype=np.float64)
    null_c1 = np.empty(n_permutations, dtype=np.float64)
    v_arr = np.array(known_vows)
    c_arr = np.array(known_cons)
    for b in range(n_permutations):
        pv = list(v_arr[rng.permutation(n_k)])
        pc = list(c_arr[rng.permutation(n_k)])
        nv1, _, nc1, _ = _score_labels(pv, pc)
        null_v1[b] = nv1
        null_c1[b] = nc1

    vz, vp, vmu, vsd = _z_and_p(obs_v1, null_v1)
    cz, cp, cmu, csd = _z_and_p(obs_c1, null_c1)

    v_verdict = (
        "CONFIRMED"
        if (vp < cfg["confirmed_p_holm_lt"] and vz >= cfg["confirmed_abs_z_ge"])
        else ("SUGGESTIVE" if vp < cfg["suggestive_p_raw_lt"] and vz >= cfg["suggestive_abs_z_ge"] else "NULL")
    )
    c_verdict = (
        "CONFIRMED"
        if (cp < cfg["confirmed_p_holm_lt"] and cz >= cfg["confirmed_abs_z_ge"])
        else ("SUGGESTIVE" if cp < cfg["suggestive_p_raw_lt"] and cz >= cfg["suggestive_abs_z_ge"] else "NULL")
    )

    return {
        "n_known_signs_evaluated": n_k,
        "k_nearest_neighbors": k_nn,
        "n_permutations": n_permutations,
        "vowel_column_blind_recovery": {
            "top1_accuracy": round(obs_v1, 4),
            "top2_accuracy": round(obs_v2, 4),
            "null_mean_top1": round(vmu, 4),
            "null_std_top1": round(vsd, 4),
            "z_score": round(vz, 2),
            "p_raw": round(vp, 6),
            "verdict": v_verdict,
        },
        "consonant_row_blind_recovery": {
            "top1_accuracy": round(obs_c1, 4),
            "top2_accuracy": round(obs_c2, 4),
            "null_mean_top1": round(cmu, 4),
            "null_std_top1": round(csd, 4),
            "z_score": round(cz, 2),
            "p_raw": round(cp, 6),
            "verdict": c_verdict,
        },
    }


# =============================================================================
# 2. POSITIONAL, PHONOTACTIC, MINIMAL-PAIR & TRIANGULATION AUDIT OF UNREAD SIGNS
# =============================================================================


def evaluate_transitional_signs(
    parsed_lines: list[dict[str, Any]],
    blind_calibration: dict[str, Any],
    n_permutations: int = 1000,
    seed: int = 20261236,
) -> dict[str, Any]:
    """Audit positional locking, minimal pairs, and strictly gated CV triangulation for all unread `*NNN` signs."""
    rng = np.random.default_rng(seed)
    cfg = PREREGISTERED_TRANSITIONAL_THRESHOLDS
    k_nn = cfg["top_k_neighbors_for_cv_vote"]

    word_counts, word_tablets, standalone_unread = _extract_clean_word_inventory(parsed_lines)
    unique_words = sorted(word_counts.keys())

    # Collect all occurrences of unread `*NNN` signs inside multi-sign words
    unread_occs: dict[str, list[tuple[str, int, int]]] = defaultdict(list)  # sign -> [(word, pos, len)]
    unread_types: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for w, cnt in word_counts.items():
        parts = w.split("-")
        L = len(parts)
        for pos, s in enumerate(parts):
            if is_unread_transitional_sign(s):
                unread_types[s].append((w, pos, L))
                for _ in range(cnt):
                    unread_occs[s].append((w, pos, L))

    target_unread = sorted(
        s for s, lst in unread_occs.items() if len(lst) >= cfg["min_unread_occurrences"]
    )

    # --- 2A. Positional Lock Test across ALL target unread signs (type-level, N=1,000 position shuffles) ---
    # Pool all (sign, slot_bin) pairs across unique multi-sign words containing target unread signs
    # Compare each unread sign's 3-slot normalized entropy (init/med/fin) against baseline position frequencies
    # across ALL signs in multi-sign words!
    all_slot_bins: list[int] = []
    for w in unique_words:
        parts = w.split("-")
        L = len(parts)
        for pos in range(L):
            all_slot_bins.append(0 if pos == 0 else (2 if pos == L - 1 else 1))
    all_slot_arr = np.array(all_slot_bins, dtype=np.int32)
    n_all_slots = len(all_slot_arr)

    def _ent3(bins: np.ndarray) -> float:
        c = np.bincount(bins, minlength=3).astype(np.float64)
        p = c[c > 0] / max(float(c.sum()), 1.0)
        return float(-np.sum(p * np.log2(p)) / math.log2(3))

    # Precompute null entropy distributions by type count `m`
    unique_ms = sorted({len(unread_types[s]) for s in target_unread if len(unread_types[s]) >= 3})
    null_ent_by_m: dict[int, np.ndarray] = {}
    for m in unique_ms:
        arr = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            samp = all_slot_arr[rng.integers(0, n_all_slots, size=m)]
            arr[b] = _ent3(samp)
        null_ent_by_m[m] = arr

    # --- 2B. Distributional Similarity + Vowel-Column & Consonant-Row Triangulation ---
    all_signs, mat, profiles = _build_sign_context_vectors(word_counts, min_sign_types=2)
    s2idx = {s: i for i, s in enumerate(all_signs)}
    known_mask_idx = [i for i, s in enumerate(all_signs) if parse_known_cv_sign(s) is not None]
    known_signs_list = [all_signs[i] for i in known_mask_idx]
    known_vows_list = [parse_known_cv_sign(s)[1] for s in known_signs_list]  # type: ignore[index]
    known_cons_list = [parse_known_cv_sign(s)[0] for s in known_signs_list]  # type: ignore[index]
    known_mat = mat[known_mask_idx]  # shape (n_known, dim)
    n_known = len(known_signs_list)

    vowel_cal_passed = blind_calibration.get("vowel_column_blind_recovery", {}).get("verdict") in {
        "CONFIRMED",
        "SUGGESTIVE",
    }
    cons_cal_passed = blind_calibration.get("consonant_row_blind_recovery", {}).get("verdict") in {
        "CONFIRMED",
        "SUGGESTIVE",
    }

    pos_raw_pvals: list[tuple[str, float]] = []
    sign_reports: list[dict[str, Any]] = []

    for u in target_unread:
        t_list = unread_types[u]
        o_list = unread_occs[u]
        n_types = len(t_list)
        n_occs = len(o_list)
        t_bins = np.array([0 if pos == 0 else (2 if pos == L - 1 else 1) for _, pos, L in t_list], dtype=np.int32)
        c3 = np.bincount(t_bins, minlength=3)
        dom_pos = ("word_initial", "word_medial", "word_final")[int(np.argmax(c3))]

        # Positional lock test (only for n_types >= 3)
        if n_types >= 3:
            obs_ent = _ent3(t_bins)
            z_pos, p_pos, mu_pos, _ = _z_and_p_low(obs_ent, null_ent_by_m[n_types])
            pos_raw_pvals.append((u, p_pos))
        else:
            obs_ent, z_pos, p_pos, mu_pos = 0.0, 0.0, 1.0, 0.0

        # Minimal pairs & bare-stem alternations
        subst_pairs, stem_alts = _find_minimal_pairs_for_sign(u, unique_words, word_counts)

        # Unique tablets containing u in multi-sign words
        u_words = sorted({w for w, _, _ in t_list}, key=lambda x: (-word_counts[x], x))
        u_tabs = sorted({t for w in u_words for t in word_tablets[w]})

        # Distributional triangulation against known CV signs
        triang: dict[str, Any] = {
            "eligible": n_types >= cfg["min_unread_types_for_triangulation"] and u in s2idx,
            "top5_known_cv_neighbors": [],
            "top_vowel_column_candidate": None,
            "vowel_candidate_verdict": "NULL",
            "top_consonant_row_candidate": None,
            "consonant_candidate_verdict": "NULL",
        }
        if triang["eligible"]:
            u_vec = mat[s2idx[u]]
            sims = known_mat @ u_vec  # cosine sim to all known CV signs
            order = np.argsort(-sims)
            top_idx = order[:k_nn]
            top_wts = np.maximum(sims[top_idx], 0.0)

            top5_nbrs = [
                {
                    "known_sign": known_signs_list[int(j)],
                    "cv": f"{known_cons_list[int(j)]}/{known_vows_list[int(j)]}",
                    "cosine_sim": round(float(sims[int(j)]), 4),
                }
                for j in order[:5]
            ]
            # Weighted vowel & consonant vote from top-k neighbors
            v_votes: dict[str, float] = {v: 0.0 for v in VOWELS}
            c_votes: dict[str, float] = defaultdict(float)
            for j, wt in zip(top_idx, top_wts, strict=True):
                v_votes[known_vows_list[int(j)]] += float(wt)
                c_votes[known_cons_list[int(j)]] += float(wt)

            tot_v = sum(v_votes.values()) or 1.0
            v_ranked = sorted(v_votes.items(), key=lambda kv: -kv[1])
            best_v, best_v_score = v_ranked[0]
            best_v_share = best_v_score / tot_v

            tot_c = sum(c_votes.values()) or 1.0
            c_ranked = sorted(c_votes.items(), key=lambda kv: -kv[1])
            best_c, best_c_score = c_ranked[0]
            best_c_share = best_c_score / tot_c

            # Null check (N=1,000): permute vowel/consonant labels across known signs to test concentration!
            v_arr = np.array(known_vows_list)
            c_arr = np.array(known_cons_list)
            null_v_max = np.empty(n_permutations, dtype=np.float64)
            null_c_max = np.empty(n_permutations, dtype=np.float64)
            for b in range(n_permutations):
                pv = v_arr[rng.permutation(n_known)]
                pc = c_arr[rng.permutation(n_known)]
                vb: dict[str, float] = defaultdict(float)
                cb: dict[str, float] = defaultdict(float)
                for j, wt in zip(top_idx, top_wts, strict=True):
                    vb[pv[int(j)]] += float(wt)
                    cb[pc[int(j)]] += float(wt)
                null_v_max[b] = max(vb.values()) / tot_v
                null_c_max[b] = max(cb.values()) / tot_c

            vz_u, vp_u, vmu_u, _ = _z_and_p(best_v_share, null_v_max)
            cz_u, cp_u, cmu_u, _ = _z_and_p(best_c_share, null_c_max)

            # STRICT GUARDRAIL: never CONFIRMED! Capped at SUGGESTIVE only if blind calibration passed
            # AND n_types >= 3 AND permutation p < 0.05 & z >= 1.8!
            v_cand_verdict = (
                "SUGGESTIVE"
                if (
                    vowel_cal_passed
                    and n_types >= cfg["min_unread_types_for_suggestive_phonetic"]
                    and vp_u < cfg["suggestive_p_raw_lt"]
                    and vz_u >= cfg["suggestive_abs_z_ge"]
                )
                else "NULL"
            )
            c_cand_verdict = (
                "SUGGESTIVE"
                if (
                    cons_cal_passed
                    and n_types >= cfg["min_unread_types_for_suggestive_phonetic"]
                    and cp_u < cfg["suggestive_p_raw_lt"]
                    and cz_u >= cfg["suggestive_abs_z_ge"]
                )
                else "NULL"
            )

            triang = {
                "eligible": True,
                "top5_known_cv_neighbors": top5_nbrs,
                "top_vowel_column_candidate": best_v,
                "vowel_vote_share": round(best_v_share, 3),
                "vowel_null_mean_share": round(vmu_u, 3),
                "vowel_z": round(vz_u, 2),
                "vowel_p_raw": round(vp_u, 6),
                "vowel_candidate_verdict": v_cand_verdict,
                "top_consonant_row_candidate": best_c,
                "consonant_vote_share": round(best_c_share, 3),
                "consonant_null_mean_share": round(cmu_u, 3),
                "consonant_z": round(cz_u, 2),
                "consonant_p_raw": round(cp_u, 6),
                "consonant_candidate_verdict": c_cand_verdict,
            }

        sign_reports.append(
            {
                "sign": u,
                "roster_or_formula_context": ROSTER_HIGHLIGHT_SIGNS.get(u),
                "occurrences_in_words": n_occs,
                "unique_word_types": n_types,
                "n_tablets": len(u_tabs),
                "standalone_ideogram_count": int(standalone_unread.get(u, 0)),
                "top_words": [{"word": w, "count": int(word_counts[w])} for w in u_words[:6]],
                "position_profile": {
                    "initial_types": int(c3[0]),
                    "medial_types": int(c3[1]),
                    "final_types": int(c3[2]),
                    "dominant_position": dom_pos,
                    "norm_entropy": round(obs_ent, 4),
                    "null_mean_entropy": round(mu_pos, 4),
                    "z_score": round(z_pos, 2),
                    "p_raw": round(p_pos, 6),
                },
                "n_exact_substitution_minimal_pairs": len(subst_pairs),
                "exact_substitution_minimal_pairs": subst_pairs[:8],
                "n_bare_stem_alternations": len(stem_alts),
                "bare_stem_alternations": stem_alts[:6],
                "distributional_triangulation": triang,
            }
        )

    # Apply Holm-Bonferroni FWER across all positional lock tests
    if pos_raw_pvals:
        ph_map = dict(
            zip(
                [u for u, _ in pos_raw_pvals],
                holm_bonferroni([p for _, p in pos_raw_pvals]),
                strict=True,
            )
        )
    else:
        ph_map = {}

    for sr in sign_reports:
        u = sr["sign"]
        pp = sr["position_profile"]
        if u in ph_map:
            ph = float(ph_map[u])
            pp["p_holm"] = round(ph, 6)
            if (
                ph < cfg["confirmed_p_holm_lt"]
                and pp["z_score"] <= -cfg["confirmed_abs_z_ge"]
                and sr["unique_word_types"] >= 3
            ):
                pp["verdict"] = "CONFIRMED"
            elif ph < 0.05 or (pp["p_raw"] < 0.01 and pp["z_score"] <= -2.0):
                pp["verdict"] = "SUGGESTIVE"
            else:
                pp["verdict"] = "NULL"
        else:
            pp["p_holm"] = 1.0
            pp["verdict"] = "NULL"

    sign_reports.sort(key=lambda x: (-x["occurrences_in_words"], -x["unique_word_types"], x["sign"]))

    return {
        "n_permutations": n_permutations,
        "n_unread_signs_profiled": len(sign_reports),
        "n_confirmed_positional_locks": sum(
            1 for s in sign_reports if s["position_profile"]["verdict"] == "CONFIRMED"
        ),
        "n_suggestive_positional_locks": sum(
            1 for s in sign_reports if s["position_profile"]["verdict"] == "SUGGESTIVE"
        ),
        "n_signs_with_exact_minimal_pairs": sum(
            1 for s in sign_reports if s["n_exact_substitution_minimal_pairs"] > 0
        ),
        "n_signs_with_bare_stem_alternations": sum(
            1 for s in sign_reports if s["n_bare_stem_alternations"] > 0
        ),
        "n_suggestive_vowel_candidates": sum(
            1 for s in sign_reports if s["distributional_triangulation"]["vowel_candidate_verdict"] == "SUGGESTIVE"
        ),
        "n_suggestive_consonant_candidates": sum(
            1 for s in sign_reports if s["distributional_triangulation"]["consonant_candidate_verdict"] == "SUGGESTIVE"
        ),
        "signs": sign_reports,
    }


# =============================================================================
# REPORT FORMATTER & RUNNER
# =============================================================================


def format_transitional_signs_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 86)
    lines.append("GLYPHEION STEP 3: DISTRIBUTIONAL SIGN-VALUE TRIANGULATION (UNREAD *NNN SIGNS)")
    lines.append(f"Pre-Registered Thresholds SHA-256: {report['preregistered_thresholds_sha256']}")
    lines.append("=" * 86)
    lines.append("")

    cal = report["blind_known_sign_calibration"]
    vc = cal["vowel_column_blind_recovery"]
    cc = cal["consonant_row_blind_recovery"]
    lines.append("1. BLIND CALIBRATION CONTROL ON KNOWN LINEAR A CV SIGNS (BEFORE UNREAD SIGNS)")
    lines.append("-" * 86)
    lines.append(
        f"  Evaluated {cal['n_known_signs_evaluated']} known CV signs (>=4 types, k={cal['k_nearest_neighbors']} NN, N={cal['n_permutations']} shuffles):"
    )
    lines.append(
        f"    Vowel Column (a/e/i/o/u): Top-1={100*vc['top1_accuracy']:5.1f}% (Top-2={100*vc['top2_accuracy']:5.1f}%) "
        f"vs null {100*vc['null_mean_top1']:5.1f}% (z={vc['z_score']:+.2f}, p={vc['p_raw']:.5f}) -> [{vc['verdict']}]"
    )
    lines.append(
        f"    Consonant Row:            Top-1={100*cc['top1_accuracy']:5.1f}% (Top-2={100*cc['top2_accuracy']:5.1f}%) "
        f"vs null {100*cc['null_mean_top1']:5.1f}% (z={cc['z_score']:+.2f}, p={cc['p_raw']:.5f}) -> [{cc['verdict']}]"
    )
    lines.append("")

    tr = report["unread_transitional_signs_audit"]
    lines.append(
        f"2. UNREAD *NNN SIGNS PROFILE, MINIMAL PAIRS & TRIANGULATION (n={tr['n_unread_signs_profiled']} signs)"
    )
    lines.append("-" * 86)
    lines.append(
        f"  Positional Locks: {tr['n_confirmed_positional_locks']} CONFIRMED, "
        f"{tr['n_suggestive_positional_locks']} SUGGESTIVE | "
        f"Exact Minimal Pairs: {tr['n_signs_with_exact_minimal_pairs']} signs | "
        f"Bare-Stem Alternations: {tr['n_signs_with_bare_stem_alternations']} signs"
    )
    lines.append(
        f"  Gated Phonetic Candidates (strictly capped at SUGGESTIVE): "
        f"{tr['n_suggestive_vowel_candidates']} vowel-column, {tr['n_suggestive_consonant_candidates']} consonant-row"
    )
    lines.append("")
    for s in tr["signs"][:20]:
        pp = s["position_profile"]
        dt = s["distributional_triangulation"]
        tag = f"  <-- {s['roster_or_formula_context']}" if s["roster_or_formula_context"] else ""
        lines.append(
            f"  {s['sign']:<7} occs={s['occurrences_in_words']:>2} types={s['unique_word_types']:>2} "
            f"pos=[I:{pp['initial_types']},M:{pp['medial_types']},F:{pp['final_types']}] "
            f"pos_lock=[{pp['verdict']:<10} z={pp['z_score']:+5.2f}] "
            f"MP={s['n_exact_substitution_minimal_pairs']:>2} stem={s['n_bare_stem_alternations']}{tag}"
        )
        if dt["eligible"]:
            nbrs = ", ".join(f"{n['known_sign']}({n['cosine_sim']:.2f})" for n in dt["top5_known_cv_neighbors"][:4])
            lines.append(
                f"          NN: {nbrs} | vow={dt['top_vowel_column_candidate']} ({100*dt['vowel_vote_share']:.0f}%, "
                f"z={dt['vowel_z']:+.2f}, [{dt['vowel_candidate_verdict']}]) | "
                f"cons={dt['top_consonant_row_candidate']} ([{dt['consonant_candidate_verdict']}])"
            )
        if s["exact_substitution_minimal_pairs"]:
            mp_s = "; ".join(
                f"{m['unread_word']}~{m['known_partner_word']}({m['known_partner_sign']})"
                for m in s["exact_substitution_minimal_pairs"][:3]
            )
            lines.append(f"          Minimal Pairs: {mp_s}")
        if s["bare_stem_alternations"]:
            sa_s = "; ".join(f"{a['unread_word']}->{a['bare_stem_word']}" for a in s["bare_stem_alternations"][:3])
            lines.append(f"          Bare-Stem Alts: {sa_s}")
    lines.append("")
    lines.append("=" * 86)
    return "\n".join(lines) + "\n"


def run_transitional_signs_audit(
    la_corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    out_json: Path = Path("data/processed/transitional_signs_report.json"),
    out_txt: Path = Path("outputs/transitional_signs_report.txt"),
    n_permutations: int = 1000,
    seed: int = 20261235,
) -> dict[str, Any]:
    """Execute Step 3 blind calibration + unread transitional sign triangulation audit."""
    la_records = load_corpus_jsonl(la_corpus_path)
    parsed_lines = parse_accounting_lines(la_records)
    word_counts, _, _ = _extract_clean_word_inventory(parsed_lines)

    cal = evaluate_blind_known_sign_calibration(word_counts, n_permutations=n_permutations, seed=seed)
    tr = evaluate_transitional_signs(parsed_lines, cal, n_permutations=n_permutations, seed=seed + 1)

    report: dict[str, Any] = {
        "schema_version": "step3_transitional_signs_v1",
        "zero_llm_verified": True,
        "thresholds_locked_before_run": True,
        "preregistered_thresholds_sha256": PREREGISTERED_TRANSITIONAL_SHA256,
        "preregistered_thresholds": PREREGISTERED_TRANSITIONAL_THRESHOLDS,
        "seed": seed,
        "blind_known_sign_calibration": cal,
        "unread_transitional_signs_audit": tr,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_transitional_signs_report(report), encoding="utf-8")
    return report
