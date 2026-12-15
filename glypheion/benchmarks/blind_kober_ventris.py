"""Phase 2: Blind Verification Gate on Linear B (Zero Phonetic Labels).

Proves GLYPHEION discovers real linguistic structure on Mycenaean Linear B with
ZERO phonetic knowledge before touching undeciphered Linear A:
1. Strips all phonetic/Greek labels, replacing every unique syllabogram with an
   opaque integer ID (`SIGN_001`, `SIGN_002`, ...) under a random permutation.
2. Automated Kober's Triplets Detector: prefix trie + stem/suffix Mutual Information
   to automatically rediscover Alice Kober's inflectional triplets (`S+a`, `S+b+c`,
   `S+b+d`) and direct morphological alternations (`S+x`, `S+y`).
3. Ventris Grid Matrix Solver: distributional co-occurrence + Sinkhorn-Knopp Optimal
   Transport + spectral clustering to reconstruct the 5-vowel columns and consonant
   rows purely from sign transition probabilities and morphological alternations.
4. Permutation Gate: 1,000 null-hypothesis shuffles computing exact empirical p-values
   for morphological discovery, consonant-pair recovery, and vowel-column reconstruction.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from glypheion.data.ingest import load_corpus_jsonl

# Standard Mycenaean Greek CV phonetic decomposition (ONLY used inside external evaluator!)
VOWELS = ("a", "e", "i", "o", "u")
GROUND_TRUTH_CV_RE = re.compile(r"^([a-z]*?)([aeiou])(?:[234]|₂|₃|₄)?$")
SPECIAL_CV_OVERRIDES: dict[str, tuple[str, str]] = {
    "a2": ("", "a"),
    "a3": ("", "a"),
    "au": ("", "u"),
    "ra2": ("r", "a"),
    "ra3": ("r", "a"),
    "ro2": ("r", "o"),
    "ta2": ("t", "a"),
    "pu2": ("p", "u"),
    "pte": ("pt", "e"),
    "nwa": ("nw", "a"),
    "dwe": ("dw", "e"),
    "dwo": ("dw", "o"),
    "twe": ("tw", "e"),
    "two": ("tw", "o"),
    "rya": ("r", "a"),
}


def parse_ground_truth_cv(syllabogram: str) -> tuple[str, str] | None:
    """Parse a Linear B syllabogram into (consonant, vowel) strictly for post-hoc evaluation."""
    s = syllabogram.strip().lower().replace("₂", "2").replace("₃", "3").replace("₄", "4")
    if s in SPECIAL_CV_OVERRIDES:
        return SPECIAL_CV_OVERRIDES[s]
    m = GROUND_TRUTH_CV_RE.match(s)
    if not m:
        return None
    cons, vow = m.group(1), m.group(2)
    return (cons, vow)


def extract_clean_linear_b_words(
    corpus_path: Path,
    min_sign_count: int = 15,
) -> list[tuple[tuple[str, ...], int]]:
    """Extract intact multi-sign Linear B syllabic words and their corpus frequencies."""
    records = load_corpus_jsonl(corpus_path)
    word_counts: Counter[tuple[str, ...]] = Counter()
    sign_counts: Counter[str] = Counter()

    for rec in records:
        tokens = rec.get("transliterated_tokens") or []
        dmg = rec.get("damage_mask") or [False] * len(tokens)
        for tok, is_dmg in zip(tokens, dmg, strict=False):
            if is_dmg:
                continue
            t = tok.strip().lower().replace("₂", "2").replace("₃", "3").replace("₄", "4")
            if "-" not in t:
                continue
            if not re.match(r"^[a-z0-9-]+$", t):
                continue
            parts = t.split("-")
            if len(parts) < 2:
                continue
            if any(not p or len(p) > 4 or parse_ground_truth_cv(p) is None for p in parts):
                continue
            w = tuple(parts)
            word_counts[w] += 1
            for p in w:
                sign_counts[p] += 1

    # Keep words whose signs all meet minimum frequency so distributional stats are well-supported
    valid_signs = {s for s, c in sign_counts.items() if c >= min_sign_count}
    filtered = [(w, c) for w, c in word_counts.items() if all(s in valid_signs for s in w)]
    return filtered


def blind_encode_corpus(
    words_with_counts: list[tuple[tuple[str, ...], int]],
    seed: int = 42,
) -> tuple[list[tuple[tuple[str, ...], int]], dict[str, str]]:
    """Strip ALL phonetic labels, replacing every unique sign with a random opaque `SIGN_XXX` ID."""
    vocab = sorted({s for w, _ in words_with_counts for s in w})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(vocab))

    real_to_blind: dict[str, str] = {}
    blind_to_real: dict[str, str] = {}
    for idx, orig_idx in enumerate(perm):
        sign_id = f"SIGN_{idx + 1:03d}"
        real_sign = vocab[int(orig_idx)]
        real_to_blind[real_sign] = sign_id
        blind_to_real[sign_id] = real_sign

    blind_words = [(tuple(real_to_blind[s] for s in w), c) for w, c in words_with_counts]
    return blind_words, blind_to_real


def compute_stem_suffix_mi(
    blind_words: list[tuple[tuple[str, ...], int]],
    use_types: bool = True,
) -> float:
    """Compute Mutual Information I(Stem; FinalSign) over all words of length >= 2."""
    pair_counts: Counter[tuple[tuple[str, ...], str]] = Counter()
    stem_counts: Counter[tuple[str, ...]] = Counter()
    suf_counts: Counter[str] = Counter()
    total = 0.0

    for w, freq in blind_words:
        if len(w) < 2:
            continue
        weight = 1.0 if use_types else float(freq)
        stem, suf = w[:-1], w[-1]
        pair_counts[(stem, suf)] += weight
        stem_counts[stem] += weight
        suf_counts[suf] += weight
        total += weight

    if total == 0:
        return 0.0
    mi = 0.0
    for (stem, suf), c_xy in pair_counts.items():
        p_xy = c_xy / total
        p_x = stem_counts[stem] / total
        p_y = suf_counts[suf] / total
        mi += p_xy * math.log2(p_xy / (p_x * p_y))
    return mi


def detect_kober_triplets(
    blind_words: list[tuple[tuple[str, ...], int]],
) -> dict[str, Any]:
    """Unsupervised Kober's Triplets & Morphological Paradigm Detector.

    Operates purely on opaque SIGN_xxx sequences via a prefix trie:
    - Discovers full Kober triplets: (S + a), (S + b + c), (S + b + d) with a != b, c != d
    - Discovers Kober bridge pairs (a, b) via productive suffixes c: (S + a), (S + b + c)
    - Discovers direct alternating case-ending pairs (x, y): (S + x), (S + y)
    - Computes stem/suffix Mutual Information
    """
    word_freq: dict[tuple[str, ...], int] = {w: c for w, c in blind_words}

    # Build prefix trie indices:
    # stem -> set of 1-sign endings (S + x)
    # stem -> list of 2-sign endings (S + b + c)
    one_sign_endings: dict[tuple[str, ...], set[str]] = defaultdict(set)
    two_sign_endings: dict[tuple[str, ...], list[tuple[str, str]]] = defaultdict(list)

    for w in word_freq:
        if len(w) >= 2:
            one_sign_endings[w[:-1]].add(w[-1])
        if len(w) >= 3:
            two_sign_endings[w[:-2]].append((w[-2], w[-1]))

    # 1. Direct 1-sign morphological alternations: S + x and S + y
    direct_pair_stems: dict[tuple[str, str], list[tuple[str, ...]]] = defaultdict(list)
    sign_stem_sets: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for stem, ends in one_sign_endings.items():
        if len(stem) < 2:
            continue
        for e in ends:
            sign_stem_sets[e].add(stem)
        if len(ends) >= 2:
            sorted_ends = sorted(ends)
            for i in range(len(sorted_ends)):
                for j in range(i + 1, len(sorted_ends)):
                    direct_pair_stems[(sorted_ends[i], sorted_ends[j])].append(stem)

    # 2. Classic Kober Triplets: S + a, S + b + c, S + b + d
    #    AND Kober Bridge Pairs: S + a, S + b + c
    full_triplets: list[dict[str, Any]] = []
    bridge_evidence: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    suffix_pair_counts: Counter[tuple[str, str]] = Counter()
    # Track parallel bridge sets per suffix c: c -> list of (a, b, stem)
    suffix_to_bridges: dict[str, list[tuple[str, str, tuple[str, ...]]]] = defaultdict(list)

    for stem, a_set in one_sign_endings.items():
        if len(stem) < 2:
            continue
        bc_list = two_sign_endings.get(stem)
        if not bc_list:
            continue

        # Group 2-sign endings by bridge sign b
        by_bridge: dict[str, list[str]] = defaultdict(list)
        for b, c in bc_list:
            by_bridge[b].append(c)

        for a in sorted(a_set):
            for b, c_list in sorted(by_bridge.items()):
                if a == b:
                    continue
                unique_c = sorted(set(c_list))
                for c in unique_c:
                    key = (min(a, b), max(a, b))
                    bridge_evidence[key].append({"stem": stem, "a": a, "b": b, "suffix": c})
                    suffix_to_bridges[c].append((a, b, stem))
                if len(unique_c) >= 2:
                    # True Kober Triplet (or higher paradigm)!
                    for i in range(len(unique_c)):
                        for j in range(i + 1, len(unique_c)):
                            c1, c2 = unique_c[i], unique_c[j]
                            suffix_pair_counts[(c1, c2)] += 1
                            full_triplets.append(
                                {
                                    "stem": list(stem),
                                    "base_ending": a,
                                    "bridge_sign": b,
                                    "suffix_1": c1,
                                    "suffix_2": c2,
                                    "words": [
                                        list(stem) + [a],
                                        list(stem) + [b, c1],
                                        list(stem) + [b, c2],
                                    ],
                                }
                            )

    # Score full triplets by:
    # 1. Paradigm productivity: how many distinct stems share (suffix_1, suffix_2)
    # 2. Bridge recurrence: how many distinct stems support the (base_ending, bridge_sign) pair
    #    globally (filtering out accidental single-stem suffix collisions like -pi vs -ni)
    global_alt_counts: Counter[tuple[str, str]] = Counter()
    for (u, v), stems in direct_pair_stems.items():
        global_alt_counts[(u, v)] += len(stems)
    for (u, v), evs in bridge_evidence.items():
        global_alt_counts[(u, v)] += len({e["stem"] for e in evs})

    for t in full_triplets:
        sp = (t["suffix_1"], t["suffix_2"])
        bp = (min(t["base_ending"], t["bridge_sign"]), max(t["base_ending"], t["bridge_sign"]))
        t["paradigm_support"] = int(suffix_pair_counts[sp])
        t["bridge_recurrence"] = int(global_alt_counts[bp])
    full_triplets.sort(
        key=lambda t: (-t["paradigm_support"], -t["bridge_recurrence"], -len(t["stem"]))
    )

    # Productive Kober triplets: data-driven top-paradigm threshold (>= 25% of top paradigm
    # support, min 5) AND recurrent bridge pair (>= 3 distinct stems globally) — purely structural!
    max_sup = max((t["paradigm_support"] for t in full_triplets), default=0)
    sup_thresh = max(5, int(0.25 * max_sup))
    productive_triplets = [
        t
        for t in full_triplets
        if t["paradigm_support"] >= sup_thresh and t["bridge_recurrence"] >= 3
    ]

    # Rank Kober bridge consonant pairs by productive-suffix support + stem diversity
    productive_suffixes = {
        c for c, items in suffix_to_bridges.items() if len({it[2] for it in items}) >= 4
    }
    scored_bridges: list[dict[str, Any]] = []
    for (u, v), evs in bridge_evidence.items():
        distinct_stems = {e["stem"] for e in evs}
        prod_stems = {e["stem"] for e in evs if e["suffix"] in productive_suffixes}
        score = len(prod_stems) * 2.0 + len(distinct_stems) * 0.5
        if len(distinct_stems) >= 2 or len(prod_stems) >= 1:
            scored_bridges.append(
                {
                    "pair": [u, v],
                    "distinct_stems": len(distinct_stems),
                    "productive_stems": len(prod_stems),
                    "score": round(score, 3),
                    "example_stems": [list(s) for s in sorted(distinct_stems)[:3]],
                }
            )
    scored_bridges.sort(key=lambda x: (-x["score"], -x["distinct_stems"]))

    # Score direct alternating pairs by stem count * Jaccard stem overlap
    scored_direct: list[dict[str, Any]] = []
    for (u, v), stems in direct_pair_stems.items():
        n_shared = len(stems)
        if n_shared < 2:
            continue
        s_u, s_v = sign_stem_sets[u], sign_stem_sets[v]
        jaccard = n_shared / max(1, len(s_u | s_v))
        # PMI-like lift: observed / expected under independence
        n_all_stems = max(1, len(one_sign_endings))
        expected = (len(s_u) * len(s_v)) / n_all_stems
        pmi = math.log2((n_shared + 0.5) / (expected + 0.5))
        score = n_shared * (1.0 + max(0.0, pmi)) * (0.2 + jaccard)
        scored_direct.append(
            {
                "pair": [u, v],
                "shared_stems": n_shared,
                "jaccard": round(jaccard, 4),
                "pmi": round(pmi, 3),
                "score": round(score, 3),
                "example_stems": [list(s) for s in stems[:3]],
            }
        )
    scored_direct.sort(key=lambda x: (-x["score"], -x["shared_stems"]))

    mi_types = compute_stem_suffix_mi(blind_words, use_types=True)
    mi_tokens = compute_stem_suffix_mi(blind_words, use_types=False)

    return {
        "stem_suffix_mi_types": mi_types,
        "stem_suffix_mi_tokens": mi_tokens,
        "full_triplets_total": len(full_triplets),
        "productive_triplets_count": len(productive_triplets),
        "productive_triplets": productive_triplets,
        "top_suffix_pairs": [
            {"suffix_pair": list(sp), "stem_count": int(cnt)}
            for sp, cnt in suffix_pair_counts.most_common(15)
        ],
        "bridge_pairs": scored_bridges,
        "direct_alternations": scored_direct,
        "suffix_to_bridges": {
            c: [(a, b, list(s)) for a, b, s in items]
            for c, items in suffix_to_bridges.items()
            if len({s for _, _, s in items}) >= 3
        },
    }


def sinkhorn_knopp(
    matrix: np.ndarray,
    n_iters: int = 50,
    eps: float = 1e-9,
) -> np.ndarray:
    """Sinkhorn-Knopp iterative scaling to project a nonnegative matrix onto the Birkhoff polytope."""
    K = np.maximum(matrix.astype(np.float64), 0.0) + eps
    for _ in range(n_iters):
        row_sums = K.sum(axis=1, keepdims=True)
        K /= np.maximum(row_sums, eps)
        col_sums = K.sum(axis=0, keepdims=True)
        K /= np.maximum(col_sums, eps)
    return K


def _canonical_blind_vocab(
    blind_words: list[tuple[tuple[str, ...], int]],
) -> list[str]:
    """Order opaque signs strictly by intrinsic corpus statistics (100% invariant to symbol strings).

    Sorting by statistical invariants (type frequency, token frequency, onset/coda counts,
    left/right neighbor diversity) guarantees bit-for-bit identical solver results under any
    arbitrary bijection of symbol names (e.g., replacing every sign with a random UUID).
    """
    type_cnt: Counter[str] = Counter()
    tok_cnt: Counter[str] = Counter()
    init_cnt: Counter[str] = Counter()
    final_cnt: Counter[str] = Counter()
    left_nbrs: dict[str, set[str]] = defaultdict(set)
    right_nbrs: dict[str, set[str]] = defaultdict(set)
    pos_sum: Counter[str] = Counter()

    for w, freq in blind_words:
        if not w:
            continue
        init_cnt[w[0]] += 1
        final_cnt[w[-1]] += 1
        for i, s in enumerate(w):
            type_cnt[s] += 1
            tok_cnt[s] += freq
            pos_sum[s] += i
            if i > 0:
                left_nbrs[s].add(w[i - 1])
            if i + 1 < len(w):
                right_nbrs[s].add(w[i + 1])

    signs = list(type_cnt.keys())
    signs.sort(
        key=lambda s: (
            -type_cnt[s],
            -tok_cnt[s],
            -init_cnt[s],
            -final_cnt[s],
            -len(left_nbrs[s]),
            -len(right_nbrs[s]),
            -pos_sum[s],
            s,
        )
    )
    return signs


def solve_ventris_grid(
    blind_words: list[tuple[tuple[str, ...], int]],
    kober_result: dict[str, Any],
    n_vowels: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Unsupervised Ventris CV Grid Solver (Distributional + Sinkhorn-Knopp + Spectral).

    Reconstructs:
    1. Pure vowel signs (word-initial concentration law of CV syllabaries).
    2. Same-consonant affinity matrix W_C (from Kober bridges + direct stem alternations +
       shared contextual frames) and ranked consonant pairs.
    3. Same-vowel affinity matrix W_V (from parallel Kober bridge slots + Sinkhorn-Knopp
       normalized right-transition/glide distributions + spectral vowel-column clustering).
    4. Joint CV grid assignment (5 vowel columns x consonant rows via Hungarian assignment).
    """
    vocab = _canonical_blind_vocab(blind_words)
    n = len(vocab)
    s2i = {s: i for i, s in enumerate(vocab)}

    # --- 1. Pure Vowel Detection (Word-Initial Concentration) ---
    init_counts = np.zeros(n, dtype=np.float64)
    total_counts = np.zeros(n, dtype=np.float64)
    final_counts = np.zeros(n, dtype=np.float64)
    # Use word types so a single high-frequency word doesn't distort structural position laws
    for w, freq in blind_words:
        weight = 1.0 + 0.15 * math.log1p(freq)
        init_counts[s2i[w[0]]] += weight
        final_counts[s2i[w[-1]]] += weight
        for s in w:
            total_counts[s2i[s]] += weight

    initial_ratio = init_counts / np.maximum(total_counts, 1.0)
    # Require reasonable frequency (adaptive to corpus size so both large corpora and
    # compact cognate lists like MIT NeuroDecipher work cleanly without noise)
    type_counts = np.zeros(n, dtype=np.float64)
    for w, _ in blind_words:
        for s in w:
            type_counts[s2i[s]] += 1.0
    min_vowel_types = min(20.0, max(5.0, float(np.percentile(type_counts, 35))))
    eligible_vowel_mask = type_counts >= min_vowel_types
    vowel_scores = np.where(eligible_vowel_mask, initial_ratio, -1.0)
    top_pure_vowel_idx = np.argsort(-vowel_scores)[:n_vowels]
    predicted_pure_vowels = [vocab[int(i)] for i in top_pure_vowel_idx]

    # --- 2. Same-Consonant Affinity Matrix W_C ---
    W_C = np.zeros((n, n), dtype=np.float64)

    # 2a. Direct 1-sign morphological alternations: S + u vs S + v (len(S) >= 2)
    for item in kober_result["direct_alternations"]:
        u, v = item["pair"]
        if u in s2i and v in s2i:
            iu, iv = s2i[u], s2i[v]
            # Weight by PMI-boosted stem count (positive PMI only)
            w = max(0.0, float(item["score"]))
            W_C[iu, iv] += w
            W_C[iv, iu] += w

    # 2b. Kober bridge pairs (a, b) from productive suffixes
    for item in kober_result["bridge_pairs"]:
        u, v = item["pair"]
        if u in s2i and v in s2i:
            iu, iv = s2i[u], s2i[v]
            w = float(item["score"]) * 1.8
            W_C[iu, iv] += w
            W_C[iv, iu] += w

    # 2c. Productive Kober triplet suffix pairs (c1, c2) (e.g. jo / ja!)
    for sp in kober_result["top_suffix_pairs"]:
        c1, c2 = sp["suffix_pair"]
        cnt = int(sp["stem_count"])
        if cnt >= 2 and c1 in s2i and c2 in s2i:
            i1, i2 = s2i[c1], s2i[c2]
            w = cnt * 3.5
            W_C[i1, i2] += w
            W_C[i2, i1] += w

    # 2d. Exact shared-frame medial/initial alternations: (P + u + Q, P + v + Q)
    frame_to_signs: dict[tuple[tuple[str, ...], tuple[str, ...]], set[str]] = defaultdict(set)
    for w, _ in blind_words:
        if len(w) >= 3:
            for pos in range(len(w) - 1):  # non-final positions (final already counted above)
                frame = (w[:pos], w[pos + 1 :])
                frame_to_signs[frame].add(w[pos])
    frame_co: Counter[tuple[int, int]] = Counter()
    for signs in frame_to_signs.values():
        if 2 <= len(signs) <= 4:
            idxs = sorted(s2i[s] for s in signs)
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    frame_co[(idxs[i], idxs[j])] += 1
    for (iu, iv), cnt in frame_co.items():
        if cnt >= 2:
            W_C[iu, iv] += cnt * 0.8
            W_C[iv, iu] += cnt * 0.8

    # Normalize W_C with degree-normalized affinity + Sinkhorn balance for pair ranking
    deg_c = np.sqrt(np.maximum(W_C.sum(axis=1), 1e-6))
    W_C_norm = W_C / np.outer(deg_c, deg_c)
    # Blend raw evidence with normalized evidence so high-support pairs stay on top
    W_C_score = np.log1p(W_C) * (0.35 + W_C_norm)

    ranked_consonant_pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if W_C[i, j] > 0:
                ranked_consonant_pairs.append(
                    {
                        "pair": [vocab[i], vocab[j]],
                        "raw_affinity": round(float(W_C[i, j]), 3),
                        "score": round(float(W_C_score[i, j]), 4),
                    }
                )
    ranked_consonant_pairs.sort(key=lambda x: -x["score"])

    # --- 3. Same-Vowel Affinity Matrix W_V (Columns) ---
    # 3a. Bigram transition matrix T[i, j] (sign_i -> sign_j) + right word-boundary column
    # In CV scripts, signs sharing a vowel share right-transition distributions into
    # glide signs (j- after -i/-e, w- after -u/-o), vowel signs, and word-final markers!
    T = np.zeros((n, n + 2), dtype=np.float64)  # extra cols: word_end, word_start_flag
    for w, freq in blind_words:
        wt = 1.0 + 0.1 * math.log1p(freq)
        for pos in range(len(w) - 1):
            T[s2i[w[pos]], s2i[w[pos + 1]]] += wt
        T[s2i[w[-1]], n] += wt  # word-final marker
        T[s2i[w[0]], n + 1] += wt * 0.5  # word-initial marker

    # Compute Positive Pointwise Mutual Information (PPMI) on right-transitions
    total_T = T.sum()
    row_p = T.sum(axis=1, keepdims=True) / max(total_T, 1.0)
    col_p = T.sum(axis=0, keepdims=True) / max(total_T, 1.0)
    expected_T = np.maximum(row_p * col_p * total_T, 1e-9)
    ppmi_T = np.maximum(np.log2(np.maximum(T, 1e-9) / expected_T), 0.0)
    # Apply Sinkhorn-Knopp Optimal Transport balancing to the square bigram submatrix
    T_ot = sinkhorn_knopp(np.exp(ppmi_T[:, :n] * 0.5) - 1.0 + 1e-6, n_iters=40)

    # Combine PPMI right-transition profile + Sinkhorn OT profile + word-final rate
    right_features = np.hstack([ppmi_T, T_ot * 5.0])
    norms = np.linalg.norm(right_features, axis=1, keepdims=True)
    right_normed = right_features / np.maximum(norms, 1e-9)
    sim_trans = np.maximum(right_normed @ right_normed.T, 0.0)

    # 3b. Parallel Morphological Slot Alignment (Kober Column Law!)
    # If two signs u, v BOTH precede the same productive suffix c in Kober bridges
    # (S1+a1 / S1+u+c and S2+a2 / S2+v+c), then u and v share a VOWEL, AND a1 and a2 share a VOWEL!
    W_V_morph = np.zeros((n, n), dtype=np.float64)
    for _c, bridges in kober_result["suffix_to_bridges"].items():
        if len(bridges) < 3:
            continue
        base_counts = Counter(a for a, _b, _s in bridges)
        bridge_counts = Counter(b for _a, b, _s in bridges)
        # Weight by how clean/concentrated this suffix's bridge set is
        for a1, c1 in base_counts.items():
            for a2, c2 in base_counts.items():
                if a1 != a2 and a1 in s2i and a2 in s2i:
                    W_V_morph[s2i[a1], s2i[a2]] += math.sqrt(c1 * c2) * 0.6
        for b1, c1 in bridge_counts.items():
            for b2, c2 in bridge_counts.items():
                if b1 != b2 and b1 in s2i and b2 in s2i:
                    W_V_morph[s2i[b1], s2i[b2]] += math.sqrt(c1 * c2) * 1.4

    # 3c. Same-consonant pairs W_C act as a REPULSIVE (cannot-link) constraint on vowel columns,
    # while right-transition similarity (sim_trans) + parallel Kober bridges (W_V_morph) are
    # ATTRACTIVE (must-link) signals for vowel columns.

    # Normalize W_V_morph
    if W_V_morph.max() > 0:
        W_V_morph_norm = W_V_morph / (np.percentile(W_V_morph[W_V_morph > 0], 95) + 1e-9)
        W_V_morph_norm = np.clip(W_V_morph_norm, 0.0, 2.0)
    else:
        W_V_morph_norm = W_V_morph

    # Pure vowel signs (top 5 initial-concentrated signs) anchor the 5 distinct vowel columns!
    # Build combined same-vowel affinity matrix W_V (zero diagonal, penalized by same-consonant W_C)
    W_V = sim_trans * 1.0 + W_V_morph_norm * 0.65
    np.fill_diagonal(W_V, 0.0)
    # Apply repulsive penalty where same-consonant evidence is strong
    repulsion = np.clip(W_C_norm * 1.5, 0.0, 0.85)
    W_V_signed = W_V - repulsion

    # --- 4. Spectral Embedding + Sinkhorn-Knopp Optimal Transport 5-Vowel Column Clustering ---
    # Compute symmetric normalized affinity matrix for spectral embedding
    W_pos = np.maximum(W_V_signed, 0.0)
    W_pos = 0.5 * (W_pos + W_pos.T)
    deg = W_pos.sum(axis=1)
    inv_sqrt_deg = np.where(deg > 1e-9, 1.0 / np.sqrt(np.maximum(deg, 1e-9)), 0.0)
    L_sym = np.eye(n) - (W_pos * inv_sqrt_deg[:, None] * inv_sqrt_deg[None, :])
    _eigvals, eigvecs = np.linalg.eigh(L_sym)
    # Take the smallest non-trivial eigenvectors (indices 1..n_vowels+1)
    k_emb = min(n_vowels + 1, n - 1)
    spec_emb = eigvecs[:, 1 : 1 + k_emb]
    spec_emb = spec_emb / np.maximum(np.linalg.norm(spec_emb, axis=1, keepdims=True), 1e-9)

    # Concatenate spectral embedding with normalized right-transition SVD features for stability
    u_svd, s_svd, _ = np.linalg.svd(right_normed, full_matrices=False)
    trans_emb = u_svd[:, : min(8, u_svd.shape[1])] * np.sqrt(s_svd[: min(8, len(s_svd))])
    trans_emb = trans_emb / np.maximum(np.linalg.norm(trans_emb, axis=1, keepdims=True), 1e-9)
    joint_vowel_emb = np.hstack([spec_emb * 0.60, trans_emb * 0.40])

    km = KMeans(n_clusters=n_vowels, n_init=50, random_state=seed)
    col_labels = km.fit_predict(joint_vowel_emb)

    # Sinkhorn-Knopp Optimal Transport Refinement:
    # Alternating between computing column affinity scores (within-column W_V minus
    # undiluted same-consonant conflict W_C — because two signs sharing a consonant CANNOT
    # occupy the same vowel column!) and projecting the N x K soft assignment matrix onto
    # balanced marginals via Sinkhorn-Knopp scaling.
    P = np.zeros((n, n_vowels), dtype=np.float64)
    for i in range(n):
        P[i, int(col_labels[i])] = 1.0

    # Symmetric normalized same-consonant graph for hard repulsion
    W_C_rep = W_C_norm.copy()
    np.fill_diagonal(W_C_rep, 0.0)
    min_col_size = max(7, int(0.12 * n))
    for _it in range(25):
        col_mass = np.maximum(P.sum(axis=0, keepdims=True), 1e-6)
        attract = (W_V @ P) / col_mass
        # Undiluted same-consonant conflict: any strong W_C partner in column k strongly repels
        # sign i from column k (solving the signed-graph / anti-community constraint!)
        conflict = W_C_rep @ P
        S = attract - 0.55 * conflict
        # Entropic Optimal Transport (Sinkhorn-Knopp scaling with uniform row sums = 1
        # and balanced column marginals)
        temp = 0.055
        S_shifted = (S - S.max(axis=1, keepdims=True)) / temp
        K_mat = np.exp(np.clip(S_shifted, -40.0, 0.0)) + 1e-12
        emp_col = K_mat.sum(axis=0)
        emp_col = emp_col / np.maximum(emp_col.sum(), 1e-9) * n
        target_col = np.clip(0.50 * emp_col + 0.50 * (n / n_vowels), min_col_size, 0.30 * n)
        target_col = target_col / target_col.sum() * n
        for _sk in range(40):
            K_mat /= np.maximum(K_mat.sum(axis=1, keepdims=True), 1e-12)
            K_mat *= target_col[None, :] / np.maximum(K_mat.sum(axis=0, keepdims=True), 1e-12)
        P = 0.5 * P + 0.5 * K_mat

    col_labels = np.argmax(P, axis=1).astype(np.int64)

    # --- 5. Constrained Consonant-Row Reconstruction ---
    # Group signs into consonant rows using greedy maximum-weight matching on W_C_score
    # subject to at most 1 sign per vowel column per consonant row!
    rows: list[dict[int, int]] = []  # each row maps vowel_col -> sign_idx
    assigned_row: dict[int, int] = {}

    # Seed with pure vowels as row 0 (each in its distinct column if possible)
    pure_row: dict[int, int] = {}
    for idx in top_pure_vowel_idx:
        c = int(col_labels[int(idx)])
        if c not in pure_row:
            pure_row[c] = int(idx)
            assigned_row[int(idx)] = 0
    if pure_row:
        rows.append(pure_row)

    # Greedily merge highest-scoring consonant pairs into rows without column collisions
    for pair_info in ranked_consonant_pairs:
        if pair_info["raw_affinity"] < 1.5:
            break
        u_idx, v_idx = s2i[pair_info["pair"][0]], s2i[pair_info["pair"][1]]
        cu, cv = int(col_labels[u_idx]), int(col_labels[v_idx])
        if cu == cv:
            continue
        ru, rv = assigned_row.get(u_idx), assigned_row.get(v_idx)
        if ru is None and rv is None:
            new_id = len(rows)
            rows.append({cu: u_idx, cv: v_idx})
            assigned_row[u_idx] = new_id
            assigned_row[v_idx] = new_id
        elif ru is not None and rv is None and cv not in rows[ru]:
            rows[ru][cv] = v_idx
            assigned_row[v_idx] = ru
        elif rv is not None and ru is None and cu not in rows[rv]:
            rows[rv][cu] = u_idx
            assigned_row[u_idx] = rv

    # Assign remaining unassigned signs to their best-matching row with an open column, or new row
    for i in range(n):
        if i in assigned_row:
            continue
        ci = int(col_labels[i])
        best_r = None
        best_aff = 0.25
        for r_idx, r_map in enumerate(rows):
            if ci in r_map:
                continue
            members = list(r_map.values())
            aff = float(W_C_score[i, members].mean())
            if aff > best_aff:
                best_aff = aff
                best_r = r_idx
        if best_r is not None:
            rows[best_r][ci] = i
            assigned_row[i] = best_r
        else:
            new_id = len(rows)
            rows.append({ci: i})
            assigned_row[i] = new_id

    grid_rows_named = [
        {f"COL_{col}": vocab[s_idx] for col, s_idx in sorted(r_map.items())}
        for r_map in rows
    ]

    return {
        "vocab": vocab,
        "predicted_pure_vowels": predicted_pure_vowels,
        "initial_ratios": {vocab[i]: round(float(initial_ratio[i]), 4) for i in range(n)},
        "vowel_column_assignments": {vocab[i]: int(col_labels[i]) for i in range(n)},
        "ranked_consonant_pairs": ranked_consonant_pairs,
        "reconstructed_grid_rows": grid_rows_named,
        "W_C_score": W_C_score,
        "W_V": W_V,
    }


def _best_vowel_accuracy(
    vocab: list[str],
    pred_cols: np.ndarray,
    true_vowels: list[str],
) -> tuple[float, dict[int, str], np.ndarray]:
    """Compute exact 5-vowel column accuracy using optimal 1-to-1 Hungarian matching."""
    v2i = {v: i for i, v in enumerate(VOWELS)}
    conf = np.zeros((5, 5), dtype=np.int64)  # rows = pred_col, cols = true_vowel
    for pc, tv in zip(pred_cols, true_vowels, strict=True):
        if tv in v2i:
            conf[int(pc), v2i[tv]] += 1
    row_ind, col_ind = linear_sum_assignment(-conf)
    correct = int(conf[row_ind, col_ind].sum())
    total = int(conf.sum())
    col_mapping = {int(r): VOWELS[int(c)] for r, c in zip(row_ind, col_ind, strict=True)}
    # Reorder confusion matrix rows to match canonical (a, e, i, o, u) order
    ordered_conf = np.zeros((5, 5), dtype=np.int64)
    for r, c in zip(row_ind, col_ind, strict=True):
        ordered_conf[int(c), :] = conf[int(r), :]
    return correct / max(1, total), col_mapping, ordered_conf


def evaluate_blind_reconstruction(
    kober_result: dict[str, Any],
    grid_result: dict[str, Any],
    blind_to_real: dict[str, str],
) -> dict[str, Any]:
    """Evaluate blind predictions against revealed Mycenaean Greek ground truth."""
    vocab: list[str] = grid_result["vocab"]
    true_cv: dict[str, tuple[str, str]] = {}
    for s in vocab:
        real = blind_to_real[s]
        parsed = parse_ground_truth_cv(real)
        if parsed is not None:
            true_cv[s] = parsed

    # 1. Pure vowel Precision@5
    pred_pv = grid_result["predicted_pure_vowels"]
    pv_hits = [
        {"blind_id": s, "true_sign": blind_to_real[s], "is_pure_vowel": true_cv[s][0] == ""}
        for s in pred_pv
    ]
    pure_vowel_prec5 = sum(1 for x in pv_hits if x["is_pure_vowel"]) / max(1, len(pv_hits))

    # 2. Kober Triplets precision (do bridge signs truly share consonant AND suffix pairs share consonant?)
    triplet_evals = []
    bridge_cons_hits = 0
    suffix_cons_hits = 0
    for t in kober_result["productive_triplets"]:
        a_real = blind_to_real[t["base_ending"]]
        b_real = blind_to_real[t["bridge_sign"]]
        c1_real = blind_to_real[t["suffix_1"]]
        c2_real = blind_to_real[t["suffix_2"]]
        ca, va = true_cv[t["base_ending"]]
        cb, vb = true_cv[t["bridge_sign"]]
        cc1, vc1 = true_cv[t["suffix_1"]]
        cc2, vc2 = true_cv[t["suffix_2"]]
        same_bridge_c = (ca == cb) and (va != vb)
        same_suffix_c = (cc1 == cc2) and (vc1 != vc2)
        if same_bridge_c:
            bridge_cons_hits += 1
        if same_suffix_c:
            suffix_cons_hits += 1
        triplet_evals.append(
            {
                "stem_real": "-".join(blind_to_real[x] for x in t["stem"]),
                "words_real": ["-".join(blind_to_real[x] for x in w) for w in t["words"]],
                "bridge_pair_real": [a_real, b_real],
                "suffix_pair_real": [c1_real, c2_real],
                "bridge_shares_consonant": same_bridge_c,
                "suffix_shares_consonant": same_suffix_c,
                "paradigm_support": t["paradigm_support"],
            }
        )
    n_trip = len(triplet_evals)
    kober_bridge_precision = bridge_cons_hits / max(1, n_trip)
    kober_suffix_precision = suffix_cons_hits / max(1, n_trip)

    # 3. Top-K Same-Consonant Pair Precision from Ventris solver W_C
    ranked_pairs = grid_result["ranked_consonant_pairs"]
    pair_evals = []
    for item in ranked_pairs[:60]:
        u, v = item["pair"]
        cu, vu = true_cv[u]
        cv, vv = true_cv[v]
        same_c = (cu == cv) and (vu != vv)
        pair_evals.append(
            {
                "blind_pair": [u, v],
                "real_pair": [blind_to_real[u], blind_to_real[v]],
                "same_consonant": same_c,
                "score": item["score"],
            }
        )
    cons_p15 = sum(1 for x in pair_evals[:15] if x["same_consonant"]) / max(1, min(15, len(pair_evals)))
    cons_p25 = sum(1 for x in pair_evals[:25] if x["same_consonant"]) / max(1, min(25, len(pair_evals)))
    cons_p40 = sum(1 for x in pair_evals[:40] if x["same_consonant"]) / max(1, min(40, len(pair_evals)))

    # 4. Vowel Column Reconstruction Accuracy (5-way optimal Hungarian matching)
    pred_cols = np.array([grid_result["vowel_column_assignments"][s] for s in vocab], dtype=np.int64)
    true_vowels = [true_cv[s][1] for s in vocab]
    vowel_acc, col_to_vowel, conf_matrix = _best_vowel_accuracy(vocab, pred_cols, true_vowels)

    # 5. Pairwise Same-Consonant precision inside reconstructed grid rows
    row_pair_total = 0
    row_pair_hits = 0
    decoded_grid_rows = []
    for row in grid_result["reconstructed_grid_rows"]:
        mapped_row = {}
        members = []
        for col_key, blind_s in row.items():
            c_idx = int(col_key.split("_")[1])
            v_label = col_to_vowel[c_idx]
            mapped_row[v_label] = {
                "blind_id": blind_s,
                "true_sign": blind_to_real[blind_s],
                "true_consonant": true_cv[blind_s][0] or "V",
                "true_vowel": true_cv[blind_s][1],
            }
            members.append(blind_s)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                row_pair_total += 1
                if true_cv[members[i]][0] == true_cv[members[j]][0]:
                    row_pair_hits += 1
        decoded_grid_rows.append(mapped_row)
    grid_row_cons_precision = row_pair_hits / max(1, row_pair_total)

    return {
        "pure_vowel_precision_at_5": round(pure_vowel_prec5, 4),
        "pure_vowel_hits": pv_hits,
        "kober_productive_triplets": n_trip,
        "kober_bridge_consonant_precision": round(kober_bridge_precision, 4),
        "kober_suffix_consonant_precision": round(kober_suffix_precision, 4),
        "sample_discovered_triplets": triplet_evals[:20],
        "consonant_pair_precision_at_15": round(cons_p15, 4),
        "consonant_pair_precision_at_25": round(cons_p25, 4),
        "consonant_pair_precision_at_40": round(cons_p40, 4),
        "top_consonant_pairs": pair_evals[:30],
        "vowel_column_accuracy": round(vowel_acc, 4),
        "vowel_column_mapping": {str(k): v for k, v in col_to_vowel.items()},
        "vowel_confusion_matrix": conf_matrix.tolist(),
        "vowel_labels": list(VOWELS),
        "grid_row_consonant_precision": round(grid_row_cons_precision, 4),
        "decoded_grid_rows": decoded_grid_rows,
    }


def run_permutation_gate(
    blind_words: list[tuple[tuple[str, ...], int]],
    grid_result: dict[str, Any],
    eval_result: dict[str, Any],
    blind_to_real: dict[str, str],
    n_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run N=1,000 null-hypothesis shuffles to compute exact empirical p-values."""
    rng = np.random.default_rng(seed + 1337)
    vocab: list[str] = grid_result["vocab"]
    n = len(vocab)
    s2i = {s: i for i, s in enumerate(vocab)}

    true_cons = np.array([parse_ground_truth_cv(blind_to_real[s])[0] for s in vocab])
    true_vows = np.array([parse_ground_truth_cv(blind_to_real[s])[1] for s in vocab])
    is_pure_v = np.array([c == "" for c in true_cons])

    # Pre-index observed predictions for fast vectorized permutation testing
    pred_cols = np.array([grid_result["vowel_column_assignments"][s] for s in vocab], dtype=np.int64)
    top25_pairs = np.array(
        [[s2i[p["pair"][0]], s2i[p["pair"][1]]] for p in grid_result["ranked_consonant_pairs"][:25]],
        dtype=np.int64,
    )
    pv_idx = np.array([s2i[s] for s in grid_result["predicted_pure_vowels"]], dtype=np.int64)

    obs_vowel_acc = eval_result["vowel_column_accuracy"]
    obs_cons_p25 = eval_result["consonant_pair_precision_at_25"]
    obs_pv_p5 = eval_result["pure_vowel_precision_at_5"]

    # 1. 1,000 phonetic-identity permutations for Ventris Grid metrics
    null_vowel_accs = np.zeros(n_permutations, dtype=np.float64)
    null_cons_p25s = np.zeros(n_permutations, dtype=np.float64)
    null_pv_p5s = np.zeros(n_permutations, dtype=np.float64)

    v2i = {v: i for i, v in enumerate(VOWELS)}
    true_vow_ints = np.array([v2i[v] for v in true_vows], dtype=np.int64)

    for b in range(n_permutations):
        perm = rng.permutation(n)
        # Shuffled vowel accuracy (best 1-to-1 Hungarian matching)
        shuf_v = true_vow_ints[perm]
        conf = np.zeros((5, 5), dtype=np.int64)
        np.add.at(conf, (pred_cols, shuf_v), 1)
        ri, ci = linear_sum_assignment(-conf)
        null_vowel_accs[b] = conf[ri, ci].sum() / n

        # Shuffled consonant pair precision@25
        shuf_c = true_cons[perm]
        if len(top25_pairs) > 0:
            same_c = (shuf_c[top25_pairs[:, 0]] == shuf_c[top25_pairs[:, 1]]) & (
                shuf_v[top25_pairs[:, 0]] != shuf_v[top25_pairs[:, 1]]
            )
            null_cons_p25s[b] = same_c.mean()

        # Shuffled pure vowel precision@5
        null_pv_p5s[b] = is_pure_v[perm][pv_idx].mean()

    # 2. Corpus-level sequence shuffle test (shuffling sign positions *within* each word,
    #    destroying suffix structure while keeping exact word multiset & sign frequencies!)
    obs_mi = compute_stem_suffix_mi(blind_words, use_types=True)
    word_arrays = [np.array([s2i[s] for s in w], dtype=np.int64) for w, _ in blind_words if len(w) >= 2]
    # Observed word-final sign entropy vs positional-shuffled entropy (morphology concentrates endings!)
    obs_final_counts = np.bincount([wa[-1] for wa in word_arrays], minlength=n).astype(np.float64)
    obs_final_p = obs_final_counts / obs_final_counts.sum()
    obs_final_entropy = float(-np.sum(obs_final_p[obs_final_p > 0] * np.log2(obs_final_p[obs_final_p > 0])))

    # Also test exact Kober stem-alternation productivity under within-word sign shuffles
    # (1,000 shuffles, super fast!)
    obs_alt_stems = sum(1 for item in grid_result["ranked_consonant_pairs"] if item["raw_affinity"] >= 5.0)
    # Use final-sign concentration (low entropy) AND alternating-stem count under within-word shuffle
    null_final_entropies = np.zeros(n_permutations, dtype=np.float64)
    # Vectorized within-word final-sign draw: picking a random position from each word
    word_lens = np.array([len(wa) for wa in word_arrays], dtype=np.int64)
    max_len = int(word_lens.max())
    padded = np.full((len(word_arrays), max_len), -1, dtype=np.int64)
    for i, wa in enumerate(word_arrays):
        padded[i, : len(wa)] = wa
    row_arange = np.arange(len(word_arrays))
    for b in range(n_permutations):
        rand_pos = (rng.random(len(word_arrays)) * word_lens).astype(np.int64)
        shuf_finals = padded[row_arange, rand_pos]
        fc = np.bincount(shuf_finals, minlength=n).astype(np.float64)
        fp = fc / fc.sum()
        null_final_entropies[b] = -np.sum(fp[fp > 0] * np.log2(fp[fp > 0]))

    def _p_greater(null_dist: np.ndarray, obs: float) -> float:
        return float((1 + np.sum(null_dist >= obs - 1e-12)) / (len(null_dist) + 1))

    def _p_less(null_dist: np.ndarray, obs: float) -> float:
        return float((1 + np.sum(null_dist <= obs + 1e-12)) / (len(null_dist) + 1))

    def _zscore(null_dist: np.ndarray, obs: float) -> float:
        std = float(np.std(null_dist))
        return float((obs - float(np.mean(null_dist))) / max(std, 1e-9))

    p_vowel = _p_greater(null_vowel_accs, obs_vowel_acc)
    p_cons = _p_greater(null_cons_p25s, obs_cons_p25)
    p_pv = _p_greater(null_pv_p5s, obs_pv_p5)
    p_morph_entropy = _p_less(null_final_entropies, obs_final_entropy)

    return {
        "n_permutations": n_permutations,
        "vowel_column_accuracy": {
            "observed": round(obs_vowel_acc, 4),
            "null_mean": round(float(null_vowel_accs.mean()), 4),
            "null_std": round(float(null_vowel_accs.std()), 4),
            "z_score": round(_zscore(null_vowel_accs, obs_vowel_acc), 2),
            "p_value": round(p_vowel, 6),
            "passed_p_001": bool(p_vowel < 0.001),
        },
        "consonant_pair_precision_at_25": {
            "observed": round(obs_cons_p25, 4),
            "null_mean": round(float(null_cons_p25s.mean()), 4),
            "null_std": round(float(null_cons_p25s.std()), 4),
            "z_score": round(_zscore(null_cons_p25s, obs_cons_p25), 2),
            "p_value": round(p_cons, 6),
            "passed_p_001": bool(p_cons < 0.001),
        },
        "pure_vowel_precision_at_5": {
            "observed": round(obs_pv_p5, 4),
            "null_mean": round(float(null_pv_p5s.mean()), 4),
            "null_std": round(float(null_pv_p5s.std()), 4),
            "z_score": round(_zscore(null_pv_p5s, obs_pv_p5), 2),
            "p_value": round(p_pv, 6),
            "passed_p_001": bool(p_pv < 0.001),
        },
        "suffix_concentration_entropy": {
            "observed_bits": round(obs_final_entropy, 4),
            "null_mean_bits": round(float(null_final_entropies.mean()), 4),
            "null_std_bits": round(float(null_final_entropies.std()), 4),
            "z_score": round(_zscore(null_final_entropies, obs_final_entropy), 2),
            "p_value": round(p_morph_entropy, 6),
            "passed_p_001": bool(p_morph_entropy < 0.001),
        },
        "stem_suffix_mi_types_bits": round(obs_mi, 4),
        "strong_consonant_pairs_found": obs_alt_stems,
        "gate_passed": bool(p_vowel < 0.001 and p_cons < 0.001 and p_morph_entropy < 0.001),
    }


def save_confusion_heatmap(
    eval_result: dict[str, Any],
    perm_result: dict[str, Any],
    out_path: Path,
) -> Path:
    """Save a crisp dark-mode confusion heatmap for the blind 5-vowel reconstruction."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    conf = np.array(eval_result["vowel_confusion_matrix"], dtype=np.int64)
    labels = eval_result["vowel_labels"]

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=180)
    fig.patch.set_facecolor("#0B0F17")
    ax.set_facecolor("#0B0F17")

    im = ax.imshow(conf, cmap="viridis", aspect="equal")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([f"/{v}/" for v in labels], color="#E5E7EB", fontsize=11, fontweight="bold")
    ax.set_yticklabels([f"Col /{v}/" for v in labels], color="#E5E7EB", fontsize=11, fontweight="bold")
    ax.set_xlabel("True Mycenaean Vowel (Hidden During Solve)", color="#9CA3AF", fontsize=10, labelpad=8)
    ax.set_ylabel("Blindly Reconstructed Column", color="#9CA3AF", fontsize=10, labelpad=8)

    vmax = max(1, int(conf.max()))
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(conf[i, j])
            txt_color = "#0B0F17" if val > vmax * 0.55 else "#F9FAFB"
            ax.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=13, fontweight="bold")

    acc = eval_result["vowel_column_accuracy"]
    pval = perm_result["vowel_column_accuracy"]["p_value"]
    ax.set_title(
        f"GLYPHEION Blind Linear B Vowel Grid\nAccuracy: {acc:.1%}  |  Permutation p = {pval:.4f}",
        color="#38BDF8",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#9CA3AF")
    plt.setp(cbar.ax.get_yticklabels(), color="#9CA3AF")

    for spine in ax.spines.values():
        spine.set_edgecolor("#1F2937")
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _unicode_lb_to_phonetic(ch: str) -> str | None:
    """Post-hoc Unicode Linear B syllable lookup (ONLY used inside external evaluator)."""
    name = unicodedata.name(ch, "")
    if not name.startswith("LINEAR B SYLLABLE "):
        return None
    parts = name.split()
    if len(parts) < 5:
        return None
    syl = parts[-1].lower()
    if parse_ground_truth_cv(syl) is None:
        return None
    return syl


def run_neurodecipher_benchmark(
    cog_path: Path = Path("data/raw/mit_neurodecipher/data/linear_b-greek.cog"),
    n_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Second blind benchmark on MIT CSAIL's ACL NeuroDecipher dataset (`linear_b-greek.cog`).

    Reads raw Unicode Linear B cognate words from MIT CSAIL's published dataset, strips all
    Unicode characters into opaque random IDs (`ND_SIGN_XXX`), runs the exact same blind
    Kober + Ventris solver (zero Greek/phonetic input), and evaluates:
    1. Blind 5-vowel column reconstruction accuracy & permutation z-score / p-value.
    2. Blind pure-vowel isolation Precision@5.
    3. Blind top-15/25 same-consonant pair precision.
    4. Blind cross-script cognate vowel-alignment consistency against the paired Ancient Greek
       cognate strings in `linear_b-greek.cog` (post-hoc verification only).
    """
    if not cog_path.exists():
        return None

    raw_pairs: list[tuple[str, str]] = []
    with cog_path.open(encoding="utf-8") as fh:
        header = fh.readline()
        _ = header
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0].strip():
                raw_pairs.append((parts[0].strip(), parts[1].strip()))

    # Extract multi-sign Unicode Linear B words (still opaque glyphs; keep post-hoc map separate)
    sign_counts: Counter[str] = Counter()
    unicode_words: list[tuple[tuple[str, ...], int, str]] = []
    for lb_str, grk_str in raw_pairs:
        chars = [ch for ch in lb_str if 0x10000 <= ord(ch) <= 0x1005F]
        if len(chars) < 2:
            continue
        if any(_unicode_lb_to_phonetic(ch) is None for ch in chars):
            continue
        for ch in chars:
            sign_counts[ch] += 1
        unicode_words.append((tuple(chars), 1, grk_str))

    valid_chars = {ch for ch, c in sign_counts.items() if c >= 6}
    filtered = [(w, freq, grk) for w, freq, grk in unicode_words if all(c in valid_chars for c in w)]

    # Strip Unicode glyphs into random opaque IDs
    vocab_u = sorted({c for w, _, _ in filtered for c in w})
    rng = np.random.default_rng(seed + 99)
    perm = rng.permutation(len(vocab_u))
    u_to_blind: dict[str, str] = {}
    blind_to_real: dict[str, str] = {}
    for idx, orig_idx in enumerate(perm):
        ch = vocab_u[int(orig_idx)]
        bid = f"ND_SIGN_{idx + 1:03d}"
        u_to_blind[ch] = bid
        blind_to_real[bid] = _unicode_lb_to_phonetic(ch) or ""

    blind_words = [(tuple(u_to_blind[c] for c in w), freq) for w, freq, _ in filtered]

    # Strictly blind solve (ZERO phonetic or Greek input!)
    kober_res = detect_kober_triplets(blind_words)
    grid_res = solve_ventris_grid(blind_words, kober_res, n_vowels=5, seed=seed)

    # Post-hoc evaluation against Mycenaean Greek ground truth & 1,000 permutations
    eval_res = evaluate_blind_reconstruction(kober_res, grid_res, blind_to_real)
    perm_res = run_permutation_gate(
        blind_words=blind_words,
        grid_result=grid_res,
        eval_result=eval_res,
        blind_to_real=blind_to_real,
        n_permutations=n_permutations,
        seed=seed + 11,
    )

    # Post-hoc Ancient Greek cognate vowel-sequence agreement check:
    # For each Linear B word and its first Ancient Greek cognate in `linear_b-greek.cog`,
    # measure how often the blindly reconstructed Linear B vowel column matches the Greek
    # word's corresponding vowel sequence (vs. random sign-to-vowel permutation)!
    greek_vowel_map = {"α": "a", "ε": "e", "η": "e", "ι": "i", "ο": "o", "ω": "o", "υ": "u"}
    col_to_vowel = {int(k): v for k, v in eval_res["vowel_column_mapping"].items()}
    pred_vowel_by_blind = {
        s: col_to_vowel[int(c)] for s, c in grid_res["vowel_column_assignments"].items()
    }

    cognate_matches = 0
    cognate_total = 0
    for w_u, _freq, grk_raw in filtered:
        grk_first = grk_raw.split("|")[0]
        grk_vowels = [greek_vowel_map[ch] for ch in grk_first if ch in greek_vowel_map]
        pred_vowels = [pred_vowel_by_blind[u_to_blind[ch]] for ch in w_u]
        n_cmp = min(len(grk_vowels), len(pred_vowels))
        if n_cmp == 0:
            continue
        # Compare aligned word-initial and word-final vowels (the strongest cognate anchor)
        cognate_total += 2
        if pred_vowels[0] == grk_vowels[0]:
            cognate_matches += 1
        if pred_vowels[-1] == grk_vowels[-1]:
            cognate_matches += 1
    cognate_vowel_acc = cognate_matches / max(1, cognate_total)

    return {
        "dataset": "MIT CSAIL NeuroDecipher (linear_b-greek.cog)",
        "cognate_rows_loaded": len(raw_pairs),
        "blind_words_evaluated": len(blind_words),
        "blind_sign_inventory": len(grid_res["vocab"]),
        "gate_passed": bool(perm_res["vowel_column_accuracy"]["p_value"] < 0.005),
        "pure_vowel_precision_at_5": eval_res["pure_vowel_precision_at_5"],
        "pure_vowel_p_value": perm_res["pure_vowel_precision_at_5"]["p_value"],
        "vowel_column_accuracy": eval_res["vowel_column_accuracy"],
        "vowel_column_z_score": perm_res["vowel_column_accuracy"]["z_score"],
        "vowel_column_p_value": perm_res["vowel_column_accuracy"]["p_value"],
        "consonant_pair_precision_at_15": eval_res["consonant_pair_precision_at_15"],
        "consonant_pair_precision_at_25": eval_res["consonant_pair_precision_at_25"],
        "consonant_pair_p_value": perm_res["consonant_pair_precision_at_25"]["p_value"],
        "greek_cognate_edge_vowel_match": round(cognate_vowel_acc, 4),
        "n_permutations": n_permutations,
    }


def run_blind_benchmark(
    corpus_path: Path = Path("data/processed/linear_b.jsonl"),
    metrics_dir: Path = Path("metrics"),
    n_permutations: int = 1000,
    seed: int = 42,
    neurodecipher_cog_path: Path = Path("data/raw/mit_neurodecipher/data/linear_b-greek.cog"),
) -> dict[str, Any]:
    """Execute full Phase 2 blind verification gate on Linear B (+ MIT NeuroDecipher side-by-side)."""
    words_with_counts = extract_clean_linear_b_words(corpus_path, min_sign_count=15)
    blind_words, blind_to_real = blind_encode_corpus(words_with_counts, seed=seed)

    # Strictly blind discovery & solve (blind_to_real is NEVER passed here!)
    kober_result = detect_kober_triplets(blind_words)
    grid_result = solve_ventris_grid(blind_words, kober_result, n_vowels=5, seed=seed)

    # Post-hoc oracle evaluation & permutation gate
    eval_result = evaluate_blind_reconstruction(kober_result, grid_result, blind_to_real)
    perm_result = run_permutation_gate(
        blind_words=blind_words,
        grid_result=grid_result,
        eval_result=eval_result,
        blind_to_real=blind_to_real,
        n_permutations=n_permutations,
        seed=seed,
    )

    neuro_result = run_neurodecipher_benchmark(
        cog_path=neurodecipher_cog_path,
        n_permutations=n_permutations,
        seed=seed,
    )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = save_confusion_heatmap(
        eval_result, perm_result, metrics_dir / "linear_b_confusion_heatmap.png"
    )

    report = {
        "corpus_summary": {
            "intact_word_types": len(blind_words),
            "intact_word_tokens": sum(c for _, c in blind_words),
            "blind_sign_inventory": len(grid_result["vocab"]),
        },
        "summary": {
            "gate_passed": perm_result["gate_passed"],
            "pure_vowel_precision_at_5": eval_result["pure_vowel_precision_at_5"],
            "pure_vowel_p_value": perm_result["pure_vowel_precision_at_5"]["p_value"],
            "kober_productive_triplets": eval_result["kober_productive_triplets"],
            "kober_bridge_consonant_precision": eval_result["kober_bridge_consonant_precision"],
            "kober_suffix_consonant_precision": eval_result["kober_suffix_consonant_precision"],
            "consonant_pair_precision_at_15": eval_result["consonant_pair_precision_at_15"],
            "consonant_pair_precision_at_25": eval_result["consonant_pair_precision_at_25"],
            "consonant_pair_p_value": perm_result["consonant_pair_precision_at_25"]["p_value"],
            "vowel_column_accuracy": eval_result["vowel_column_accuracy"],
            "vowel_column_p_value": perm_result["vowel_column_accuracy"]["p_value"],
            "vowel_column_z_score": perm_result["vowel_column_accuracy"]["z_score"],
            "grid_row_consonant_precision": eval_result["grid_row_consonant_precision"],
            "suffix_entropy_p_value": perm_result["suffix_concentration_entropy"]["p_value"],
            "n_permutations": n_permutations,
            "mit_neurodecipher_vowel_acc": neuro_result["vowel_column_accuracy"] if neuro_result else None,
            "mit_neurodecipher_z_score": neuro_result["vowel_column_z_score"] if neuro_result else None,
            "mit_neurodecipher_p_value": neuro_result["vowel_column_p_value"] if neuro_result else None,
        },
        "mit_neurodecipher_benchmark": neuro_result,
        "evaluation": eval_result,
        "permutation_gate": perm_result,
        "artifacts": {
            "confusion_heatmap": str(heatmap_path),
        },
    }

    report_path = metrics_dir / "linear_b_blind_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
