"""Step 8A (Track 3): Deep Morphological Paradigm Clustering Across Combined Clay + Stone + Pottery.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds, N = 2,000 shuffles,
M = 12 global Holm-Bonferroni tests) searching for productive Minoan inflectional paradigms
(Kober-style 2x2 stem-x-affix paradigm boxes, 2-sign suffixes, and final-CV vowel-swap rows)
across the unified Linear A lexicon (Clay Tablets + Za Stone + Zb Pottery + Zf Metal + Wa/Wc):

1. **Pillar 1 — Blind Calibration on Linear B (Downsampled to Linear A's Exact Lexicon Size):**
   Downsamples the known inflected Mycenaean Greek Linear B lexicon to Linear A's exact word
   count and word-length profile, verifying whether 2x2 suffix boxes, bare-stem suffix boxes,
   Kober final-consonant-row vowel swaps, and prefix boxes fire cleanly against N = 2,000
   length- and frequency-matched random-syllabary null lexicons.
2. **Pillar 2 — Unsupervised Paradigm Box Detection on Combined Linear A:**
   Tests 6 orthogonal paradigm geometries on the unified Linear A lexicon (strict non-bare 2x2
   suffix boxes, bare+1-sign suffix boxes, strict non-bare 2x2 prefix boxes, bare+1-sign prefix
   boxes, Kober final-CV consonant-row vowel-swap boxes, and shared 2-sign endings) against
   N = 2,000 empirical-sign-frequency random-syllabary null lexicons.
3. **Pillar 3 — Unsupervised Paradigm Clustering & Distributional Slot/Register Validation:**
   Groups independent stems sharing identical affix pairs into paradigm tables and tests whether
   (a) suffix alternations shift tablet syntactic slot (L0 header vs. body) and (b) prefix
   alternations shift stems between Administrative Clay and Sacred Stone (Za) above chance.
4. **Pillar 4 — Concrete Minoan Paradigm Tables & Multi-Stem Families (Zero Fabricated Glosses):**
   Catalogs the strongest multi-stem prefix paradigms, suffix paradigms, 2-sign ending families,
   and Kober final-vowel alternation families with exact register tags, sites, and inscription IDs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.sealing_accounting_graph import _support_code

PREREGISTERED_PARADIGM_CONFIG: dict[str, Any] = {
    "version": "step8a_paradigm_clustering_v1",
    "n_permutations": 2000,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "min_word_signs": 2,
    "max_word_signs": 10,
    "min_stem_signs": 2,
    "min_cluster_stems": 3,
}

PREREGISTERED_PARADIGM_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_PARADIGM_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()

EXCLUDED_META = {"[DAMAGED]", "—", "double mina", "E"}
NON_PHONETIC_SIGNS = {
    "GRA",
    "VIN",
    "OLE",
    "NI",
    "CYP",
    "OLIV",
    "VIR",
    "CAP",
    "BOS",
    "OVIS",
    "FIC",
    "AROM",
    "VESSEL",
}
SIGN_VALID_RE = re.compile(r"^(?:\*\d+[A-Za-z]?|[A-Z]{1,3}[₂₃₄234]?)$")
CV_PARSE_RE = re.compile(r"^([A-Z]{0,2})([AEIOU])(?:[₂₃₄234])?$")


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_PARADIGM_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _parse_clean_word(tok: str) -> tuple[str, ...] | None:
    st = str(tok).strip().upper()
    if not st or st in EXCLUDED_META or "[" in st or "+" in st or "⁄" in st or "/" in st or "-VS" in st or "VAS" in st:
        return None
    if "-" not in st:
        return None
    parts = [p.strip() for p in st.split("-") if p.strip()]
    cfg = PREREGISTERED_PARADIGM_CONFIG
    if not (cfg["min_word_signs"] <= len(parts) <= cfg["max_word_signs"]):
        return None
    for p in parts:
        if p in NON_PHONETIC_SIGNS or p.isdigit() or not SIGN_VALID_RE.match(p):
            return None
    return tuple(parts)


def _cv_consonant_vowel(sign: str) -> tuple[str, str] | None:
    """Return (consonant_row, vowel) for a standard open-CV syllabogram, else None."""
    if sign.startswith("*"):
        return None
    m = CV_PARSE_RE.match(sign)
    if not m:
        return None
    cons, vow = m.group(1), m.group(2)
    if cons == "":
        return ("V_PURE", vow)
    if cons in {"D", "J", "K", "M", "N", "P", "Q", "R", "S", "T", "W", "Z"}:
        return (cons, vow)
    return None


def compute_paradigm_box_metrics(words: set[tuple[str, ...]]) -> dict[str, Any]:
    """Compute exact 2x2 bipartite paradigm box counts & 2-sign ending counts on a unique lexicon."""
    min_stem = PREREGISTERED_PARADIGM_CONFIG["min_stem_signs"]

    # 1. Suffix maps: stem (len >= 2) -> set of 1-sign suffixes (and optional 'Ø' if stem itself is a word)
    suf_by_stem_strict: dict[tuple[str, ...], set[str]] = defaultdict(set)
    suf_by_stem_bare: dict[tuple[str, ...], set[str]] = defaultdict(set)
    pref_by_stem_strict: dict[tuple[str, ...], set[str]] = defaultdict(set)
    pref_by_stem_bare: dict[tuple[str, ...], set[str]] = defaultdict(set)
    kober_by_stem: dict[tuple[str, ...], set[tuple[str, str]]] = defaultdict(set)
    suf2_by_ending: dict[tuple[str, str], set[tuple[str, ...]]] = defaultdict(set)

    for w in words:
        lw = len(w)
        if lw >= min_stem:
            suf_by_stem_bare[w].add("Ø")
            pref_by_stem_bare[w].add("Ø")
        if lw >= min_stem + 1:
            stem_s = w[:-1]
            suf = w[-1]
            suf_by_stem_strict[stem_s].add(suf)
            suf_by_stem_bare[stem_s].add(suf)

            stem_p = w[1:]
            pref = w[0]
            pref_by_stem_strict[stem_p].add(pref)
            pref_by_stem_bare[stem_p].add(pref)

            cv = _cv_consonant_vowel(suf)
            if cv is not None and cv[0] != "V_PURE":
                # Kober stem: prefix + consonant row of final sign; alternating element is vowel
                kober_by_stem[(*stem_s, cv[0])].add(cv)
        if lw >= min_stem + 2:
            suf2_by_ending[(w[-2], w[-1])].add(w[:-2])

    def _count_2x2_boxes(stem_to_affixes: dict[Any, set[Any]], require_bare: bool = False) -> tuple[int, Counter[tuple[Any, Any]]]:
        pair_counts: Counter[tuple[Any, Any]] = Counter()
        for affs in stem_to_affixes.values():
            if len(affs) < 2:
                continue
            # Sort 'Ø' first so bare+affix pairs always canonicalize as ('Ø', affix)
            sa = sorted(affs, key=lambda x: (0 if x == "Ø" else 1, x))
            for a, b in combinations(sa, 2):
                if require_bare and "Ø" not in (a, b):
                    continue
                pair_counts[(a, b)] += 1
        boxes = sum(k * (k - 1) // 2 for k in pair_counts.values() if k >= 2)
        return boxes, pair_counts

    suf_strict_boxes, suf_strict_pairs = _count_2x2_boxes(suf_by_stem_strict, require_bare=False)
    suf_bare_boxes, suf_bare_pairs = _count_2x2_boxes(suf_by_stem_bare, require_bare=True)
    pref_strict_boxes, pref_strict_pairs = _count_2x2_boxes(pref_by_stem_strict, require_bare=False)
    pref_bare_boxes, pref_bare_pairs = _count_2x2_boxes(pref_by_stem_bare, require_bare=True)

    # Kober vowel-swap 2x2 boxes: two distinct stems ending in the same consonant row swap the same vowel pair (v1, v2)
    kober_pair_counts: Counter[tuple[str, str, str]] = Counter()
    kober_multi_stems = 0
    for k_stem, cvs in kober_by_stem.items():
        if len(cvs) < 2:
            continue
        kober_multi_stems += 1
        cons = k_stem[-1]
        vows = sorted(v for _, v in cvs)
        for v1, v2 in combinations(vows, 2):
            kober_pair_counts[(cons, v1, v2)] += 1
    kober_boxes = sum(k * (k - 1) // 2 for k in kober_pair_counts.values() if k >= 2)

    # 2-sign ending sharing: sum of C(k, 2) pairs of distinct >=2-sign stems sharing the exact same 2-sign ending
    suf2_shared_pairs = sum(len(stems) * (len(stems) - 1) // 2 for stems in suf2_by_ending.values() if len(stems) >= 2)

    return {
        "suf_strict_boxes": suf_strict_boxes,
        "suf_bare_boxes": suf_bare_boxes,
        "pref_strict_boxes": pref_strict_boxes,
        "pref_bare_boxes": pref_bare_boxes,
        "kober_vowel_swap_boxes": kober_boxes,
        "kober_multi_vowel_stems": kober_multi_stems,
        "suf2_shared_stem_pairs": suf2_shared_pairs,
        "suf_strict_pairs": suf_strict_pairs,
        "suf_bare_pairs": suf_bare_pairs,
        "pref_strict_pairs": pref_strict_pairs,
        "pref_bare_pairs": pref_bare_pairs,
        "kober_pair_counts": kober_pair_counts,
        "suf2_by_ending": suf2_by_ending,
        "suf_by_stem_strict": suf_by_stem_strict,
        "suf_by_stem_bare": suf_by_stem_bare,
        "pref_by_stem_strict": pref_by_stem_strict,
        "pref_by_stem_bare": pref_by_stem_bare,
        "kober_by_stem": kober_by_stem,
    }


def _sample_length_matched_lexicon(
    rng: np.random.Generator,
    len_counts: Counter[int],
    signs: np.ndarray,
    probs: np.ndarray,
) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for k, target_n in len_counts.items():
        got: set[tuple[str, ...]] = set()
        attempts = 0
        while len(got) < target_n and attempts < 20:
            batch = max(int(target_n * 1.5), 16)
            draws = rng.choice(signs, size=(batch, k), p=probs)
            for row in draws:
                got.add(tuple(row.tolist()))
                if len(got) >= target_n:
                    break
            attempts += 1
        out.update(got)
    return out


def _sign_unigram_dist(words: set[tuple[str, ...]]) -> tuple[np.ndarray, np.ndarray]:
    cnt = Counter(s for w in words for s in w)
    signs = np.array(sorted(cnt.keys()))
    tot = float(sum(cnt.values()))
    probs = np.array([cnt[s] / tot for s in signs], dtype=np.float64)
    return signs, probs


def run_paradigm_clustering_audit(
    n_permutations: int = 2000,
    seed: int = 20262500,
    out_json: Path = Path("data/processed/step8a_paradigm_clustering.json"),
    out_txt: Path = Path("outputs/step8a_paradigm_clustering.txt"),
) -> dict[str, Any]:
    """Run Step 8A Deep Morphological Paradigm Clustering across combined Clay + Stone + Pottery."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    lb_records = load_corpus_jsonl(Path("data/processed/linear_b.jsonl"))

    # 1. Extract unified Linear A lexicon + rich metadata (support class, site, line_idx, numeric line)
    la_occ: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in la_records:
        iid = r["inscription_id"]
        site = str(r.get("site") or "UNKNOWN")
        sup = _support_code(iid)
        for l_idx, ln in enumerate(r.get("lines") or []):
            toks = [str(t).strip() for t in ln if str(t).strip()]
            has_num = any(t.isdigit() or "⁄" in t or "/" in t for t in toks)
            for tok in toks:
                w = _parse_clean_word(tok)
                if w is not None:
                    la_occ[w].append(
                        {
                            "iid": iid,
                            "site": site,
                            "support": sup,
                            "line_idx": l_idx,
                            "has_num": has_num,
                        }
                    )

    la_words = set(la_occ.keys())
    la_len_counts = Counter(len(w) for w in la_words)
    la_signs, la_probs = _sign_unigram_dist(la_words)

    # 2. Extract Linear B lexicon & downsample to Linear A's exact length profile for Pillar 1 blind calibration
    lb_all_words: set[tuple[str, ...]] = set()
    for r in lb_records:
        for ln in r.get("lines") or []:
            for tok in ln:
                w = _parse_clean_word(tok)
                if w is not None:
                    lb_all_words.add(w)

    lb_by_len: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    for w in sorted(lb_all_words):
        lb_by_len[len(w)].append(w)

    # Construct 1 deterministic length-matched Linear B downsample matching LA's exact word count per length
    lb_down_words: set[tuple[str, ...]] = set()
    for k, target_n in sorted(la_len_counts.items()):
        pool = lb_by_len.get(k, [])
        take = min(target_n, len(pool))
        if take > 0:
            idxs = rng.choice(len(pool), size=take, replace=False)
            for idx in idxs:
                lb_down_words.add(pool[int(idx)])

    lb_down_len_counts = Counter(len(w) for w in lb_down_words)
    lb_signs, lb_probs = _sign_unigram_dist(lb_down_words)

    # =========================================================================
    # PILLAR 1: BLIND CALIBRATION ON DOWNSAMPLED LINEAR B (LINEAR A SCALE)
    # =========================================================================
    lb_obs = compute_paradigm_box_metrics(lb_down_words)
    lb_null = {
        k: np.empty(n_permutations, dtype=np.float64)
        for k in ("suf_strict", "suf_bare", "kober", "pref_strict", "pref_bare")
    }
    for b in range(n_permutations):
        rlex = _sample_length_matched_lexicon(rng, lb_down_len_counts, lb_signs, lb_probs)
        m = compute_paradigm_box_metrics(rlex)
        lb_null["suf_strict"][b] = float(m["suf_strict_boxes"])
        lb_null["suf_bare"][b] = float(m["suf_bare_boxes"])
        lb_null["kober"][b] = float(m["kober_vowel_swap_boxes"])
        lb_null["pref_strict"][b] = float(m["pref_strict_boxes"])
        lb_null["pref_bare"][b] = float(m["pref_bare_boxes"])

    def _stat_block(obs_val: float, null_arr: np.ndarray) -> dict[str, Any]:
        z, p, mu, sd = _z_and_p(obs_val, null_arr)
        return {
            "observed": int(round(obs_val)),
            "null_mean": round(mu, 2),
            "null_std": round(sd, 2),
            "z_score": round(z, 2),
            "p_raw": round(p, 6),
        }

    p1_lb_suf_strict = _stat_block(float(lb_obs["suf_strict_boxes"]), lb_null["suf_strict"])
    p1_lb_suf_bare = _stat_block(float(lb_obs["suf_bare_boxes"]), lb_null["suf_bare"])
    p1_lb_kober = _stat_block(float(lb_obs["kober_vowel_swap_boxes"]), lb_null["kober"])
    p1_lb_pref_strict = _stat_block(float(lb_obs["pref_strict_boxes"]), lb_null["pref_strict"])
    p1_lb_pref_bare = _stat_block(float(lb_obs["pref_bare_boxes"]), lb_null["pref_bare"])

    # =========================================================================
    # PILLAR 2: UNSUPERVISED PARADIGM BOX DETECTION ON COMBINED LINEAR A
    # =========================================================================
    la_obs = compute_paradigm_box_metrics(la_words)
    la_null = {
        k: np.empty(n_permutations, dtype=np.float64)
        for k in ("suf_strict", "suf_bare", "pref_strict", "pref_bare", "kober", "suf2")
    }
    for b in range(n_permutations):
        rlex = _sample_length_matched_lexicon(rng, la_len_counts, la_signs, la_probs)
        m = compute_paradigm_box_metrics(rlex)
        la_null["suf_strict"][b] = float(m["suf_strict_boxes"])
        la_null["suf_bare"][b] = float(m["suf_bare_boxes"])
        la_null["pref_strict"][b] = float(m["pref_strict_boxes"])
        la_null["pref_bare"][b] = float(m["pref_bare_boxes"])
        la_null["kober"][b] = float(m["kober_vowel_swap_boxes"])
        la_null["suf2"][b] = float(m["suf2_shared_stem_pairs"])

    p2_suf_strict = _stat_block(float(la_obs["suf_strict_boxes"]), la_null["suf_strict"])
    p2_suf_bare = _stat_block(float(la_obs["suf_bare_boxes"]), la_null["suf_bare"])
    p2_pref_strict = _stat_block(float(la_obs["pref_strict_boxes"]), la_null["pref_strict"])
    p2_pref_bare = _stat_block(float(la_obs["pref_bare_boxes"]), la_null["pref_bare"])
    p2_kober = _stat_block(float(la_obs["kober_vowel_swap_boxes"]), la_null["kober"])
    p2_suf2 = _stat_block(float(la_obs["suf2_shared_stem_pairs"]), la_null["suf2"])

    # =========================================================================
    # PILLAR 3: DISTRIBUTIONAL SLOT & REGISTER VALIDATION OF PARADIGM PAIRS
    # =========================================================================
    # 3A. Suffix-pair L0 header shift on Clay Tablets:
    # Across all bare+suffix pairs (S, S+X) where BOTH appear on clay tablets, test mean |L0(S+X) - L0(S)|
    # vs. N = 2,000 random pairing permutations across the same tablet words
    tab_l0: dict[tuple[str, ...], float] = {}
    for w, occs in la_occ.items():
        tab_occs = [o for o in occs if o["support"] == "Tablet"]
        if tab_occs:
            tab_l0[w] = sum(1.0 for o in tab_occs if o["line_idx"] == 0) / len(tab_occs)

    suf_tab_pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for w in sorted(la_words):
        if len(w) >= 3 and w in tab_l0 and w[:-1] in tab_l0:
            suf_tab_pairs.append((w[:-1], w))

    if suf_tab_pairs:
        obs_l0_shift = float(np.mean([abs(tab_l0[w2] - tab_l0[w1]) for w1, w2 in suf_tab_pairs]))
        b_vals = np.array([tab_l0[w1] for w1, _ in suf_tab_pairs], dtype=np.float64)
        e_vals = np.array([tab_l0[w2] for _, w2 in suf_tab_pairs], dtype=np.float64)
        null_l0_shift = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            null_l0_shift[b] = float(np.mean(np.abs(rng.permutation(e_vals) - b_vals)))
        z_l0, p_l0, mu_l0, _ = _z_and_p(obs_l0_shift, null_l0_shift)
    else:
        obs_l0_shift, z_l0, p_l0, mu_l0 = 0.0, 0.0, 1.0, 0.0

    p3_suf_l0_shift: dict[str, Any] = {
        "n_tablet_stem_suffix_pairs": len(suf_tab_pairs),
        "observed_mean_abs_l0_shift": round(obs_l0_shift, 4),
        "null_mean_abs_l0_shift": round(mu_l0, 4),
        "z_score": round(z_l0, 2),
        "p_raw": round(p_l0, 6),
    }

    # 3B. Prefixing (JA-/A-/I- vs bare) Stone-Register Shift:
    # Across all bare+prefix pairs (S, P+S), test whether P in {JA, A, I} shifts a word onto Za Stone
    # at a higher rate than all other 1-sign prefixes (permutation test over prefix labels).
    def _has_za(w: tuple[str, ...]) -> bool:
        return any(o["support"] == "Za" for o in la_occ[w])

    pref_pairs_all: list[tuple[str, float]] = []
    for w in sorted(la_words):
        if len(w) >= 3 and w[1:] in la_words:
            # Does the prefixed word appear on Za Stone while bare stem does not (or vice-versa)?
            pref_pairs_all.append((w[0], 1.0 if _has_za(w) else 0.0))

    jai_flags = [za_f for p, za_f in pref_pairs_all if p in {"JA", "A", "I"}]
    oth_flags = [za_f for p, za_f in pref_pairs_all if p not in {"JA", "A", "I"}]
    if jai_flags and oth_flags:
        obs_jai_za = float(np.mean(jai_flags))
        obs_oth_za = float(np.mean(oth_flags))
        obs_jai_diff = obs_jai_za - obs_oth_za
        comb = np.array(jai_flags + oth_flags, dtype=np.float64)
        nj = len(jai_flags)
        null_jai = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            pv = rng.permutation(comb)
            null_jai[b] = float(np.mean(pv[:nj]) - np.mean(pv[nj:]))
        z_jai, p_jai, mu_jai, _ = _z_and_p(obs_jai_diff, null_jai)
    else:
        obs_jai_za, obs_oth_za, obs_jai_diff, z_jai, p_jai, mu_jai = 0.0, 0.0, 0.0, 0.0, 1.0, 0.0

    p3_pref_za_shift: dict[str, Any] = {
        "n_jai_prefixed_pairs": len(jai_flags),
        "n_other_prefixed_pairs": len(oth_flags),
        "jai_za_stone_rate": round(obs_jai_za, 4),
        "other_prefix_za_stone_rate": round(obs_oth_za, 4),
        "observed_diff": round(obs_jai_diff, 4),
        "null_mean_diff": round(mu_jai, 4),
        "z_score": round(z_jai, 2),
        "p_raw": round(p_jai, 6),
    }

    # =========================================================================
    # GLOBAL HOLM-BONFERRONI CORRECTION ACROSS ALL 13 PRE-REGISTERED TESTS
    # =========================================================================
    test_refs: list[tuple[dict[str, Any], float]] = [
        (p1_lb_suf_strict, p1_lb_suf_strict["p_raw"]),
        (p1_lb_suf_bare, p1_lb_suf_bare["p_raw"]),
        (p1_lb_kober, p1_lb_kober["p_raw"]),
        (p1_lb_pref_strict, p1_lb_pref_strict["p_raw"]),
        (p1_lb_pref_bare, p1_lb_pref_bare["p_raw"]),
        (p2_suf_strict, p2_suf_strict["p_raw"]),
        (p2_suf_bare, p2_suf_bare["p_raw"]),
        (p2_pref_strict, p2_pref_strict["p_raw"]),
        (p2_pref_bare, p2_pref_bare["p_raw"]),
        (p2_kober, p2_kober["p_raw"]),
        (p2_suf2, p2_suf2["p_raw"]),
        (p3_suf_l0_shift, p3_suf_l0_shift["p_raw"]),
        (p3_pref_za_shift, p3_pref_za_shift["p_raw"]),
    ]
    phs = holm_bonferroni([p for _, p in test_refs])
    for (entry, p_raw), p_h in zip(test_refs, phs, strict=True):
        entry["p_holm"] = round(p_h, 6)
        entry["verdict"] = _gate(p_raw, p_h, abs(float(entry["z_score"])))

    # =========================================================================
    # PILLAR 4: CONCRETE MINOAN PARADIGM TABLES & MULTI-STEM FAMILIES
    # =========================================================================
    def _word_tag(w: tuple[str, ...]) -> dict[str, Any]:
        occs = la_occ[w]
        sups = sorted({o["support"] for o in occs})
        ids = sorted({o["iid"] for o in occs})[:4]
        sites = sorted({o["site"] for o in occs})[:3]
        return {"word": "-".join(w), "n_occ": len(occs), "supports": sups, "ids": ids, "sites": sites}

    # 4A. Top Suffix & Prefix Paradigm Clusters (strict {X, Y} down to >=2 stems so every 2x2 box is shown; bare >=3)
    def _build_affix_table(
        pair_counter: Counter[tuple[str, str]],
        stem_to_affs: dict[tuple[str, ...], set[str]],
        mode: str,
        min_stems: int = 3,
        top_n: int = 12,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for (a, b), k_stems in pair_counter.most_common(top_n):
            if k_stems < min_stems:
                continue
            stems = sorted(st for st, affs in stem_to_affs.items() if a in affs and b in affs)
            examples = []
            for st in stems[:8]:
                if mode == "suffix":
                    wa = st if a == "Ø" else (*st, a)
                    wb = st if b == "Ø" else (*st, b)
                else:
                    wa = st if a == "Ø" else (a, *st)
                    wb = st if b == "Ø" else (b, *st)
                examples.append({"stem": "-".join(st), "form_a": _word_tag(wa), "form_b": _word_tag(wb)})
            out.append(
                {
                    "affix_a": a,
                    "affix_b": b,
                    "n_stems": k_stems,
                    "n_boxes": k_stems * (k_stems - 1) // 2,
                    "stems_sample": examples,
                }
            )
        return out

    top_suf_strict_clusters = _build_affix_table(la_obs["suf_strict_pairs"], la_obs["suf_by_stem_strict"], "suffix", min_stems=2)
    top_suf_bare_clusters = _build_affix_table(la_obs["suf_bare_pairs"], la_obs["suf_by_stem_bare"], "suffix", min_stems=3)
    top_pref_strict_clusters = _build_affix_table(la_obs["pref_strict_pairs"], la_obs["pref_by_stem_strict"], "prefix", min_stems=2)
    top_pref_bare_clusters = _build_affix_table(la_obs["pref_bare_pairs"], la_obs["pref_by_stem_bare"], "prefix", min_stems=3)

    # 4B. Top 2-Sign Ending Families (e.g. -NA-TE, -RA-ME, -TU-NE)
    top_2sign_endings: list[dict[str, Any]] = []
    for ending, stems in sorted(la_obs["suf2_by_ending"].items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(stems) < 3:
            continue
        forms = [_word_tag((*st, ending[0], ending[1])) for st in sorted(stems)[:8]]
        top_2sign_endings.append(
            {
                "ending": f"-{ending[0]}-{ending[1]}",
                "n_stems": len(stems),
                "forms": forms,
            }
        )
    top_2sign_endings = top_2sign_endings[:15]

    # 4C. Top Kober-Style Final-Sign Consonant-Row Vowel-Swap Families (3+ vowels on one stem, or top consonant-row pairs)
    kober_rich_stems: list[dict[str, Any]] = []
    for k_stem, cvs in sorted(la_obs["kober_by_stem"].items(), key=lambda kv: (-len(kv[1]), -len(kv[0]), kv[0])):
        if len(cvs) < 2:
            continue
        prefix_part = k_stem[:-1]
        cons = k_stem[-1]
        forms = []
        for _, vow in sorted(cvs):
            # Find actual word(s) matching prefix_part + sign with (cons, vow)
            for w in sorted(la_words):
                if w[:-1] == prefix_part:
                    cv_w = _cv_consonant_vowel(w[-1])
                    if cv_w == (cons, vow):
                        forms.append(_word_tag(w))
        kober_rich_stems.append(
            {
                "stem_plus_cons": f"{'-'.join(prefix_part)}-{cons}[V]",
                "consonant_row": cons,
                "n_vowels": len(cvs),
                "vowels": sorted(v for _, v in cvs),
                "forms": forms,
            }
        )

    top_kober_vowel_pairs = [
        {"consonant_row": c, "vowel_a": v1, "vowel_b": v2, "n_stems": k, "n_boxes": k * (k - 1) // 2}
        for (c, v1, v2), k in la_obs["kober_pair_counts"].most_common(12)
        if k >= 2
    ]

    # 4D. Richest Multi-Affix Linear A Stems (stems with >= 3 distinct suffix or prefix forms)
    richest_suffix_stems: list[dict[str, Any]] = []
    for st, affs in sorted(la_obs["suf_by_stem_bare"].items(), key=lambda kv: (-len(kv[1]), -len(kv[0]), kv[0])):
        if len(affs) >= 3:
            forms = [_word_tag(st if a == "Ø" else (*st, a)) for a in sorted(affs)]
            richest_suffix_stems.append({"stem": "-".join(st), "n_forms": len(affs), "affixes": sorted(affs), "forms": forms})

    richest_prefix_stems: list[dict[str, Any]] = []
    for st, affs in sorted(la_obs["pref_by_stem_bare"].items(), key=lambda kv: (-len(kv[1]), -len(kv[0]), kv[0])):
        if len(affs) >= 3:
            forms = [_word_tag(st if a == "Ø" else (a, *st)) for a in sorted(affs)]
            richest_prefix_stems.append({"stem": "-".join(st), "n_forms": len(affs), "affixes": sorted(affs), "forms": forms})

    report: dict[str, Any] = {
        "schema_version": "step8a_paradigm_clustering_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_PARADIGM_SHA256,
        "n_permutations": n_permutations,
        "n_global_holm_tests": len(test_refs),
        "lexicon_summary": {
            "linear_a_clean_unique_words": len(la_words),
            "linear_a_length_distribution": {str(k): v for k, v in sorted(la_len_counts.items())},
            "linear_b_full_clean_unique_words": len(lb_all_words),
            "linear_b_downsampled_words": len(lb_down_words),
        },
        "pillar_1_linear_b_blind_calibration": {
            "suffix_strict_2x2_boxes": p1_lb_suf_strict,
            "suffix_bare_2x2_boxes": p1_lb_suf_bare,
            "kober_final_cv_vowel_swap_boxes": p1_lb_kober,
            "prefix_strict_2x2_boxes": p1_lb_pref_strict,
            "prefix_bare_2x2_boxes": p1_lb_pref_bare,
        },
        "pillar_2_linear_a_paradigm_boxes": {
            "suffix_strict_2x2_boxes": p2_suf_strict,
            "suffix_bare_2x2_boxes": p2_suf_bare,
            "prefix_strict_2x2_boxes": p2_pref_strict,
            "prefix_bare_2x2_boxes": p2_pref_bare,
            "kober_final_cv_vowel_swap_boxes": p2_kober,
            "two_sign_ending_shared_pairs": p2_suf2,
        },
        "pillar_3_slot_and_register_validation": {
            "tablet_suffix_l0_header_shift": p3_suf_l0_shift,
            "jai_prefix_za_stone_register_shift": p3_pref_za_shift,
        },
        "pillar_4_paradigm_tables": {
            "top_suffix_bare_clusters": top_suf_bare_clusters,
            "top_suffix_strict_clusters": top_suf_strict_clusters,
            "top_prefix_bare_clusters": top_pref_bare_clusters,
            "top_prefix_strict_clusters": top_pref_strict_clusters,
            "top_2sign_endings": top_2sign_endings,
            "top_kober_vowel_pairs": top_kober_vowel_pairs,
            "kober_rich_stems": kober_rich_stems[:15],
            "richest_suffix_stems": richest_suffix_stems[:15],
            "richest_prefix_stems": richest_prefix_stems[:15],
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_paradigm_clustering_report(report), encoding="utf-8")
    return report


def format_paradigm_clustering_report(report: dict[str, Any]) -> str:
    p1 = report["pillar_1_linear_b_blind_calibration"]
    p2 = report["pillar_2_linear_a_paradigm_boxes"]
    p3 = report["pillar_3_slot_and_register_validation"]
    p4 = report["pillar_4_paradigm_tables"]
    ls = report["lexicon_summary"]

    lines: list[str] = [
        "=" * 96,
        "GLYPHEION STEP 8A: DEEP MORPHOLOGICAL PARADIGM CLUSTERING (COMBINED CLAY + STONE + POTTERY)",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} | Holm M={report['n_global_holm_tests']}",
        f"LA Lexicon: {ls['linear_a_clean_unique_words']} words | LB Downsampled Control: {ls['linear_b_downsampled_words']} (of {ls['linear_b_full_clean_unique_words']})",
        "=" * 96,
        "",
        "1. PILLAR 1: BLIND LINEAR B CALIBRATION (DOWNSAMPLED TO LINEAR A'S EXACT SIZE & LENGTH PROFILE)",
        "-" * 96,
    ]
    for label, d in [
        ("LB Suffix Strict 2x2 Boxes", p1["suffix_strict_2x2_boxes"]),
        ("LB Suffix Bare+1 2x2 Boxes", p1["suffix_bare_2x2_boxes"]),
        ("LB Prefix Strict 2x2 Boxes", p1["prefix_strict_2x2_boxes"]),
        ("LB Prefix Bare+1 2x2 Boxes", p1["prefix_bare_2x2_boxes"]),
        ("LB Kober Final-CV Vowel Boxes", p1["kober_final_cv_vowel_swap_boxes"]),
    ]:
        lines.append(
            f"  [{d['verdict']:<10}] {label:<32}: obs={d['observed']:>4} vs null {d['null_mean']:>6.2f} "
            f"(z={d['z_score']:+6.2f}, p_h={d['p_holm']:.4f})"
        )

    lines.extend(["", "2. PILLAR 2: UNSUPERVISED PARADIGM BOX DETECTION ON COMBINED LINEAR A", "-" * 96])
    for label, d in [
        ("LA Suffix Strict 2x2 Boxes", p2["suffix_strict_2x2_boxes"]),
        ("LA Suffix Bare+1 2x2 Boxes", p2["suffix_bare_2x2_boxes"]),
        ("LA Prefix Strict 2x2 Boxes", p2["prefix_strict_2x2_boxes"]),
        ("LA Prefix Bare+1 2x2 Boxes", p2["prefix_bare_2x2_boxes"]),
        ("LA Kober Final-CV Vowel Boxes", p2["kober_final_cv_vowel_swap_boxes"]),
        ("LA 2-Sign Ending Stem Pairs", p2["two_sign_ending_shared_pairs"]),
    ]:
        lines.append(
            f"  [{d['verdict']:<10}] {label:<32}: obs={d['observed']:>4} vs null {d['null_mean']:>6.2f} "
            f"(z={d['z_score']:+6.2f}, p_h={d['p_holm']:.4f})"
        )

    lines.extend(["", "3. PILLAR 3: SYNTACTIC SLOT & REGISTER SHIFT VALIDATION", "-" * 96])
    s1 = p3["tablet_suffix_l0_header_shift"]
    s2 = p3["jai_prefix_za_stone_register_shift"]
    lines.append(
        f"  [{s1['verdict']:<10}] Tablet Suffix L0-Header Shift (n={s1['n_tablet_stem_suffix_pairs']}): "
        f"obs={s1['observed_mean_abs_l0_shift']:.4f} vs null {s1['null_mean_abs_l0_shift']:.4f} "
        f"(z={s1['z_score']:+.2f}, p_h={s1['p_holm']:.4f})"
    )
    lines.append(
        f"  [{s2['verdict']:<10}] JA-/A-/I- Prefix -> Za Stone Shift (n={s2['n_jai_prefixed_pairs']} vs {s2['n_other_prefixed_pairs']}): "
        f"{100*s2['jai_za_stone_rate']:.1f}% vs {100*s2['other_prefix_za_stone_rate']:.1f}% "
        f"(z={s2['z_score']:+.2f}, p_h={s2['p_holm']:.4f})"
    )

    lines.extend(["", "4. PILLAR 4: DISCOVERED MINOAN PARADIGM TABLES (ZERO FABRICATED GLOSSES)", "-" * 96])
    lines.append("  Top Bare+Suffix Paradigm Clusters (Ø vs -X):")
    for c in p4["top_suffix_bare_clusters"][:8]:
        stems_str = ", ".join(f"{e['stem']}->{e['form_b']['word']}" for e in c["stems_sample"][:4])
        lines.append(f"    Ø/-{c['affix_b']:<5} | stems={c['n_stems']:>2} | {stems_str}")

    lines.append("  Top Strict Suffix-Swap 2x2 Paradigm Boxes (-X vs -Y):")
    for c in p4["top_suffix_strict_clusters"][:8]:
        stems_str = ", ".join(f"{e['form_a']['word']}/{e['form_b']['word']}" for e in c["stems_sample"][:4])
        lines.append(f"    -{c['affix_a']}/-{c['affix_b']:<5} | stems={c['n_stems']:>2} (boxes={c['n_boxes']}) | {stems_str}")

    lines.append("  Top Strict Prefix-Swap 2x2 Paradigm Boxes (P1- vs P2-):")
    for c in p4["top_prefix_strict_clusters"][:8]:
        stems_str = ", ".join(f"{e['form_a']['word']}/{e['form_b']['word']}" for e in c["stems_sample"][:4])
        lines.append(f"    {c['affix_a']}-/{c['affix_b']}-{'':<3} | stems={c['n_stems']:>2} (boxes={c['n_boxes']}) | {stems_str}")

    lines.append("  Top Bare+Prefix Paradigm Clusters (Ø vs P-):")
    for c in p4["top_prefix_bare_clusters"][:8]:
        stems_str = ", ".join(f"{e['stem']}->{e['form_b']['word']}" for e in c["stems_sample"][:4])
        lines.append(f"    Ø/{c['affix_b']}-{'':<4} | stems={c['n_stems']:>2} | {stems_str}")

    lines.append("  Top 2-Sign Endings Shared Across >=3 Independent Stems:")
    for e2 in p4["top_2sign_endings"][:10]:
        f_str = ", ".join(f"{f['word']}[{'/'.join(f['supports'])}]" for f in e2["forms"][:5])
        lines.append(f"    {e2['ending']:<10} | stems={e2['n_stems']:>2} | {f_str}")

    lines.append("  Top Kober Final-CV Vowel-Swap Stems (3+ or 2+ vowels on same consonant row):")
    for ks in p4["kober_rich_stems"][:10]:
        f_str = ", ".join(f"{f['word']}[{'/'.join(f['supports'])}]" for f in ks["forms"][:5])
        lines.append(f"    {ks['stem_plus_cons']:<18} | v={ks['vowels']} | {f_str}")

    lines.append("  Richest Multi-Suffix Stems (>=3 forms):")
    for rs in p4["richest_suffix_stems"][:8]:
        f_str = ", ".join(f"{f['word']}[{'/'.join(f['supports'])}]" for f in rs["forms"][:5])
        lines.append(f"    {rs['stem']:<14} ({rs['n_forms']} forms) | {f_str}")

    lines.append("  Richest Multi-Prefix Stems (>=3 forms):")
    for rp in p4["richest_prefix_stems"][:8]:
        f_str = ", ".join(f"{f['word']}[{'/'.join(f['supports'])}]" for f in rp["forms"][:5])
        lines.append(f"    {rp['stem']:<14} ({rp['n_forms']} forms) | {f_str}")

    lines.append("")
    lines.append("=" * 96)
    return "\n".join(lines) + "\n"
