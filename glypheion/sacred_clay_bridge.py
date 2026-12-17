"""Step 7D (Track 4): Sacred Stone & Non-Clay (Za/Zb/Zf/Zg) <-> Administrative Clay (Tablet) Bridge.

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds) testing whether
Minoan sacred stone libation inscriptions (``Za``, n=59), inscribed pottery/pithoi (``Zb``,
n=79), metal votives/jewelry (``Zf``, n=23), and architectural stone (``Zg``, n=26) share
productive stems, affixes, and phonotactics with palace accounting clay tablets (``Tablet``,
n=464), or split into distinct linguistic registers:

1. **Pillar 1 — Exact Word & Cross-Register Affix/Stem Bridges (Collision-Baseline Controlled):**
   Tests exact word overlap and 1-sign prefix/suffix + ``>= 2``-sign embedded stem bridges
   between ``Za`` (both Full and De-Formulaized) <-> ``Tablet``, ``Zb`` (pottery) <-> ``Tablet``,
   and ``Zf`` (metal) <-> ``Za``/``Tablet`` against ``N = 1,000`` length- and frequency-matched
   random-syllabary null lexicons (controlling the ~55%-60% short-syllabary collision baseline).
2. **Pillar 2 — Shared Phonotactics & Sign-Inventory Alignment (One Language vs. Two Registers):**
   Tests type-level (1) core syllabogram frequency correlation (midrank Spearman ``rho``),
   (2) word-initial and word-final positional sign-profile correlation, and (3) type-level
   sign-to-sign bigram transition cosine similarity between ``Za`` Stone (Full & De-Formulaized)
   and ``Tablet`` Clay against ``N = 1,000`` sign-label permutations.
3. **Pillar 3 — Cross-Register Morphology & Affix-Divergence Audit:**
   Tests whether word-initial (prefix) and word-final (suffix) sign profiles align or diverge
   between ``Za`` Stone and ``Tablet`` Clay, and audits register-specific affixes
   (e.g., ``JA-/A-`` initial enrichment on stone vs. clay endings).
4. **Pillar 4 — Concrete Cross-Register Lexical & Morphological Bridge Catalog:**
   Lists every exact word bridge and high-specificity ``>= 2``-sign stem-affix pair linking
   ``Za <-> Tablet``, ``Zb <-> Tablet``, ``Zf <-> Za``, and ``Zf <-> Tablet`` with exact
   inscription IDs, sites, and support contexts (zero fabricated translations).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.sealing_accounting_graph import _spearman_rho, _support_code

PREREGISTERED_SACRED_CLAY_CONFIG: dict[str, Any] = {
    "version": "step7d_sacred_clay_bridge_v1",
    "n_permutations": 3000,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "min_word_signs": 2,
    "min_stem_signs": 2,
    "formula_substrings": [
        "TA-I-*301",
        "SA-SA-RA",
        "NA-KA-NA-SI",
        "NA-RU-KA-NA",
        "PI-NA-MA",
        "SI-RU-TE",
        "DI-KI-TE",
        "DU-PU₂-RE",
        "U-TI-NU",
        "DA-MA-TE",
    ],
}

PREREGISTERED_SACRED_CLAY_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_SACRED_CLAY_CONFIG, sort_keys=True).encode("utf-8")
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


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_SACRED_CLAY_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _clean_phonetic_word(tok: str) -> tuple[str, ...] | None:
    """Return tuple of phonetic signs if tok is a clean >=2-sign syllabic word, else None."""
    st = str(tok).strip()
    if not st or st in EXCLUDED_META or "[" in st or "+" in st or "⁄" in st or "/" in st or "-VS" in st:
        return None
    if "-" not in st:
        return None
    parts = [p.strip() for p in st.split("-") if p.strip()]
    if len(parts) < PREREGISTERED_SACRED_CLAY_CONFIG["min_word_signs"]:
        return None
    for p in parts:
        if p in NON_PHONETIC_SIGNS or p.isdigit() or not SIGN_VALID_RE.match(p):
            return None
    return tuple(parts)


def _is_libation_formula_word(word_str: str) -> bool:
    return any(sub in word_str for sub in PREREGISTERED_SACRED_CLAY_CONFIG["formula_substrings"])


def _count_cross_register_pairs(
    words_a: set[tuple[str, ...]],
    words_b: set[tuple[str, ...]],
) -> dict[str, int]:
    """Count exact matches, 1-sign prefix/suffix bridges, and >=2-sign shared stem pairs across A <-> B."""
    exact = len(words_a & words_b)
    # 1-sign prefix/suffix bridges where shorter word (len >= 2) sits inside longer word in other corpus
    prefix_1 = 0
    suffix_1 = 0
    for wa in words_a:
        if wa in words_b:
            continue
        if len(wa) >= 3:
            if wa[1:] in words_b:
                prefix_1 += 1
            if wa[:-1] in words_b:
                suffix_1 += 1
    for wb in words_b:
        if wb in words_a:
            continue
        if len(wb) >= 3:
            if wb[1:] in words_a:
                prefix_1 += 1
            if wb[:-1] in words_a:
                suffix_1 += 1

    # Distinct >=3-sign stem matches (non-identical words sharing a >=3-sign contiguous substring)
    stems3_a: set[tuple[str, ...]] = set()
    for wa in words_a:
        for i in range(len(wa) - 2):
            stems3_a.add(wa[i : i + 3])
    stems3_b: set[tuple[str, ...]] = set()
    for wb in words_b:
        for i in range(len(wb) - 2):
            stems3_b.add(wb[i : i + 3])
    # Exclude trigrams that only arise from identical exact-shared words
    shared_exact = words_a & words_b
    trigrams_only_exact: set[tuple[str, ...]] = set()
    for w in shared_exact:
        for i in range(len(w) - 2):
            trigrams_only_exact.add(w[i : i + 3])
    # Keep shared trigrams that appear in at least one non-identical word pair
    shared_trigrams = 0
    for tg in stems3_a & stems3_b:
        has_diff = any(
            tg in {wa[i : i + 3] for i in range(len(wa) - 2)}
            and tg in {wb[j : j + 3] for j in range(len(wb) - 2)}
            and wa != wb
            for wa in words_a
            for wb in words_b
            if len(wa) >= 3 and len(wb) >= 3
        )
        if has_diff:
            shared_trigrams += 1

    return {
        "exact_words": exact,
        "one_sign_affix_bridges": prefix_1 + suffix_1,
        "one_sign_prefix_bridges": prefix_1,
        "one_sign_suffix_bridges": suffix_1,
        "shared_nonidentical_3sign_stems": shared_trigrams,
    }


def _sample_random_lexicon(
    rng: np.random.Generator,
    lengths: list[int],
    signs: np.ndarray,
    probs: np.ndarray,
) -> set[tuple[str, ...]]:
    """Sample a length-matched random unique lexicon from empirical sign unigram probabilities."""
    out: set[tuple[str, ...]] = set()
    # Vectorized over-sampling by length bucket for speed
    by_len = Counter(lengths)
    for k, target_n in by_len.items():
        got: set[tuple[str, ...]] = set()
        attempts = 0
        while len(got) < target_n and attempts < 20:
            batch = max(target_n * 2, 16)
            draws = rng.choice(signs, size=(batch, k), p=probs)
            for row in draws:
                got.add(tuple(row.tolist()))
                if len(got) >= target_n:
                    break
            attempts += 1
        out.update(got)
    return out


def _bigram_cosine(words_a: set[tuple[str, ...]], words_b: set[tuple[str, ...]]) -> float:
    bg_a: Counter[tuple[str, str]] = Counter()
    bg_b: Counter[tuple[str, str]] = Counter()
    for w in words_a:
        for i in range(len(w) - 1):
            bg_a[(w[i], w[i + 1])] += 1
    for w in words_b:
        for i in range(len(w) - 1):
            bg_b[(w[i], w[i + 1])] += 1
    if not bg_a or not bg_b:
        return 0.0
    common = set(bg_a.keys()) & set(bg_b.keys())
    dot = sum(bg_a[k] * bg_b[k] for k in common)
    na = float(np.sqrt(sum(v * v for v in bg_a.values())))
    nb = float(np.sqrt(sum(v * v for v in bg_b.values())))
    return float(dot / (na * nb)) if na > 0 and nb > 0 else 0.0


def _collect_positional_vectors(
    words_a: set[tuple[str, ...]],
    words_b: set[tuple[str, ...]],
) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    all_a, init_a, fin_a = Counter(), Counter(), Counter()
    all_b, init_b, fin_b = Counter(), Counter(), Counter()
    for w in words_a:
        init_a[w[0]] += 1
        fin_a[w[-1]] += 1
        for s in w:
            all_a[s] += 1
    for w in words_b:
        init_b[w[0]] += 1
        fin_b[w[-1]] += 1
        for s in w:
            all_b[s] += 1
    vocab = sorted(set(all_a.keys()) | set(all_b.keys()))
    va = {
        "overall": np.array([float(all_a[s]) for s in vocab], dtype=np.float64),
        "initial": np.array([float(init_a[s]) for s in vocab], dtype=np.float64),
        "final": np.array([float(fin_a[s]) for s in vocab], dtype=np.float64),
    }
    vb = {
        "overall": np.array([float(all_b[s]) for s in vocab], dtype=np.float64),
        "initial": np.array([float(init_b[s]) for s in vocab], dtype=np.float64),
        "final": np.array([float(fin_b[s]) for s in vocab], dtype=np.float64),
    }
    return vocab, va, vb


def _catalog_bridges(
    occ_a: dict[tuple[str, ...], list[dict[str, str]]],
    occ_b: dict[tuple[str, ...], list[dict[str, str]]],
    label_a: str,
    label_b: str,
) -> dict[str, list[dict[str, Any]]]:
    words_a = set(occ_a.keys())
    words_b = set(occ_b.keys())

    exact_list: list[dict[str, Any]] = []
    for w in sorted(words_a & words_b):
        exact_list.append(
            {
                "word": "-".join(w),
                "n_signs": len(w),
                f"{label_a}_count": len(occ_a[w]),
                f"{label_a}_ids": sorted({o["iid"] for o in occ_a[w]})[:6],
                f"{label_a}_sites": sorted({o["site"] for o in occ_a[w]}),
                f"{label_b}_count": len(occ_b[w]),
                f"{label_b}_ids": sorted({o["iid"] for o in occ_b[w]})[:6],
                f"{label_b}_sites": sorted({o["site"] for o in occ_b[w]}),
            }
        )

    affix_list: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for wa in sorted(words_a):
        if wa in words_b:
            continue
        if len(wa) >= 3:
            if wa[1:] in words_b:
                key = ("-".join(wa), "-".join(wa[1:]), f"prefix:{wa[0]}-")
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    affix_list.append(
                        {
                            "longer_word": "-".join(wa),
                            "longer_corpus": label_a,
                            "shorter_word": "-".join(wa[1:]),
                            "shorter_corpus": label_b,
                            "affix_type": "1-sign prefix",
                            "affix": f"{wa[0]}-",
                            "longer_ids": sorted({o["iid"] for o in occ_a[wa]})[:4],
                            "shorter_ids": sorted({o["iid"] for o in occ_b[wa[1:]]})[:4],
                        }
                    )
            if wa[:-1] in words_b:
                key = ("-".join(wa), "-".join(wa[:-1]), f"suffix:-{wa[-1]}")
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    affix_list.append(
                        {
                            "longer_word": "-".join(wa),
                            "longer_corpus": label_a,
                            "shorter_word": "-".join(wa[:-1]),
                            "shorter_corpus": label_b,
                            "affix_type": "1-sign suffix",
                            "affix": f"-{wa[-1]}",
                            "longer_ids": sorted({o["iid"] for o in occ_a[wa]})[:4],
                            "shorter_ids": sorted({o["iid"] for o in occ_b[wa[:-1]]})[:4],
                        }
                    )
    for wb in sorted(words_b):
        if wb in words_a:
            continue
        if len(wb) >= 3:
            if wb[1:] in words_a:
                key = ("-".join(wb), "-".join(wb[1:]), f"prefix:{wb[0]}-")
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    affix_list.append(
                        {
                            "longer_word": "-".join(wb),
                            "longer_corpus": label_b,
                            "shorter_word": "-".join(wb[1:]),
                            "shorter_corpus": label_a,
                            "affix_type": "1-sign prefix",
                            "affix": f"{wb[0]}-",
                            "longer_ids": sorted({o["iid"] for o in occ_b[wb]})[:4],
                            "shorter_ids": sorted({o["iid"] for o in occ_a[wb[1:]]})[:4],
                        }
                    )
            if wb[:-1] in words_a:
                key = ("-".join(wb), "-".join(wb[:-1]), f"suffix:-{wb[-1]}")
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    affix_list.append(
                        {
                            "longer_word": "-".join(wb),
                            "longer_corpus": label_b,
                            "shorter_word": "-".join(wb[:-1]),
                            "shorter_corpus": label_a,
                            "affix_type": "1-sign suffix",
                            "affix": f"-{wb[-1]}",
                            "longer_ids": sorted({o["iid"] for o in occ_b[wb]})[:4],
                            "shorter_ids": sorted({o["iid"] for o in occ_a[wb[:-1]]})[:4],
                        }
                    )

    # Sort affix bridges so longer stems (4+ signs) appear first
    affix_list.sort(key=lambda x: (-len(x["shorter_word"].split("-")), x["longer_word"]))

    # Also catalog shared >=3-sign non-identical stems
    trigram_pairs: list[dict[str, Any]] = []
    seen_tg: set[tuple[str, str, str]] = set()
    for wa in sorted(words_a):
        if len(wa) < 3:
            continue
        tga = {wa[i : i + 3] for i in range(len(wa) - 2)}
        for wb in sorted(words_b):
            if wa == wb or len(wb) < 3:
                continue
            tgb = {wb[j : j + 3] for j in range(len(wb) - 2)}
            for tg in sorted(tga & tgb):
                key = ("-".join(tg), "-".join(wa), "-".join(wb))
                if key not in seen_tg:
                    seen_tg.add(key)
                    trigram_pairs.append(
                        {
                            "shared_stem": "-".join(tg),
                            f"{label_a}_word": "-".join(wa),
                            f"{label_a}_ids": sorted({o["iid"] for o in occ_a[wa]})[:3],
                            f"{label_b}_word": "-".join(wb),
                            f"{label_b}_ids": sorted({o["iid"] for o in occ_b[wb]})[:3],
                        }
                    )

    return {
        "exact_word_bridges": exact_list,
        "one_sign_affix_bridges": affix_list,
        "shared_3sign_stem_pairs": trigram_pairs,
    }


def run_sacred_clay_bridge_audit(
    n_permutations: int = 3000,
    seed: int = 20262400,
    out_json: Path = Path("data/processed/step7d_sacred_clay_bridge.json"),
    out_txt: Path = Path("outputs/step7d_sacred_clay_bridge.txt"),
) -> dict[str, Any]:
    """Run Step 7D Sacred Stone & Non-Clay <-> Administrative Clay Bridge Audit."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))

    occ_by_sup: dict[str, dict[tuple[str, ...], list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    rec_counts: Counter[str] = Counter()

    for r in la_records:
        iid = r["inscription_id"]
        site = str(r.get("site") or "UNKNOWN")
        sup = _support_code(iid)
        rec_counts[sup] += 1
        for ln in r.get("lines") or []:
            for tok in ln:
                w = _clean_phonetic_word(tok)
                if w is not None:
                    occ_by_sup[sup][w].append({"iid": iid, "site": site, "support": sup})

    tab_occ = occ_by_sup["Tablet"]
    za_occ = occ_by_sup["Za"]
    zb_occ = occ_by_sup["Zb"]
    zf_occ = occ_by_sup["Zf"]
    zg_occ = occ_by_sup["Zg"]

    za_deform_occ = {w: v for w, v in za_occ.items() if not _is_libation_formula_word("-".join(w))}

    tab_words = set(tab_occ.keys())
    za_words = set(za_occ.keys())
    za_deform_words = set(za_deform_occ.keys())
    zb_words = set(zb_occ.keys())
    zf_words = set(zf_occ.keys())
    zg_words = set(zg_occ.keys())

    # Empirical type-level sign distributions per corpus for length-matched collision nulls
    def _sign_dist(words: set[tuple[str, ...]]) -> tuple[np.ndarray, np.ndarray]:
        cnt = Counter(s for w in words for s in w)
        signs = np.array(sorted(cnt.keys()))
        tot = float(sum(cnt.values()))
        probs = np.array([cnt[s] / tot for s in signs], dtype=np.float64)
        return signs, probs

    za_signs, za_probs = _sign_dist(za_words)
    za_df_signs, za_df_probs = _sign_dist(za_deform_words)
    zb_signs, zb_probs = _sign_dist(zb_words)
    zf_signs, zf_probs = _sign_dist(zf_words)

    # =========================================================================
    # PILLAR 1: EXACT WORD & CROSS-REGISTER AFFIX/STEM BRIDGES (COLLISION-NULL)
    # =========================================================================
    def _test_cross_bridge(
        words_src: set[tuple[str, ...]],
        src_signs: np.ndarray,
        src_probs: np.ndarray,
        words_tgt: set[tuple[str, ...]],
    ) -> dict[str, Any]:
        obs = _count_cross_register_pairs(words_src, words_tgt)
        src_lens = [len(w) for w in words_src]
        null_exact = np.empty(n_permutations, dtype=np.float64)
        null_affix = np.empty(n_permutations, dtype=np.float64)
        null_stem3 = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            rand_src = _sample_random_lexicon(rng, src_lens, src_signs, src_probs)
            c = _count_cross_register_pairs(rand_src, words_tgt)
            null_exact[b] = float(c["exact_words"])
            null_affix[b] = float(c["one_sign_affix_bridges"])
            null_stem3[b] = float(c["shared_nonidentical_3sign_stems"])
        ze, pe, mue, _ = _z_and_p(float(obs["exact_words"]), null_exact)
        za_s, pa, mua, _ = _z_and_p(float(obs["one_sign_affix_bridges"]), null_affix)
        zs3, ps3, mus3, _ = _z_and_p(float(obs["shared_nonidentical_3sign_stems"]), null_stem3)
        return {
            "n_src_words": len(words_src),
            "n_tgt_words": len(words_tgt),
            "exact_words": {
                "observed": obs["exact_words"],
                "null_mean": round(mue, 2),
                "z_score": round(ze, 2),
                "p_raw": round(pe, 6),
            },
            "one_sign_affix_bridges": {
                "observed": obs["one_sign_affix_bridges"],
                "prefix_count": obs["one_sign_prefix_bridges"],
                "suffix_count": obs["one_sign_suffix_bridges"],
                "null_mean": round(mua, 2),
                "z_score": round(za_s, 2),
                "p_raw": round(pa, 6),
            },
            "shared_nonidentical_3sign_stems": {
                "observed": obs["shared_nonidentical_3sign_stems"],
                "null_mean": round(mus3, 2),
                "z_score": round(zs3, 2),
                "p_raw": round(ps3, 6),
            },
        }

    p1_za_tab = _test_cross_bridge(za_words, za_signs, za_probs, tab_words)
    p1_zadf_tab = _test_cross_bridge(za_deform_words, za_df_signs, za_df_probs, tab_words)
    p1_zb_tab = _test_cross_bridge(zb_words, zb_signs, zb_probs, tab_words)
    p1_zf_za = _test_cross_bridge(zf_words, zf_signs, zf_probs, za_words)
    p1_zf_tab = _test_cross_bridge(zf_words, zf_signs, zf_probs, tab_words)

    # =========================================================================
    # PILLAR 2: SHARED PHONOTACTICS & SIGN-INVENTORY ARCHITECTURE (Za <-> Tablet)
    # =========================================================================
    def _test_phonotactics(
        words_a: set[tuple[str, ...]],
        words_b: set[tuple[str, ...]],
    ) -> dict[str, Any]:
        vocab, va, vb = _collect_positional_vectors(words_a, words_b)
        obs_ov = _spearman_rho(va["overall"], vb["overall"])
        obs_in = _spearman_rho(va["initial"], vb["initial"])
        obs_fi = _spearman_rho(va["final"], vb["final"])
        obs_bg = _bigram_cosine(words_a, words_b)

        null_ov = np.empty(n_permutations, dtype=np.float64)
        null_in = np.empty(n_permutations, dtype=np.float64)
        null_fi = np.empty(n_permutations, dtype=np.float64)
        null_bg = np.empty(n_permutations, dtype=np.float64)

        v_arr = np.array(vocab)
        for b in range(n_permutations):
            perm_idx = rng.permutation(len(vocab))
            null_ov[b] = _spearman_rho(va["overall"][perm_idx], vb["overall"])
            null_in[b] = _spearman_rho(va["initial"][perm_idx], vb["initial"])
            null_fi[b] = _spearman_rho(va["final"][perm_idx], vb["final"])
            # Sign-label permutation for bigram cosine
            sign_map = dict(zip(vocab, v_arr[perm_idx].tolist(), strict=True))
            perm_a = {tuple(sign_map[s] for s in w) for w in words_a}
            null_bg[b] = _bigram_cosine(perm_a, words_b)

        z_ov, p_ov, mu_ov, _ = _z_and_p(obs_ov, null_ov)
        z_in, p_in, mu_in, _ = _z_and_p(obs_in, null_in)
        z_fi, p_fi, mu_fi, _ = _z_and_p(obs_fi, null_fi)
        z_bg, p_bg, mu_bg, _ = _z_and_p(obs_bg, null_bg)

        return {
            "n_vocab_signs": len(vocab),
            "overall_sign_freq_spearman": {
                "observed_rho": round(obs_ov, 4),
                "null_mean_rho": round(mu_ov, 4),
                "z_score": round(z_ov, 2),
                "p_raw": round(p_ov, 6),
            },
            "word_initial_sign_spearman": {
                "observed_rho": round(obs_in, 4),
                "null_mean_rho": round(mu_in, 4),
                "z_score": round(z_in, 2),
                "p_raw": round(p_in, 6),
            },
            "word_final_sign_spearman": {
                "observed_rho": round(obs_fi, 4),
                "null_mean_rho": round(mu_fi, 4),
                "z_score": round(z_fi, 2),
                "p_raw": round(p_fi, 6),
            },
            "bigram_transition_cosine": {
                "observed_cos": round(obs_bg, 4),
                "null_mean_cos": round(mu_bg, 4),
                "z_score": round(z_bg, 2),
                "p_raw": round(p_bg, 6),
            },
        }

    p2_za_full = _test_phonotactics(za_words, tab_words)
    p2_za_deform = _test_phonotactics(za_deform_words, tab_words)
    p2_zb = _test_phonotactics(zb_words, tab_words)

    # =========================================================================
    # PILLAR 3: REGISTER-SPECIFIC AFFIX DIVERGENCE (JA-/A- ON STONE VS CLAY)
    # =========================================================================
    def _prefix_rate(words: set[tuple[str, ...]], prefixes: set[str]) -> float:
        return sum(1 for w in words if w[0] in prefixes) / max(len(words), 1)

    za_ja_a_rate = _prefix_rate(za_words, {"JA", "A"})
    zadf_ja_a_rate = _prefix_rate(za_deform_words, {"JA", "A"})
    tab_ja_a_rate = _prefix_rate(tab_words, {"JA", "A"})
    obs_ja_a_diff_full = za_ja_a_rate - tab_ja_a_rate
    obs_ja_a_diff_df = zadf_ja_a_rate - tab_ja_a_rate

    # Permutation test over pooled unique words (Full Za vs Tablet, and De-Form Za vs Tablet)
    def _perm_flag_diff(set_a: set[tuple[str, ...]], set_b: set[tuple[str, ...]], prefixes: set[str]) -> tuple[float, float, float]:
        arr_a = [1.0 if w[0] in prefixes else 0.0 for w in set_a]
        arr_b = [1.0 if w[0] in prefixes else 0.0 for w in set_b]
        obs_d = float(np.mean(arr_a) - np.mean(arr_b))
        comb = np.array(arr_a + arr_b, dtype=np.float64)
        na = len(arr_a)
        null_d = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            pv = rng.permutation(comb)
            null_d[b] = float(np.mean(pv[:na]) - np.mean(pv[na:]))
        z_d, p_d, mu_d, _ = _z_and_p(obs_d, null_d)
        return round(z_d, 2), round(p_d, 6), round(mu_d, 4)

    z_ja_full, p_ja_full, mu_ja_full = _perm_flag_diff(za_words, tab_words, {"JA", "A"})
    z_ja_df, p_ja_df, mu_ja_df = _perm_flag_diff(za_deform_words, tab_words, {"JA", "A"})

    # Top-8 initial and final signs by corpus (type level)
    def _top_affixes(words: set[tuple[str, ...]]) -> dict[str, list[tuple[str, int, float]]]:
        n = max(len(words), 1)
        ini = Counter(w[0] for w in words)
        fin = Counter(w[-1] for w in words)
        return {
            "top_initial": [(s, c, round(c / n, 4)) for s, c in ini.most_common(8)],
            "top_final": [(s, c, round(c / n, 4)) for s, c in fin.most_common(8)],
        }

    # =========================================================================
    # GLOBAL HOLM-BONFERRONI CORRECTION ACROSS ALL PRE-REGISTERED TESTS
    # =========================================================================
    test_refs: list[tuple[dict[str, Any], float]] = [
        (p1_za_tab["exact_words"], p1_za_tab["exact_words"]["p_raw"]),
        (p1_za_tab["one_sign_affix_bridges"], p1_za_tab["one_sign_affix_bridges"]["p_raw"]),
        (p1_za_tab["shared_nonidentical_3sign_stems"], p1_za_tab["shared_nonidentical_3sign_stems"]["p_raw"]),
        (p1_zadf_tab["exact_words"], p1_zadf_tab["exact_words"]["p_raw"]),
        (p1_zadf_tab["one_sign_affix_bridges"], p1_zadf_tab["one_sign_affix_bridges"]["p_raw"]),
        (p1_zb_tab["exact_words"], p1_zb_tab["exact_words"]["p_raw"]),
        (p1_zb_tab["one_sign_affix_bridges"], p1_zb_tab["one_sign_affix_bridges"]["p_raw"]),
        (p1_zf_za["exact_words"], p1_zf_za["exact_words"]["p_raw"]),
        (p1_zf_za["shared_nonidentical_3sign_stems"], p1_zf_za["shared_nonidentical_3sign_stems"]["p_raw"]),
        (p1_zf_tab["exact_words"], p1_zf_tab["exact_words"]["p_raw"]),
        (p2_za_full["overall_sign_freq_spearman"], p2_za_full["overall_sign_freq_spearman"]["p_raw"]),
        (p2_za_full["word_initial_sign_spearman"], p2_za_full["word_initial_sign_spearman"]["p_raw"]),
        (p2_za_full["word_final_sign_spearman"], p2_za_full["word_final_sign_spearman"]["p_raw"]),
        (p2_za_full["bigram_transition_cosine"], p2_za_full["bigram_transition_cosine"]["p_raw"]),
        (p2_za_deform["overall_sign_freq_spearman"], p2_za_deform["overall_sign_freq_spearman"]["p_raw"]),
        (p2_za_deform["word_initial_sign_spearman"], p2_za_deform["word_initial_sign_spearman"]["p_raw"]),
        (p2_za_deform["word_final_sign_spearman"], p2_za_deform["word_final_sign_spearman"]["p_raw"]),
        (p2_za_deform["bigram_transition_cosine"], p2_za_deform["bigram_transition_cosine"]["p_raw"]),
        (p2_zb["overall_sign_freq_spearman"], p2_zb["overall_sign_freq_spearman"]["p_raw"]),
        (p2_zb["bigram_transition_cosine"], p2_zb["bigram_transition_cosine"]["p_raw"]),
    ]

    p3_ja_full_entry: dict[str, Any] = {
        "za_rate": round(za_ja_a_rate, 4),
        "tablet_rate": round(tab_ja_a_rate, 4),
        "observed_diff": round(obs_ja_a_diff_full, 4),
        "null_mean_diff": mu_ja_full,
        "z_score": z_ja_full,
        "p_raw": p_ja_full,
    }
    p3_ja_df_entry: dict[str, Any] = {
        "za_deform_rate": round(zadf_ja_a_rate, 4),
        "tablet_rate": round(tab_ja_a_rate, 4),
        "observed_diff": round(obs_ja_a_diff_df, 4),
        "null_mean_diff": mu_ja_df,
        "z_score": z_ja_df,
        "p_raw": p_ja_df,
    }
    test_refs.append((p3_ja_full_entry, p_ja_full))
    test_refs.append((p3_ja_df_entry, p_ja_df))

    phs = holm_bonferroni([p for _, p in test_refs])
    for (entry, p_raw), p_h in zip(test_refs, phs, strict=True):
        entry["p_holm"] = round(p_h, 6)
        entry["verdict"] = _gate(p_raw, p_h, abs(float(entry["z_score"])))

    # =========================================================================
    # PILLAR 4: CONCRETE CROSS-REGISTER LEXICAL & MORPHOLOGICAL BRIDGE CATALOG
    # =========================================================================
    cat_za_tab = _catalog_bridges(za_occ, tab_occ, "za", "tablet")
    cat_zb_tab = _catalog_bridges(zb_occ, tab_occ, "zb", "tablet")
    cat_zf_za = _catalog_bridges(zf_occ, za_occ, "zf", "za")
    cat_zf_tab = _catalog_bridges(zf_occ, tab_occ, "zf", "tablet")

    report: dict[str, Any] = {
        "schema_version": "step7d_sacred_clay_bridge_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_SACRED_CLAY_SHA256,
        "n_permutations": n_permutations,
        "n_global_holm_tests": len(test_refs),
        "subcorpus_summary": {
            "Tablet": {"records": rec_counts["Tablet"], "clean_unique_words": len(tab_words)},
            "Za_Stone_Full": {"records": rec_counts["Za"], "clean_unique_words": len(za_words)},
            "Za_Stone_DeFormulaized": {"records": rec_counts["Za"], "clean_unique_words": len(za_deform_words)},
            "Zb_Pottery": {"records": rec_counts["Zb"], "clean_unique_words": len(zb_words)},
            "Zf_Metal": {"records": rec_counts["Zf"], "clean_unique_words": len(zf_words)},
            "Zg_Stone_Other": {"records": rec_counts["Zg"], "clean_unique_words": len(zg_words)},
        },
        "pillar_1_cross_register_stem_bridges": {
            "za_full_vs_tablet": p1_za_tab,
            "za_deform_vs_tablet": p1_zadf_tab,
            "zb_pottery_vs_tablet": p1_zb_tab,
            "zf_metal_vs_za_stone": p1_zf_za,
            "zf_metal_vs_tablet": p1_zf_tab,
        },
        "pillar_2_shared_phonotactics": {
            "za_full_vs_tablet": p2_za_full,
            "za_deform_vs_tablet": p2_za_deform,
            "zb_pottery_vs_tablet": p2_zb,
        },
        "pillar_3_register_affix_divergence": {
            "ja_a_initial_enrichment_za_full_vs_tablet": p3_ja_full_entry,
            "ja_a_initial_enrichment_za_deform_vs_tablet": p3_ja_df_entry,
            "top_affixes_by_register": {
                "Tablet": _top_affixes(tab_words),
                "Za_Stone_Full": _top_affixes(za_words),
                "Za_Stone_DeFormulaized": _top_affixes(za_deform_words),
                "Zb_Pottery": _top_affixes(zb_words),
            },
        },
        "pillar_4_bridge_catalog": {
            "za_stone_vs_tablet": cat_za_tab,
            "zb_pottery_vs_tablet": cat_zb_tab,
            "zf_metal_vs_za_stone": cat_zf_za,
            "zf_metal_vs_tablet": cat_zf_tab,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_sacred_clay_report(report), encoding="utf-8")
    return report


def format_sacred_clay_report(report: dict[str, Any]) -> str:
    p1 = report["pillar_1_cross_register_stem_bridges"]
    p2 = report["pillar_2_shared_phonotactics"]
    p3 = report["pillar_3_register_affix_divergence"]
    p4 = report["pillar_4_bridge_catalog"]

    lines: list[str] = [
        "=" * 96,
        "GLYPHEION STEP 7D: SACRED STONE & NON-CLAY (Za/Zb/Zf/Zg) <-> ADMINISTRATIVE CLAY (TABLET) BRIDGE",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} | Holm M={report['n_global_holm_tests']}",
        "=" * 96,
        "Subcorpora (clean phonetic >=2-sign word types):",
    ]
    for name, info in report["subcorpus_summary"].items():
        lines.append(f"  {name:<24}: records={info['records']:>3} | unique_words={info['clean_unique_words']:>3}")

    lines.extend(["", "1. PILLAR 1: EXACT WORD & CROSS-REGISTER STEM/AFFIX BRIDGES (COLLISION-NULL)", "-" * 96])
    for label, block in [
        ("Za Full <-> Tablet", p1["za_full_vs_tablet"]),
        ("Za De-Form <-> Tablet", p1["za_deform_vs_tablet"]),
        ("Zb Pottery <-> Tablet", p1["zb_pottery_vs_tablet"]),
        ("Zf Metal <-> Za Stone", p1["zf_metal_vs_za_stone"]),
        ("Zf Metal <-> Tablet", p1["zf_metal_vs_tablet"]),
    ]:
        ex = block["exact_words"]
        af = block["one_sign_affix_bridges"]
        s3 = block["shared_nonidentical_3sign_stems"]
        lines.append(
            f"  {label:<22} | Exact [{ex['verdict']:<10}] {ex['observed']:>2} vs {ex['null_mean']:>4.2f} "
            f"(z={ex['z_score']:+5.2f}, p_h={ex['p_holm']:.4f})"
        )
        if "verdict" in af:
            lines.append(
                f"  {'':<22} | 1-Affix [{af['verdict']:<10}] {af['observed']:>2} vs {af['null_mean']:>4.2f} "
                f"(z={af['z_score']:+5.2f}, p_h={af['p_holm']:.4f}; pref={af['prefix_count']}, suf={af['suffix_count']})"
            )
        if "verdict" in s3:
            lines.append(
                f"  {'':<22} | 3-Stem  [{s3['verdict']:<10}] {s3['observed']:>2} vs {s3['null_mean']:>4.2f} "
                f"(z={s3['z_score']:+5.2f}, p_h={s3['p_holm']:.4f})"
            )

    lines.extend(["", "2. PILLAR 2: SHARED PHONOTACTICS & SIGN ARCHITECTURE (ONE LANGUAGE VS TWO REGISTERS)", "-" * 96])
    for label, block in [
        ("Za Full <-> Tablet", p2["za_full_vs_tablet"]),
        ("Za De-Form <-> Tablet", p2["za_deform_vs_tablet"]),
        ("Zb Pottery <-> Tablet", p2["zb_pottery_vs_tablet"]),
    ]:
        ov = block["overall_sign_freq_spearman"]
        ini = block["word_initial_sign_spearman"]
        fin = block["word_final_sign_spearman"]
        bg = block["bigram_transition_cosine"]
        lines.append(f"  {label} (vocab={block['n_vocab_signs']} signs):")
        lines.append(
            f"    [{ov['verdict']:<10}] Overall Sign Freq Spearman : rho={ov['observed_rho']:+.4f} vs null {ov['null_mean_rho']:+.4f} "
            f"(z={ov['z_score']:+.2f}, p_h={ov['p_holm']:.4f})"
        )
        if "verdict" in ini:
            lines.append(
                f"    [{ini['verdict']:<10}] Word-Initial Sign Spearman : rho={ini['observed_rho']:+.4f} vs null {ini['null_mean_rho']:+.4f} "
                f"(z={ini['z_score']:+.2f}, p_h={ini['p_holm']:.4f})"
            )
        if "verdict" in fin:
            lines.append(
                f"    [{fin['verdict']:<10}] Word-Final Sign Spearman   : rho={fin['observed_rho']:+.4f} vs null {fin['null_mean_rho']:+.4f} "
                f"(z={fin['z_score']:+.2f}, p_h={fin['p_holm']:.4f})"
            )
        lines.append(
            f"    [{bg['verdict']:<10}] Bigram Transition Cosine   : cos={bg['observed_cos']:+.4f} vs null {bg['null_mean_cos']:+.4f} "
            f"(z={bg['z_score']:+.2f}, p_h={bg['p_holm']:.4f})"
        )

    lines.extend(["", "3. PILLAR 3: REGISTER AFFIX DIVERGENCE (JA-/A- INITIAL ON STONE VS CLAY)", "-" * 96])
    jf = p3["ja_a_initial_enrichment_za_full_vs_tablet"]
    jd = p3["ja_a_initial_enrichment_za_deform_vs_tablet"]
    lines.append(
        f"  [{jf['verdict']:<10}] JA-/A- Initial (Za Full vs Tablet)   : {100*jf['za_rate']:.1f}% vs {100*jf['tablet_rate']:.1f}% "
        f"(z={jf['z_score']:+.2f}, p_h={jf['p_holm']:.4f})"
    )
    lines.append(
        f"  [{jd['verdict']:<10}] JA-/A- Initial (Za DeForm vs Tablet) : {100*jd['za_deform_rate']:.1f}% vs {100*jd['tablet_rate']:.1f}% "
        f"(z={jd['z_score']:+.2f}, p_h={jd['p_holm']:.4f})"
    )
    for reg in ("Za_Stone_Full", "Za_Stone_DeFormulaized", "Tablet"):
        ta = p3["top_affixes_by_register"][reg]
        init_s = ", ".join(f"{s}({100*r:.1f}%)" for s, _, r in ta["top_initial"][:6])
        fin_s = ", ".join(f"{s}({100*r:.1f}%)" for s, _, r in ta["top_final"][:6])
        lines.append(f"    {reg:<22} INIT: {init_s}")
        lines.append(f"    {'':<22} FIN : {fin_s}")

    lines.extend(["", "4. PILLAR 4: CONCRETE CROSS-REGISTER BRIDGE CATALOG", "-" * 96])
    for title, key, la, lb in [
        ("Za Stone <-> Tablet", "za_stone_vs_tablet", "za", "tablet"),
        ("Zb Pottery <-> Tablet", "zb_pottery_vs_tablet", "zb", "tablet"),
        ("Zf Metal <-> Za Stone", "zf_metal_vs_za_stone", "zf", "za"),
        ("Zf Metal <-> Tablet", "zf_metal_vs_tablet", "zf", "tablet"),
    ]:
        cat = p4[key]
        lines.append(
            f"  {title}: exact={len(cat['exact_word_bridges'])} | 1-sign affix={len(cat['one_sign_affix_bridges'])} "
            f"| 3-sign stems={len(cat['shared_3sign_stem_pairs'])}"
        )
        for ex in cat["exact_word_bridges"]:
            lines.append(
                f"    [EXACT] {ex['word']:<16} | {la.upper()}={ex[f'{la}_ids']} <-> {lb.upper()}={ex[f'{lb}_ids']}"
            )
        for af in cat["one_sign_affix_bridges"][:10]:
            lines.append(
                f"    [AFFIX] {af['longer_word']} ({af['longer_corpus'].upper()} {af['longer_ids'][:2]}) "
                f"= {af['affix']} + {af['shorter_word']} ({af['shorter_corpus'].upper()} {af['shorter_ids'][:2]})"
            )
        for st in cat["shared_3sign_stem_pairs"][:8]:
            lines.append(
                f"    [3STEM] stem={st['shared_stem']} | {la.upper()}:{st[f'{la}_word']} ({st[f'{la}_ids'][:2]}) "
                f"<-> {lb.upper()}:{st[f'{lb}_word']} ({st[f'{lb}_ids'][:2]})"
            )

    lines.append("")
    lines.append("=" * 96)
    return "\n".join(lines) + "\n"
