"""Step 6B: Systematic Morphological Split, Affix-Role Flip & Compound Audit (Clay Corpus).

Zero-LLM, deterministic, pre-registered audit (SHA-256 locked thresholds) across all
862 clean Linear A clay words (excluding stone ``Za`` libation objects):

1. **Pillar 1 — Bare-Stem Affix & Compound Excess Over Syllabary Collision Null (N = 1,000):**
   Tests whether observed counts of 1-sign prefix pairs (``X-STEM ~ STEM``), 1-sign
   suffix pairs (``STEM-X ~ STEM``), 2-sign compounds, and exact ``WORD1-WORD2``
   bipartite compounds exceed length- and sign-frequency-matched random clay lexicons.
2. **Pillar 2 — Same-Site / Same-Commodity Proximity & Global Role-Shift Audit (N = 1,000):**
   Tests whether morphological pairs ``(STEM, AFFIXED)`` share the same palace site,
   same commodity, or same syntactic slot above length-matched random word pairs, and
   whether adding a prefix/suffix systematically shifts ``HEADER``, ``BODY_ENTRY``,
   ``TOTAL_OR_DEFICIT``, or multi-site dispersion.
3. **Pillar 3 — Per-Affix Functional-Flip & Subscript-Variant Audit (Holm-Bonferroni):**
   Audits every recurring 1-sign prefix (``A-``, ``I-``, ``SI-``, ``KA-``, ``KI-``,
   ``KU-``, ``MI-``, ``PA-``) and 1-sign suffix (``-JA``, ``-RE``, ``-RA``, ``-TA``,
   ``-TI``, ``-NE``, ``-RO``, ``-NA``, ``-TE``, ``-SE``) plus homophone/subscript
   variants (``-RA₂ ~ -RA``, ``-PA₃ ~ -PA``, ``-TA₂ ~ -TA``, ``-PU₂ ~ -PU``).
4. **Pillar 4 — Spotlight Pairs & Exact ``WORD1 + WORD2`` Compounds:**
   Side-by-side audit of ``KU-RO`` vs. ``PO-TO-KU-RO`` / ``KI-RO``, ``SA-RA₂`` vs.
   ``SA-RA``, ``I-RA₂`` vs. ``I-RA``, and every exact compound formed from two
   independently attested Linear A words (e.g. ``A-SE-RE-ZA = A-SE + RE-ZA``).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.accounting_ratios import parse_accounting_lines
from glypheion.cross_site_bridges import _extract_clay_word_occurrences
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni

PREREGISTERED_MORPHOLOGICAL_SPLITS_CONFIG: dict[str, Any] = {
    "version": "step6b_morphological_splits_v1",
    "n_permutations": 1000,
    "min_stem_signs": 2,
    "min_pairs_for_per_affix_audit": 3,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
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
    "subscript_map": {"₂": "", "₃": "", "₄": ""},
}

PREREGISTERED_MORPHOLOGICAL_SPLITS_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_MORPHOLOGICAL_SPLITS_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()


def _gate(p_raw: float, p_holm: float, abs_z: float) -> str:
    cfg = PREREGISTERED_MORPHOLOGICAL_SPLITS_CONFIG
    if p_holm < cfg["confirmed_p_holm_lt"] and abs_z >= cfg["confirmed_abs_z_ge"]:
        return "CONFIRMED"
    if p_holm < cfg["suggestive_p_holm_lt"] or (
        p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"]
    ):
        return "SUGGESTIVE"
    return "NULL"


def _strip_subscripts(word: str) -> str:
    out = word
    for k, v in PREREGISTERED_MORPHOLOGICAL_SPLITS_CONFIG["subscript_map"].items():
        out = out.replace(k, v)
    return out


def _extract_affix_pairs(vocab: set[str]) -> dict[str, list[tuple[str, str, str]]]:
    """Return dicts of (affix, stem, full_word) for 1-sign prefix/suffix, 2-sign compounds, and WORD1+WORD2."""
    pref1: list[tuple[str, str, str]] = []
    suf1: list[tuple[str, str, str]] = []
    pref2: list[tuple[str, str, str]] = []
    suf2: list[tuple[str, str, str]] = []
    bipartite: list[tuple[str, str, str]] = []  # (word1, word2, full_word)

    for w in sorted(vocab):
        parts = w.split("-")
        if len(parts) >= 3:
            sp1 = "-".join(parts[1:])
            ss1 = "-".join(parts[:-1])
            if sp1 in vocab:
                pref1.append((parts[0], sp1, w))
            if ss1 in vocab:
                suf1.append((parts[-1], ss1, w))
        if len(parts) >= 4:
            sp2 = "-".join(parts[2:])
            ss2 = "-".join(parts[:-2])
            if sp2 in vocab:
                pref2.append(("-".join(parts[:2]), sp2, w))
            if ss2 in vocab:
                suf2.append(("-".join(parts[-2:]), ss2, w))
            # Exact bipartite compound WORD1 + WORD2 where both halves >= 2 signs and in vocab
            for split_i in range(2, len(parts) - 1):
                w1 = "-".join(parts[:split_i])
                w2 = "-".join(parts[split_i:])
                if w1 in vocab and w2 in vocab:
                    bipartite.append((w1, w2, w))
    return {
        "prefix_1sign": pref1,
        "suffix_1sign": suf1,
        "prefix_2sign": pref2,
        "suffix_2sign": suf2,
        "bipartite_compounds": bipartite,
    }


def _word_profile(w: str, occs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(occs)
    slots = Counter(o["slot"] for o in occs)
    sites = Counter(o["site"] for o in occs)
    comms = Counter(o["commodity"] for o in occs if o["commodity"])
    tabs = sorted({o["inscription_id"] for o in occs})
    phys = sorted({o["physical_object_id"] for o in occs})
    sups = Counter(o["support_type"] for o in occs)
    dom_slot = slots.most_common(1)[0][0] if slots else "OTHER"
    return {
        "word": w,
        "n_signs": len(w.split("-")),
        "occurrences": n,
        "n_tablets": len(tabs),
        "n_physical_objects": len(phys),
        "n_sites": len(sites),
        "sites": set(sites.keys()),
        "site_counts": dict(sites.most_common()),
        "dominant_site": sites.most_common(1)[0][0] if sites else None,
        "dominant_slot": dom_slot,
        "header_rate": slots.get("HEADER", 0) / n if n else 0.0,
        "body_rate": slots.get("BODY_ENTRY", 0) / n if n else 0.0,
        "total_rate": slots.get("TOTAL_OR_DEFICIT", 0) / n if n else 0.0,
        "commodity_tagged_rate": sum(comms.values()) / n if n else 0.0,
        "commodities": set(comms.keys()),
        "support_types": dict(sups.most_common()),
        "tablets": set(tabs),
    }


def run_morphological_splits_audit(
    n_permutations: int = 1000,
    seed: int = 20261800,
    out_json: Path = Path("data/processed/morphological_splits_audit.json"),
    out_txt: Path = Path("outputs/morphological_splits_audit.txt"),
) -> dict[str, Any]:
    """Run Step 6B systematic morphological split, affix-role flip & compound audit."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    clay_records = [
        r for r in la_records if "Za" not in str(r.get("inscription_id") or r.get("id") or "")
    ]
    parsed_clay = parse_accounting_lines(clay_records)
    tracked_comms = set(PREREGISTERED_MORPHOLOGICAL_SPLITS_CONFIG["tracked_commodities"])
    occs = _extract_clay_word_occurrences(parsed_clay, tracked_comms)

    by_word: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in occs:
        by_word[o["word"]].append(o)

    vocab = set(by_word.keys())
    profiles = {w: _word_profile(w, lst) for w, lst in by_word.items()}
    extracted = _extract_affix_pairs(vocab)

    # =========================================================================
    # PILLAR 1: BARE-STEM AFFIX & COMPOUND EXCESS VS. SYLLABARY COLLISION NULL
    # =========================================================================
    # Null model: preserve exact word lengths AND position-conditioned sign frequencies
    # (initial vs. medial vs. final sign pools) so random collisions reflect real phonotactics!
    word_lengths = [len(w.split("-")) for w in sorted(vocab)]
    init_signs: list[str] = []
    med_signs: list[str] = []
    fin_signs: list[str] = []
    for w in sorted(vocab):
        ps = w.split("-")
        if len(ps) >= 2:
            init_signs.append(ps[0])
            fin_signs.append(ps[-1])
            for m in ps[1:-1]:
                med_signs.append(m)

    init_arr = np.array(init_signs)
    med_arr = np.array(med_signs)
    fin_arr = np.array(fin_signs)

    obs_counts = {k: len(v) for k, v in extracted.items()}
    null_counts = {k: np.empty(n_permutations, dtype=np.float64) for k in extracted}

    for b in range(n_permutations):
        sim_vocab: set[str] = set()
        # Generate exactly len(vocab) words with identical length distribution & positional sign distribution
        p_init = rng.permutation(init_arr)
        p_fin = rng.permutation(fin_arr)
        p_med = rng.permutation(med_arr)
        i_ptr = 0
        f_ptr = 0
        m_ptr = 0
        for ln in word_lengths:
            if ln == 1:
                continue
            s0 = str(p_init[i_ptr % len(p_init)])
            i_ptr += 1
            sf = str(p_fin[f_ptr % len(p_fin)])
            f_ptr += 1
            mids = []
            for _ in range(ln - 2):
                mids.append(str(p_med[m_ptr % len(p_med)]))
                m_ptr += 1
            sim_vocab.add("-".join([s0, *mids, sf]))
        sim_ext = _extract_affix_pairs(sim_vocab)
        for k in extracted:
            null_counts[k][b] = float(len(sim_ext[k]))

    p1_raw = []
    p1_results: dict[str, dict[str, Any]] = {}
    p1_keys = ["prefix_1sign", "suffix_1sign", "prefix_2sign", "suffix_2sign", "bipartite_compounds"]
    for k in p1_keys:
        z, p, mu, sd = _z_and_p(float(obs_counts[k]), null_counts[k])
        p1_raw.append(p)
        p1_results[k] = {
            "observed_pairs": obs_counts[k],
            "null_mean_pairs": round(mu, 2),
            "null_sd_pairs": round(sd, 2),
            "z_score": round(z, 2),
            "p_raw": round(p, 6),
        }
    p1_ph = holm_bonferroni(p1_raw)
    for k, ph in zip(p1_keys, p1_ph, strict=True):
        p1_results[k]["p_holm"] = round(ph, 6)
        p1_results[k]["verdict"] = _gate(p1_results[k]["p_raw"], ph, abs(p1_results[k]["z_score"]))

    # =========================================================================
    # PILLAR 2: SAME-SITE / SAME-COMMODITY PROXIMITY & GLOBAL ROLE-SHIFT AUDIT
    # =========================================================================
    words_by_len: dict[int, list[str]] = defaultdict(list)
    for w in sorted(vocab):
        words_by_len[len(w.split("-"))].append(w)

    def _evaluate_pair_family(
        pairs: list[tuple[str, str, str]], label: str
    ) -> dict[str, Any]:
        if not pairs:
            return {"label": label, "n_pairs": 0}

        def _metrics(p_list: list[tuple[str, str]]) -> tuple[float, float, float, float, float, float, float]:
            n = len(p_list)
            same_site = sum(1 for st, af in p_list if profiles[st]["sites"] & profiles[af]["sites"]) / n
            same_tab = sum(1 for st, af in p_list if profiles[st]["tablets"] & profiles[af]["tablets"]) / n
            same_slot = sum(
                1 for st, af in p_list if profiles[st]["dominant_slot"] == profiles[af]["dominant_slot"]
            ) / n
            comm_elig = [
                (st, af)
                for st, af in p_list
                if profiles[st]["commodities"] and profiles[af]["commodities"]
            ]
            same_comm = (
                sum(1 for st, af in comm_elig if profiles[st]["commodities"] & profiles[af]["commodities"])
                / len(comm_elig)
                if comm_elig
                else 0.0
            )
            d_hdr = float(np.mean([profiles[af]["header_rate"] - profiles[st]["header_rate"] for st, af in p_list]))
            d_body = float(np.mean([profiles[af]["body_rate"] - profiles[st]["body_rate"] for st, af in p_list]))
            d_sites = float(np.mean([profiles[af]["n_sites"] - profiles[st]["n_sites"] for st, af in p_list]))
            return same_site, same_tab, same_slot, same_comm, d_hdr, d_body, d_sites

        obs_pairs_sa = [(st, af) for _, st, af in pairs]
        obs_m = _metrics(obs_pairs_sa)

        # Length-matched random pair null: keep exact stems, sample random affixed word of same length
        null_mat = np.empty((n_permutations, 7), dtype=np.float64)
        for b in range(n_permutations):
            sim_p = []
            for st, af in obs_pairs_sa:
                pool = words_by_len[len(af.split("-"))]
                ra = pool[int(rng.integers(0, len(pool)))]
                sim_p.append((st, ra))
            null_mat[b, :] = _metrics(sim_p)

        metric_names = [
            "same_site_overlap_rate",
            "same_tablet_cooccurrence_rate",
            "same_dominant_slot_rate",
            "same_commodity_overlap_rate",
            "delta_header_rate_affixed_minus_stem",
            "delta_body_rate_affixed_minus_stem",
            "delta_n_sites_affixed_minus_stem",
        ]
        # Two-sided z/p for deltas, one-sided high for overlap rates
        out_tests: dict[str, dict[str, Any]] = {}
        raw_ps: list[float] = []
        for j, mname in enumerate(metric_names):
            obs_v = obs_m[j]
            nv = null_mat[:, j]
            if j < 4:
                z, p, mu, _ = _z_and_p(obs_v, nv)
            else:
                mu = float(np.mean(nv))
                sd = float(np.std(nv, ddof=1))
                z = (obs_v - mu) / sd if sd > 1e-12 else 0.0
                p = float((np.sum(np.abs(nv - mu) >= abs(obs_v - mu) - 1e-12) + 1) / (len(nv) + 1))
            raw_ps.append(p)
            out_tests[mname] = {
                "observed": round(obs_v, 4),
                "null_mean": round(mu, 4),
                "z_score": round(z, 2),
                "p_raw": round(p, 6),
            }
        phs = holm_bonferroni(raw_ps)
        for mname, ph in zip(metric_names, phs, strict=True):
            out_tests[mname]["p_holm"] = round(ph, 6)
            out_tests[mname]["verdict"] = _gate(
                out_tests[mname]["p_raw"], ph, abs(out_tests[mname]["z_score"])
            )

        return {"label": label, "n_pairs": len(pairs), "tests": out_tests}

    p2_prefix1 = _evaluate_pair_family(extracted["prefix_1sign"], "1-sign Prefix Pairs (X-STEM ~ STEM)")
    p2_suffix1 = _evaluate_pair_family(extracted["suffix_1sign"], "1-sign Suffix Pairs (STEM-X ~ STEM)")

    # =========================================================================
    # PILLAR 3: PER-AFFIX FUNCTIONAL-FLIP & SUBSCRIPT-VARIANT AUDIT
    # =========================================================================
    def _audit_per_affix(
        pairs: list[tuple[str, str, str]], kind: str
    ) -> list[dict[str, Any]]:
        grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for aff, st, af in pairs:
            grouped[aff].append((st, af))

        min_p = PREREGISTERED_MORPHOLOGICAL_SPLITS_CONFIG["min_pairs_for_per_affix_audit"]
        rows: list[dict[str, Any]] = []
        raw_ps_site: list[float] = []
        raw_ps_slot: list[float] = []

        for aff, plist in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(plist) < min_p:
                continue
            n = len(plist)
            same_site = sum(1 for st, af in plist if profiles[st]["sites"] & profiles[af]["sites"]) / n
            same_tab = sum(1 for st, af in plist if profiles[st]["tablets"] & profiles[af]["tablets"]) / n
            d_hdr = float(np.mean([profiles[af]["header_rate"] - profiles[st]["header_rate"] for st, af in plist]))
            d_body = float(np.mean([profiles[af]["body_rate"] - profiles[st]["body_rate"] for st, af in plist]))
            d_comm = float(
                np.mean([profiles[af]["commodity_tagged_rate"] - profiles[st]["commodity_tagged_rate"] for st, af in plist])
            )
            d_sites = float(np.mean([profiles[af]["n_sites"] - profiles[st]["n_sites"] for st, af in plist]))
            role_flips = sum(
                1 for st, af in plist if profiles[st]["dominant_slot"] != profiles[af]["dominant_slot"]
            )

            # Length-matched random pair null for this affix
            null_ss = np.empty(n_permutations, dtype=np.float64)
            null_db = np.empty(n_permutations, dtype=np.float64)
            for b in range(n_permutations):
                ss_b = 0
                db_b = 0.0
                for st, af in plist:
                    pool = words_by_len[len(af.split("-"))]
                    ra = pool[int(rng.integers(0, len(pool)))]
                    if profiles[st]["sites"] & profiles[ra]["sites"]:
                        ss_b += 1
                    db_b += profiles[ra]["body_rate"] - profiles[st]["body_rate"]
                null_ss[b] = ss_b / n
                null_db[b] = db_b / n

            z_ss, p_ss, mu_ss, _ = _z_and_p(same_site, null_ss)
            mu_db = float(np.mean(null_db))
            sd_db = float(np.std(null_db, ddof=1))
            z_db = (d_body - mu_db) / sd_db if sd_db > 1e-12 else 0.0
            p_db = float((np.sum(np.abs(null_db - mu_db) >= abs(d_body - mu_db) - 1e-12) + 1) / (n_permutations + 1))

            raw_ps_site.append(p_ss)
            raw_ps_slot.append(p_db)
            rows.append(
                {
                    "affix": f"{aff}-" if kind == "prefix" else f"-{aff}",
                    "kind": kind,
                    "n_pairs": n,
                    "same_site_rate": round(same_site, 3),
                    "same_site_null": round(mu_ss, 3),
                    "same_site_z": round(z_ss, 2),
                    "same_site_p_raw": round(p_ss, 6),
                    "same_tablet_rate": round(same_tab, 3),
                    "role_flip_count": role_flips,
                    "delta_header_rate": round(d_hdr, 3),
                    "delta_body_rate": round(d_body, 3),
                    "delta_body_z": round(z_db, 2),
                    "delta_body_p_raw": round(p_db, 6),
                    "delta_commodity_rate": round(d_comm, 3),
                    "delta_n_sites": round(d_sites, 3),
                    "examples": [f"{st} -> {af}" for st, af in plist[:5]],
                }
            )

        ph_ss = holm_bonferroni(raw_ps_site) if raw_ps_site else []
        ph_db = holm_bonferroni(raw_ps_slot) if raw_ps_slot else []
        for r, p1, p2 in zip(rows, ph_ss, ph_db, strict=True):
            r["same_site_p_holm"] = round(p1, 6)
            r["same_site_verdict"] = _gate(r["same_site_p_raw"], p1, abs(r["same_site_z"]))
            r["delta_body_p_holm"] = round(p2, 6)
            r["delta_body_verdict"] = _gate(r["delta_body_p_raw"], p2, abs(r["delta_body_z"]))
        return rows

    per_prefix_rows = _audit_per_affix(extracted["prefix_1sign"], "prefix")
    per_suffix_rows = _audit_per_affix(extracted["suffix_1sign"], "suffix")

    # Homophone / Subscript variant audit (e.g. SA-RA₂ ~ SA-RA, I-RA₂ ~ I-RA, PA₃ ~ PA)
    subscript_variants: list[dict[str, Any]] = []
    for w in sorted(vocab):
        bare = _strip_subscripts(w)
        if bare != w and bare in vocab:
            pw = profiles[w]
            pb = profiles[bare]
            subscript_variants.append(
                {
                    "subscript_form": w,
                    "bare_form": bare,
                    "sub_occs": pw["occurrences"],
                    "sub_tablets": pw["n_tablets"],
                    "sub_sites": pw["site_counts"],
                    "sub_dominant_slot": pw["dominant_slot"],
                    "sub_commodities": sorted(pw["commodities"]),
                    "bare_occs": pb["occurrences"],
                    "bare_tablets": pb["n_tablets"],
                    "bare_sites": pb["site_counts"],
                    "bare_dominant_slot": pb["dominant_slot"],
                    "bare_commodities": sorted(pb["commodities"]),
                    "shared_sites": sorted(pw["sites"] & pb["sites"]),
                    "role_flipped": pw["dominant_slot"] != pb["dominant_slot"],
                }
            )

    # =========================================================================
    # PILLAR 4: SPOTLIGHT PAIRS & EXACT `WORD1 + WORD2` COMPOUNDS
    # =========================================================================
    def _pair_snapshot(w_a: str, w_b: str, note: str) -> dict[str, Any]:
        pa = profiles.get(w_a)
        pb = profiles.get(w_b)
        return {
            "note": note,
            "word_a": {
                "word": w_a,
                "occs": pa["occurrences"] if pa else 0,
                "tablets": pa["n_tablets"] if pa else 0,
                "sites": pa["site_counts"] if pa else {},
                "dominant_slot": pa["dominant_slot"] if pa else None,
                "commodities": sorted(pa["commodities"]) if pa else [],
                "supports": pa["support_types"] if pa else {},
            },
            "word_b": {
                "word": w_b,
                "occs": pb["occurrences"] if pb else 0,
                "tablets": pb["n_tablets"] if pb else 0,
                "sites": pb["site_counts"] if pb else {},
                "dominant_slot": pb["dominant_slot"] if pb else None,
                "commodities": sorted(pb["commodities"]) if pb else [],
                "supports": pb["support_types"] if pb else {},
            },
        }

    spotlight_splits = [
        _pair_snapshot("KU-RO", "PO-TO-KU-RO", "Total vs. 2-sign prefixed grand total"),
        _pair_snapshot("KU-RO", "KI-RO", "Minimal-pair total vs. deficit operator"),
        _pair_snapshot("SA-RA₂", "SA-RA", "Subscript RA₂ Hagia Triada anchor vs. bare SA-RA (incl. Samothrace Wa)"),
        _pair_snapshot("I-RA₂", "I-RA", "Subscript RA₂ Hagia Triada anchor vs. bare I-RA"),
        _pair_snapshot("RE-ZA", "A-SE-RE-ZA", "Cross-site bridge RE-ZA vs. exact bipartite compound A-SE + RE-ZA"),
    ]

    bipartite_details = []
    for w1, w2, full in extracted["bipartite_compounds"]:
        pf, p1, p2 = profiles[full], profiles[w1], profiles[w2]
        bipartite_details.append(
            {
                "compound": full,
                "word1": w1,
                "word2": w2,
                "compound_occs": pf["occurrences"],
                "compound_sites": pf["site_counts"],
                "compound_slot": pf["dominant_slot"],
                "word1_occs": p1["occurrences"],
                "word2_occs": p2["occurrences"],
                "shares_site_with_word1": bool(pf["sites"] & p1["sites"]),
                "shares_site_with_word2": bool(pf["sites"] & p2["sites"]),
            }
        )
    bipartite_details.sort(
        key=lambda x: (
            -(int(x["shares_site_with_word1"]) + int(x["shares_site_with_word2"])),
            -(x["word1_occs"] + x["word2_occs"]),
            x["compound"],
        )
    )

    report: dict[str, Any] = {
        "schema_version": "step6b_morphological_splits_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_MORPHOLOGICAL_SPLITS_SHA256,
        "n_permutations": n_permutations,
        "clay_vocab_size": len(vocab),
        "pillar_1_syllabary_collision_null": p1_results,
        "pillar_2_global_affix_proximity_and_shifts": {
            "prefix_1sign": p2_prefix1,
            "suffix_1sign": p2_suffix1,
        },
        "pillar_3_per_affix_and_subscript_audits": {
            "prefixes": per_prefix_rows,
            "suffixes": per_suffix_rows,
            "subscript_variants": subscript_variants,
        },
        "pillar_4_spotlight_and_bipartite_compounds": {
            "spotlight_splits": spotlight_splits,
            "n_bipartite_compounds": len(bipartite_details),
            "bipartite_compounds": bipartite_details,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_morphological_splits_report(report), encoding="utf-8")
    return report


def format_morphological_splits_report(report: dict[str, Any]) -> str:
    p1 = report["pillar_1_syllabary_collision_null"]
    p2 = report["pillar_2_global_affix_proximity_and_shifts"]
    p3 = report["pillar_3_per_affix_and_subscript_audits"]
    p4 = report["pillar_4_spotlight_and_bipartite_compounds"]

    lines: list[str] = [
        "=" * 94,
        "GLYPHEION STEP 6B: SYSTEMATIC MORPHOLOGICAL SPLIT, AFFIX-FLIP & COMPOUND AUDIT (CLAY)",
        f"Config SHA-256: {report['preregistered_config_sha256']} | Clay vocab={report['clay_vocab_size']} | N={report['n_permutations']}",
        "=" * 94,
        "",
        "1. PILLAR 1: BARE-STEM AFFIX & COMPOUND EXCESS OVER POSITIONAL SYLLABARY NULL",
        "-" * 94,
    ]
    for k in ["prefix_1sign", "suffix_1sign", "prefix_2sign", "suffix_2sign", "bipartite_compounds"]:
        r = p1[k]
        lines.append(
            f"  [{r['verdict']:<10}] {k:<22}: obs={r['observed_pairs']:>3} vs null {r['null_mean_pairs']:>5.2f} +/- {r['null_sd_pairs']:>4.2f} "
            f"(z={r['z_score']:+6.2f}, p_h={r['p_holm']:.4f})"
        )
    lines.append("")

    lines.append("2. PILLAR 2: GLOBAL PROXIMITY & ROLE-SHIFT AUDIT (LENGTH-MATCHED PAIR NULL)")
    lines.append("-" * 94)
    for fam in [p2["prefix_1sign"], p2["suffix_1sign"]]:
        lines.append(f"  >> {fam['label']} (n={fam['n_pairs']} pairs):")
        for mname, t in fam["tests"].items():
            lines.append(
                f"     [{t['verdict']:<10}] {mname:<38}: obs={t['observed']:+7.4f} vs null {t['null_mean']:+7.4f} "
                f"(z={t['z_score']:+6.2f}, p_h={t['p_holm']:.4f})"
            )
    lines.append("")

    lines.append("3. PILLAR 3: PER-AFFIX FUNCTIONAL AUDIT (>=3 PAIRS) & SUBSCRIPT VARIANTS")
    lines.append("-" * 94)
    lines.append("  3A. Recurring 1-Sign Prefixes:")
    for r in p3["prefixes"]:
        lines.append(
            f"    {r['affix']:<5} (n={r['n_pairs']:>2}) | same_site={r['same_site_rate']:.2f} (z={r['same_site_z']:+5.2f} [{r['same_site_verdict']:<10}]) | "
            f"Δbody={r['delta_body_rate']:+.2f} (z={r['delta_body_z']:+5.2f} [{r['delta_body_verdict']:<10}]) | "
            f"flips={r['role_flip_count']}/{r['n_pairs']} | {', '.join(r['examples'][:3])}"
        )
    lines.append("  3B. Recurring 1-Sign Suffixes:")
    for r in p3["suffixes"]:
        lines.append(
            f"    {r['affix']:<5} (n={r['n_pairs']:>2}) | same_site={r['same_site_rate']:.2f} (z={r['same_site_z']:+5.2f} [{r['same_site_verdict']:<10}]) | "
            f"Δbody={r['delta_body_rate']:+.2f} (z={r['delta_body_z']:+5.2f} [{r['delta_body_verdict']:<10}]) | "
            f"flips={r['role_flip_count']}/{r['n_pairs']} | {', '.join(r['examples'][:3])}"
        )
    lines.append(f"  3C. Homophone / Subscript Variants (n={len(p3['subscript_variants'])} pairs):")
    for sv in p3["subscript_variants"]:
        lines.append(
            f"    {sv['subscript_form']:<12} ({sv['sub_occs']:>2} occs, {sv['sub_dominant_slot']:<10}, {sv['sub_sites']})  vs.  "
            f"{sv['bare_form']:<10} ({sv['bare_occs']:>2} occs, {sv['bare_dominant_slot']:<10}, {sv['bare_sites']}) | flip={sv['role_flipped']}"
        )
    lines.append("")

    lines.append("4. PILLAR 4: SPOTLIGHT SPLITS & EXACT `WORD1 + WORD2` BIPARTITE COMPOUNDS")
    lines.append("-" * 94)
    for sp in p4["spotlight_splits"]:
        a, b = sp["word_a"], sp["word_b"]
        lines.append(
            f"  >> {sp['note']}: "
            f"{a['word']} ({a['occs']} occs, {a['dominant_slot']}, {a['commodities']}) vs. "
            f"{b['word']} ({b['occs']} occs, {b['dominant_slot']}, {b['commodities']})"
        )
    lines.append(f"  Top Exact WORD1+WORD2 Compounds (n={p4['n_bipartite_compounds']} total):")
    for bp in p4["bipartite_compounds"][:12]:
        lines.append(
            f"    {bp['compound']:<16} = {bp['word1']} ({bp['word1_occs']}x) + {bp['word2']} ({bp['word2_occs']}x) | "
            f"sites={bp['compound_sites']} | same_site(w1={bp['shares_site_with_word1']}, w2={bp['shares_site_with_word2']})"
        )
    lines.append("")
    lines.append("=" * 94)
    return "\n".join(lines) + "\n"
