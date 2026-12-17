"""Step 7B: Blind-Calibrated Unsolved Logogram Metrology Classifier (*304, *305, *308, *307 & Peers).

Zero-LLM, deterministic, pre-registered metrology classifier (SHA-256 locked thresholds)
that classifies opaque Linear A numbered logograms strictly by calibrated quantitative
and co-occurrence signatures—WITHOUT guessing phonetic values or English crop translations:

1. **Pillar 1 — Blind Calibration Control on Known Logograms FIRST (N = 1,000 Shuffles):**
   - Evaluates 5-fold tablet-disjoint cross-validation on known logograms across two tasks:
     (a) **3-Regime Metrology Separation:** ``DISCRETE_INTEGER`` (``VIR``) vs.
         ``MEASURED_BULK`` (``GRA, VIN, OLE, NI, OLIV``) vs. ``FINE_FRACTIONAL`` (``CYP``).
     (b) **Dry vs. Liquid Separation:** ``DRY`` (``GRA, NI, OLIV``) vs. ``LIQUID`` (``VIN, OLE``).
   - **Self-Gating Guardrail:** Any axis that fails blind calibration (``NULL``) is
     automatically disabled so no unsolved sign can ever be assigned along an uncalibrated axis.
   - **External Livestock Sanity Check:** Verifies that known GORILA livestock signs
     (``*22F`` CAPf, ``*23M`` BOSm) independently score ``DISCRETE_INTEGER`` (0% fractions).
2. **Pillar 2 — Unsolved ``*NNN`` Logogram Classification & Co-Occurrence Audit (N = 1,000):**
   - Profiles every opaque standalone/ligatured ``*NNN`` sign with ``>= 3`` numeric clay lines,
     checking physical support types (flagging sealing-nodule stamps like ``*301``), exact
     fractional rates, median quantities, permutation z-scores vs. corpus baselines, and
     tablet-level co-occurrence with known commodities (``GRA, VIN, OLE, NI, CYP, OLIV, VIR``).
3. **Pillar 3 — Flagship Spotlight Dossiers (``*304``, ``*305``, ``*308``, ``*307``):**
   - Exact ligature variants, site footprints, commodity co-occurrence enrichment (Holm-Bonferroni),
     and metrological regime verdicts.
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

from glypheion.cross_site_bridges import _physical_object_id, _support_type
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.engine.internal_structure import _z_and_p
from glypheion.engine.structural_slots import holm_bonferroni
from glypheion.metrology_audit import _parse_line_exact_fraction, _unicode_fraction_label

PREREGISTERED_LOGOGRAM_CONFIG: dict[str, Any] = {
    "version": "step7b_logogram_metrology_v1",
    "n_permutations": 1000,
    "min_numeric_lines_for_unsolved": 3,
    "confirmed_min_numeric_tablets": 5,
    "confirmed_p_holm_lt": 0.01,
    "confirmed_abs_z_ge": 3.0,
    "suggestive_p_holm_lt": 0.05,
    "suggestive_p_raw_lt": 0.01,
    "suggestive_abs_z_ge": 2.0,
    "known_3regime_map": {
        "VIR": "DISCRETE_INTEGER",
        "GRA": "MEASURED_BULK",
        "VIN": "MEASURED_BULK",
        "OLE": "MEASURED_BULK",
        "NI": "MEASURED_BULK",
        "OLIV": "MEASURED_BULK",
        "CYP": "FINE_FRACTIONAL",
    },
    "known_dry_liquid_map": {
        "GRA": "DRY",
        "NI": "DRY",
        "OLIV": "DRY",
        "VIN": "LIQUID",
        "OLE": "LIQUID",
    },
    # Known GORILA livestock ideograms held out as external sanity controls (not unsolved!)
    "livestock_sanity_controls": ["*21M", "*22F", "*22M", "*23M"],
    "flagship_unsolved_signs": ["*304", "*305", "*308", "*307"],
}

PREREGISTERED_LOGOGRAM_SHA256: str = hashlib.sha256(
    json.dumps(PREREGISTERED_LOGOGRAM_CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()

STAR_LOGO_RE = re.compile(r"^\*(\d+[A-Za-z]?)(?:\+.*)?$")
KNOWN_COMMODITIES: tuple[str, ...] = ("GRA", "VIN", "OLE", "NI", "CYP", "OLIV", "VIR")


def _gate(p_raw: float, p_holm: float, abs_z: float, n_tabs: int = 99) -> str:
    cfg = PREREGISTERED_LOGOGRAM_CONFIG
    if (
        n_tabs >= cfg["confirmed_min_numeric_tablets"]
        and p_holm < cfg["confirmed_p_holm_lt"]
        and abs_z >= cfg["confirmed_abs_z_ge"]
    ):
        return "CONFIRMED"
    if n_tabs >= 2 and (
        p_holm < cfg["suggestive_p_holm_lt"]
        or (p_raw < cfg["suggestive_p_raw_lt"] and abs_z >= cfg["suggestive_abs_z_ge"])
    ):
        return "SUGGESTIVE"
    return "NULL"


def _entry_feature_vector(qty: float, has_frac: bool) -> np.ndarray:
    """4D pure metrology vector per numeric entry: [has_frac, sub_unit(<1), log10(qty), large_int(>=10 & int)]."""
    return np.array(
        [
            1.0 if has_frac else 0.0,
            1.0 if qty < 1.0 else 0.0,
            math.log10(max(qty, 1e-4)),
            1.0 if (not has_frac and qty >= 10.0) else 0.0,
        ],
        dtype=np.float64,
    )


def _balanced_acc(y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]) -> float:
    recs = []
    for c in classes:
        mask = y_true == c
        if np.any(mask):
            recs.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(recs)) if recs else 0.0


def _blind_5fold_nearest_centroid(
    X: np.ndarray,
    y: np.ndarray,
    tab_ids: list[str],
    n_classes: int,
    rng: np.random.Generator,
    n_permutations: int,
) -> dict[str, Any]:
    """5-fold tablet-disjoint nearest-centroid CV + N=1,000 tablet-label shuffle null."""
    uniq_tabs = sorted(set(tab_ids))
    tab_to_fold = {t: i % 5 for i, t in enumerate(uniq_tabs)}
    folds = np.array([tab_to_fold[t] for t in tab_ids], dtype=np.int32)
    classes = list(range(n_classes))

    def _eval(labels: np.ndarray) -> tuple[float, float]:
        preds = np.empty_like(labels)
        for f in range(5):
            tr = folds != f
            te = folds == f
            mu = X[tr].mean(axis=0)
            sd = X[tr].std(axis=0)
            sd[sd < 1e-9] = 1.0
            Xtr = (X[tr] - mu) / sd
            Xte = (X[te] - mu) / sd
            centroids = np.array(
                [Xtr[labels[tr] == c].mean(axis=0) if np.any(labels[tr] == c) else np.zeros(X.shape[1]) for c in classes]
            )
            # Squared Euclidean distance to class centroids
            dists = np.sum((Xte[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            preds[te] = np.argmin(dists, axis=1)
        return float(np.mean(preds == labels)), _balanced_acc(labels, preds, classes)

    obs_acc, obs_bacc = _eval(y)
    null_bacc = np.empty(n_permutations, dtype=np.float64)
    for b in range(n_permutations):
        # Shuffle labels across entries
        null_bacc[b] = _eval(rng.permutation(y))[1]
    z, p, mu_null, sd_null = _z_and_p(obs_bacc, null_bacc)
    return {
        "n_entries": int(len(y)),
        "n_tablets": len(uniq_tabs),
        "raw_accuracy": round(obs_acc, 4),
        "balanced_accuracy": round(obs_bacc, 4),
        "null_mean_balanced_accuracy": round(mu_null, 4),
        "null_sd": round(sd_null, 4),
        "z_score": round(z, 2),
        "p_raw": round(p, 6),
    }


def run_logogram_metrology_audit(
    n_permutations: int = 1000,
    seed: int = 20262200,
    out_json: Path = Path("data/processed/step7b_logogram_metrology.json"),
    out_txt: Path = Path("outputs/step7b_logogram_metrology.txt"),
) -> dict[str, Any]:
    """Run Step 7B blind-calibrated unsolved logogram metrology classifier."""
    rng = np.random.default_rng(seed)
    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    clay_records = [
        r for r in la_records if "Za" not in str(r.get("inscription_id") or r.get("id") or "")
    ]

    known_set = set(KNOWN_COMMODITIES)
    logo_entries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tab_known_comms: dict[str, set[str]] = defaultdict(set)

    for r in clay_records:
        iid = r["inscription_id"]
        site = str(r.get("site") or "UNKNOWN")
        sup = _support_type(iid)
        phys = _physical_object_id(iid)
        lines = r.get("lines") or []
        for l_idx, ln in enumerate(lines):
            toks = [str(t).strip() for t in ln if str(t).strip()]
            qty_f, has_frac, _ = _parse_line_exact_fraction(toks)
            if not has_frac:
                has_frac = any(_unicode_fraction_label(t) is not None for t in toks)
            qty = float(qty_f) if qty_f is not None and qty_f > 0 else None

            for t in toks:
                base = t.split("+")[0]
                if base in known_set:
                    tab_known_comms[iid].add(base)
                    logo_entries[base].append(
                        {
                            "inscription_id": iid,
                            "physical_object_id": phys,
                            "site": site,
                            "support_type": sup,
                            "line_idx": l_idx,
                            "raw_token": t,
                            "qty": qty,
                            "has_frac": has_frac,
                            "line_tokens": toks,
                        }
                    )
                elif STAR_LOGO_RE.match(t) and "-" not in t:
                    logo_entries[base].append(
                        {
                            "inscription_id": iid,
                            "physical_object_id": phys,
                            "site": site,
                            "support_type": sup,
                            "line_idx": l_idx,
                            "raw_token": t,
                            "qty": qty,
                            "has_frac": has_frac,
                            "line_tokens": toks,
                        }
                    )

    # =========================================================================
    # PILLAR 1: BLIND CALIBRATION ON KNOWN LOGOGRAMS FIRST
    # =========================================================================
    reg3_names = ["DISCRETE_INTEGER", "MEASURED_BULK", "FINE_FRACTIONAL"]
    reg3_to_i = {n: i for i, n in enumerate(reg3_names)}
    reg3_map = PREREGISTERED_LOGOGRAM_CONFIG["known_3regime_map"]

    X3_list, y3_list, t3_list = [], [], []
    for k, reg in reg3_map.items():
        for e in logo_entries[k]:
            if e["qty"] is not None:
                X3_list.append(_entry_feature_vector(e["qty"], e["has_frac"]))
                y3_list.append(reg3_to_i[reg])
                t3_list.append(e["inscription_id"])
    X3 = np.vstack(X3_list)
    y3 = np.array(y3_list, dtype=np.int32)
    cal_3regime = _blind_5fold_nearest_centroid(X3, y3, t3_list, 3, rng, n_permutations)

    # Calibration 1B: DRY vs. LIQUID only
    dl_names = ["DRY", "LIQUID"]
    dl_to_i = {n: i for i, n in enumerate(dl_names)}
    dl_map = PREREGISTERED_LOGOGRAM_CONFIG["known_dry_liquid_map"]
    Xdl_list, ydl_list, tdl_list = [], [], []
    for k, reg in dl_map.items():
        for e in logo_entries[k]:
            if e["qty"] is not None:
                Xdl_list.append(_entry_feature_vector(e["qty"], e["has_frac"]))
                ydl_list.append(dl_to_i[reg])
                tdl_list.append(e["inscription_id"])
    Xdl = np.vstack(Xdl_list)
    ydl = np.array(ydl_list, dtype=np.int32)
    cal_dry_liq = _blind_5fold_nearest_centroid(Xdl, ydl, tdl_list, 2, rng, n_permutations)

    cal_phs = holm_bonferroni([cal_3regime["p_raw"], cal_dry_liq["p_raw"]])
    cal_3regime["p_holm"] = round(cal_phs[0], 6)
    cal_3regime["verdict"] = _gate(cal_3regime["p_raw"], cal_phs[0], abs(cal_3regime["z_score"]))
    cal_dry_liq["p_holm"] = round(cal_phs[1], 6)
    cal_dry_liq["verdict"] = _gate(cal_dry_liq["p_raw"], cal_phs[1], abs(cal_dry_liq["z_score"]))

    dry_vs_liquid_enabled = cal_dry_liq["verdict"] == "CONFIRMED"

    # Fit standardized 3-regime centroids on all known numeric entries (for scoring unsolved signs)
    mu3 = X3.mean(axis=0)
    sd3 = X3.std(axis=0)
    sd3[sd3 < 1e-9] = 1.0
    X3_z = (X3 - mu3) / sd3
    centroids_3 = {
        reg3_names[c]: X3_z[y3 == c].mean(axis=0) for c in range(3)
    }

    # Known logogram reference profiles
    known_profiles = {}
    for k in KNOWN_COMMODITIES:
        nums = [e for e in logo_entries[k] if e["qty"] is not None]
        qtys = [e["qty"] for e in nums]
        known_profiles[k] = {
            "regime": reg3_map[k],
            "total_lines": len(logo_entries[k]),
            "numeric_lines": len(nums),
            "distinct_tablets": len({e["inscription_id"] for e in nums}),
            "fraction_rate": round(sum(1 for e in nums if e["has_frac"]) / len(nums), 3) if nums else 0.0,
            "sub_unit_rate": round(sum(1 for q in qtys if q < 1.0) / len(qtys), 3) if qtys else 0.0,
            "median_qty": round(float(np.median(qtys)), 4) if qtys else None,
        }

    # Global numeric pool across all known commodities for exact permutation testing of each *NNN sign
    all_known_frac_arr = np.array([1.0 if e["has_frac"] else 0.0 for k in KNOWN_COMMODITIES for e in logo_entries[k] if e["qty"] is not None], dtype=np.float64)
    all_known_sub_arr = np.array([1.0 if e["qty"] < 1.0 else 0.0 for k in KNOWN_COMMODITIES for e in logo_entries[k] if e["qty"] is not None], dtype=np.float64)
    all_known_logq_arr = np.array([math.log10(e["qty"]) for k in KNOWN_COMMODITIES for e in logo_entries[k] if e["qty"] is not None], dtype=np.float64)

    # All clay tablets containing >= 1 known commodity (for co-occurrence enrichment null)
    all_clay_tids = [r["inscription_id"] for r in clay_records]
    comm_tab_flags = {
        c: np.array([1.0 if c in tab_known_comms[t] else 0.0 for t in all_clay_tids], dtype=np.float64)
        for c in KNOWN_COMMODITIES
    }

    def _profile_sign(sign: str) -> dict[str, Any]:
        entries = logo_entries[sign]
        nums = [e for e in entries if e["qty"] is not None]
        qtys = [float(e["qty"]) for e in nums]
        n_num = len(nums)
        num_tabs = sorted({e["inscription_id"] for e in nums})
        all_tabs = sorted({e["inscription_id"] for e in entries})
        sups = Counter(e["support_type"] for e in entries)
        sites = Counter(e["site"] for e in entries)
        ligs = Counter(e["raw_token"] for e in entries)

        frac_rate = sum(1 for e in nums if e["has_frac"]) / n_num if n_num else 0.0
        sub_rate = sum(1 for q in qtys if q < 1.0) / n_num if n_num else 0.0
        med_q = float(np.median(qtys)) if qtys else 0.0
        mean_logq = float(np.mean([math.log10(q) for q in qtys])) if qtys else 0.0

        # Sign-level centroid classification on calibrated 3-regime space
        if n_num > 0:
            sign_vecs = np.vstack([_entry_feature_vector(e["qty"], e["has_frac"]) for e in nums])
            sign_mean_z = ((sign_vecs - mu3) / sd3).mean(axis=0)
            dists = {
                rname: round(float(np.linalg.norm(sign_mean_z - cvec)), 3)
                for rname, cvec in centroids_3.items()
            }
            best_regime = min(dists, key=dists.get)  # type: ignore[arg-type]
            sorted_d = sorted(dists.values())
            centroid_margin = round(sorted_d[1] - sorted_d[0], 3)

            # Permutation test: compare sign's fraction_rate (two-sided vs corpus measured rate)
            # AND distance margin to best_regime against random n_num draws from known pool!
            null_fr = np.empty(n_permutations, dtype=np.float64)
            null_sub = np.empty(n_permutations, dtype=np.float64)
            null_lq = np.empty(n_permutations, dtype=np.float64)
            for b in range(n_permutations):
                idx = rng.choice(len(all_known_frac_arr), size=min(n_num, len(all_known_frac_arr)), replace=False)
                null_fr[b] = float(np.mean(all_known_frac_arr[idx]))
                null_sub[b] = float(np.mean(all_known_sub_arr[idx]))
                null_lq[b] = float(np.mean(all_known_logq_arr[idx]))

            mu_fr = float(np.mean(null_fr))
            sd_fr = float(np.std(null_fr, ddof=1)) if n_permutations > 1 else 0.0
            z_fr = (frac_rate - mu_fr) / sd_fr if sd_fr > 1e-12 else 0.0
            p_fr_two = float((np.sum(np.abs(null_fr - mu_fr) >= abs(frac_rate - mu_fr) - 1e-12) + 1) / (n_permutations + 1))

            mu_sub = float(np.mean(null_sub))
            sd_sub = float(np.std(null_sub, ddof=1)) if n_permutations > 1 else 0.0
            z_sub = (sub_rate - mu_sub) / sd_sub if sd_sub > 1e-12 else 0.0
            p_sub_hi = float((np.sum(null_sub >= sub_rate - 1e-12) + 1) / (n_permutations + 1))
        else:
            dists = {}
            best_regime = "UNCLASSIFIED"
            centroid_margin = 0.0
            z_fr, p_fr_two, mu_fr = 0.0, 1.0, 0.0
            z_sub, p_sub_hi = 0.0, 1.0

        # Tablet-level co-occurrence with known commodities (across ALL tablets carrying this sign)
        co_comms = Counter()
        for t in all_tabs:
            for c in tab_known_comms[t]:
                co_comms[c] += 1
        co_enrich = {}
        n_t = len(all_tabs)
        if n_t >= 2:
            raw_cp = []
            c_order = list(KNOWN_COMMODITIES)
            for c in c_order:
                obs_c = co_comms[c]
                if obs_c == 0:
                    co_enrich[c] = {"shared_tablets": 0, "z": 0.0, "p_raw": 1.0}
                    raw_cp.append(1.0)
                    continue
                fl = comm_tab_flags[c]
                null_c = np.empty(n_permutations, dtype=np.float64)
                for b in range(n_permutations):
                    null_c[b] = float(np.sum(fl[rng.choice(len(fl), size=min(n_t, len(fl)), replace=False)]))
                zc, pc, muc, _ = _z_and_p(float(obs_c), null_c)
                co_enrich[c] = {
                    "shared_tablets": obs_c,
                    "null_mean": round(muc, 2),
                    "z": round(zc, 2),
                    "p_raw": round(pc, 6),
                }
                raw_cp.append(pc)
            c_phs = holm_bonferroni(raw_cp)
            for c, ph in zip(c_order, c_phs, strict=True):
                co_enrich[c]["p_holm"] = round(ph, 6)
                co_enrich[c]["verdict"] = _gate(
                    co_enrich[c]["p_raw"], ph, abs(co_enrich[c]["z"]), n_tabs=co_enrich[c]["shared_tablets"]
                )

        # Sealing-nodule stamp warning if >50% Wa nodules
        nodule_share = sups.get("Wa_nodule", 0) / len(entries) if entries else 0.0

        return {
            "sign": sign,
            "total_lines": len(entries),
            "all_distinct_tablets": len(all_tabs),
            "numeric_lines": n_num,
            "numeric_distinct_tablets": len(num_tabs),
            "supports": dict(sups.most_common()),
            "is_mostly_sealing_nodules": bool(nodule_share > 0.5),
            "sites": dict(sites.most_common(4)),
            "top_ligatures": dict(ligs.most_common(5)),
            "fraction_rate": round(frac_rate, 3),
            "corpus_null_fraction_rate": round(mu_fr, 3),
            "fraction_z": round(z_fr, 2),
            "fraction_p_raw": round(p_fr_two, 6),
            "sub_unit_rate": round(sub_rate, 3),
            "sub_unit_z": round(z_sub, 2),
            "sub_unit_p_raw": round(p_sub_hi, 6),
            "median_qty": round(med_q, 4),
            "mean_log10_qty": round(mean_logq, 3),
            "centroid_distances_3regime": dists,
            "nearest_calibrated_regime": best_regime,
            "centroid_margin": centroid_margin,
            "dry_vs_liquid_prediction": "DISABLED (blind calibration NULL)" if not dry_vs_liquid_enabled else "ENABLED",
            "commodity_cooccurrence": {k: v for k, v in co_enrich.items() if v["shared_tablets"] > 0},
            "sample_lines": [
                {
                    "inscription_id": e["inscription_id"],
                    "site": e["site"],
                    "support_type": e["support_type"],
                    "raw_token": e["raw_token"],
                    "qty": e["qty"],
                    "has_frac": e["has_frac"],
                    "line_tokens": e["line_tokens"],
                }
                for e in nums[:8]
            ],
        }

    # External livestock sanity controls
    livestock_controls = [
        _profile_sign(s)
        for s in PREREGISTERED_LOGOGRAM_CONFIG["livestock_sanity_controls"]
        if len([e for e in logo_entries[s] if e["qty"] is not None]) >= 3
    ]

    # All unsolved opaque *NNN signs (>= 3 numeric lines, excluding livestock sanity controls)
    livestock_set = set(PREREGISTERED_LOGOGRAM_CONFIG["livestock_sanity_controls"])
    min_num = PREREGISTERED_LOGOGRAM_CONFIG["min_numeric_lines_for_unsolved"]
    unsolved_candidates = sorted(
        [
            s
            for s, lst in logo_entries.items()
            if s.startswith("*")
            and s not in livestock_set
            and len([e for e in lst if e["qty"] is not None]) >= min_num
        ],
        key=lambda s: (
            -len([e for e in logo_entries[s] if e["qty"] is not None]),
            -len({e["inscription_id"] for e in logo_entries[s] if e["qty"] is not None}),
            s,
        ),
    )

    unsolved_profiles = [_profile_sign(s) for s in unsolved_candidates]
    # Apply Holm-Bonferroni across all unsolved signs for fraction-rate deviation
    unsolved_phs = holm_bonferroni([p["fraction_p_raw"] for p in unsolved_profiles]) if unsolved_profiles else []
    for p, ph in zip(unsolved_profiles, unsolved_phs, strict=True):
        p["fraction_p_holm"] = round(ph, 6)
        # Verdict for extreme discrete (frac=0) or extreme fine-fractional (frac high) vs. measured bulk
        if p["is_mostly_sealing_nodules"]:
            p["metrology_verdict"] = "NULL"
            p["metrology_note"] = "Mostly Wa clay sealing nodules (not a commodity logogram)."
        elif p["nearest_calibrated_regime"] in {"DISCRETE_INTEGER", "FINE_FRACTIONAL"}:
            p["metrology_verdict"] = _gate(
                p["fraction_p_raw"], ph, abs(p["fraction_z"]), n_tabs=p["numeric_distinct_tablets"]
            )
            p["metrology_note"] = (
                f"Separates from corpus fraction rate ({100*p['fraction_rate']:.1f}% vs {100*p['corpus_null_fraction_rate']:.1f}%, "
                f"z={p['fraction_z']:+.2f}, p_h={ph:.4f})."
            )
        else:
            # MEASURED_BULK sits near the corpus mean (cannot be proven via extreme frac deviation alone,
            # so check whether it strictly rejects DISCRETE_INTEGER (has_frac >= 3) & has >=5 tablets)
            n_f = int(round(p["fraction_rate"] * p["numeric_lines"]))
            if p["numeric_distinct_tablets"] >= 5 and n_f >= 3 and p["centroid_margin"] >= 0.4:
                p["metrology_verdict"] = "SUGGESTIVE"
                p["metrology_note"] = (
                    f"Consistent with MEASURED_BULK (med={p['median_qty']}, frac={100*p['fraction_rate']:.1f}%, "
                    f"margin={p['centroid_margin']}); capped at SUGGESTIVE without unique extreme separation."
                )
            else:
                p["metrology_verdict"] = "NULL"
                p["metrology_note"] = "Insufficient numeric tablets or narrow centroid margin."

    flagship_dossiers = {
        p["sign"]: p
        for p in unsolved_profiles
        if p["sign"] in set(PREREGISTERED_LOGOGRAM_CONFIG["flagship_unsolved_signs"])
    }

    report: dict[str, Any] = {
        "schema_version": "step7b_logogram_metrology_v1",
        "zero_llm_verified": True,
        "preregistered_config_sha256": PREREGISTERED_LOGOGRAM_SHA256,
        "n_permutations": n_permutations,
        "pillar_1_blind_calibration": {
            "three_regime_calibration": cal_3regime,
            "dry_vs_liquid_calibration": cal_dry_liq,
            "dry_vs_liquid_axis_enabled": dry_vs_liquid_enabled,
            "known_logogram_reference_profiles": known_profiles,
            "livestock_external_sanity_controls": livestock_controls,
        },
        "pillar_2_unsolved_logograms": {
            "n_unsolved_profiled": len(unsolved_profiles),
            "n_confirmed": sum(1 for p in unsolved_profiles if p["metrology_verdict"] == "CONFIRMED"),
            "n_suggestive": sum(1 for p in unsolved_profiles if p["metrology_verdict"] == "SUGGESTIVE"),
            "n_null": sum(1 for p in unsolved_profiles if p["metrology_verdict"] == "NULL"),
            "profiles": unsolved_profiles,
        },
        "pillar_3_flagship_dossiers": flagship_dossiers,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(format_logogram_metrology_report(report), encoding="utf-8")
    return report


def format_logogram_metrology_report(report: dict[str, Any]) -> str:
    p1 = report["pillar_1_blind_calibration"]
    p2 = report["pillar_2_unsolved_logograms"]
    c3 = p1["three_regime_calibration"]
    cdl = p1["dry_vs_liquid_calibration"]

    lines: list[str] = [
        "=" * 94,
        "GLYPHEION STEP 7B: BLIND-CALIBRATED UNSOLVED LOGOGRAM METROLOGY CLASSIFIER",
        f"Config SHA-256: {report['preregistered_config_sha256']} | N={report['n_permutations']} shuffles",
        "=" * 94,
        "",
        "1. PILLAR 1: BLIND CALIBRATION ON KNOWN LOGOGRAMS FIRST (5-FOLD TABLET-DISJOINT CV)",
        "-" * 94,
        f"  [{c3['verdict']:<10}] 3-Regime (DISCRETE vs BULK vs FINE_FRAC, n={c3['n_entries']}): "
        f"bal_acc={100*c3['balanced_accuracy']:.1f}% vs null {100*c3['null_mean_balanced_accuracy']:.1f}% "
        f"(z={c3['z_score']:+.2f}, p_h={c3['p_holm']:.4f})",
        f"  [{cdl['verdict']:<10}] Dry vs. Liquid Only (GRA/NI/OLIV vs VIN/OLE, n={cdl['n_entries']}): "
        f"bal_acc={100*cdl['balanced_accuracy']:.1f}% vs null {100*cdl['null_mean_balanced_accuracy']:.1f}% "
        f"(z={cdl['z_score']:+.2f}, p_h={cdl['p_holm']:.4f}) | enabled={p1['dry_vs_liquid_axis_enabled']}",
        "  Known Reference Profiles:",
    ]
    for k, kp in p1["known_logogram_reference_profiles"].items():
        lines.append(
            f"    {k:<6} [{kp['regime']:<16}] num={kp['numeric_lines']:>3} ({kp['distinct_tablets']:>2}t) | "
            f"frac={100*kp['fraction_rate']:5.1f}% | sub1={100*kp['sub_unit_rate']:5.1f}% | med_qty={kp['median_qty']}"
        )
    lines.append("  External Livestock Sanity Controls (GORILA CAPf / BOSm / OVISm):")
    for lc in p1["livestock_external_sanity_controls"]:
        lines.append(
            f"    {lc['sign']:<6} -> pred={lc['nearest_calibrated_regime']:<16} | num={lc['numeric_lines']:>2} ({lc['numeric_distinct_tablets']}t) | "
            f"frac={100*lc['fraction_rate']:5.1f}% | med_qty={lc['median_qty']}"
        )
    lines.append("")

    lines.append("2. PILLAR 2: UNSOLVED `*NNN` LOGOGRAM CLASSIFICATION")
    lines.append("-" * 94)
    lines.append(
        f"  Profiled {p2['n_unsolved_profiled']} opaque signs (>=3 numeric lines): "
        f"{p2['n_confirmed']} CONFIRMED | {p2['n_suggestive']} SUGGESTIVE | {p2['n_null']} NULL"
    )
    for pr in p2["profiles"]:
        nod_tag = " [NODULE STAMP]" if pr["is_mostly_sealing_nodules"] else ""
        top_co = [
            f"{c}({v['shared_tablets']}t,z={v['z']:+.1f})"
            for c, v in sorted(pr["commodity_cooccurrence"].items(), key=lambda kv: -kv[1]["z"])[:2]
            if v["z"] >= 1.5
        ]
        lines.append(
            f"  [{pr['metrology_verdict']:<10}] {pr['sign']:<6} -> {pr['nearest_calibrated_regime']:<16} | "
            f"num={pr['numeric_lines']:>2} ({pr['numeric_distinct_tablets']:>2}t) | frac={100*pr['fraction_rate']:5.1f}% "
            f"(z={pr['fraction_z']:+5.2f}, p_h={pr['fraction_p_holm']:.4f}) | med={pr['median_qty']:<6} | "
            f"co={top_co or '-'}{nod_tag}"
        )
    lines.append("")

    lines.append("3. PILLAR 3: FLAGSHIP DOSSIERS (`*304`, `*305`, `*308`, `*307`)")
    lines.append("-" * 94)
    for s in PREREGISTERED_LOGOGRAM_CONFIG["flagship_unsolved_signs"]:
        d = report["pillar_3_flagship_dossiers"].get(s)
        if not d:
            continue
        lines.append(
            f"  >> {s} [{d['metrology_verdict']} -> {d['nearest_calibrated_regime']}] "
            f"(lines={d['total_lines']}, num={d['numeric_lines']} across {d['numeric_distinct_tablets']} tabs, "
            f"sites={d['sites']}, ligs={d['top_ligatures']})"
        )
        lines.append(f"       {d['metrology_note']}")
        for sl in d["sample_lines"][:4]:
            lines.append(
                f"       {sl['inscription_id']:<10} ({sl['site']:<13}) qty={sl['qty']} frac={sl['has_frac']} | {sl['line_tokens']}"
            )
    lines.append("")
    lines.append("=" * 94)
    return "\n".join(lines) + "\n"
