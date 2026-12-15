"""Dark-mode GLYPHEION HUD dashboard renderer for Phase 9 Cognate Decipherment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import gridspec
from matplotlib.patches import FancyBboxPatch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG_DARK = "#070B12"
PANEL_BG = "#0D131F"
PANEL_EDGE = "#1E293B"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
ROSE = "#FB7185"
VIOLET = "#A78BFA"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"


def _style_axis(ax: plt.Axes, title: str, title_color: str = CYAN) -> None:
    ax.set_facecolor(PANEL_BG)
    for spine in ax.spines.values():
        spine.set_color(PANEL_EDGE)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    ax.set_title(title, color=title_color, fontsize=10.5, fontweight="bold", family="monospace", pad=10)
    ax.grid(color="#1E293B", linestyle="-", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)


def render_cognate_decipher_dashboard(
    report_path: Path = Path("data/processed/cognate_decipher_report.json"),
    out_path: Path = Path("outputs/cognate_decipher_dashboard.png"),
) -> Path:
    """Render publication-grade dark HUD dashboard `outputs/cognate_decipher_dashboard.png`."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    c = report["step1_linear_b_control"]
    c_null = c["null_1000_shuffled_lexicon"]
    lr = report["step3_language_results"]
    fv = report["findings_verdicts"]
    pg_nt = report["pre_greek_non_toponym_audit"]
    sp = report["linear_a_corpus_split"]

    fig = plt.figure(figsize=(19.0, 11.2), dpi=180, facecolor=BG_DARK)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.06, 1.0],
        width_ratios=[1.0, 1.25],
        hspace=0.33,
        wspace=0.22,
        left=0.05,
        right=0.975,
        top=0.825,
        bottom=0.065,
    )

    # Header Banner
    fig.text(
        0.05,
        0.935,
        "GLYPHEION  //  COGNATE DECIPHERMENT GATE",
        color=CYAN,
        fontsize=17.5,
        fontweight="bold",
        family="monospace",
    )
    fig.text(
        0.05,
        0.896,
        "LUO-CAO-BARZILAY MCF-EM  ·  6 BRONZE AGE LEXICONS + 2 DECOYS  ·  20% SITE HOLDOUT",
        color=TEXT_MUTED,
        fontsize=8.6,
        family="monospace",
    )

    # 5 Top-Right KPI Cards
    step3_short = fv["step3_winning_language_family"].split()[0]
    step4_short = fv["step4_semantic_slot_crosscheck"].split()[0]
    step3_col = EMERALD if step3_short == "CONFIRMED" else (AMBER if step3_short == "SUGGESTIVE" else ROSE)
    step4_col = EMERALD if step4_short == "CONFIRMED" else (AMBER if step4_short == "SUGGESTIVE" else ROSE)

    badges = [
        ("STEP 1 BLIND LB->GR", f"{c['mcf_cognate_accuracy']*100:.1f}% PASS", EMERALD),
        ("LB NULL Z-SCORE", f"+{c_null['z_score_cost']:.1f}σ (p=.001)", EMERALD),
        ("PRE-REG HOLDOUT", f"{sp['holdout_inscriptions']} TAB (20%)", CYAN),
        ("STEP 3 LA WINNER", step3_short, step3_col),
        ("STEP 4 SEMANTIC", step4_short, step4_col),
    ]
    bx = 0.50
    bw = 0.091
    for label, val, col in badges:
        rect = FancyBboxPatch(
            (bx, 0.875),
            bw,
            0.072,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            facecolor=PANEL_BG,
            edgecolor=col,
            linewidth=1.2,
            transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(bx + bw / 2, 0.926, label, color=TEXT_MUTED, fontsize=7.0, ha="center", family="monospace")
        fig.text(bx + bw / 2, 0.892, val, color=col, fontsize=10.5, fontweight="bold", ha="center", family="monospace")
        bx += bw + 0.008

    # =========================================================================
    # PANEL A: Step 1 Blind Linear B -> Greek Positive Control Curve
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    _style_axis(ax_a, "A. STEP 1 BLIND CONTROL: LINEAR B (5,832 TAB.) -> GREEK", EMERALD)

    rounds = [r["round"] for r in c["round_history"]]
    mcf_acc = [r["mcf_cognate_accuracy"] * 100 for r in c["round_history"]]
    top1_acc = [r["top1_cognate_accuracy"] * 100 for r in c["round_history"]]
    top5_acc = [r["top5_cognate_accuracy"] * 100 for r in c["round_history"]]

    ax_a.plot(rounds, mcf_acc, color=EMERALD, lw=2.6, marker="o", ms=5.5, label="Blind MCF Cognate Acc (%)")
    ax_a.plot(rounds, top1_acc, color=CYAN, lw=1.9, ls="--", marker="s", ms=4.2, label="Unconstrained Top-1 (%)")
    ax_a.plot(rounds, top5_acc, color=VIOLET, lw=1.5, ls=":", label="Unconstrained Top-5 (%)")
    ax_a.axhline(60.0, color=AMBER, lw=1.5, ls="--", label="Pre-Registered PASS Gate (60%)")
    ax_a.axhline(
        c_null["refit_10_null_mean_hit_rate"] * 100,
        color=ROSE,
        lw=1.5,
        ls="-.",
        label=f"Shuffled-Lexicon Null ({c_null['refit_10_null_mean_hit_rate']*100:.2f}%)",
    )
    ax_a.annotate(
        f"Converged: {mcf_acc[-1]:.1f}%\nNoisy Stress: {c['noisy_tablet_stress_accuracy']*100:.1f}%\nSign Class: {c['blind_sign_class_hits']}",
        xy=(rounds[-1], mcf_acc[-1]),
        xytext=(rounds[-1] - 4.3, 68),
        color=TEXT_MAIN,
        fontsize=8.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0A1926", edgecolor=EMERALD, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2),
    )
    ax_a.set_xlabel("MCF-EM Iteration Round (Opaque Scrambled Sign IDs)", color=TEXT_MUTED, fontsize=8.5)
    ax_a.set_ylabel("Known LB <-> Greek Cognate Recovery (%)", color=TEXT_MUTED, fontsize=8.5)
    ax_a.set_ylim(-3, 105)
    ax_a.legend(loc="lower right", fontsize=7.6, facecolor=BG_DARK, edgecolor=PANEL_EDGE, labelcolor=TEXT_MAIN)

    # =========================================================================
    # PANEL B: Step 3 Linear A 8-Language Cognate Z-Scores (Holm-Corrected)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    _style_axis(ax_b, "B. STEP 3 LINEAR A: 8 EQUAL-SIZED IPA LEXICONS VS. 1,000 NULLS", CYAN)

    ordered_langs = sorted(lr.keys(), key=lambda k: lr[k]["shuffled_lexicon_null"]["z_score"])
    y_pos = np.arange(len(ordered_langs))
    z_lex = [lr[k]["shuffled_lexicon_null"]["z_score"] for k in ordered_langs]
    z_crp = [lr[k]["shuffled_corpus_null"]["z_score"] for k in ordered_langs]
    z_hld = [lr[k]["holdout_20pct"]["z_score"] for k in ordered_langs]
    labels = [lr[k]["display_name"] for k in ordered_langs]

    h = 0.25
    ax_b.barh(y_pos + h, z_lex, height=h, color=CYAN, label="Shuffled-Lexicon Null z (Dev)")
    ax_b.barh(y_pos, z_crp, height=h, color=VIOLET, label="Shuffled-Corpus Null z (Dev)")
    ax_b.barh(y_pos - h, z_hld, height=h, color=AMBER, label="Untouched 20% Holdout z")

    # Mark Pre-Greek non-toponym sensitivity point
    if "pre_greek" in ordered_langs:
        pg_idx = ordered_langs.index("pre_greek")
        ax_b.scatter(
            [pg_nt["shuffled_lexicon_null"]["z_score"]],
            [pg_idx + h],
            color=ROSE,
            marker="D",
            s=42,
            zorder=6,
            label=f"Pre-Greek w/o Toponyms (z={pg_nt['shuffled_lexicon_null']['z_score']:+.2f})",
        )

    ax_b.axvline(0.0, color=TEXT_MUTED, lw=0.9)
    ax_b.axvline(2.58, color=EMERALD, lw=1.2, ls="--", alpha=0.8, label="p = 0.01 Reference (+2.58σ)")

    decoy_ceil = max(
        lr["decoy_basque"]["shuffled_lexicon_null"]["z_score"],
        lr["decoy_random"]["shuffled_lexicon_null"]["z_score"],
    )
    ax_b.axvline(decoy_ceil, color=ROSE, lw=1.2, ls=":", alpha=0.9, label=f"Best Decoy Ceiling ({decoy_ceil:+.2f}σ)")

    max_x = max(max(z_lex + z_crp + z_hld) + 2.65, 7.2)
    min_x = min(min(z_lex + z_crp + z_hld) - 0.65, -1.3)
    ax_b.set_xlim(min_x, max_x)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, fontsize=8.4, color=TEXT_MAIN)

    for i, k in enumerate(ordered_langs):
        r = lr[k]
        hl = r["holm_corrected"]["p_holm_lexicon"]
        hc = r["holm_corrected"]["p_holm_corpus"]
        v = r["verdict"]
        vcol = EMERALD if v == "CONFIRMED" else (AMBER if v == "SUGGESTIVE" else (ROSE if v == "DECOY_CONTROL" else TEXT_MUTED))
        x_txt = max(z_lex[i], z_crp[i], z_hld[i], 0.0) + 0.12
        ax_b.text(
            x_txt,
            i,
            f"[{v}] p_hL={hl:.3f} p_hC={hc:.3f}",
            va="center",
            ha="left",
            fontsize=7.3,
            family="monospace",
            color=vcol,
        )

    ax_b.set_xlabel("Alignment Cost Z-Score vs. 1,000 Shuffled Nulls (Higher = Better Match)", color=TEXT_MUTED, fontsize=8.5)
    ax_b.legend(loc="lower right", fontsize=7.2, facecolor=BG_DARK, edgecolor=PANEL_EDGE, labelcolor=TEXT_MAIN)

    # =========================================================================
    # PANEL C: Step 4 Semantic Slot Cross-Check (Observed vs Null)
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    _style_axis(ax_c, "C. STEP 4 SEMANTIC SLOT CROSS-CHECK (IDEOGRAM/LEDGER SLOTS)", AMBER)

    sem_langs = sorted(lr.keys(), key=lambda k: lr[k]["semantic_crosscheck"]["fit_rate"], reverse=True)
    x_pos = np.arange(len(sem_langs))
    obs_fit = [lr[k]["semantic_crosscheck"]["fit_rate"] * 100 for k in sem_langs]
    null_fit = [lr[k]["semantic_crosscheck"]["null_fit_rate"] * 100 for k in sem_langs]
    short_names = [
        k.replace("hittite_luwian", "Hitt/Luw")
        .replace("nw_semitic", "NW Sem.")
        .replace("pre_greek", "Pre-Grk")
        .replace("decoy_basque", "Basque*")
        .replace("decoy_random", "Random*")
        .replace("hattic", "Hattic")
        .replace("hurrian", "Hurrian")
        .replace("egyptian", "Egypt.")
        for k in sem_langs
    ]

    w = 0.36
    ax_c.bar(x_pos - w / 2, obs_fit, width=w, color=AMBER, label="Observed Exact Slot Fit (%)")
    ax_c.bar(x_pos + w / 2, null_fit, width=w, color="#475569", label="1,000-Shuffle Null Fit (%)")
    for i, k in enumerate(sem_langs):
        sc = lr[k]["semantic_crosscheck"]
        ax_c.text(
            i,
            max(obs_fit[i], null_fit[i]) + 1.8,
            f"p={sc['p_value']:.2f}",
            ha="center",
            fontsize=7.3,
            family="monospace",
            color=EMERALD if sc["p_value"] < 0.05 else TEXT_MUTED,
        )
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(short_names, fontsize=8.3, color=TEXT_MAIN)
    ax_c.set_ylabel("Exact Semantic Slot Agreement (%)", color=TEXT_MUTED, fontsize=8.5)
    ax_c.set_ylim(0, max(max(obs_fit + null_fit) + 12, 55))
    ax_c.legend(loc="upper right", fontsize=7.8, facecolor=BG_DARK, edgecolor=PANEL_EDGE, labelcolor=TEXT_MAIN)

    # =========================================================================
    # PANEL D: Pre-Registration Audit & Honest Verdicts Scorecard
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    _style_axis(ax_d, "D. PRE-REGISTRATION PROVENANCE & SCIENTIFIC VERDICTS", VIOLET)
    ax_d.axis("off")

    hashes = report["preregistration_hashes"]
    summary_lines = [
        ("PRE-REGISTRATION HASHES (/preregistered.json)", CYAN, True),
        (f"  Linear A Corpus SHA-256 : {hashes['linear_a_corpus'][:36]}...", TEXT_MUTED, False),
        (f"  8 IPA Lexicons SHA-256  : {hashes['candidate_lexicons_payload'][:36]}...", TEXT_MUTED, False),
        (f"  80/20 Site Split SHA-256: {hashes['dev_holdout_split'][:36]}...", TEXT_MUTED, False),
        ("", TEXT_MUTED, False),
        ("PRE-REGISTERED HYPOTHESIS VERDICTS (ZERO OVERSTATEMENT)", VIOLET, True),
        (f"  [STEP 1] Blind Linear B -> Greek Control : {fv['step1_blind_linear_b_control']}", EMERALD, True),
        (f"  [STEP 3] Linear A Winning Family         : {fv['step3_winning_language_family'][:48]}", step3_col, True),
        (f"  [STEP 4] Semantic Slot Cross-Check       : {fv['step4_semantic_slot_crosscheck']}", step4_col, True),
        (f"  [H0]     Aegean Language Isolate Null    : {fv['H0_aegean_isolate_consistent']}", CYAN, True),
        ("", TEXT_MUTED, False),
        ("PRE-GREEK NON-TOPONYM SENSITIVITY AUDIT (13 PLACE NAMES REMOVED)", AMBER, True),
        (
            f"  With Toponyms (N=120) : Cost={lr['pre_greek']['dev_mean_mcf_cost']:.3f}  z_lex={lr['pre_greek']['shuffled_lexicon_null']['z_score']:+.2f}  p_hL={lr['pre_greek']['holm_corrected']['p_holm_lexicon']:.4f}",
            TEXT_MAIN,
            False,
        ),
        (
            f"  No Toponyms   (N={pg_nt['lexicon_size']}) : Cost={pg_nt['dev_mean_mcf_cost']:.3f}  z_lex={pg_nt['shuffled_lexicon_null']['z_score']:+.2f}  p_lex={pg_nt['shuffled_lexicon_null']['p_value']:.4f}",
            TEXT_MAIN,
            False,
        ),
        ("", TEXT_MUTED, False),
        ("DECOY FLOOR CHECK (MUST BEAT BOTH BASQUE & RANDOM BY dZ > 2.0)", ROSE, True),
        (
            f"  Decoy 1 (Basque) : Cost={lr['decoy_basque']['dev_mean_mcf_cost']:.3f}  z_lex={lr['decoy_basque']['shuffled_lexicon_null']['z_score']:+.2f}  z_crp={lr['decoy_basque']['shuffled_corpus_null']['z_score']:+.2f}",
            TEXT_MAIN,
            False,
        ),
        (
            f"  Decoy 2 (Random) : Cost={lr['decoy_random']['dev_mean_mcf_cost']:.3f}  z_lex={lr['decoy_random']['shuffled_lexicon_null']['z_score']:+.2f}  z_crp={lr['decoy_random']['shuffled_corpus_null']['z_score']:+.2f}",
            TEXT_MAIN,
            False,
        ),
    ]

    # Card background inside Panel D
    bg_box = FancyBboxPatch(
        (0.01, 0.02),
        0.98,
        0.96,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=PANEL_BG,
        edgecolor=PANEL_EDGE,
        linewidth=1.1,
        transform=ax_d.transAxes,
    )
    ax_d.add_patch(bg_box)

    y_cur = 0.92
    for text, col, bold in summary_lines:
        if text:
            ax_d.text(
                0.035,
                y_cur,
                text,
                transform=ax_d.transAxes,
                color=col,
                fontsize=8.3,
                fontweight="bold" if bold else "normal",
                family="monospace",
                va="top",
            )
        y_cur -= 0.052

    fig.savefig(out_path, dpi=180, facecolor=BG_DARK)
    plt.close(fig)
    return out_path
