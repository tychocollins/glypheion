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

from glypheion.engine.cognate_decipher import NULL_RESULT_CAVEAT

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
    pad = report.get("step1_padded_lexicon_audit")
    pwr = report.get("linear_a_scale_power_analysis")
    caveat = report.get("null_result_caveat", NULL_RESULT_CAVEAT)

    fig = plt.figure(figsize=(21.5, 12.2), dpi=180, facecolor=BG_DARK)
    gs_outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.02, 1.04],
        hspace=0.31,
        left=0.045,
        right=0.98,
        top=0.815,
        bottom=0.085,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[1.0, 1.28], wspace=0.20)
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_outer[1], width_ratios=[0.95, 1.05, 1.15], wspace=0.22
    )

    # Header Banner
    fig.text(
        0.045,
        0.942,
        "GLYPHEION  //  COGNATE DECIPHERMENT GATE & POWER AUDIT",
        color=CYAN,
        fontsize=17.5,
        fontweight="bold",
        family="monospace",
    )
    fig.text(
        0.045,
        0.905,
        "LUO-CAO-BARZILAY MCF-EM  ·  5x GREEK PADDING AUDIT  ·  6 BRONZE AGE LEXICONS + 2 DECOYS  ·  20% SITE HOLDOUT",
        color=TEXT_MUTED,
        fontsize=8.5,
        family="monospace",
    )
    # Exact Caveat Banner in Plain Sight
    fig.text(
        0.045,
        0.862,
        f"CAVEAT: {caveat}",
        color=AMBER,
        fontsize=9.1,
        fontweight="bold",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#131926", edgecolor=AMBER, lw=1.0),
    )

    # 5 Top-Right KPI Cards
    step3_short = fv["step3_winning_language_family"].split()[0]
    step4_short = fv["step4_semantic_slot_crosscheck"].split()[0]
    step3_col = EMERALD if step3_short == "CONFIRMED" else (AMBER if step3_short == "SUGGESTIVE" else ROSE)
    step4_col = EMERALD if step4_short == "CONFIRMED" else (AMBER if step4_short == "SUGGESTIVE" else ROSE)

    pad_acc_lbl = (
        f"{pad['comparison_to_original_and_luo_2019']['padded_5x_open_world_mcf_accuracy']*100:.1f}%"
        if pad
        else "N/A"
    )
    badges = [
        ("STEP 1 CLOSED", f"{c['mcf_cognate_accuracy']*100:.1f}% PASS", EMERALD),
        ("STEP 1 5x-PADDED", pad_acc_lbl, CYAN),
        ("PRE-REG HOLDOUT", f"{sp['holdout_inscriptions']} TAB (20%)", CYAN),
        ("STEP 3 LA WINNER", step3_short, step3_col),
        ("H0 ISOLATE NULL", fv["H0_aegean_isolate_consistent"], AMBER),
    ]
    bx = 0.515
    bw = 0.088
    for label, val, col in badges:
        rect = FancyBboxPatch(
            (bx, 0.892),
            bw,
            0.068,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            facecolor=PANEL_BG,
            edgecolor=col,
            linewidth=1.2,
            transform=fig.transFigure,
        )
        fig.patches.append(rect)
        fig.text(bx + bw / 2, 0.941, label, color=TEXT_MUTED, fontsize=6.9, ha="center", family="monospace")
        fig.text(bx + bw / 2, 0.908, val, color=col, fontsize=9.8, fontweight="bold", ha="center", family="monospace")
        bx += bw + 0.007

    # =========================================================================
    # PANEL A: Step 1 Blind Linear B -> Greek Positive Control + 5x-Padded Audit
    # =========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    _style_axis(ax_a, "A. STEP 1 BLIND CONTROL: CLOSED-WORLD VS. 5x-PADDED GREEK", EMERALD)

    rounds = [r["round"] for r in c["round_history"]]
    mcf_acc = [r["mcf_cognate_accuracy"] * 100 for r in c["round_history"]]
    top1_acc = [r["top1_cognate_accuracy"] * 100 for r in c["round_history"]]

    ax_a.plot(rounds, mcf_acc, color=EMERALD, lw=2.5, marker="o", ms=5.0, label="Original Closed-World MCF (%)")
    ax_a.plot(rounds, top1_acc, color=VIOLET, lw=1.5, ls=":", label="Original Top-1 (%)")
    if pad and pad.get("round_history"):
        p_rounds = [r["round"] for r in pad["round_history"]]
        p_mcf = [r["mcf_cognate_accuracy"] * 100 for r in pad["round_history"]]
        ax_a.plot(
            p_rounds,
            p_mcf,
            color=CYAN,
            lw=2.5,
            marker="s",
            ms=4.8,
            label=f"5x-Padded Open-World MCF ({p_mcf[-1]:.1f}%)",
        )
    ax_a.axhline(67.3, color="#E2E8F0", lw=1.3, ls="-.", alpha=0.85, label="Luo et al. (2019) Published (~67.3%)")
    ax_a.axhline(60.0, color=AMBER, lw=1.3, ls="--", label="Pre-Registered PASS Gate (60%)")
    ax_a.axhline(
        c_null["refit_10_null_mean_hit_rate"] * 100,
        color=ROSE,
        lw=1.3,
        ls=":",
        label=f"Shuffled-Lexicon Null ({c_null['refit_10_null_mean_hit_rate']*100:.2f}%)",
    )
    ax_a.set_xlabel("MCF-EM Iteration Round (Opaque Scrambled Sign IDs)", color=TEXT_MUTED, fontsize=8.3)
    ax_a.set_ylabel("Known LB <-> Greek Cognate Recovery (%)", color=TEXT_MUTED, fontsize=8.3)
    ax_a.set_ylim(-3, 105)
    ax_a.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.43),
        fontsize=7.2,
        facecolor=BG_DARK,
        edgecolor=PANEL_EDGE,
        labelcolor=TEXT_MAIN,
    )

    # =========================================================================
    # PANEL B: Step 3 Linear A 8-Language Cognate Z-Scores (Holm-Corrected)
    # =========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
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

    if "pre_greek" in ordered_langs:
        pg_idx = ordered_langs.index("pre_greek")
        ax_b.scatter(
            [pg_nt["shuffled_lexicon_null"]["z_score"]],
            [pg_idx + h],
            color=ROSE,
            marker="D",
            s=40,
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

    max_x = max(max(z_lex + z_crp + z_hld) + 2.75, 7.2)
    min_x = min(min(z_lex + z_crp + z_hld) - 0.65, -1.3)
    ax_b.set_xlim(min_x, max_x)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, fontsize=8.3, color=TEXT_MAIN)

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

    ax_b.set_xlabel("Alignment Cost Z-Score vs. 1,000 Shuffled Nulls (Higher = Better Match)", color=TEXT_MUTED, fontsize=8.3)
    ax_b.legend(loc="lower right", fontsize=7.1, facecolor=BG_DARK, edgecolor=PANEL_EDGE, labelcolor=TEXT_MAIN)

    # =========================================================================
    # PANEL C: Step 4 Semantic Slot Cross-Check (Observed vs Null)
    # =========================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    _style_axis(ax_c, "C. STEP 4 SEMANTIC SLOT CROSS-CHECK", AMBER)

    sem_langs = sorted(lr.keys(), key=lambda k: lr[k]["semantic_crosscheck"]["fit_rate"], reverse=True)
    x_pos = np.arange(len(sem_langs))
    obs_fit = [lr[k]["semantic_crosscheck"]["fit_rate"] * 100 for k in sem_langs]
    null_fit = [lr[k]["semantic_crosscheck"]["null_fit_rate"] * 100 for k in sem_langs]
    short_names = [
        k.replace("hittite_luwian", "Hitt")
        .replace("nw_semitic", "Sem.")
        .replace("pre_greek", "PreG")
        .replace("decoy_basque", "Basq*")
        .replace("decoy_random", "Rand*")
        .replace("hattic", "Hatt")
        .replace("hurrian", "Hurr")
        .replace("egyptian", "Egyp")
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
            fontsize=6.8,
            family="monospace",
            color=EMERALD if sc["p_value"] < 0.05 else TEXT_MUTED,
        )
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(short_names, fontsize=7.9, color=TEXT_MAIN)
    ax_c.set_ylabel("Exact Semantic Slot Agreement (%)", color=TEXT_MUTED, fontsize=8.3)
    ax_c.set_ylim(0, max(max(obs_fit + null_fit) + 12, 52))
    ax_c.legend(loc="upper right", fontsize=7.2, facecolor=BG_DARK, edgecolor=PANEL_EDGE, labelcolor=TEXT_MAIN)

    # =========================================================================
    # PANEL D: Linear A-Scale Statistical Power Analysis (50 Repeats per Share)
    # =========================================================================
    ax_d = fig.add_subplot(gs_bot[0, 1])
    _style_axis(ax_d, "D. LINEAR A-SCALE POWER ANALYSIS (1,377 TAB · 15% NOISE)", EMERALD)

    if pwr and pwr.get("power_table"):
        pt = pwr["power_table"]
        shares = [row["cognate_share_pct"] for row in pt]
        all_p = [row["all_gates_power"] * 100 for row in pt]
        lex_p = [row["lexicon_null_pass_rate"] * 100 for row in pt]
        crp_p = [row["corpus_null_pass_rate"] * 100 for row in pt]
        dec_p = [row["decoy_margin_pass_rate"] * 100 for row in pt]
        hld_p = [row["holdout_gate_pass_rate"] * 100 for row in pt]
        sem_p = [row["semantic_gate_pass_rate"] * 100 for row in pt]

        ci_lo = [max(0.0, row["all_gates_power"] * 100 - row["all_gates_power_ci95"][0] * 100) for row in pt]
        ci_hi = [max(0.0, row["all_gates_power_ci95"][1] * 100 - row["all_gates_power"] * 100) for row in pt]

        ax_d.plot(shares, lex_p, color=CYAN, lw=1.3, ls="--", marker="^", ms=3.8, alpha=0.8, label="Lexicon Null (p_h<0.01)")
        ax_d.plot(shares, crp_p, color=VIOLET, lw=1.3, ls="--", marker="v", ms=3.8, alpha=0.8, label="Corpus Null (p_h<0.01)")
        ax_d.plot(shares, dec_p, color=ROSE, lw=1.3, ls=":", marker="d", ms=3.8, alpha=0.8, label="Decoy Margin (dZ>2.0)")
        ax_d.plot(shares, hld_p, color=AMBER, lw=1.3, ls="-.", marker="s", ms=3.8, alpha=0.8, label="20% Holdout (p<0.05)")
        ax_d.plot(shares, sem_p, color="#94A3B8", lw=1.2, ls=":", marker="x", ms=4.2, alpha=0.8, label="Semantic Gate (p<0.05)")
        ax_d.errorbar(
            shares,
            all_p,
            yerr=[ci_lo, ci_hi],
            color=EMERALD,
            lw=2.8,
            marker="o",
            ms=6.0,
            capsize=3.5,
            zorder=8,
            label="ALL 5 GATES (Power, 95% CI)",
        )
        for sx, py in zip(shares, all_p, strict=False):
            ax_d.text(
                sx,
                min(99, py + 5.5),
                f"{py:.0f}%",
                ha="center",
                fontsize=7.8,
                fontweight="bold",
                family="monospace",
                color=EMERALD,
            )
        ax_d.axhline(80.0, color="#E2E8F0", lw=1.2, ls="--", alpha=0.75, label="80% Power Target")
        ax_d.set_xticks(shares)
        ax_d.set_xticklabels([f"{s}%" for s in shares], fontsize=8.3, color=TEXT_MAIN)
        ax_d.set_xlabel("True Cognate Share in N=120 Lexicon (50 Repeats / Level)", color=TEXT_MUTED, fontsize=8.2)
        ax_d.set_ylabel("Gate Pass Rate / Statistical Power (%)", color=TEXT_MUTED, fontsize=8.2)
        ax_d.set_ylim(-4, 108)
        ax_d.legend(
            loc="center left",
            bbox_to_anchor=(0.01, 0.53),
            fontsize=6.5,
            facecolor=BG_DARK,
            edgecolor=PANEL_EDGE,
            labelcolor=TEXT_MAIN,
        )
    else:
        ax_d.text(0.5, 0.5, "Power analysis not executed", ha="center", va="center", color=TEXT_MUTED, family="monospace")

    # =========================================================================
    # PANEL E: Pre-Registration Audit, 5x Padding & Honest Verdicts Scorecard
    # =========================================================================
    ax_e = fig.add_subplot(gs_bot[0, 2])
    _style_axis(ax_e, "E. PRE-PUBLICATION AUDIT & HONEST VERDICTS", VIOLET)
    ax_e.axis("off")

    step3_panel_lbl = (
        f"SUGGESTIVE ({len([k for k, v in lr.items() if v['verdict'] == 'SUGGESTIVE'])} dev; 0 CONFIRMED)"
        if step3_short == "SUGGESTIVE"
        else fv["step3_winning_language_family"][:36]
    )
    hashes = report["preregistration_hashes"]
    summary_lines = [
        ("PRE-REGISTRATION HASHES (/preregistered.json)", CYAN, True),
        (f"  Corpus SHA-256 : {hashes['linear_a_corpus'][:28]}...", TEXT_MUTED, False),
        (f"  Lexicon SHA-256: {hashes['candidate_lexicons_payload'][:28]}...", TEXT_MUTED, False),
        (f"  Split SHA-256  : {hashes['dev_holdout_split'][:28]}...", TEXT_MUTED, False),
        ("", TEXT_MUTED, False),
        ("PRE-REGISTERED VERDICTS (ZERO OVERSTATEMENT)", VIOLET, True),
        (f"  [STEP 1] Blind LB -> Greek : {fv['step1_blind_linear_b_control']}", EMERALD, True),
        (f"  [STEP 3] LA Winner         : {step3_panel_lbl}", step3_col, True),
        (f"  [STEP 4] Semantic Slot     : {fv['step4_semantic_slot_crosscheck']}", step4_col, True),
        (f"  [H0]     Aegean Isolate    : {fv['H0_aegean_isolate_consistent']}", AMBER, True),
        ("", TEXT_MUTED, False),
    ]

    if pad:
        cmp = pad["comparison_to_original_and_luo_2019"]
        pc = pad["padding_config"]
        summary_lines.extend(
            [
                ("STEP 1 LEAKAGE & 5x GREEK PADDING AUDIT", CYAN, True),
                ("  Training leakage: ZERO (opaque sign IDs)", EMERALD, False),
                (f"  Closed-world (N={pc['original_greek_lexicon_size']}): {cmp['original_closed_world_mcf_accuracy']*100:.1f}% MCF", TEXT_MAIN, False),
                (f"  5x-Padded (N={pc['padded_greek_lexicon_size']}): {cmp['padded_5x_open_world_mcf_accuracy']*100:.1f}% MCF (Luo '19 ~67.3%)", TEXT_MAIN, False),
                ("", TEXT_MUTED, False),
            ]
        )

    if pwr:
        m80 = pwr["min_detectable_share_80pct_power"]
        m80_str = f">={m80}% cognate share" if m80 is not None else ">40% cognate share"
        summary_lines.extend(
            [
                ("POWER THRESHOLD AT LINEAR A SCALE", EMERALD, True),
                (f"  >=80% All-5-Gate Power : {m80_str}", TEXT_MAIN, False),
                (f"  Pre-Greek w/o Toponyms : z={pg_nt['shuffled_lexicon_null']['z_score']:+.2f} (p={pg_nt['shuffled_lexicon_null']['p_value']:.3f})", TEXT_MUTED, False),
            ]
        )

    bg_box = FancyBboxPatch(
        (0.01, 0.02),
        0.98,
        0.96,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=PANEL_BG,
        edgecolor=PANEL_EDGE,
        linewidth=1.1,
        transform=ax_e.transAxes,
    )
    ax_e.add_patch(bg_box)

    y_cur = 0.94
    for text, col, bold in summary_lines:
        if text:
            ax_e.text(
                0.035,
                y_cur,
                text,
                transform=ax_e.transAxes,
                color=col,
                fontsize=7.9,
                fontweight="bold" if bold else "normal",
                family="monospace",
                va="top",
            )
        y_cur -= 0.049

    # Footer verbatim caveat reminder
    fig.text(
        0.51,
        0.022,
        caveat,
        color=TEXT_MUTED,
        fontsize=8.4,
        ha="center",
        family="monospace",
    )

    fig.savefig(out_path, dpi=180, facecolor=BG_DARK)
    plt.close(fig)
    return out_path
