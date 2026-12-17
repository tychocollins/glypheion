"""GLYPHEION command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="glypheion",
    help="Strictly empirical computational decipherment & tablet-vision engine for Aegean scripts.",
    no_args_is_help=True,
)
benchmark_app = typer.Typer(help="Blind ground-truth verification benchmarks.")
app.add_typer(benchmark_app, name="benchmark")

console = Console()


@app.command("ingest")
def cmd_ingest(
    data_dir: Annotated[Path, typer.Option(help="Root data directory.")] = Path("data"),
    skip_clone: Annotated[bool, typer.Option(help="Skip git clone if repos already exist.")] = False,
) -> None:
    """Phase 1: Download and normalize Linear A & Linear B open GitHub corpora."""
    from glypheion.data.ingest import run_ingestion

    console.print("[bold cyan]GLYPHEION Phase 1:[/bold cyan] Open-Corpus Ingestion...")
    summary = run_ingestion(data_dir=data_dir, skip_clone=skip_clone)

    table = Table(title="Normalized Aegean Script Corpus Statistics")
    table.add_column("Metric", style="cyan")
    table.add_column("Linear B (Control)", justify="right", style="green")
    table.add_column("Linear A (Target)", justify="right", style="magenta")

    lb = summary["linear_b"]
    la = summary["linear_a"]
    table.add_row("Inscriptions / Tablets", f"{lb['inscriptions']:,}", f"{la['inscriptions']:,}")
    table.add_row("Unique Translit Signs", f"{lb['unique_syllabograms']:,}", f"{la['unique_signs']:,}")
    table.add_row("Unique Unicode Glyphs", f"{lb['unique_unicode_glyphs']:,}", f"{la['unique_unicode_glyphs']:,}")
    table.add_row("Total Tokens", f"{lb['total_tokens']:,}", f"{la['total_tokens']:,}")
    table.add_row("Damaged / Lacuna Tokens", f"{lb['damaged_tokens']:,}", f"{la['damaged_tokens']:,}")
    table.add_row("Inscriptions w/ Images", f"{lb['images_available']:,}", f"{la['inscriptions_with_images']:,}")
    table.add_row("Mapped Glyph Boxes", "—", f"{la['mapped_glyph_images']:,} images")
    table.add_row(
        "Cross-Check Overlap",
        f"InsiderPhD: {lb['insiderphd_cross_check']['tablets_csv_rows']:,} tablets",
        f"Kaphtor: {la['kaphtor_cross_check']['reconciled_overlap']:,}/{la['kaphtor_cross_check']['kaphtor_inscriptions']:,}",
    )
    console.print(table)
    console.print(f"[dim]Saved normalized Parquet/JSONL datasets to {data_dir / 'processed'}[/dim]")


@benchmark_app.command("linear-b")
def cmd_benchmark_linear_b(
    data_dir: Annotated[Path, typer.Option(help="Root data directory.")] = Path("data"),
    metrics_dir: Annotated[Path, typer.Option(help="Output directory for JSON scorecard.")] = Path("metrics"),
    n_permutations: Annotated[int, typer.Option(help="Number of null-hypothesis shuffles.")] = 1000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Phase 2: Blind Kober's Triplets & Ventris CV Grid verification gate on Linear B."""
    from glypheion.benchmarks.blind_kober_ventris import run_blind_benchmark

    console.print("[bold cyan]GLYPHEION Phase 2:[/bold cyan] Blind Linear B Verification Gate (ZERO phonetic labels)...")
    report = run_blind_benchmark(
        corpus_path=data_dir / "processed" / "linear_b.jsonl",
        metrics_dir=metrics_dir,
        n_permutations=n_permutations,
        seed=seed,
    )
    console.print(json.dumps(report["summary"], indent=2))


@app.command("analyze")
def cmd_analyze(
    data_dir: Annotated[Path, typer.Option(help="Root data directory.")] = Path("data"),
    metrics_dir: Annotated[Path, typer.Option(help="Output directory for analysis JSON.")] = Path("metrics"),
    n_permutations: Annotated[int, typer.Option(help="Permutations for allograph significance gate.")] = 1000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Phase 3: Run Linear A allograph discovery, lacuna inpainter, and ledger solver."""
    from glypheion.engine.accounting import run_accounting_analysis
    from glypheion.engine.allograph import run_allograph_discovery
    from glypheion.engine.inpaint import run_lacuna_inpainting

    corpus_path = data_dir / "processed" / "linear_a.jsonl"
    boxes_path = data_dir / "processed" / "linear_a_glyph_boxes.json"
    images_root = data_dir / "raw" / "mwenge_lineara_xyz"

    console.print("[bold cyan]GLYPHEION Phase 3.1:[/bold cyan] Visual + Contextual Allograph Discovery...")
    allo = run_allograph_discovery(
        corpus_path=corpus_path,
        glyph_boxes_path=boxes_path,
        images_root=images_root,
        metrics_dir=metrics_dir,
        n_permutations=n_permutations,
        seed=seed,
    )
    console.print(
        f"  Evaluated {allo['summary']['signs_analyzed']} signs "
        f"({allo['summary']['signs_with_visual_crops']} with real carved crops) -> "
        f"{allo['summary']['significant_candidates']} significant allograph candidates (p < 0.01)"
    )

    console.print("[bold cyan]GLYPHEION Phase 3.2:[/bold cyan] Broken Tablet Lacuna Restoration...")
    inp = run_lacuna_inpainting(
        corpus_path=corpus_path,
        metrics_dir=metrics_dir,
        seed=seed,
    )
    console.print(
        f"  Held-out Top-1: {inp['summary']['held_out_top1_accuracy']:.1%} | "
        f"Top-5: {inp['summary']['held_out_top5_accuracy']:.1%} "
        f"(model: {inp['summary']['model_type']})"
    )

    console.print("[bold cyan]GLYPHEION Phase 3.3:[/bold cyan] Minoan Ledger Constraint Solver...")
    acc = run_accounting_analysis(
        corpus_path=corpus_path,
        metrics_dir=metrics_dir,
    )
    console.print(
        f"  Parsed {acc['summary']['total_ledger_tablets']} KU-RO/KI-RO ledger tablets | "
        f"Exact sum matches: {acc['summary']['exact_sum_matches']} | "
        f"Solved missing/damaged entries: {acc['summary']['solved_missing_entries']}"
    )


@app.command("bridge")
def cmd_bridge(
    data_dir: Annotated[Path, typer.Option(help="Root data directory.")] = Path("data"),
    n_permutations: Annotated[int, typer.Option(help="Null-hypothesis shuffles.")] = 1000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Phase 5: Cross-Corpus Stem, Minoan Affix & Linear A <-> Linear B Bridge Engine."""
    from glypheion.engine.cross_reference import run_cross_reference

    console.print("[bold cyan]GLYPHEION Phase 5:[/bold cyan] Cross-Corpus Stem, Affix & Linear B Bridge...")
    res = run_cross_reference(
        la_corpus_path=data_dir / "processed" / "linear_a.jsonl",
        lb_corpus_path=data_dir / "processed" / "linear_b.jsonl",
        out_path=data_dir / "processed" / "linear_a_bridge.json",
        n_permutations=n_permutations,
        seed=seed,
    )
    bs = res["linear_a_b_bridge"]["summary"]
    afs = res["minoan_affixes"]["summary"]
    ins = res["internal_network"]["summary"]
    console.print(
        f"  HT 13 words w/ external matches: {ins['ht13_words_with_external_matches']}/7 | "
        f"HT co-occurring pairs: {ins['recurring_ht_word_pairs_ge2']} | "
        f"Suffix z=+{afs['global_suffix_z_score']}σ (p={afs['global_suffix_p_value']}) | "
        f"Tier-1 exact >=3 anchors: {bs['tier1_exact_ge3_matches']} "
        f"(Cretan z=+{bs['tier1_cretan_z_score']}σ, p={bs['tier1_cretan_p_value']})"
    )


@app.command("decipher")
def cmd_decipher(
    data_dir: Annotated[Path, typer.Option(help="Root data directory.")] = Path("data"),
    n_permutations: Annotated[int, typer.Option(help="Null-hypothesis shuffles.")] = 2000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Phase 6: Deep Structural Decipherment (Za Libation MSA, 5-Stratum Semantics, Typology)."""
    from glypheion.engine.deep_decipher import run_deep_decipherment

    console.print("[bold cyan]GLYPHEION Phase 6:[/bold cyan] Deep Structural Decipherment (N=2,000 gates)...")
    res = run_deep_decipherment(
        la_corpus_path=data_dir / "processed" / "linear_a.jsonl",
        lb_corpus_path=data_dir / "processed" / "linear_b.jsonl",
        out_path=data_dir / "processed" / "linear_a_deep_decipher.json",
        n_permutations=n_permutations,
        seed=seed,
    )
    ls = res["libation_formula_msa"]["summary"]
    ss = res["semantic_anchor_test"]["summary"]
    ti = res["typological_fingerprint"]["linear_a_invariants"]
    top_t = res["typological_fingerprint"]["typological_rankings"][0]
    console.print(
        f"  Za MSA aligned: {ls['aligned_formula_inscriptions']} inscriptions "
        f"(order concordance {ls['order_concordance_observed']:.1%}, z=+{ls['order_concordance_z_score']}σ, p={ls['order_concordance_p_value']}) | "
        f"Best semantic stratum: {ss['best_stratum']} (p={ss['best_p_value']}) | "
        f"Vowel harmony p={ti['vowel_harmony_p_value']} | Redup z={ti['cv_reduplication_z_score']:+.2f}σ (p={ti['cv_reduplication_p_value']}) | "
        f"Closest typological fit: {top_t['language']} (d={top_t['euclidean_distance']})"
    )


@app.command("lexicon")
def cmd_lexicon(
    data_dir: Annotated[Path, typer.Option(help="Root data directory.")] = Path("data"),
    n_permutations: Annotated[int, typer.Option(help="Null-hypothesis shuffles.")] = 2000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Phase 7: MDL Minoan Grammar, Functional Header Physics, Phonetic Recalibration & Lexicon."""
    from glypheion.engine.minoan_lexicon import run_minoan_lexicon_pipeline

    console.print("[bold cyan]GLYPHEION Phase 7:[/bold cyan] Minoan Grammar, Headers & Phonetic Recalibration...")
    res = run_minoan_lexicon_pipeline(
        la_corpus_path=data_dir / "processed" / "linear_a.jsonl",
        lb_corpus_path=data_dir / "processed" / "linear_b.jsonl",
        out_path=data_dir / "processed" / "minoan_lexicon_and_grammar.json",
        n_permutations=n_permutations,
        seed=seed,
    )
    au = res["pregreek_non_toponym_audit"]["pregreek_audit_summary"]
    hs = res["functional_headers"]["summary"]
    ms = res["mdl_grammar_paradigms"]["summary"]
    ps = res["phonetic_shift_recalibration"]["loocv_recalibration"]
    console.print(
        f"  Pre-Greek Non-Toponym p={au['pure_vocab_p']} (z={au['pure_vocab_z']:+.2f}σ) | "
        f"HT 13 KA-U-DE-TA -> {hs['ht13_ka_u_de_ta_class']} (cluster p={hs['cluster_p_value']}) | "
        f"MDL gain={ms['mdl_compression_gain_bits']}b (z={ms['mdl_z_score']:+.2f}σ, p={ms['mdl_p_value']}) | "
        f"LOOCV ΔLL={ps['delta_log_likelihood']:+.2f} (p={ps['loocv_p_value']}) | "
        f"Lexicon: {res['empirical_minoan_lexicon']['entry_count']} entries"
    )


@app.command("bedrock")
def cmd_bedrock(
    la_corpus: Annotated[
        Path, typer.Option(help="Processed Linear A JSONL.")
    ] = Path("data/processed/linear_a.jsonl"),
    lb_corpus: Annotated[
        Path, typer.Option(help="Processed Linear B JSONL.")
    ] = Path("data/processed/linear_b.jsonl"),
    out_path: Annotated[
        Path, typer.Option(help="Output Phase 8 JSON.")
    ] = Path("data/processed/linear_a_bedrock.json"),
    n_permutations: Annotated[int, typer.Option(help="Monte Carlo shuffles.")] = 2000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Phase 8: Exhaustive Bedrock Decipherment (Wanderwort split, CHIC bridge, HT economy, Shannon ceiling)."""
    from glypheion.engine.bedrock import run_bedrock_pipeline

    console.print("[bold cyan]GLYPHEION Phase 8:[/bold cyan] Exhaustive Bedrock Decipherment...")
    res = run_bedrock_pipeline(
        la_corpus_path=la_corpus,
        lb_corpus_path=lb_corpus,
        out_path=out_path,
        n_permutations=n_permutations,
        seed=seed,
    )
    lw = res["loanword_vs_isolate_split"]
    bt = lw["trade_vessel_results"][0] if lw["trade_vessel_results"] else {}
    bc = lw["core_ritual_results"][0] if lw["core_ritual_results"] else {}
    ch = res["cretan_hieroglyphic_bridge"]["graphic_homomorph_continuity_test"]
    ec = res["hagia_triada_palace_economy"]["summary"]
    sh = res["shannon_decipherability_ceiling"]["fitted_learning_law"]
    console.print(
        f"  Trade best={bt.get('stratum')} (z={bt.get('z_score', 0):+.2f}σ, p={bt.get('p_value', 1):.4f}) vs "
        f"Core best={bc.get('stratum')} (p={bc.get('p_value', 1):.4f}) | "
        f"CHIC->LA exact={ch['observed_exact_collisions']} (z={ch['exact_z_score']:+.2f}σ, p={ch['exact_p_value']:.4f}) | "
        f"HT KI-RO traced={ec['kiro_entities_traced_cross_tablet']} | "
        f"Shannon LA-matched acc={sh['empirical_acc_at_la_tokens']:.1%}, 85% gate={sh['threshold_85_tokens']} tok"
    )


@app.command("render")
def cmd_render(
    data_dir: Annotated[Path, typer.Option(help="Root data directory.")] = Path("data"),
    metrics_dir: Annotated[Path, typer.Option(help="Metrics directory.")] = Path("metrics"),
    outputs_dir: Annotated[Path, typer.Option(help="Output visual artifacts directory.")] = Path("outputs"),
    demo_dir: Annotated[Path, typer.Option(help="Standalone demo directory.")] = Path("demo"),
) -> None:
    """Phase 4: Generate dark-mode visual artifacts (validation grid, HT 13 overlay, 3D galaxy)."""
    from glypheion.viz.render_demo import render_all_artifacts

    console.print("[bold cyan]GLYPHEION Phase 4:[/bold cyan] Generating Visual Artifacts...")
    paths = render_all_artifacts(
        data_dir=data_dir,
        metrics_dir=metrics_dir,
        outputs_dir=outputs_dir,
        demo_dir=demo_dir,
    )
    for name, p in paths.items():
        console.print(f"  [green]✓[/green] {name}: {p}")


@app.command("report")
def cmd_report(
    metrics_dir: Annotated[Path, typer.Option(help="Metrics directory.")] = Path("metrics"),
    outputs_dir: Annotated[Path, typer.Option(help="Outputs directory.")] = Path("outputs"),
) -> None:
    """Print complete empirical readout tables across Phases 2, 3, and 4."""
    lb = json.loads((metrics_dir / "linear_b_blind_report.json").read_text(encoding="utf-8"))
    allo = json.loads((metrics_dir / "linear_a_allographs.json").read_text(encoding="utf-8"))
    inp = json.loads((metrics_dir / "linear_a_inpaint.json").read_text(encoding="utf-8"))
    acc = json.loads((metrics_dir / "linear_a_accounting.json").read_text(encoding="utf-8"))

    # 1. Phase 2 Blind Benchmarks
    t1 = Table(title="1. Phase 2 Zero-Leakage Blind Linear B Benchmarks (N=1,000 Permutations)")
    t1.add_column("Benchmark", style="cyan")
    t1.add_column("Signs", justify="right")
    t1.add_column("5-Vowel Acc", justify="right", style="green")
    t1.add_column("z-Score", justify="right", style="green")
    t1.add_column("Perm p-val", justify="right", style="magenta")
    t1.add_column("Pure V P@5", justify="right")
    t1.add_column("Cons P@15", justify="right")
    s_lb = lb["summary"]
    t1.add_row(
        "mwenge/linearb.xyz (5,832 tablets)",
        str(lb["corpus_summary"]["blind_sign_inventory"]),
        f"{s_lb['vowel_column_accuracy']:.1%}",
        f"+{s_lb['vowel_column_z_score']:.2f}σ",
        f"{s_lb['vowel_column_p_value']:.6f}",
        f"{s_lb['pure_vowel_precision_at_5']:.0%}",
        f"{s_lb['consonant_pair_precision_at_15']:.0%}",
    )
    nd = lb.get("mit_neurodecipher_benchmark")
    if nd:
        t1.add_row(
            "MIT CSAIL NeuroDecipher (919 cognates)",
            str(nd["blind_sign_inventory"]),
            f"{nd['vowel_column_accuracy']:.1%}",
            f"+{nd['vowel_column_z_score']:.2f}σ",
            f"{nd['vowel_column_p_value']:.6f}",
            f"{nd['pure_vowel_precision_at_5']:.0%}",
            f"{nd['consonant_pair_precision_at_15']:.0%}",
        )
    console.print(t1)

    # 2a. True Mystery Sign Identifications (Contrast-Vetoed)
    t2 = Table(title="2a. True Mystery Sign Identifications (Minimal-Pair Vetoed + Scribe-Controlled)")
    t2.add_column("Sign A", style="cyan")
    t2.add_column("Sign B", style="cyan")
    t2.add_column("Roles (SigLA)")
    t2.add_column("Vis (Ctrl)", justify="right")
    t2.add_column("Ctx Sim", justify="right")
    t2.add_column("Joint", justify="right", style="yellow")
    t2.add_column("Perm p-val", justify="right", style="green")
    t2.add_column("Contrast (W/T)", justify="right")
    for c in (allo.get("mystery_sign_identifications") or [])[:10]:
        t2.add_row(
            c["sign_a"],
            c["sign_b"],
            f"{c['sigla_role_a']} / {c['sigla_role_b']}",
            f"{c['visual_similarity']:.4f}",
            f"{c['contextual_similarity']:.4f}",
            f"{c['joint_score']:.4f}",
            f"{c['p_value']:.6f}",
            f"{c['same_word_cooccurrences']}w / {c['same_tablet_cooccurrences']}t",
        )
    console.print(t2)

    # 2b. Structural/Visual Confusability Pairs (Vetoed Core Signs)
    t2b = Table(title="2b. Structural/Visual Confusability Pairs (Vetoed Distinct Core Signs)")
    t2b.add_column("Sign A", style="magenta")
    t2b.add_column("Sign B", style="magenta")
    t2b.add_column("Vis (Ctrl)", justify="right")
    t2b.add_column("Ctx Sim", justify="right")
    t2b.add_column("Raw Joint", justify="right")
    t2b.add_column("Veto Evidence (Word / MinPair / Tablet)", justify="right")
    for c in (allo.get("structural_confusability_pairs") or [])[:6]:
        t2b.add_row(
            c["sign_a"],
            c["sign_b"],
            f"{c['visual_similarity']:.4f}",
            f"{c['contextual_similarity']:.4f}",
            f"{c['raw_joint_score']:.4f}",
            f"{c['same_word_cooccurrences']}w / {c['minimal_pair_contrasts']}mp / {c['same_tablet_cooccurrences']}t",
        )
    console.print(t2b)

    # 2c. HT 13 Mystery Sign *118 Report
    r118 = allo.get("ht13_mystery_sign_118_report") or {}
    if r118.get("present_in_analysis"):
        t118 = Table(title=f"2c. HT 13 Mystery Sign *118 Report (freq={r118['frequency']}, crops={r118['crops_extracted']}, role={r118['sigla_role']})")
        t118.add_column("Candidate", style="cyan")
        t118.add_column("SigLA Role")
        t118.add_column("Vis (Ctrl)", justify="right")
        t118.add_column("Ctx Sim", justify="right")
        t118.add_column("Joint", justify="right", style="yellow")
        t118.add_column("Same-Word/Tab", justify="right")
        for m in r118.get("top_unvetoed_joint_matches", [])[:6]:
            t118.add_row(
                m["candidate_sign"],
                m["sigla_role"],
                f"{m['visual_similarity']:.4f}",
                f"{m['contextual_similarity']:.4f}",
                f"{m['joint_score']:.4f}",
                f"{m['same_word_cooccurrences']}w / {m['same_tablet_cooccurrences']}t",
            )
        console.print(t118)

    # 3. Minoan Fraction Solver + HT 13 Forensic
    t3 = Table(title="3. Minoan Fraction-Sign Constraint Solver (KU-RO Equations & Ligatures)")
    t3.add_column("Sign", style="cyan")
    t3.add_column("Glyph")
    t3.add_column("KU-RO Attest.", justify="right")
    t3.add_column("Solved", justify="right", style="green")
    t3.add_column("Status")
    t3.add_column("Epigraphic Consensus")
    for f in acc["fraction_solver"]["solved_fractions"]:
        t3.add_row(
            f["sign_code"],
            f["glyph"],
            str(f["kuro_attestations"]),
            f"{f['solved_fraction']} ({f['solved_float']:.4f})",
            f["determination_status"],
            f["epigraphic_consensus"],
        )
    console.print(t3)
    if acc.get("ht13_forensic_analysis"):
        h13 = acc["ht13_forensic_analysis"]
        console.print(
            f"[bold yellow]HT 13 Discrepancy Resolution:[/bold yellow] Raw={h13['raw_reading_sum']} vs "
            f"KU-RO={h13['kuro_target_total']} (Δ={h13['raw_discrepancy']}) -> {h13['symbolic_proof']}"
        )

    # 4. Lacuna Inpainting vs Frequency Baseline
    si = inp["summary"]
    t4 = Table(title="4. Linear A Broken-Tablet Lacuna Inpainting (SigLA Certainty-Filtered)")
    t4.add_column("Model", style="cyan")
    t4.add_column("Held-Out Top-1", justify="right", style="green")
    t4.add_column("Held-Out Top-5", justify="right", style="green")
    t4.add_row("Unigram Frequency Baseline", f"{si['frequency_baseline_top1']:.1%}", f"{si['frequency_baseline_top5']:.1%}")
    t4.add_row("Bidirectional Markov + Skip-Frame", f"{si['markov_top1_accuracy']:.1%}", f"{si['markov_top5_accuracy']:.1%}")
    if si.get("transformer_top1_accuracy") is not None:
        t4.add_row("PyTorch 2-Layer Masked Transformer", f"{si['transformer_top1_accuracy']:.1%}", f"{si['transformer_top5_accuracy']:.1%}")
    t4.add_row("Calibrated Ensemble (Transformer+Markov)", f"{si['held_out_top1_accuracy']:.1%}", f"{si['held_out_top5_accuracy']:.1%}")
    console.print(t4)

    t5 = Table(title="Top Verified Physical Lacuna Restorations (Broken Clay Edges)")
    t5.add_column("Tablet", style="cyan")
    t5.add_column("Site")
    t5.add_column("Verified Context")
    t5.add_column("Top-3 Predictions", style="green")
    phys_list = inp.get("top_physical_lacuna_restorations") or inp["top_lacuna_restorations"]
    for r in phys_list[:8]:
        disp = r.get("display_context", "[?]")
        top3 = ", ".join(f"{p['sign']} ({p['probability']:.0%})" for p in r["top5_predictions"][:3])
        t5.add_row(r["inscription_id"], r["site"], disp, top3)
    console.print(t5)

    bridge_path = Path("data/processed/linear_a_bridge.json")
    if bridge_path.exists():
        br = json.loads(bridge_path.read_text(encoding="utf-8"))
        t6 = Table(title="5a. Phase 5: HT 13 Cross-Tablet Dossier")
        t6.add_column("HT 13 Word", style="cyan")
        t6.add_column("Ext Tablets", justify="right", style="green")
        t6.add_column("Other Tablets & Commodities")
        t6.add_column("Top Stem Neighbors")
        for d in br["internal_network"]["ht13_dossier"]:
            ext_s = ", ".join(
                f"{a['inscription_id']}({','.join(a['commodities'][:2]) or '-'})"
                for a in d["other_attestations"][:4]
            ) or "—"
            nbr_s = ", ".join(n["word"] for n in d["morphological_neighbors"][:4]) or "—"
            t6.add_row(d["word"], str(d["other_tablets_count"]), ext_s, nbr_s)
        console.print(t6)

        t7 = Table(title="5b. Phase 5: Top Linear A <-> Linear B Anchors (Tier-1 & Tier-2)")
        t7.add_column("Tier")
        t7.add_column("Linear A", style="cyan")
        t7.add_column("Linear B", style="green")
        t7.add_column("Knossos / Mainland", justify="right")
        t7.add_column("Notes")
        for m in br["linear_a_b_bridge"]["tier1_exact_anchors"][:10]:
            t7.add_row(
                "T1-EXACT",
                m["word"],
                m["word"],
                f"{m['lb_cretan_count']} KN / {m['lb_mainland_count']} ML",
                f"LA sites: {', '.join(m['la_sites'][:2])}",
            )
        for m in br["linear_a_b_bridge"]["tier2_morphological_and_soft_anchors"][:8]:
            t7.add_row(
                "T2-BRIDGE",
                m["la_word"],
                m["lb_word"],
                f"{m['lb_cretan_count']} KN / {m['lb_mainland_count']} ML",
                f"{m['match_type']}: {' '.join(m['notes'])}",
            )
        console.print(t7)

        t8 = Table(title="5c. Phase 5: Tier-3 Wildcard Mystery-Sign Phonetic Constraint Solver")
        t8.add_column("Mystery Sign", style="cyan")
        t8.add_column("Carriers", justify="right")
        t8.add_column("Top Value", style="yellow")
        t8.add_column("Score", justify="right")
        t8.add_column("p_FWER", justify="right", style="magenta")
        t8.add_column("Status")
        for wc in br["linear_a_b_bridge"]["tier3_wildcard_solver"]:
            tc = wc["top_candidates"][0] if wc["top_candidates"] else None
            t8.add_row(
                wc["mystery_sign"],
                str(wc["carrier_words_tested"]),
                tc["candidate_value"] if tc else "—",
                f"{wc['best_score']:.2f}",
                f"{wc['p_fwer']:.6f}",
                wc["status"],
            )
        console.print(t8)

    decipher_path = Path("data/processed/linear_a_deep_decipher.json")
    if decipher_path.exists():
        dd = json.loads(decipher_path.read_text(encoding="utf-8"))
        t9 = Table(title="6a. Phase 6: 5-Stratum Semantic Anchor Permutation Test (N=2,000)")
        t9.add_column("Stratum", style="cyan")
        t9.add_column("Obs Mean", justify="right")
        t9.add_column("Null Mean", justify="right")
        t9.add_column("z-Score", justify="right", style="yellow")
        t9.add_column("Perm p-val", justify="right", style="magenta")
        t9.add_column("Top Within-Category Match")
        for s in dd["semantic_anchor_test"]["strata_comparison"]:
            tm = s["top_matches"][0] if s["top_matches"] else None
            tm_s = f"{tm['la_word']} ↔ {tm['ref_root']} ({tm['category']}, {tm['similarity']:.2f})" if tm else "—"
            t9.add_row(
                s["stratum"],
                f"{s['observed_mean_similarity']:.4f}",
                f"{s['null_mean_similarity']:.4f}",
                f"{s['z_score']:+.2f}σ",
                f"{s['p_value']:.6f}",
                tm_s,
            )
        console.print(t9)

        t10 = Table(title="6b. Phase 6: Typological Distance Ranking vs. Bronze Age Languages")
        t10.add_column("Language", style="cyan")
        t10.add_column("Family")
        t10.add_column("Distance", justify="right", style="green")
        t10.add_column("Cosine", justify="right")
        t10.add_column("Pre/Suf Ref", justify="right")
        t10.add_column("Compatibility")
        for r in dd["typological_fingerprint"]["typological_rankings"]:
            t10.add_row(
                r["language"],
                r["family"],
                f"{r['euclidean_distance']:.4f}",
                f"{r['cosine_similarity']:+.4f}",
                f"{r['prefix_suffix_ratio_ref']:.2f}",
                r["compatibility"],
            )
        console.print(t10)

    lex_path = Path("data/processed/minoan_lexicon_and_grammar.json")
    if lex_path.exists():
        lx = json.loads(lex_path.read_text(encoding="utf-8"))
        t11 = Table(title="7a. Phase 7: Top Induced MDL Minoan Paradigms")
        t11.add_column("Root", style="cyan")
        t11.add_column("Forms", justify="right", style="green")
        t11.add_column("Prefixes")
        t11.add_column("Suffixes")
        t11.add_column("Surface Paradigm")
        for p in lx["mdl_grammar_paradigms"]["top_paradigms"][:10]:
            t11.add_row(
                p["root"],
                str(p["form_count"]),
                ", ".join(p["prefixes_observed"]) or "—",
                ", ".join(p["suffixes_observed"]) or "—",
                " · ".join(f["surface"] for f in p["forms"][:5]),
            )
        console.print(t11)

        t12 = Table(title="7b. Phase 7: Empirical Minoan Functional Lexicon (Top 15 of 100)")
        t12.add_column("Word", style="cyan")
        t12.add_column("Functional Class", style="green")
        t12.add_column("Tier", style="yellow")
        t12.add_column("Attest.", justify="right")
        t12.add_column("Evidence / Bridge")
        for e in lx["empirical_minoan_lexicon"]["entries"][:15]:
            t12.add_row(
                e["word"],
                e["functional_class"],
                e["confidence_tier"],
                str(e["attestations"]),
                e["evidence_bridge"][:48],
            )
        console.print(t12)

    bedrock_path = Path("data/processed/linear_a_bedrock.json")
    if bedrock_path.exists():
        bd = json.loads(bedrock_path.read_text(encoding="utf-8"))
        t13 = Table(title="8a. Phase 8: Trade Wanderwort vs. Indigenous Core Split (N=2,000)")
        t13.add_column("Stratum", style="cyan")
        t13.add_column("Trade/Vessel z", justify="right", style="green")
        t13.add_column("Trade p", justify="right", style="magenta")
        t13.add_column("Core/Ritual z", justify="right", style="yellow")
        t13.add_column("Core p", justify="right", style="magenta")
        core_by_s = {r["stratum"]: r for r in bd["loanword_vs_isolate_split"]["core_ritual_results"]}
        for tr in bd["loanword_vs_isolate_split"]["trade_vessel_results"]:
            cr = core_by_s.get(tr["stratum"], {})
            t13.add_row(
                tr["stratum"],
                f"{tr['z_score']:+.2f}σ",
                f"{tr['p_value']:.4f}",
                f"{cr.get('z_score', 0.0):+.2f}σ",
                f"{cr.get('p_value', 1.0):.4f}",
            )
        console.print(t13)

        t14 = Table(title="8b. Phase 8: Linear B Downsampling & Shannon Decipherability Ceiling")
        t14.add_column("Scale", style="cyan")
        t14.add_column("Tokens", justify="right")
        t14.add_column("Signs", justify="right")
        t14.add_column("Blind 5-V Acc", justify="right", style="green")
        t14.add_column("Kober Triplets", justify="right", style="yellow")
        t14.add_column("Cons P@15", justify="right")
        for pt in bd["shannon_decipherability_ceiling"]["downsampling_curve"]:
            t14.add_row(
                pt["label"],
                f"{pt['mean_tokens']:,}",
                str(pt["mean_active_signs"]),
                f"{pt['blind_vowel_accuracy_mean']:.1%} ± {pt['blind_vowel_accuracy_std']:.1%}",
                f"{pt['kober_triplets_mean']:.1f}",
                f"{pt['cons_p15_mean']:.0%}",
            )
        console.print(t14)

    console.print("[bold cyan]Visual Artifacts:[/bold cyan]")
    for fpath in sorted(outputs_dir.glob("*")):
        console.print(f"  ✓ {fpath.resolve()}")


@app.command("cognate")
def cognate_cmd(
    n_shuffles: int = typer.Option(1000, "--n-shuffles", help="Permutation shuffles per null distribution."),
    seed: int = typer.Option(20261215, "--seed", help="Deterministic RNG seed for pre-registration & splits."),
) -> None:
    """Run Phase 9 pre-registered MCF-EM cognate decipherment (Linear B control + 8 Linear A lexicons)."""
    from glypheion.engine.cognate_decipher import (
        format_plain_text_report,
        run_full_cognate_decipherment_pipeline,
    )
    from glypheion.viz.cognate_dashboard import render_cognate_decipher_dashboard

    report = run_full_cognate_decipherment_pipeline(n_null_shuffles=n_shuffles, seed=seed)
    console.print(format_plain_text_report(report))
    if report.get("status") == "COMPLETED":
        dash_path = render_cognate_decipher_dashboard()
        console.print(f"[bold green]Dashboard rendered:[/bold green] {dash_path.resolve()}")


@app.command("structural")
def structural_cmd(
    n_permutations: int = typer.Option(2000, "--n-permutations", help="Monte Carlo permutations per null test."),
    seed: int = typer.Option(20261215, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Phase 10 ideogram/commodity slot, structural motif, and damaged-tablet restoration study."""
    from glypheion.engine.structural_slots import (
        format_structural_report,
        run_structural_slot_investigation,
    )

    report = run_structural_slot_investigation(n_permutations=n_permutations, seed=seed)
    console.print(format_structural_report(report))


@app.command("internal-structure")
def internal_structure_cmd(
    n_permutations: int = typer.Option(2000, "--n-permutations", help="Monte Carlo shuffles per null test."),
    seed: int = typer.Option(20261215, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Phase 11 zero-LLM internal structural discovery sprint (roles, stone vs clay grammar, joint ledger audit)."""
    from glypheion.engine.internal_structure import (
        format_internal_structure_report,
        run_internal_structure_sprint,
    )

    report = run_internal_structure_sprint(n_permutations=n_permutations, seed=seed)
    console.print(format_internal_structure_report(report))


@app.command("audit-internal-structure")
def audit_internal_structure_cmd(
    n_overlap_splits: int = typer.Option(1000, "--n-overlap-splits", help="Site-stratified random splits for overlap null."),
    n_permutations: int = typer.Option(2000, "--n-permutations", help="Permutations for length and affix tests."),
    n_bootstraps: int = typer.Option(100, "--n-bootstraps", help="Bootstrap resamples for cluster ARI stability."),
    n_shuffle_nulls: int = typer.Option(1000, "--n-shuffle-nulls", help="Shuffled feature-column null trials."),
    seed: int = typer.Option(20261216, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run pre-registered 5-part methodological audit of Phase 11 (stone-vs-clay & word roles)."""
    from glypheion.engine.internal_structure_audit import (
        format_internal_structure_audit_report,
        run_internal_structure_audit,
    )

    report = run_internal_structure_audit(
        n_overlap_splits=n_overlap_splits,
        n_permutations=n_permutations,
        n_bootstraps=n_bootstraps,
        n_shuffle_nulls=n_shuffle_nulls,
        seed=seed,
    )
    console.print(format_internal_structure_audit_report(report), markup=False)


@app.command("audit-core")
def audit_core_cmd(
    seed: int = typer.Option(20261220, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run pre-registered 4-part audit of core headline claims (HT 13/ledgers, fractions, inpainting, scale ceiling)."""
    from glypheion.engine.core_discoveries_audit import (
        format_core_discoveries_audit_report,
        run_core_discoveries_audit,
    )

    report = run_core_discoveries_audit(seed=seed)
    console.print(format_core_discoveries_audit_report(report), markup=False)


@app.command("audit-accounting-ratios")
def audit_accounting_ratios_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261225, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 1A cross-tablet commodity ratio, proportion, balance & scribal-hand consistency audit."""
    from glypheion.accounting_ratios import (
        format_accounting_ratios_report,
        run_accounting_ratios_audit,
    )

    report = run_accounting_ratios_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_accounting_ratios_report(report), markup=False)


@app.command("audit-prosopography")
def audit_prosopography_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261230, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 2 proper-noun slot, prosopography roster network & cross-script Linear B onomastics audit."""
    from glypheion.prosopography_slots import (
        format_prosopography_report,
        run_prosopography_audit,
    )

    report = run_prosopography_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_prosopography_report(report), markup=False)


@app.command("audit-transitional-signs")
def audit_transitional_signs_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261235, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 3 blind CV calibration & distributional triangulation for unread Linear A *NNN signs."""
    from glypheion.transitional_signs import (
        format_transitional_signs_report,
        run_transitional_signs_audit,
    )

    report = run_transitional_signs_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_transitional_signs_report(report), markup=False)


@app.command("audit-cross-script")
def audit_cross_script_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261240, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 4 cross-script formula & structural alignment across CHIC, Linear A & Cypro-Minoan."""
    from glypheion.cross_script_alignment import (
        format_cross_script_report,
        run_cross_script_alignment_audit,
    )

    report = run_cross_script_alignment_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_cross_script_report(report), markup=False)


@app.command("run-hypotheses")
def run_hypotheses_cmd(
    fresh: bool = typer.Option(False, "--fresh/--no-fresh", help="Recompute Steps 1A-4 from scratch instead of loading cached reports."),
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    verify_manifest: bool = typer.Option(True, "--verify-manifest/--no-verify-manifest", help="Run SHA-256 proofs/MANIFEST.json verification."),
) -> None:
    """Run Step 5 unified falsifiable hypothesis-testing engine across Steps 1A-4."""
    from glypheion.hypothesis_engine import (
        format_hypothesis_ledger_report,
        run_all_hypotheses,
    )

    report = run_all_hypotheses(
        fresh=fresh,
        n_permutations=n_permutations,
        verify_manifest=verify_manifest,
    )
    console.print(format_hypothesis_ledger_report(report), markup=False)


@app.command("test-word")
def test_word_cmd(
    word: str = typer.Argument(..., help="Linear A word to test (e.g., KU-RO, SA-RU, DA-SI-*118)."),
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261250, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Falsifiably test whether a Linear A word acts as a total, recipient, header, or site anchor."""
    from glypheion.data.ingest import load_corpus_jsonl
    from glypheion.hypothesis_engine import (
        evaluate_word_role_hypothesis,
        format_word_role_report,
    )

    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    res = evaluate_word_role_hypothesis(word, la_records, n_permutations=n_permutations, seed=seed)
    console.print(format_word_role_report(res), markup=False)


@app.command("test-sign")
def test_sign_cmd(
    unread_sign: str = typer.Argument(..., help="Unread Linear A sign (e.g., *310, *118, *325)."),
    candidate_cv: str = typer.Argument(..., help="Candidate CV phonetic value to test (e.g., TA, NE, ME)."),
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261251, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Falsifiably test substituting phonetic value Y for unread sign Z (strictly capped at SUGGESTIVE)."""
    from glypheion.data.ingest import load_corpus_jsonl
    from glypheion.hypothesis_engine import (
        evaluate_sign_substitution_hypothesis,
        format_sign_substitution_report,
    )

    la_records = load_corpus_jsonl(Path("data/processed/linear_a.jsonl"))
    lb_records = load_corpus_jsonl(Path("data/processed/linear_b.jsonl"))
    res = evaluate_sign_substitution_hypothesis(
        unread_sign, candidate_cv, la_records, lb_records, n_permutations=n_permutations, seed=seed
    )
    console.print(format_sign_substitution_report(res), markup=False)


@app.command("stress-test")
def stress_test_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261500, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run adversarial boundary stress tests on test-word, test-sign (all 13 rows), and subcorpus splits."""
    from glypheion.boundary_stress_test import (
        format_boundary_stress_test_report,
        run_boundary_stress_tests,
    )

    report = run_boundary_stress_tests(n_permutations=n_permutations, seed=seed)
    console.print(format_boundary_stress_test_report(report), markup=False)


@app.command("audit-non-ht")
def audit_non_ht_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261600, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 5C Non-Hagia Triada subcorpus audit (Zakros, Khania, Phaistos, commodity specialization & bridges)."""
    from glypheion.non_ht_subcorpus_audit import (
        format_non_ht_subcorpus_report,
        run_non_ht_subcorpus_audit,
    )

    report = run_non_ht_subcorpus_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_non_ht_subcorpus_report(report), markup=False)


@app.command("audit-cross-site-bridges")
def audit_cross_site_bridges_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Within-site permutation shuffles per null test."),
    seed: int = typer.Option(20261700, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 6A cross-site word bridge role & commodity consistency audit across Cretan palaces."""
    from glypheion.cross_site_bridges import (
        format_cross_site_bridges_report,
        run_cross_site_bridges_audit,
    )

    report = run_cross_site_bridges_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_cross_site_bridges_report(report), markup=False)


@app.command("audit-morphological-splits")
def audit_morphological_splits_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261800, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 6B systematic morphological split, affix-flip, subscript-variant & compound audit."""
    from glypheion.morphological_splits import (
        format_morphological_splits_report,
        run_morphological_splits_audit,
    )

    report = run_morphological_splits_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_morphological_splits_report(report), markup=False)


@app.command("audit-rosters-and-windows")
def audit_rosters_and_windows_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20261900, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 6C roster vs. admin title classifier, borderline context-window & RA2 audit."""
    from glypheion.roster_titles_and_windows import (
        format_rosters_titles_windows_report,
        run_rosters_titles_and_windows_audit,
    )

    report = run_rosters_titles_and_windows_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_rosters_titles_windows_report(report), markup=False)


@app.command("audit-neighborhood-frames")
def audit_neighborhood_frames_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262000, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 6D compound/bridge neighborhood frames & local-vs-cross-palace body audit."""
    from glypheion.neighborhood_frames import (
        format_neighborhood_frames_report,
        run_neighborhood_frames_audit,
    )

    report = run_neighborhood_frames_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_neighborhood_frames_report(report), markup=False)


@app.command("audit-metrology")
def audit_metrology_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262100, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 7A exact rational fractional arithmetic, KU-RO/PO-TO-KU-RO/KI-RO & commodity metrology audit."""
    from glypheion.metrology_audit import (
        format_metrology_audit_report,
        run_metrology_audit,
    )

    report = run_metrology_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_metrology_audit_report(report), markup=False)


@app.command("audit-logograms")
def audit_logograms_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262200, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 7B blind-calibrated unsolved logogram metrology classifier (*304, *305, *308, *307 & peers)."""
    from glypheion.logogram_metrology import (
        format_logogram_metrology_report,
        run_logogram_metrology_audit,
    )

    report = run_logogram_metrology_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_logogram_metrology_report(report), markup=False)


@app.command("audit-sealing-graph")
def audit_sealing_graph_cmd(
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262300, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 7C Hidden Accounting Graph (Wa/Wb/Wc clay sealings <-> ledger tablets)."""
    from glypheion.sealing_accounting_graph import (
        format_sealing_graph_report,
        run_sealing_accounting_graph_audit,
    )

    report = run_sealing_accounting_graph_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_sealing_graph_report(report), markup=False)


@app.command("audit-sacred-clay-bridge")
def audit_sacred_clay_bridge_cmd(
    n_permutations: int = typer.Option(3000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262400, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 7D Sacred Stone & Non-Clay (Za/Zb/Zf/Zg) <-> Administrative Clay (Tablet) Bridge."""
    from glypheion.sacred_clay_bridge import (
        format_sacred_clay_report,
        run_sacred_clay_bridge_audit,
    )

    report = run_sacred_clay_bridge_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_sacred_clay_report(report), markup=False)


@app.command("audit-paradigms")
def audit_paradigms_cmd(
    n_permutations: int = typer.Option(2000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262500, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 8A Deep Morphological Paradigm Clustering across combined Clay + Stone + Pottery."""
    from glypheion.paradigm_clustering import (
        format_paradigm_clustering_report,
        run_paradigm_clustering_audit,
    )

    report = run_paradigm_clustering_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_paradigm_clustering_report(report), markup=False)


@app.command("audit-la-lb-alignment")
def audit_la_lb_alignment_cmd(
    n_permutations: int = typer.Option(2000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262600, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 8B Null-Calibrated Linear A <-> Linear B Phonetic, Geographic & Structural Alignment."""
    from glypheion.la_lb_alignment import (
        format_la_lb_alignment_report,
        run_la_lb_alignment_audit,
    )

    report = run_la_lb_alignment_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_la_lb_alignment_report(report), markup=False)


@app.command("audit-targeted-contexts")
def audit_targeted_contexts_cmd(
    n_permutations: int = typer.Option(2000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262700, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 8C Targeted Context Audit of Knossos CRETE_ONLY matches & Step 8A prefix-swap pairs."""
    from glypheion.targeted_context_audit import (
        format_targeted_context_report,
        run_targeted_context_audit,
    )

    report = run_targeted_context_audit(n_permutations=n_permutations, seed=seed)
    console.print(format_targeted_context_report(report), markup=False)


@app.command("audit-all-surface")
def audit_all_surface_cmd(
    n_permutations: int = typer.Option(2000, "--n-permutations", help="Permutation shuffles per null test."),
    seed: int = typer.Option(20262800, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Run Step 9A Unsupervised All-Surface Joint Model (Rooms + Carved Glyph Geometry + Chronology + 4 Scripts)."""
    from glypheion.all_surface_joint_model import (
        format_all_surface_report,
        run_all_surface_joint_model,
    )

    report = run_all_surface_joint_model(n_permutations=n_permutations, seed=seed)
    console.print(format_all_surface_report(report), markup=False)


@app.command("export-proofs")
def export_proofs_cmd() -> None:
    """Export all canonical JSON/TXT proofs into proofs/ with SHA-256 MANIFEST.json."""
    from glypheion.proofs import build_proofs_archive, verify_proofs_manifest

    manifest = build_proofs_archive(Path("."))
    res = verify_proofs_manifest(Path("proofs"))
    console.print(
        f"[bold green]Proof archive built & verified:[/bold green] "
        f"{res['files_checked']} files ({manifest['total_bytes'] / 1024:.1f} KB) -> proofs/MANIFEST.json"
    )


if __name__ == "__main__":
    app()
