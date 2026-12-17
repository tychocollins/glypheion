"""Unified, self-verifying proof archive exporter and integrity checker for GLYPHEION.

Collects every deterministic JSON & plain-text proof artifact across all phases
into a single Git-tracked ``proofs/`` directory alongside a SHA-256
``MANIFEST.json`` and human-readable ``README.md``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from glypheion.engine.cognate_decipher import NULL_RESULT_CAVEAT

FORBIDDEN_LOCAL_PATH_TOKENS = ("/Users/", "/home/", "C:\\Users\\")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_metrics(dest_name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Pull canonical headline numbers directly from each proof JSON (never hardcoded)."""
    if dest_name == "01_corpus_stats.json":
        la = data["linear_a"]
        lb = data["linear_b"]
        return {
            "linear_a_inscriptions": la["inscriptions"],
            "linear_a_tokens": la["total_tokens"],
            "linear_a_unique_signs": la["unique_signs"],
            "linear_b_inscriptions": lb["inscriptions"],
            "linear_b_tokens": lb["total_tokens"],
            "linear_b_unique_syllabograms": lb["unique_syllabograms"],
        }

    if dest_name == "02_linear_b_blind_benchmark.json":
        s = data["summary"]
        return {
            "gate_passed": s["gate_passed"],
            "vowel_column_accuracy": s["vowel_column_accuracy"],
            "vowel_column_z_score": s["vowel_column_z_score"],
            "vowel_column_p_value": s["vowel_column_p_value"],
            "kober_productive_triplets": s["kober_productive_triplets"],
            "mit_neurodecipher_vowel_acc": s["mit_neurodecipher_vowel_acc"],
            "mit_neurodecipher_z_score": s["mit_neurodecipher_z_score"],
            "n_permutations": s["n_permutations"],
        }

    if dest_name == "03a_linear_a_accounting_ht13.json":
        s = data["summary"]
        ht13 = data["ht13_forensic_analysis"]
        return {
            "kuro_tablets": s["kuro_tablets"],
            "kiro_tablets": s["kiro_tablets"],
            "exact_sum_matches": s["exact_sum_matches"],
            "uniquely_solved_damaged_entries": s["uniquely_solved_damaged_entries"],
            "fraction_signs_solved": s["fraction_signs_solved"],
            "ht13_solved_re_za": ht13["damaged_entry"]["solved_exact_value"],
            "ht13_kuro_total": ht13["kuro_target_total"],
            "ht13_symbolic_proof": ht13["symbolic_proof"],
        }

    if dest_name == "03b_linear_a_lacuna_inpainting.json":
        s = data["summary"]
        return {
            "held_out_masked_signs": s["held_out_masked_signs"],
            "markov_top5_accuracy": s["markov_top5_accuracy"],
            "ensemble_top5_accuracy": s["held_out_top5_accuracy"],
            "ensemble_top1_accuracy": s["held_out_top1_accuracy"],
            "transformer_top5_accuracy": s["transformer_top5_accuracy"],
            "frequency_baseline_top5": s["frequency_baseline_top5"],
            "broken_lacuna_slots_restored": s["broken_lacuna_slots_restored"],
        }

    if dest_name == "03c_linear_a_allographs.json":
        s = data["summary"]
        return {
            "signs_analyzed": s["signs_analyzed"],
            "signs_with_visual_crops": s["signs_with_visual_crops"],
            "total_glyph_crops_extracted": s["total_glyph_crops_extracted"],
            "significant_candidates_p01": s["significant_candidates"],
            "significant_candidates_p05": s["significant_candidates_p05"],
            "mantel_vis_ctx_r": s["mantel_vis_ctx_r"],
            "mantel_p_value": s["mantel_p_value"],
        }

    if dest_name == "05_linear_a_b_bridge.json":
        bs = data["linear_a_b_bridge"]["summary"]
        afs = data["minoan_affixes"]["summary"]
        ins = data["internal_network"]["summary"]
        return {
            "tier1_exact_ge3_matches": bs["tier1_exact_ge3_matches"],
            "tier1_z_score": bs["tier1_z_score"],
            "tier1_p_value": bs["tier1_p_value"],
            "tier1_cretan_z_score": bs["tier1_cretan_z_score"],
            "global_suffix_z_score": afs["global_suffix_z_score"],
            "global_prefix_z_score": afs["global_prefix_z_score"],
            "recurring_ht_word_pairs_ge2": ins["recurring_ht_word_pairs_ge2"],
        }

    if dest_name == "06_deep_decipher_za_prayers.json":
        ls = data["libation_formula_msa"]["summary"]
        ss = data["semantic_anchor_test"]["summary"]
        return {
            "za_stone_libation_tables": ls["za_stone_libation_tables"],
            "aligned_formula_inscriptions": ls["aligned_formula_inscriptions"],
            "order_concordance_observed": ls["order_concordance_observed"],
            "order_concordance_z_score": ls["order_concordance_z_score"],
            "order_concordance_p_value": ls["order_concordance_p_value"],
            "semantic_anchors_tested": ss["total_semantic_anchors"],
            "note": "Pre-audit semantic anchor test included toponyms; see Phase 7 & Phase 9 for toponym-stripped and pre-registered audits.",
        }

    if dest_name == "07_minoan_lexicon_and_grammar.json":
        pg = data["pregreek_non_toponym_audit"]["pregreek_audit_summary"]
        fh = data["functional_headers"]["summary"]
        mdl = data["mdl_grammar_paradigms"]["summary"]
        bv = data["phonetic_shift_recalibration"]["back_vowel_merger_test"]
        return {
            "mdl_compression_gain_bits": mdl["mdl_compression_gain_bits"],
            "mdl_z_score": mdl["mdl_z_score"],
            "mdl_p_value": mdl["mdl_p_value"],
            "induced_multi_form_paradigms": mdl["induced_multi_form_paradigms"],
            "header_cluster_z_score": fh["cluster_z_score"],
            "header_cluster_p_value": fh["cluster_p_value"],
            "la_final_o_rate": bv["la_final_o_rate"],
            "lb_final_o_rate": bv["lb_final_o_rate"],
            "final_o_deficit_gap": bv["final_o_deficit_gap"],
            "pregreek_pure_vocab_p": pg["pure_vocab_p"],
            "pregreek_toponym_z": pg["toponym_z"],
        }

    if dest_name == "08_linear_a_bedrock_shannon.json":
        sh = data["shannon_decipherability_ceiling"]["fitted_learning_law"]
        ht = data["hagia_triada_palace_economy"]["summary"]
        return {
            "shannon_r_squared": sh["r_squared"],
            "threshold_85_tokens": sh["threshold_85_tokens"],
            "corpus_deficit_multiplier": sh["corpus_deficit_multiplier"],
            "empirical_triplets_at_la_tokens": sh["empirical_triplets_at_la_tokens"],
            "ht_admin_tablets": ht["ht_admin_tablets"],
            "kiro_deficit_tablets": ht["kiro_deficit_tablets"],
        }

    if dest_name == "09_cognate_decipher_audit.json":
        fv = data["findings_verdicts"]
        s1 = data["step1_linear_b_control"]
        pad = data["step1_padded_lexicon_audit"]
        comp = pad["comparison_to_original_and_luo_2019"]
        pw = data["linear_a_scale_power_analysis"]
        return {
            "step1_closed_world_mcf_acc": s1["mcf_cognate_accuracy"],
            "step1_closed_world_z": s1["null_1000_shuffled_lexicon"]["z_score_cost"],
            "step1_padded_5x_mcf_acc": comp["padded_5x_open_world_mcf_accuracy"],
            "step1_padded_5x_z": pad["padded_null_1000_shuffled_lexicon"]["z_score_cost"],
            "step3_verdict": fv["step3_winning_language_family"],
            "step4_semantic_verdict": fv["step4_semantic_slot_crosscheck"],
            "H0_aegean_isolate": fv["H0_aegean_isolate_consistent"],
            "power_at_40pct_cognates": pw["power_table"][-1]["all_gates_power"],
            "min_detectable_share_80pct": (
                ">40%"
                if pw["min_detectable_share_80pct_power"] is None
                else pw["min_detectable_share_80pct_power"]
            ),
        }

    if dest_name == "09_preregistered.json":
        return {
            "protocol_version": data["protocol_version"],
            "registered_utc": data["registered_utc"],
            "random_seed": data["random_seed"],
            "hashes_sha256": data["hashes_sha256"],
        }

    if dest_name == "10_structural_slots_and_motifs.json":
        vl = data["verdict_ledger"]
        return {
            "total_verdicts": len(vl),
            "confirmed_count": sum(1 for r in vl if r["verdict"] == "CONFIRMED"),
            "suggestive_count": sum(1 for r in vl if r["verdict"] == "SUGGESTIVE"),
            "null_count": sum(1 for r in vl if r["verdict"] == "NULL"),
        }

    if dest_name == "11_internal_structural_decipherment.json":
        p1 = data["pillar_1_functional_roles"]
        p2 = data["pillar_2_ritual_vs_clay_grammar"]
        p3 = data["pillar_3_joint_ledger_sequence_audit"]
        return {
            "clean_lexical_words_mapped": p1["vocabulary_summary"]["total_clean_lexical_words"],
            "recurring_words_clustered": p1["vocabulary_summary"]["recurring_words_clustered_ge2"],
            "role_cluster_silhouette": p1["global_cluster_separation_gate"]["observed_silhouette"],
            "role_cluster_z_score": p1["global_cluster_separation_gate"]["z_score"],
            "role_cluster_verdict": p1["global_cluster_separation_gate"]["verdict"],
            "confirmed_role_enrichment_tests": p1["n_confirmed_enrichment_tests"],
            "stone_ritual_inscriptions": p2["corpus_split"]["stone_ritual_numeral_free_inscriptions"],
            "clay_ledger_inscriptions": p2["corpus_split"]["clay_accounting_ledger_inscriptions"],
            "stone_clay_jaccard_overlap": p2["corpus_split"]["jaccard_lexical_overlap"],
            "target_reconciled_ledgers_confirmed": p3["summary"]["target_ledgers_confirmed_exact_algebra"],
            "joint_math_sharp_sequence_intersections": p3["summary"]["joint_math_and_sharp_sequence_intersections"],
            "bounded_underdetermined_suggestive": p3["summary"]["bounded_underdetermined_ledgers_suggestive"],
        }

    if dest_name == "11b_internal_structure_audit.json":
        sv = data["summary_verdicts"]
        a1 = data["audit_1_overlap_null"]
        a45 = data["audit_4_and_5_role_clusters_and_coverage"]
        return {
            "thresholds_sha256": data["preregistered_thresholds_sha256"][:16],
            "zakros_misclassified_records": a1["zakros_support_bug_finding"]["n_misclassified_zakros_records"],
            "overlap_verdict_90_322": sv["overlap_published_90_322"],
            "overlap_verdict_corrected": sv["overlap_corrected_true_support"],
            "length_verdict_corrected": sv["word_length_corrected_true_support"],
            "stone_affixes_verdict_corrected": sv["stone_affixes_corrected_true_support"],
            "role_clusters_verdict_19feat": sv["role_clusters_corrected_19feat"],
            "role_clusters_verdict_no_support": sv["role_clusters_ablated_16feat_no_support"],
            "confident_role_coverage_19feat": a45["corrected_19feat_with_support_flags"]["coverage"]["confident_role_words_strict"],
            "confident_role_coverage_no_support": a45["ablated_16feat_no_support_flags"]["coverage"]["confident_role_words_strict"],
        }

    if dest_name == "12_core_discoveries_audit.json":
        a = data["audit_a_ledgers_and_ht13"]
        b = data["audit_b_minoan_fractions"]
        c = data["audit_c_lacuna_inpainting"]
        d = data["audit_d_scale_ceiling_and_power"]
        return {
            "thresholds_sha256": data["preregistered_thresholds_sha256"][:16],
            "ht13_verdict": a["ht13_exhaustive_audit"]["verdict"],
            "ten_ledgers_verified_exact": a["ten_reconciled_ledgers_audit"]["n_verified_exact_clean"],
            "fractions_b_rules_out_1_3": b["audited_verdicts"]["B_rules_out_1_3_via_HT27a_ligature"],
            "fractions_b_exact_1_5_from_clay": b["audited_verdicts"]["B_equals_1_5_exact_from_clay_alone"],
            "inpaint_5fold_markov_top5_all": c["five_fold_site_stratified_cv"]["all_held_out_tablets"]["phase3b_markov_skip"]["top5_mean"],
            "inpaint_5fold_markov_top5_dedup": c["five_fold_site_stratified_cv"]["strictly_deduplicated_tablets"]["phase3b_markov_skip"]["top5_mean"],
            "inpaint_5fold_logreg_top5_all": c["five_fold_site_stratified_cv"]["all_held_out_tablets"]["l2_logistic_regression"]["top5_mean"],
            "inpaint_5fold_mlp_top5_all": c["five_fold_site_stratified_cv"]["all_held_out_tablets"]["regularized_mlp_128"]["top5_mean"],
            "shannon_empirical_la_scale_verdict": d["shannon_scale_ceiling_audit"]["empirical_interpolation_at_la_tokens"]["verdict"],
            "shannon_extrapolation_239k_verdict": d["shannon_scale_ceiling_audit"]["point_estimate_239k_40x_verdict"],
        }

    if dest_name == "13_accounting_ratios.json":
        h1 = data["hypothesis_1_ratios_and_proportions"]
        h2 = data["hypothesis_2_balance_residuals"]
        h3 = data["hypothesis_3_site_and_hand_consistency"]
        return {
            "thresholds_sha256": data["preregistered_thresholds_sha256"][:16],
            "parsed_lines": data["parsed_table_summary"]["total_lines"],
            "typed_commodity_entries": data["parsed_table_summary"]["commodity_entries_total"],
            "word_qty_cv_suggestive": h1["word_commodity_quantity_cv_tests"]["n_suggestive"],
            "inter_commodity_pairs_suggestive": h1["inter_commodity_ratio_tests"]["n_suggestive"],
            "kuro_exact_balance_z": h2["explicit_kuro_balance_test"]["results_by_tolerance"]["tol_0.0"]["z_score"],
            "kuro_exact_balance_verdict": h2["explicit_kuro_balance_test"]["results_by_tolerance"]["tol_0.0"]["verdict"],
            "unmarked_final_row_verdict": h2["unmarked_multiline_balance_test"]["results_by_tolerance"]["tol_0.0"]["verdict"],
            "within_scribe_hand_z": h3["within_scribe_hand_quantity_consistency"]["z_score"],
            "within_scribe_hand_verdict": h3["within_scribe_hand_quantity_consistency"]["verdict"],
        }

    if dest_name == "14_prosopography_slots.json":
        p1 = data["pillar_2_1_slot_and_hand_concentration"]
        p2 = data["pillar_2_2_prosopography_and_operator_separation"]
        p3 = data["pillar_2_3_cross_script_onomastics"]
        return {
            "thresholds_sha256": data["preregistered_thresholds_sha256"][:16],
            "tracked_recurring_words": p1["n_tracked_recurring_words"],
            "global_slot_rigidity_z": p1["global_slot_rigidity"]["z_score"],
            "global_slot_rigidity_verdict": p1["global_slot_rigidity"]["verdict"],
            "within_site_hand_lock_z": p1["global_within_site_scribal_hand_concentration"]["z_score"],
            "within_site_hand_lock_verdict": p1["global_within_site_scribal_hand_concentration"]["verdict"],
            "tablet_site_lock_z": p1["global_tablet_site_concentration"]["z_score"],
            "roster_network_edges": p2["prosopography_roster_network"]["observed_recurring_pair_edges"],
            "roster_network_z": p2["prosopography_roster_network"]["edge_count_z"],
            "roster_network_verdict": p2["prosopography_roster_network"]["verdict"],
            "combined_knossos_verdict": p3["combined_accounting_candidates_audit"]["class_level_knossos_verdict"],
            "combined_crete_specificity_verdict": p3["combined_accounting_candidates_audit"]["class_level_crete_specificity_verdict"],
        }

    if dest_name == "15_transitional_signs.json":
        cal = data["blind_known_sign_calibration"]
        tr = data["unread_transitional_signs_audit"]
        return {
            "thresholds_sha256": data["preregistered_thresholds_sha256"][:16],
            "blind_known_signs_evaluated": cal["n_known_signs_evaluated"],
            "blind_vowel_top1": cal["vowel_column_blind_recovery"]["top1_accuracy"],
            "blind_vowel_verdict": cal["vowel_column_blind_recovery"]["verdict"],
            "blind_consonant_top1": cal["consonant_row_blind_recovery"]["top1_accuracy"],
            "blind_consonant_z": cal["consonant_row_blind_recovery"]["z_score"],
            "blind_consonant_verdict": cal["consonant_row_blind_recovery"]["verdict"],
            "unread_signs_profiled": tr["n_unread_signs_profiled"],
            "signs_with_exact_minimal_pairs": tr["n_signs_with_exact_minimal_pairs"],
            "suggestive_vowel_candidates": tr["n_suggestive_vowel_candidates"],
            "suggestive_consonant_candidates": tr["n_suggestive_consonant_candidates"],
        }

    if dest_name == "16_cross_script_alignment.json":
        p1 = data["pillar_4_1_chic_vs_linear_a"]
        p2 = data["pillar_4_2_linear_a_vs_cypro_minoan"]
        p3 = data["pillar_4_3_three_script_structural_typology"]
        ch_by = {t["label"]: t for t in p1["alignment_tests"]}
        cm_by = {t["label"]: t for t in p2["alignment_tests"]}
        prof_by = {p["subcorpus"]: p for p in p3["structural_morphology_profiles"]}
        return {
            "thresholds_sha256": data["preregistered_thresholds_sha256"][:16],
            "chic_archives_vs_la_clay_verdict": ch_by["chic_archives_vs_la_clay_ledgers"]["verdict"],
            "chic_archives_vs_la_clay_map_z": ch_by["chic_archives_vs_la_clay_ledgers"]["sign_map_null_z"],
            "chic_archives_vs_la_clay_seq_z": ch_by["chic_archives_vs_la_clay_ledgers"]["sequence_null_z"],
            "chic_seals_vs_la_stone_verdict": ch_by["chic_seals_vs_la_stone_ritual"]["verdict"],
            "cm_vs_la_lr_len2_verdict": cm_by["cm_vs_la_lr_merged_len2plus"]["verdict"],
            "cm_vs_la_lr_len3_matches": cm_by["cm_vs_la_lr_merged_len3plus"]["observed_exact_matches"],
            "cm_prefix_z": prof_by["Cypro_Minoan_All"]["prefix_z"],
            "cm_suffix_z": prof_by["Cypro_Minoan_All"]["suffix_z"],
            "three_script_len3_matches": p3["three_script_simultaneous_overlap"]["n_len3plus_tri_matches"],
        }

    if dest_name == "17_hypothesis_ledger.json":
        sc = data["summary_counts"]
        mc = data["manifest_integrity_check"]
        return {
            "engine_config_sha256": data["engine_config_sha256"][:16],
            "total_hypotheses": sc["total_hypotheses"],
            "confirmed_count": sc["CONFIRMED"],
            "suggestive_count": sc["SUGGESTIVE"],
            "null_count": sc["NULL"],
            "manifest_verified": mc.get("verified"),
            "sample_word_queries": len(data.get("sample_word_role_queries", [])),
            "sample_sign_queries": len(data.get("sample_sign_substitution_queries", [])),
        }

    if dest_name == "18_boundary_stress_test.json":
        b1 = data["battery_1_word_boundaries"]
        b2 = data["battery_2_sign_multi_row_sweep"]
        b3 = data["battery_3_cross_script_and_subcorpus_splits"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "single_tablet_traps_all_null": b1["single_tablet_repetition_trap"]["all_gated_null"],
            "sign_substitutions_swept": b2["total_substitutions_tested"],
            "zero_confirmed_phonetic_leaks": b2["zero_confirmed_phonetic_leaks"],
            "single_tablet_signs_100pct_null": b2["single_tablet_signs_100pct_null"],
            "chic_9_matches_with_confirmed_role": b3["chic_9_matches_linear_a_role_audit"]["n_with_confirmed_role"],
            "chic_9_matches_with_suggestive_role": b3["chic_9_matches_linear_a_role_audit"]["n_with_suggestive_role"],
        }

    if dest_name == "19_non_ht_subcorpus_audit.json":
        p1 = data["pillar_1_ht_shadow_masking_sweep"]
        p2 = data["pillar_2_non_ht_syntax_and_rosters"]
        p3 = data["pillar_3_commodity_specialization_and_86ro"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "non_ht_clay_inscriptions": data["corpus_partition"]["non_ht_clay_only"],
            "unmasked_words_count": p1["n_unmasked_by_removing_ht"],
            "non_ht_slot_rigidity_verdict": p2["global_slot_rigidity"]["verdict"],
            "non_ht_site_lock_verdict": p2["global_tablet_site_lock"]["verdict"],
            "non_ht_roster_network_verdict": p2["non_ht_roster_network"]["verdict"],
            "all_sites_commodity_chi2_verdict": p3["all_major_sites_chi2"]["verdict"],
            "non_ht_sites_commodity_chi2_verdict": p3["non_ht_sites_only_chi2"]["verdict"],
        }

    if dest_name == "20_cross_site_bridges_audit.json":
        gt = data["global_consistency_tests"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "multi_site_clay_words": data["corpus_summary"]["total_multi_site_clay_words"],
            "slot_agree_all_verdict": gt["slot_agreement_all_43_bridges"]["verdict"],
            "slot_agree_all_z": gt["slot_agreement_all_43_bridges"]["z_score"],
            "slot_agree_18_rec_verdict": gt["slot_agreement_18_recurring_bridges"]["verdict"],
            "slot_agree_excl_kuro_kiro_verdict": gt["slot_agreement_excluding_kuro_kiro"]["verdict"],
            "commodity_preservation_verdict": gt["commodity_preservation_across_sites"]["verdict"],
            "mixed_support_bridges": data["support_type_audit"]["mixed_support_bridges_count"],
        }

    if dest_name == "21_morphological_splits_audit.json":
        p1 = data["pillar_1_syllabary_collision_null"]
        p2 = data["pillar_2_global_affix_proximity_and_shifts"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "clay_vocab_size": data["clay_vocab_size"],
            "prefix_1sign_pairs": p1["prefix_1sign"]["observed_pairs"],
            "prefix_1sign_z": p1["prefix_1sign"]["z_score"],
            "prefix_1sign_verdict": p1["prefix_1sign"]["verdict"],
            "suffix_1sign_pairs": p1["suffix_1sign"]["observed_pairs"],
            "suffix_1sign_z": p1["suffix_1sign"]["z_score"],
            "suffix_1sign_verdict": p1["suffix_1sign"]["verdict"],
            "bipartite_compounds": p1["bipartite_compounds"]["observed_pairs"],
            "bipartite_verdict": p1["bipartite_compounds"]["verdict"],
            "prefix_same_site_verdict": p2["prefix_1sign"]["tests"]["same_site_overlap_rate"]["verdict"],
            "suffix_same_site_verdict": p2["suffix_1sign"]["tests"]["same_site_overlap_rate"]["verdict"],
        }

    if dest_name == "22_step6c_rosters_titles_windows.json":
        p1 = data["pillar_1_roster_vs_title_classifier"]
        ra2 = data["pillar_3_bipartite_compounds_and_ra2_audit"]["corpus_wide_ra2_vs_ra_audit"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "recurring_words_classified": p1["n_recurring_words_classified"],
            "bucket_counts": p1["bucket_counts"],
            "ra2_token_ht_verdict": ra2["token_level_ht_test"]["verdict"],
            "ra2_token_ht_z": ra2["token_level_ht_test"]["z_score"],
            "ra2_type_ht_verdict": ra2["type_level_ht_test"]["verdict"],
            "ra2_type_ht_z": ra2["type_level_ht_test"]["z_score"],
        }

    if dest_name == "23_step6d_neighborhood_frames.json":
        p1 = data["pillar_1_ordered_bigram_frames"]
        p3 = data["pillar_3_header_to_body_frames"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "ordered_bigrams_obs": p1["ordered_bigram_types_test"]["observed_recurring_bigrams"],
            "ordered_bigrams_z": p1["ordered_bigram_types_test"]["z_score"],
            "ordered_bigrams_verdict": p1["ordered_bigram_types_test"]["verdict"],
            "header_body_obs": p3["observed_recurring_pairs"],
            "header_body_z": p3["z_score"],
            "header_body_verdict": p3["verdict"],
        }

    if dest_name == "24_step7a_metrology_audit.json":
        p1 = data["pillar_1_kuro_exact_census"]
        p3 = data["pillar_3_commodity_fraction_metrology"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "exact_intact_simple_matches": p1["exact_intact_simple_matches"],
            "total_intact_simple_blocks": p1["total_intact_simple_blocks"],
            "special_exact_proofs": p1["special_exact_proofs_count"],
            "vir_integer_law_verdict": p3["vir_integer_headcount_law"]["verdict"],
            "vir_integer_law_z": p3["vir_integer_headcount_law"]["z_score"],
            "regime_fraction_chi2_verdict": p3["fraction_sign_regime_specialization_chi2"]["verdict"],
            "regime_fraction_chi2_z": p3["fraction_sign_regime_specialization_chi2"]["z_score"],
            "dry_vs_liquid_chi2_verdict": p3["dry_vs_liquid_fraction_chi2"]["verdict"],
        }

    if dest_name == "25_step7b_logogram_metrology.json":
        p1 = data["pillar_1_blind_calibration"]
        p2 = data["pillar_2_unsolved_logograms"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "cal_3regime_bal_acc": p1["three_regime_calibration"]["balanced_accuracy"],
            "cal_3regime_z": p1["three_regime_calibration"]["z_score"],
            "cal_3regime_verdict": p1["three_regime_calibration"]["verdict"],
            "cal_dry_liquid_verdict": p1["dry_vs_liquid_calibration"]["verdict"],
            "dry_liquid_enabled": p1["dry_vs_liquid_axis_enabled"],
            "unsolved_profiled": p2["n_unsolved_profiled"],
            "unsolved_confirmed": p2["n_confirmed"],
            "unsolved_suggestive": p2["n_suggestive"],
        }

    if dest_name == "26_step7c_sealing_accounting_graph.json":
        p1 = data["pillar_1_regional_sealing_architecture"]
        p2 = data["pillar_2_wa_countermarks_vs_tablets"]
        p3 = data["pillar_3_sealing_to_tablet_bridges"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "wa_vs_wc_chi2_z": p1["wa_vs_wc_only_chi2"]["z_score"],
            "wa_vs_wc_chi2_verdict": p1["wa_vs_wc_only_chi2"]["verdict"],
            "countermark_spearman_rho": p2["spearman_rank_correlation"]["observed_rho"],
            "countermark_spearman_verdict": p2["spearman_rank_correlation"]["verdict"],
            "countermark_top10_overlap": p2["top10_countermark_overlap"]["observed_overlap"],
            "wc_vs_wa_richness_verdict": p3["wc_vs_wa_lexical_logogram_richness"]["verdict"],
            "bridge_l0_enrichment_verdict": p3["bridge_word_tablet_l0_header_enrichment"]["verdict"],
            "same_site_word_bridges": p3["n_same_site_word_bridges"],
            "same_site_ligature_bridges": p3["n_same_site_ligature_bridges"],
        }

    if dest_name == "27_step7d_sacred_clay_bridge.json":
        p1 = data["pillar_1_cross_register_stem_bridges"]
        p2 = data["pillar_2_shared_phonotactics"]
        p3 = data["pillar_3_register_affix_divergence"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "za_full_overall_rho": p2["za_full_vs_tablet"]["overall_sign_freq_spearman"]["observed_rho"],
            "za_full_overall_verdict": p2["za_full_vs_tablet"]["overall_sign_freq_spearman"]["verdict"],
            "za_deform_overall_rho": p2["za_deform_vs_tablet"]["overall_sign_freq_spearman"]["observed_rho"],
            "za_deform_overall_verdict": p2["za_deform_vs_tablet"]["overall_sign_freq_spearman"]["verdict"],
            "za_full_bigram_verdict": p2["za_full_vs_tablet"]["bigram_transition_cosine"]["verdict"],
            "za_exact_words_verdict": p1["za_full_vs_tablet"]["exact_words"]["verdict"],
            "zb_exact_words_verdict": p1["zb_pottery_vs_tablet"]["exact_words"]["verdict"],
            "zf_vs_za_3stem_verdict": p1["zf_metal_vs_za_stone"]["shared_nonidentical_3sign_stems"]["verdict"],
            "ja_a_stone_enrichment_verdict": p3["ja_a_initial_enrichment_za_full_vs_tablet"]["verdict"],
        }

    if dest_name == "28_step8a_paradigm_clustering.json":
        p1 = data["pillar_1_linear_b_blind_calibration"]
        p2 = data["pillar_2_linear_a_paradigm_boxes"]
        p3 = data["pillar_3_slot_and_register_validation"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "lb_kober_z": p1["kober_final_cv_vowel_swap_boxes"]["z_score"],
            "lb_kober_verdict": p1["kober_final_cv_vowel_swap_boxes"]["verdict"],
            "la_suf_strict_z": p2["suffix_strict_2x2_boxes"]["z_score"],
            "la_suf_strict_verdict": p2["suffix_strict_2x2_boxes"]["verdict"],
            "la_suf_bare_z": p2["suffix_bare_2x2_boxes"]["z_score"],
            "la_suf_bare_verdict": p2["suffix_bare_2x2_boxes"]["verdict"],
            "la_pref_bare_z": p2["prefix_bare_2x2_boxes"]["z_score"],
            "la_pref_bare_verdict": p2["prefix_bare_2x2_boxes"]["verdict"],
            "la_kober_z": p2["kober_final_cv_vowel_swap_boxes"]["z_score"],
            "la_kober_verdict": p2["kober_final_cv_vowel_swap_boxes"]["verdict"],
            "la_2sign_endings_z": p2["two_sign_ending_shared_pairs"]["z_score"],
            "la_2sign_endings_verdict": p2["two_sign_ending_shared_pairs"]["verdict"],
            "jai_za_shift_verdict": p3["jai_prefix_za_stone_register_shift"]["verdict"],
        }

    if dest_name == "29_step8b_la_lb_alignment.json":
        p1 = data["pillar_1_exact_and_geographic_overlap"]
        p2 = data["pillar_2_hellenized_stem_and_vowel_alignment"]
        p3 = data["pillar_3_role_stratification_and_syntax"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "exact_len3p_obs": p1["exact_len3p_vs_null"]["observed"],
            "exact_len3p_z": p1["exact_len3p_vs_null"]["z_score"],
            "exact_len3p_verdict": p1["exact_len3p_vs_null"]["verdict"],
            "exact_len4p_obs": p1["exact_len4p_vs_null"]["observed"],
            "exact_len4p_verdict": p1["exact_len4p_vs_null"]["verdict"],
            "crete_exact_3p_verdict": p1["crete_specificity_exact_len3p"]["verdict"],
            "stem_ext_verdict": p2["stem_extension_len3p_vs_null"]["verdict"],
            "final_vowel_verdict": p2["final_vowel_adaptation_len3p_vs_null"]["verdict"],
            "clay_vs_za_verdict": p3["clay_tablets_vs_za_stone_match_rate"]["verdict"],
            "ending2_rho": p3["two_sign_ending_freq_spearman"]["observed_rho"],
            "ending2_verdict": p3["two_sign_ending_freq_spearman"]["verdict"],
        }

    if dest_name == "30_step8c_targeted_context_audit.json":
        aa = data["audit_a_knossos_crete_only_context"]
        ab = data["audit_b_strict_prefix_swap_pairs"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "a1_la_body_numeric_verdict": aa["a1_la_body_numeric_enrichment"]["verdict"],
            "a1_la_body_numeric_z": aa["a1_la_body_numeric_enrichment"]["z_score"],
            "a2_central_south_crete_verdict": aa["a2_central_south_crete_provenance"]["verdict"],
            "a2_central_south_crete_z": aa["a2_central_south_crete_provenance"]["z_score"],
            "a3_knossos_roster_series_verdict": aa["a3_knossos_roster_series_enrichment"]["verdict"],
            "a3_knossos_roster_series_z": aa["a3_knossos_roster_series_enrichment"]["z_score"],
            "b1_prefix_support_verdict": ab["b1_same_support_register_agreement"]["verdict"],
            "b2_prefix_site_verdict": ab["b2_same_site_colocality"]["verdict"],
            "b3_prefix_slot_verdict": ab["b3_tablet_body_numeric_slot_agreement"]["verdict"],
        }

    if dest_name == "31_step9a_all_surface_joint_model.json":
        p1 = data["pillar_1_hagia_triada_room_archives"]
        p2 = data["pillar_2_physical_glyph_geometry"]
        p3 = data["pillar_3_chronological_stratigraphy"]
        p4 = data["pillar_4_multiscript_surface_graph"]
        return {
            "config_sha256": data["preregistered_config_sha256"][:16],
            "ht_room_support_verdict": p1["room_support_chi2"]["verdict"],
            "ht_room_commodity_verdict": p1["room_commodity_chi2"]["verdict"],
            "ht_room_vocab_purity_verdict": p1["room_vocabulary_purity"]["verdict"],
            "glyph_comm_vs_phon_verdict": p2["commodity_ideogram_vs_phonetic_height"]["verdict"],
            "glyph_hdr_vs_body_verdict": p2["opening_header_vs_body_height"]["verdict"],
            "glyph_num_vs_frac_verdict": p2["whole_numeral_vs_fraction_height"]["verdict"],
            "glyph_op_vs_body_verdict": p2["kuro_kiro_operator_vs_body_height"]["verdict"],
            "era_support_verdict": p3["era_support_chi2"]["verdict"],
            "era_sign_continuity_verdict": p3["cross_era_sign_continuity_spearman"]["verdict"],
            "multiscript_archival_verdict": p4["archival_clay_vs_seal_ritual_numeric_rate"]["verdict"],
        }

    return {}


PROOF_SPECS: list[dict[str, str | None]] = [
    {
        "phase": "Phase 1",
        "source": "data/processed/corpus_stats.json",
        "dest": "01_corpus_stats.json",
        "title": "Normalized Aegean Corpus Provenance (Linear A & Linear B)",
        "status": "PROVENANCE",
        "reproduce_command": "glypheion ingest",
        "figure": None,
        "test_suite": "tests/test_ingest.py",
    },
    {
        "phase": "Phase 2",
        "source": "metrics/linear_b_blind_report.json",
        "dest": "02_linear_b_blind_benchmark.json",
        "title": "Blind Linear B 5-Vowel Ventris Grid & MIT NeuroDecipher Benchmark",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion benchmark linear-b",
        "figure": "outputs/linear_b_validation_grid.png",
        "test_suite": "tests/test_blind_benchmark.py & tests/test_zero_phonetic_leakage.py",
    },
    {
        "phase": "Phase 3A",
        "source": "metrics/linear_a_accounting.json",
        "dest": "03a_linear_a_accounting_ht13.json",
        "title": "HT 13 Chipped-Clay Algebra Solve (RE-ZA = 5) & Minoan Fractions (J=1/2, B=1/5)",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion analyze",
        "figure": "outputs/ht13_tablet_decoded_overlay.png",
        "test_suite": "tests/test_engine.py",
    },
    {
        "phase": "Phase 3B",
        "source": "metrics/linear_a_inpaint.json",
        "dest": "03b_linear_a_lacuna_inpainting.json",
        "title": "Broken-Clay Lacuna Sign Restoration (SigLA Certainty-Masked)",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion analyze",
        "figure": "outputs/ht13_tablet_decoded_overlay.png",
        "test_suite": "tests/test_engine.py",
    },
    {
        "phase": "Phase 3C",
        "source": "metrics/linear_a_allographs.json",
        "dest": "03c_linear_a_allographs.json",
        "title": "Visual + Contextual Allograph Discovery & 3D Glyph Galaxy Coordinates",
        "status": "SUGGESTIVE",
        "reproduce_command": "glypheion analyze",
        "figure": "outputs/glyph_galaxy.html",
        "test_suite": "tests/test_engine.py",
    },
    {
        "phase": "Phase 5",
        "source": "data/processed/linear_a_bridge.json",
        "dest": "05_linear_a_b_bridge.json",
        "title": "Linear A <-> Knossos Linear B City Bridge, Affixes & HT 13 Cliques",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion bridge",
        "figure": "outputs/cretan_bridge_network.png",
        "test_suite": "tests/test_cross_reference.py",
    },
    {
        "phase": "Phase 6",
        "source": "data/processed/linear_a_deep_decipher.json",
        "dest": "06_deep_decipher_za_prayers.json",
        "title": "7-Slot Za Stone Altar Libation Alignment & Typological Fingerprint",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion decipher",
        "figure": "outputs/minoan_structural_decipherment.png",
        "test_suite": "tests/test_deep_decipher.py",
    },
    {
        "phase": "Phase 7",
        "source": "data/processed/minoan_lexicon_and_grammar.json",
        "dest": "07_minoan_lexicon_and_grammar.json",
        "title": "MDL Paradigm Grammar, Functional Headers, -o Deficit & Pre-Greek Non-Toponym Audit",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion lexicon",
        "figure": "outputs/minoan_grammar_and_lexicon.png",
        "test_suite": "tests/test_minoan_lexicon.py",
    },
    {
        "phase": "Phase 8",
        "source": "data/processed/linear_a_bedrock.json",
        "dest": "08_linear_a_bedrock_shannon.json",
        "title": "Bedrock Synthesis: Shannon ~239k Decipherability Limit, CHIC, Rations & Trade Split",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion bedrock",
        "figure": "outputs/minoan_bedrock_synthesis.png",
        "test_suite": "tests/test_bedrock.py",
    },
    {
        "phase": "Phase 9",
        "source": "data/processed/cognate_decipher_report.json",
        "dest": "09_cognate_decipher_audit.json",
        "title": "Pre-Registered MCF-EM Cognate Study, 5x Greek Padding Audit & 50-Repeat Power Analysis",
        "status": "NOT REJECTED",
        "reproduce_command": "glypheion cognate",
        "figure": "outputs/cognate_decipher_dashboard.png",
        "test_suite": "tests/test_cognate_decipher.py",
    },
    {
        "phase": "Phase 9 (TXT)",
        "source": "outputs/cognate_decipher_report.txt",
        "dest": "09_cognate_decipher_audit.txt",
        "title": "Plain-Text Cognate Decipherment & Pre-Publication Audit Report",
        "status": "NOT REJECTED",
        "reproduce_command": "glypheion cognate",
        "figure": "outputs/cognate_decipher_dashboard.png",
        "test_suite": "tests/test_cognate_decipher.py",
    },
    {
        "phase": "Phase 9 (Lock)",
        "source": "preregistered.json",
        "dest": "09_preregistered.json",
        "title": "SHA-256 Pre-Registration Lockfile (Corpus, 8 IPA Lexicons, 20% Site Holdout)",
        "status": "PROVENANCE",
        "reproduce_command": "glypheion cognate",
        "figure": "outputs/cognate_decipher_dashboard.png",
        "test_suite": "tests/test_cognate_decipher.py",
    },
    {
        "phase": "Phase 10",
        "source": "data/processed/structural_slots_report.json",
        "dest": "10_structural_slots_and_motifs.json",
        "title": "Ideogram & Commodity Slot Enrichment, Scribal Motifs & Damaged-Tablet Restorations",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion structural",
        "figure": None,
        "test_suite": "tests/test_structural_slots.py",
    },
    {
        "phase": "Phase 10 (TXT)",
        "source": "outputs/structural_slots_report.txt",
        "dest": "10_structural_slots_and_motifs.txt",
        "title": "Plain-Text Ideogram Slots, Motifs & Broken-Clay Restoration Report",
        "status": "CONFIRMED",
        "reproduce_command": "glypheion structural",
        "figure": None,
        "test_suite": "tests/test_structural_slots.py",
    },
    {
        "phase": "Phase 11",
        "source": "data/processed/internal_structure_report.json",
        "dest": "11_internal_structural_decipherment.json",
        "title": "Internal Structural Sprint (Zakros ZA Fix Applied — See 11B Audit for Null/Suggestive Gates)",
        "status": "AUDITED (SEE 11B)",
        "reproduce_command": "glypheion internal-structure",
        "figure": None,
        "test_suite": "tests/test_internal_structure.py",
    },
    {
        "phase": "Phase 11 (TXT)",
        "source": "outputs/internal_structure_report.txt",
        "dest": "11_internal_structural_decipherment.txt",
        "title": "Plain-Text Internal Structural Decipherment Sprint Report (Zakros ZA Fix Applied)",
        "status": "AUDITED (SEE 11B)",
        "reproduce_command": "glypheion internal-structure",
        "figure": None,
        "test_suite": "tests/test_internal_structure.py",
    },
    {
        "phase": "Phase 11B (Audit)",
        "source": "data/processed/internal_structure_audit_report.json",
        "dest": "11b_internal_structure_audit.json",
        "title": "Pre-Registered Audit of Phase 11 (Overlap Null, Non-Formula Length/Affixes, Role Holdout/ARI & Coverage)",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-internal-structure",
        "figure": None,
        "test_suite": "tests/test_internal_structure_audit.py",
    },
    {
        "phase": "Phase 11B (Audit TXT)",
        "source": "outputs/internal_structure_audit_report.txt",
        "dest": "11b_internal_structure_audit.txt",
        "title": "Plain-Text Pre-Registered Methodological Audit of Phase 11",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-internal-structure",
        "figure": None,
        "test_suite": "tests/test_internal_structure_audit.py",
    },
    {
        "phase": "Phase 12 (Core Audit)",
        "source": "data/processed/core_discoveries_audit_report.json",
        "dest": "12_core_discoveries_audit.json",
        "title": "Pre-Registered Core-Discoveries Audit (HT 13 & 10 Ledgers, Fractions, 5-Fold Inpainting & Shannon Ceiling)",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-core",
        "figure": None,
        "test_suite": "tests/test_core_discoveries_audit.py",
    },
    {
        "phase": "Phase 12 (Core Audit TXT)",
        "source": "outputs/core_discoveries_audit_report.txt",
        "dest": "12_core_discoveries_audit.txt",
        "title": "Plain-Text Pre-Registered Core-Discoveries Audit Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-core",
        "figure": None,
        "test_suite": "tests/test_core_discoveries_audit.py",
    },
    {
        "phase": "Step 1A (Ratios)",
        "source": "data/processed/accounting_ratios_report.json",
        "dest": "13_accounting_ratios.json",
        "title": "Step 1A Cross-Tablet Commodity Ratios, Proportions, Balance & Scribal-Hand Audit",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-accounting-ratios",
        "figure": None,
        "test_suite": "tests/test_accounting_ratios.py",
    },
    {
        "phase": "Step 1A (Ratios TXT)",
        "source": "outputs/accounting_ratios_report.txt",
        "dest": "13_accounting_ratios.txt",
        "title": "Plain-Text Step 1A Cross-Tablet Commodity Ratios & Accounting Syntax Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-accounting-ratios",
        "figure": None,
        "test_suite": "tests/test_accounting_ratios.py",
    },
    {
        "phase": "Step 2 (Prosopography)",
        "source": "data/processed/prosopography_slots_report.json",
        "dest": "14_prosopography_slots.json",
        "title": "Step 2 Proper-Noun Slots, Prosopography Roster Networks & Cross-Script Linear B Onomastics",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-prosopography",
        "figure": None,
        "test_suite": "tests/test_prosopography_slots.py",
    },
    {
        "phase": "Step 2 (Prosopography TXT)",
        "source": "outputs/prosopography_slots_report.txt",
        "dest": "14_prosopography_slots.txt",
        "title": "Plain-Text Step 2 Proper-Noun Slots & Prosopography Network Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-prosopography",
        "figure": None,
        "test_suite": "tests/test_prosopography_slots.py",
    },
    {
        "phase": "Step 3 (Transitional Signs)",
        "source": "data/processed/transitional_signs_report.json",
        "dest": "15_transitional_signs.json",
        "title": "Step 3 Blind CV Calibration & Distributional Triangulation for Unread Linear A *NNN Signs",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-transitional-signs",
        "figure": None,
        "test_suite": "tests/test_transitional_signs.py",
    },
    {
        "phase": "Step 3 (Transitional Signs TXT)",
        "source": "outputs/transitional_signs_report.txt",
        "dest": "15_transitional_signs.txt",
        "title": "Plain-Text Step 3 Distributional Sign-Value Triangulation Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-transitional-signs",
        "figure": None,
        "test_suite": "tests/test_transitional_signs.py",
    },
    {
        "phase": "Step 4 (Cross-Script)",
        "source": "data/processed/cross_script_alignment_report.json",
        "dest": "16_cross_script_alignment.json",
        "title": "Step 4 Cross-Script Formula & Structural Alignment (Cretan Hieroglyphic, Linear A & Cypro-Minoan)",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-cross-script",
        "figure": None,
        "test_suite": "tests/test_cross_script_alignment.py",
    },
    {
        "phase": "Step 4 (Cross-Script TXT)",
        "source": "outputs/cross_script_alignment_report.txt",
        "dest": "16_cross_script_alignment.txt",
        "title": "Plain-Text Step 4 Cross-Script Formula & Structural Alignment Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-cross-script",
        "figure": None,
        "test_suite": "tests/test_cross_script_alignment.py",
    },
    {
        "phase": "Step 5 (Hypothesis Engine)",
        "source": "data/processed/hypothesis_ledger.json",
        "dest": "17_hypothesis_ledger.json",
        "title": "Step 5 Unified Falsifiable Hypothesis Ledger (Steps 1A-4 + Word/Sign Query Benchmarks)",
        "status": "AUDITED",
        "reproduce_command": "glypheion run-hypotheses",
        "figure": None,
        "test_suite": "tests/test_hypothesis_engine.py",
    },
    {
        "phase": "Step 5 (Hypothesis Engine TXT)",
        "source": "outputs/hypothesis_ledger.txt",
        "dest": "17_hypothesis_ledger.txt",
        "title": "Plain-Text Step 5 Unified Falsifiable Hypothesis Ledger Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion run-hypotheses",
        "figure": None,
        "test_suite": "tests/test_hypothesis_engine.py",
    },
    {
        "phase": "Step 5B (Boundary Stress Test)",
        "source": "data/processed/boundary_stress_test_report.json",
        "dest": "18_boundary_stress_test.json",
        "title": "Step 5B Adversarial Boundary Stress-Test Audit (Word Traps, 13-Row Sign Sweep & Subcorpus Splits)",
        "status": "AUDITED",
        "reproduce_command": "glypheion stress-test",
        "figure": None,
        "test_suite": "tests/test_boundary_stress_test.py",
    },
    {
        "phase": "Step 5B (Boundary Stress Test TXT)",
        "source": "outputs/boundary_stress_test_report.txt",
        "dest": "18_boundary_stress_test.txt",
        "title": "Plain-Text Step 5B Adversarial Boundary Stress-Test Audit Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion stress-test",
        "figure": None,
        "test_suite": "tests/test_boundary_stress_test.py",
    },
    {
        "phase": "Step 5C (Non-HT Subcorpus)",
        "source": "data/processed/non_ht_subcorpus_audit.json",
        "dest": "19_non_ht_subcorpus_audit.json",
        "title": "Step 5C Non-Hagia Triada Subcorpus Audit (Zakros, Khania, Phaistos, Commodity Specialization & Bridges)",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-non-ht",
        "figure": None,
        "test_suite": "tests/test_non_ht_subcorpus_audit.py",
    },
    {
        "phase": "Step 5C (Non-HT Subcorpus TXT)",
        "source": "outputs/non_ht_subcorpus_audit.txt",
        "dest": "19_non_ht_subcorpus_audit.txt",
        "title": "Plain-Text Step 5C Non-Hagia Triada Subcorpus Audit Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-non-ht",
        "figure": None,
        "test_suite": "tests/test_non_ht_subcorpus_audit.py",
    },
    {
        "phase": "Step 6A (Cross-Site Bridges)",
        "source": "data/processed/cross_site_bridges_audit.json",
        "dest": "20_cross_site_bridges_audit.json",
        "title": "Step 6A Cross-Site Word Bridge Role & Commodity Consistency Audit Across Cretan Palaces",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-cross-site-bridges",
        "figure": None,
        "test_suite": "tests/test_cross_site_bridges.py",
    },
    {
        "phase": "Step 6A (Cross-Site Bridges TXT)",
        "source": "outputs/cross_site_bridges_audit.txt",
        "dest": "20_cross_site_bridges_audit.txt",
        "title": "Plain-Text Step 6A Cross-Site Word Bridge Role & Commodity Consistency Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-cross-site-bridges",
        "figure": None,
        "test_suite": "tests/test_cross_site_bridges.py",
    },
    {
        "phase": "Step 6B (Morphological Splits)",
        "source": "data/processed/morphological_splits_audit.json",
        "dest": "21_morphological_splits_audit.json",
        "title": "Step 6B Systematic Morphological Split, Affix-Flip, Subscript-Variant & Compound Audit",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-morphological-splits",
        "figure": None,
        "test_suite": "tests/test_morphological_splits.py",
    },
    {
        "phase": "Step 6B (Morphological Splits TXT)",
        "source": "outputs/morphological_splits_audit.txt",
        "dest": "21_morphological_splits_audit.txt",
        "title": "Plain-Text Step 6B Systematic Morphological Split & Affix Audit Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-morphological-splits",
        "figure": None,
        "test_suite": "tests/test_morphological_splits.py",
    },
    {
        "phase": "Step 6C (Rosters, Titles & Windows)",
        "source": "data/processed/step6c_rosters_titles_windows.json",
        "dest": "22_step6c_rosters_titles_windows.json",
        "title": "Step 6C Roster Names vs. Admin Titles, Borderline Context-Window & Corpus-Wide RA2 Audit",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-rosters-and-windows",
        "figure": None,
        "test_suite": "tests/test_roster_titles_and_windows.py",
    },
    {
        "phase": "Step 6C (Rosters, Titles & Windows TXT)",
        "source": "outputs/step6c_rosters_titles_windows.txt",
        "dest": "22_step6c_rosters_titles_windows.txt",
        "title": "Plain-Text Step 6C Roster Names vs. Admin Titles & Context-Window Audit Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-rosters-and-windows",
        "figure": None,
        "test_suite": "tests/test_roster_titles_and_windows.py",
    },
    {
        "phase": "Step 6D (Neighborhood Frames)",
        "source": "data/processed/step6d_neighborhood_frames.json",
        "dest": "23_step6d_neighborhood_frames.json",
        "title": "Step 6D Compound/Bridge Ordered Bigram Frames, Header->Body Locks & Local-vs-Cross-Palace Body Audit",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-neighborhood-frames",
        "figure": None,
        "test_suite": "tests/test_neighborhood_frames.py",
    },
    {
        "phase": "Step 6D (Neighborhood Frames TXT)",
        "source": "outputs/step6d_neighborhood_frames.txt",
        "dest": "23_step6d_neighborhood_frames.txt",
        "title": "Plain-Text Step 6D Compound/Bridge Neighborhood Frames & Quantity Audit Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-neighborhood-frames",
        "figure": None,
        "test_suite": "tests/test_neighborhood_frames.py",
    },
    {
        "phase": "Step 7A (Metrology & Fractions)",
        "source": "data/processed/step7a_metrology_audit.json",
        "dest": "24_step7a_metrology_audit.json",
        "title": "Step 7A Exact Rational Fractional Arithmetic, KU-RO/PO-TO-KU-RO/KI-RO & Commodity Metrology Audit",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-metrology",
        "figure": None,
        "test_suite": "tests/test_metrology_audit.py",
    },
    {
        "phase": "Step 7A (Metrology & Fractions TXT)",
        "source": "outputs/step7a_metrology_audit.txt",
        "dest": "24_step7a_metrology_audit.txt",
        "title": "Plain-Text Step 7A Exact Rational Fractional Arithmetic & Commodity Metrology Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-metrology",
        "figure": None,
        "test_suite": "tests/test_metrology_audit.py",
    },
    {
        "phase": "Step 7B (Logogram Metrology)",
        "source": "data/processed/step7b_logogram_metrology.json",
        "dest": "25_step7b_logogram_metrology.json",
        "title": "Step 7B Blind-Calibrated Unsolved Logogram Metrology Classifier (*304, *305, *308, *307 & Peers)",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-logograms",
        "figure": None,
        "test_suite": "tests/test_logogram_metrology.py",
    },
    {
        "phase": "Step 7B (Logogram Metrology TXT)",
        "source": "outputs/step7b_logogram_metrology.txt",
        "dest": "25_step7b_logogram_metrology.txt",
        "title": "Plain-Text Step 7B Blind-Calibrated Unsolved Logogram Metrology Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-logograms",
        "figure": None,
        "test_suite": "tests/test_logogram_metrology.py",
    },
    {
        "phase": "Step 7C (Sealing Graph)",
        "source": "data/processed/step7c_sealing_accounting_graph.json",
        "dest": "26_step7c_sealing_accounting_graph.json",
        "title": "Step 7C Hidden Accounting Graph (Wa/Wb/Wc Clay Sealings <-> Ledger Tablets Reconciliation)",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-sealing-graph",
        "figure": None,
        "test_suite": "tests/test_sealing_accounting_graph.py",
    },
    {
        "phase": "Step 7C (Sealing Graph TXT)",
        "source": "outputs/step7c_sealing_accounting_graph.txt",
        "dest": "26_step7c_sealing_accounting_graph.txt",
        "title": "Plain-Text Step 7C Hidden Accounting Graph Reconciliation Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-sealing-graph",
        "figure": None,
        "test_suite": "tests/test_sealing_accounting_graph.py",
    },
    {
        "phase": "Step 7D (Sacred vs Clay Bridge)",
        "source": "data/processed/step7d_sacred_clay_bridge.json",
        "dest": "27_step7d_sacred_clay_bridge.json",
        "title": "Step 7D Sacred Stone & Non-Clay (Za/Zb/Zf/Zg) <-> Administrative Clay (Tablet) Stem, Affix & Phonotactic Bridge",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-sacred-clay-bridge",
        "figure": None,
        "test_suite": "tests/test_sacred_clay_bridge.py",
    },
    {
        "phase": "Step 7D (Sacred vs Clay Bridge TXT)",
        "source": "outputs/step7d_sacred_clay_bridge.txt",
        "dest": "27_step7d_sacred_clay_bridge.txt",
        "title": "Plain-Text Step 7D Sacred Stone & Non-Clay <-> Administrative Clay Bridge Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-sacred-clay-bridge",
        "figure": None,
        "test_suite": "tests/test_sacred_clay_bridge.py",
    },
    {
        "phase": "Step 8A (Paradigm Clustering)",
        "source": "data/processed/step8a_paradigm_clustering.json",
        "dest": "28_step8a_paradigm_clustering.json",
        "title": "Step 8A Deep Morphological Paradigm Clustering (Blind Linear B Calibration + Combined LA 2x2 Boxes & Kober Swaps)",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-paradigms",
        "figure": None,
        "test_suite": "tests/test_paradigm_clustering.py",
    },
    {
        "phase": "Step 8A (Paradigm Clustering TXT)",
        "source": "outputs/step8a_paradigm_clustering.txt",
        "dest": "28_step8a_paradigm_clustering.txt",
        "title": "Plain-Text Step 8A Deep Morphological Paradigm Clustering Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-paradigms",
        "figure": None,
        "test_suite": "tests/test_paradigm_clustering.py",
    },
    {
        "phase": "Step 8B (LA <-> LB Alignment)",
        "source": "data/processed/step8b_la_lb_alignment.json",
        "dest": "29_step8b_la_lb_alignment.json",
        "title": "Step 8B Null-Calibrated Linear A <-> Linear B Phonetic, Geographic (Crete vs. Mainland) & Structural Alignment",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-la-lb-alignment",
        "figure": None,
        "test_suite": "tests/test_la_lb_alignment.py",
    },
    {
        "phase": "Step 8B (LA <-> LB Alignment TXT)",
        "source": "outputs/step8b_la_lb_alignment.txt",
        "dest": "29_step8b_la_lb_alignment.txt",
        "title": "Plain-Text Step 8B Null-Calibrated Linear A <-> Linear B Alignment Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-la-lb-alignment",
        "figure": None,
        "test_suite": "tests/test_la_lb_alignment.py",
    },
    {
        "phase": "Step 8C (Targeted Context Audit)",
        "source": "data/processed/step8c_targeted_context_audit.json",
        "dest": "30_step8c_targeted_context_audit.json",
        "title": "Step 8C Targeted Audit of Knossos CRETE_ONLY Matches & Step 8A Strict Prefix-Swap Pairs",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-targeted-contexts",
        "figure": None,
        "test_suite": "tests/test_targeted_context_audit.py",
    },
    {
        "phase": "Step 8C (Targeted Context Audit TXT)",
        "source": "outputs/step8c_targeted_context_audit.txt",
        "dest": "30_step8c_targeted_context_audit.txt",
        "title": "Plain-Text Step 8C Targeted Context & Prefix-Swap Audit Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-targeted-contexts",
        "figure": None,
        "test_suite": "tests/test_targeted_context_audit.py",
    },
    {
        "phase": "Step 9A (All-Surface Joint Model)",
        "source": "data/processed/step9a_all_surface_joint_model.json",
        "dest": "31_step9a_all_surface_joint_model.json",
        "title": "Step 9A All-Surface Joint Model (Hagia Triada Room Archives, 3,086 Carved Glyph Surfaces, MM/LM Chronology & 4-Script Graph)",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-all-surface",
        "figure": None,
        "test_suite": "tests/test_all_surface_joint_model.py",
    },
    {
        "phase": "Step 9A (All-Surface Joint Model TXT)",
        "source": "outputs/step9a_all_surface_joint_model.txt",
        "dest": "31_step9a_all_surface_joint_model.txt",
        "title": "Plain-Text Step 9A All-Surface Joint Model Report",
        "status": "AUDITED",
        "reproduce_command": "glypheion audit-all-surface",
        "figure": None,
        "test_suite": "tests/test_all_surface_joint_model.py",
    },
]


def _render_readme(manifest: dict[str, Any]) -> str:
    lines = [
        "# GLYPHEION — Saved Empirical Proof Archive",
        "",
        "Every claim on [glypheion.com](https://www.glypheion.com) is backed by a deterministic, zero-LLM proof artifact in this directory. "
        "All checksums are recorded in [`MANIFEST.json`](./MANIFEST.json) and verified automatically by `pytest tests/test_proofs.py`.",
        "",
        f"> **Caveat on Null Language-Family Results:** {manifest['null_result_caveat']}",
        "",
        "## Proof Index",
        "",
        "| Phase | Proof File | Status | SHA-256 (prefix) | Size | Reproduce |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for item in manifest["proofs"]:
        kb = item["bytes"] / 1024.0
        lines.append(
            f"| {item['phase']} | [`{item['file']}`](./{item['file']}) — {item['title']} | "
            f"`{item['status']}` | `{item['sha256'][:12]}` | {kb:.1f} KB | `{item['reproduce_command']}` |"
        )

    lines.extend(
        [
            "",
            "## How to Verify Integrity",
            "",
            "```bash",
            "pytest tests/test_proofs.py",
            "```",
            "",
            "To rebuild this archive from freshly run local pipeline outputs:",
            "",
            "```bash",
            "glypheion export-proofs",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def build_proofs_archive(repo_root: Path = Path(".")) -> dict[str, Any]:
    """Copy all canonical proof artifacts into ``proofs/`` and emit ``MANIFEST.json`` + ``README.md``."""
    root = repo_root.resolve()
    proofs_dir = root / "proofs"
    proofs_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    total_bytes = 0

    for spec in PROOF_SPECS:
        src = root / str(spec["source"])
        if not src.exists():
            raise FileNotFoundError(f"Missing required proof source: {src}")
        dest_name = str(spec["dest"])
        dest = proofs_dir / dest_name
        shutil.copy2(src, dest)

        raw_text = dest.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN_LOCAL_PATH_TOKENS:
            if forbidden in raw_text:
                raise ValueError(f"Refusing to archive proof containing local path token {forbidden!r}: {dest_name}")

        metrics: dict[str, Any] = {}
        if dest.suffix == ".json":
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                metrics = _extract_metrics(dest_name, parsed)

        size_bytes = dest.stat().st_size
        total_bytes += size_bytes
        entries.append(
            {
                "phase": spec["phase"],
                "file": dest_name,
                "source_path": spec["source"],
                "title": spec["title"],
                "status": spec["status"],
                "bytes": size_bytes,
                "sha256": _sha256_file(dest),
                "reproduce_command": spec["reproduce_command"],
                "figure": spec["figure"],
                "test_suite": spec["test_suite"],
                "headline_metrics": metrics,
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_llm_policy": True,
        "null_result_caveat": NULL_RESULT_CAVEAT,
        "total_proof_files": len(entries),
        "total_bytes": total_bytes,
        "proofs": entries,
    }

    manifest_path = proofs_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    readme_path = proofs_dir / "README.md"
    readme_path.write_text(_render_readme(manifest), encoding="utf-8")

    return manifest


def verify_proofs_manifest(proofs_dir: Path = Path("proofs")) -> dict[str, Any]:
    """Verify every file in ``proofs/MANIFEST.json`` exists, matches SHA-256, and passes hygiene checks."""
    manifest_path = proofs_dir / "MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing proofs manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("null_result_caveat") != NULL_RESULT_CAVEAT:
        raise AssertionError("MANIFEST.json is missing the exact verbatim null_result_caveat.")

    checked = 0
    for item in manifest["proofs"]:
        fpath = proofs_dir / item["file"]
        if not fpath.exists():
            raise FileNotFoundError(f"Proof file listed in MANIFEST.json is missing: {fpath}")
        actual_sha = _sha256_file(fpath)
        if actual_sha != item["sha256"]:
            raise AssertionError(
                f"SHA-256 mismatch for {item['file']}: expected {item['sha256']}, got {actual_sha}"
            )
        raw_text = fpath.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN_LOCAL_PATH_TOKENS:
            if forbidden in raw_text:
                raise AssertionError(f"Local path token {forbidden!r} leaked into {item['file']}")
        if fpath.suffix == ".json":
            parsed = json.loads(raw_text)
            if item["file"] == "09_cognate_decipher_audit.json":
                fv = parsed["findings_verdicts"]
                if fv.get("H0_aegean_isolate_consistent") != "NOT REJECTED":
                    raise AssertionError("Cognate audit proof must mark H0 as NOT REJECTED.")
                if parsed.get("null_result_caveat") != NULL_RESULT_CAVEAT:
                    raise AssertionError("Cognate audit proof missing verbatim null_result_caveat.")
        checked += 1

    return {
        "verified": True,
        "files_checked": checked,
        "total_bytes": manifest["total_bytes"],
    }
