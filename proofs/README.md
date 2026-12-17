# GLYPHEION — Saved Empirical Proof Archive

Every claim on [glypheion.com](https://www.glypheion.com) is backed by a deterministic, zero-LLM proof artifact in this directory. All checksums are recorded in [`MANIFEST.json`](./MANIFEST.json) and verified automatically by `pytest tests/test_proofs.py`.

> **Caveat on Null Language-Family Results:** A null result here means no tested lexicon matched at this data size; it does not prove Linear A is an isolate.

## Proof Index

| Phase | Proof File | Status | SHA-256 (prefix) | Size | Reproduce |
| --- | --- | --- | --- | ---: | --- |
| Phase 1 | [`01_corpus_stats.json`](./01_corpus_stats.json) — Normalized Aegean Corpus Provenance (Linear A & Linear B) | `PROVENANCE` | `3636b6d39d1d` | 1.2 KB | `glypheion ingest` |
| Phase 2 | [`02_linear_b_blind_benchmark.json`](./02_linear_b_blind_benchmark.json) — Blind Linear B 5-Vowel Ventris Grid & MIT NeuroDecipher Benchmark | `CONFIRMED` | `7467be58757d` | 29.1 KB | `glypheion benchmark linear-b` |
| Phase 3A | [`03a_linear_a_accounting_ht13.json`](./03a_linear_a_accounting_ht13.json) — HT 13 Chipped-Clay Algebra Solve (RE-ZA = 5) & Minoan Fractions (J=1/2, B=1/5) | `CONFIRMED` | `815960e3fb3e` | 244.9 KB | `glypheion analyze` |
| Phase 3B | [`03b_linear_a_lacuna_inpainting.json`](./03b_linear_a_lacuna_inpainting.json) — Broken-Clay Lacuna Sign Restoration (SigLA Certainty-Masked) | `CONFIRMED` | `7a70d05e0143` | 141.7 KB | `glypheion analyze` |
| Phase 3C | [`03c_linear_a_allographs.json`](./03c_linear_a_allographs.json) — Visual + Contextual Allograph Discovery & 3D Glyph Galaxy Coordinates | `SUGGESTIVE` | `1a9f6465a540` | 151.9 KB | `glypheion analyze` |
| Phase 5 | [`05_linear_a_b_bridge.json`](./05_linear_a_b_bridge.json) — Linear A <-> Knossos Linear B City Bridge, Affixes & HT 13 Cliques | `CONFIRMED` | `6dfc184a5b3b` | 84.5 KB | `glypheion bridge` |
| Phase 6 | [`06_deep_decipher_za_prayers.json`](./06_deep_decipher_za_prayers.json) — 7-Slot Za Stone Altar Libation Alignment & Typological Fingerprint | `CONFIRMED` | `2a823911f2d7` | 42.2 KB | `glypheion decipher` |
| Phase 7 | [`07_minoan_lexicon_and_grammar.json`](./07_minoan_lexicon_and_grammar.json) — MDL Paradigm Grammar, Functional Headers, -o Deficit & Pre-Greek Non-Toponym Audit | `CONFIRMED` | `d36df2a45341` | 217.5 KB | `glypheion lexicon` |
| Phase 8 | [`08_linear_a_bedrock_shannon.json`](./08_linear_a_bedrock_shannon.json) — Bedrock Synthesis: Shannon ~239k Decipherability Limit, CHIC, Rations & Trade Split | `CONFIRMED` | `6b28a66ecee7` | 59.5 KB | `glypheion bedrock` |
| Phase 9 | [`09_cognate_decipher_audit.json`](./09_cognate_decipher_audit.json) — Pre-Registered MCF-EM Cognate Study, 5x Greek Padding Audit & 50-Repeat Power Analysis | `NOT REJECTED` | `d1a01b5eb0ae` | 59.3 KB | `glypheion cognate` |
| Phase 9 (TXT) | [`09_cognate_decipher_audit.txt`](./09_cognate_decipher_audit.txt) — Plain-Text Cognate Decipherment & Pre-Publication Audit Report | `NOT REJECTED` | `4cacb2fac4f2` | 7.4 KB | `glypheion cognate` |
| Phase 9 (Lock) | [`09_preregistered.json`](./09_preregistered.json) — SHA-256 Pre-Registration Lockfile (Corpus, 8 IPA Lexicons, 20% Site Holdout) | `PROVENANCE` | `f934a3bf571d` | 31.8 KB | `glypheion cognate` |
| Phase 10 | [`10_structural_slots_and_motifs.json`](./10_structural_slots_and_motifs.json) — Ideogram & Commodity Slot Enrichment, Scribal Motifs & Damaged-Tablet Restorations | `CONFIRMED` | `e52938041da3` | 127.9 KB | `glypheion structural` |
| Phase 10 (TXT) | [`10_structural_slots_and_motifs.txt`](./10_structural_slots_and_motifs.txt) — Plain-Text Ideogram Slots, Motifs & Broken-Clay Restoration Report | `CONFIRMED` | `19e5748dacb5` | 17.7 KB | `glypheion structural` |
| Phase 11 | [`11_internal_structural_decipherment.json`](./11_internal_structural_decipherment.json) — Internal Structural Sprint (Zakros ZA Fix Applied — See 11B Audit for Null/Suggestive Gates) | `AUDITED (SEE 11B)` | `f731b70647a7` | 136.1 KB | `glypheion internal-structure` |
| Phase 11 (TXT) | [`11_internal_structural_decipherment.txt`](./11_internal_structural_decipherment.txt) — Plain-Text Internal Structural Decipherment Sprint Report (Zakros ZA Fix Applied) | `AUDITED (SEE 11B)` | `f098ffa010cf` | 3.2 KB | `glypheion internal-structure` |
| Phase 11B (Audit) | [`11b_internal_structure_audit.json`](./11b_internal_structure_audit.json) — Pre-Registered Audit of Phase 11 (Overlap Null, Non-Formula Length/Affixes, Role Holdout/ARI & Coverage) | `AUDITED` | `7c6b60cfcb55` | 97.9 KB | `glypheion audit-internal-structure` |
| Phase 11B (Audit TXT) | [`11b_internal_structure_audit.txt`](./11b_internal_structure_audit.txt) — Plain-Text Pre-Registered Methodological Audit of Phase 11 | `AUDITED` | `fbc6147b3945` | 7.0 KB | `glypheion audit-internal-structure` |
| Phase 12 (Core Audit) | [`12_core_discoveries_audit.json`](./12_core_discoveries_audit.json) — Pre-Registered Core-Discoveries Audit (HT 13 & 10 Ledgers, Fractions, 5-Fold Inpainting & Shannon Ceiling) | `AUDITED` | `e71afc21db7e` | 41.4 KB | `glypheion audit-core` |
| Phase 12 (Core Audit TXT) | [`12_core_discoveries_audit.txt`](./12_core_discoveries_audit.txt) — Plain-Text Pre-Registered Core-Discoveries Audit Report | `AUDITED` | `47eb42f1f429` | 5.4 KB | `glypheion audit-core` |
| Step 1A (Ratios) | [`13_accounting_ratios.json`](./13_accounting_ratios.json) — Step 1A Cross-Tablet Commodity Ratios, Proportions, Balance & Scribal-Hand Audit | `AUDITED` | `6ac50a22d065` | 33.9 KB | `glypheion audit-accounting-ratios` |
| Step 1A (Ratios TXT) | [`13_accounting_ratios.txt`](./13_accounting_ratios.txt) — Plain-Text Step 1A Cross-Tablet Commodity Ratios & Accounting Syntax Report | `AUDITED` | `6a6d531e0d00` | 6.8 KB | `glypheion audit-accounting-ratios` |
| Step 2 (Prosopography) | [`14_prosopography_slots.json`](./14_prosopography_slots.json) — Step 2 Proper-Noun Slots, Prosopography Roster Networks & Cross-Script Linear B Onomastics | `AUDITED` | `832c885ffad9` | 107.0 KB | `glypheion audit-prosopography` |
| Step 2 (Prosopography TXT) | [`14_prosopography_slots.txt`](./14_prosopography_slots.txt) — Plain-Text Step 2 Proper-Noun Slots & Prosopography Network Report | `AUDITED` | `5520d6193ac1` | 3.5 KB | `glypheion audit-prosopography` |
| Step 3 (Transitional Signs) | [`15_transitional_signs.json`](./15_transitional_signs.json) — Step 3 Blind CV Calibration & Distributional Triangulation for Unread Linear A *NNN Signs | `AUDITED` | `77bcdaedb5ac` | 92.1 KB | `glypheion audit-transitional-signs` |
| Step 3 (Transitional Signs TXT) | [`15_transitional_signs.txt`](./15_transitional_signs.txt) — Plain-Text Step 3 Distributional Sign-Value Triangulation Report | `AUDITED` | `e672a02e377a` | 6.7 KB | `glypheion audit-transitional-signs` |
| Step 4 (Cross-Script) | [`16_cross_script_alignment.json`](./16_cross_script_alignment.json) — Step 4 Cross-Script Formula & Structural Alignment (Cretan Hieroglyphic, Linear A & Cypro-Minoan) | `AUDITED` | `e2c169bc5c88` | 30.3 KB | `glypheion audit-cross-script` |
| Step 4 (Cross-Script TXT) | [`16_cross_script_alignment.txt`](./16_cross_script_alignment.txt) — Plain-Text Step 4 Cross-Script Formula & Structural Alignment Report | `AUDITED` | `2e66a2f5b38f` | 3.5 KB | `glypheion audit-cross-script` |
| Step 5 (Hypothesis Engine) | [`17_hypothesis_ledger.json`](./17_hypothesis_ledger.json) — Step 5 Unified Falsifiable Hypothesis Ledger (Steps 1A-4 + Word/Sign Query Benchmarks) | `AUDITED` | `d877d60b7578` | 22.1 KB | `glypheion run-hypotheses` |
| Step 5 (Hypothesis Engine TXT) | [`17_hypothesis_ledger.txt`](./17_hypothesis_ledger.txt) — Plain-Text Step 5 Unified Falsifiable Hypothesis Ledger Report | `AUDITED` | `53e2b90ba8d4` | 6.6 KB | `glypheion run-hypotheses` |
| Step 5B (Boundary Stress Test) | [`18_boundary_stress_test.json`](./18_boundary_stress_test.json) — Step 5B Adversarial Boundary Stress-Test Audit (Word Traps, 13-Row Sign Sweep & Subcorpus Splits) | `AUDITED` | `9482634fe9a0` | 34.0 KB | `glypheion stress-test` |
| Step 5B (Boundary Stress Test TXT) | [`18_boundary_stress_test.txt`](./18_boundary_stress_test.txt) — Plain-Text Step 5B Adversarial Boundary Stress-Test Audit Report | `AUDITED` | `76211748795d` | 7.9 KB | `glypheion stress-test` |
| Step 5C (Non-HT Subcorpus) | [`19_non_ht_subcorpus_audit.json`](./19_non_ht_subcorpus_audit.json) — Step 5C Non-Hagia Triada Subcorpus Audit (Zakros, Khania, Phaistos, Commodity Specialization & Bridges) | `AUDITED` | `ae7c1e41b7ce` | 35.9 KB | `glypheion audit-non-ht` |
| Step 5C (Non-HT Subcorpus TXT) | [`19_non_ht_subcorpus_audit.txt`](./19_non_ht_subcorpus_audit.txt) — Plain-Text Step 5C Non-Hagia Triada Subcorpus Audit Report | `AUDITED` | `a79d487e7586` | 6.5 KB | `glypheion audit-non-ht` |
| Step 6A (Cross-Site Bridges) | [`20_cross_site_bridges_audit.json`](./20_cross_site_bridges_audit.json) — Step 6A Cross-Site Word Bridge Role & Commodity Consistency Audit Across Cretan Palaces | `AUDITED` | `8b6b3ffe3645` | 75.3 KB | `glypheion audit-cross-site-bridges` |
| Step 6A (Cross-Site Bridges TXT) | [`20_cross_site_bridges_audit.txt`](./20_cross_site_bridges_audit.txt) — Plain-Text Step 6A Cross-Site Word Bridge Role & Commodity Consistency Report | `AUDITED` | `c631ac482299` | 9.0 KB | `glypheion audit-cross-site-bridges` |
| Step 6B (Morphological Splits) | [`21_morphological_splits_audit.json`](./21_morphological_splits_audit.json) — Step 6B Systematic Morphological Split, Affix-Flip, Subscript-Variant & Compound Audit | `AUDITED` | `2f1ed1186446` | 30.2 KB | `glypheion audit-morphological-splits` |
| Step 6B (Morphological Splits TXT) | [`21_morphological_splits_audit.txt`](./21_morphological_splits_audit.txt) — Plain-Text Step 6B Systematic Morphological Split & Affix Audit Report | `AUDITED` | `e8877e4b3b0a` | 8.9 KB | `glypheion audit-morphological-splits` |
| Step 6C (Rosters, Titles & Windows) | [`22_step6c_rosters_titles_windows.json`](./22_step6c_rosters_titles_windows.json) — Step 6C Roster Names vs. Admin Titles, Borderline Context-Window & Corpus-Wide RA2 Audit | `AUDITED` | `ce4296ee3fb4` | 56.2 KB | `glypheion audit-rosters-and-windows` |
| Step 6C (Rosters, Titles & Windows TXT) | [`22_step6c_rosters_titles_windows.txt`](./22_step6c_rosters_titles_windows.txt) — Plain-Text Step 6C Roster Names vs. Admin Titles & Context-Window Audit Report | `AUDITED` | `239c6e7d0d00` | 5.0 KB | `glypheion audit-rosters-and-windows` |
| Step 6D (Neighborhood Frames) | [`23_step6d_neighborhood_frames.json`](./23_step6d_neighborhood_frames.json) — Step 6D Compound/Bridge Ordered Bigram Frames, Header->Body Locks & Local-vs-Cross-Palace Body Audit | `AUDITED` | `3aafa230919a` | 32.0 KB | `glypheion audit-neighborhood-frames` |
| Step 6D (Neighborhood Frames TXT) | [`23_step6d_neighborhood_frames.txt`](./23_step6d_neighborhood_frames.txt) — Plain-Text Step 6D Compound/Bridge Neighborhood Frames & Quantity Audit Report | `AUDITED` | `f55068a9be8c` | 6.4 KB | `glypheion audit-neighborhood-frames` |
| Step 7A (Metrology & Fractions) | [`24_step7a_metrology_audit.json`](./24_step7a_metrology_audit.json) — Step 7A Exact Rational Fractional Arithmetic, KU-RO/PO-TO-KU-RO/KI-RO & Commodity Metrology Audit | `AUDITED` | `2bc2bac8ee48` | 19.7 KB | `glypheion audit-metrology` |
| Step 7A (Metrology & Fractions TXT) | [`24_step7a_metrology_audit.txt`](./24_step7a_metrology_audit.txt) — Plain-Text Step 7A Exact Rational Fractional Arithmetic & Commodity Metrology Report | `AUDITED` | `f20b6ff0bfa1` | 5.8 KB | `glypheion audit-metrology` |
| Step 7B (Logogram Metrology) | [`25_step7b_logogram_metrology.json`](./25_step7b_logogram_metrology.json) — Step 7B Blind-Calibrated Unsolved Logogram Metrology Classifier (*304, *305, *308, *307 & Peers) | `AUDITED` | `f5ca34d2ae05` | 89.5 KB | `glypheion audit-logograms` |
| Step 7B (Logogram Metrology TXT) | [`25_step7b_logogram_metrology.txt`](./25_step7b_logogram_metrology.txt) — Plain-Text Step 7B Blind-Calibrated Unsolved Logogram Metrology Report | `AUDITED` | `c59c692f881c` | 6.7 KB | `glypheion audit-logograms` |
| Step 7C (Sealing Graph) | [`26_step7c_sealing_accounting_graph.json`](./26_step7c_sealing_accounting_graph.json) — Step 7C Hidden Accounting Graph (Wa/Wb/Wc Clay Sealings <-> Ledger Tablets Reconciliation) | `AUDITED` | `5bf8d17e9d86` | 16.6 KB | `glypheion audit-sealing-graph` |
| Step 7C (Sealing Graph TXT) | [`26_step7c_sealing_accounting_graph.txt`](./26_step7c_sealing_accounting_graph.txt) — Plain-Text Step 7C Hidden Accounting Graph Reconciliation Report | `AUDITED` | `a6c0c47a177f` | 4.7 KB | `glypheion audit-sealing-graph` |
| Step 7D (Sacred vs Clay Bridge) | [`27_step7d_sacred_clay_bridge.json`](./27_step7d_sacred_clay_bridge.json) — Step 7D Sacred Stone & Non-Clay (Za/Zb/Zf/Zg) <-> Administrative Clay (Tablet) Stem, Affix & Phonotactic Bridge | `AUDITED` | `dbcf2287ff39` | 37.1 KB | `glypheion audit-sacred-clay-bridge` |
| Step 7D (Sacred vs Clay Bridge TXT) | [`27_step7d_sacred_clay_bridge.txt`](./27_step7d_sacred_clay_bridge.txt) — Plain-Text Step 7D Sacred Stone & Non-Clay <-> Administrative Clay Bridge Report | `AUDITED` | `2ca6a8aa9217` | 8.6 KB | `glypheion audit-sacred-clay-bridge` |
| Step 8A (Paradigm Clustering) | [`28_step8a_paradigm_clustering.json`](./28_step8a_paradigm_clustering.json) — Step 8A Deep Morphological Paradigm Clustering (Blind Linear B Calibration + Combined LA 2x2 Boxes & Kober Swaps) | `AUDITED` | `1cc22864104d` | 133.9 KB | `glypheion audit-paradigms` |
| Step 8A (Paradigm Clustering TXT) | [`28_step8a_paradigm_clustering.txt`](./28_step8a_paradigm_clustering.txt) — Plain-Text Step 8A Deep Morphological Paradigm Clustering Report | `AUDITED` | `dacaf28a92be` | 7.5 KB | `glypheion audit-paradigms` |
| Step 8B (LA <-> LB Alignment) | [`29_step8b_la_lb_alignment.json`](./29_step8b_la_lb_alignment.json) — Step 8B Null-Calibrated Linear A <-> Linear B Phonetic, Geographic (Crete vs. Mainland) & Structural Alignment | `AUDITED` | `eaca9ce39bb6` | 25.8 KB | `glypheion audit-la-lb-alignment` |
| Step 8B (LA <-> LB Alignment TXT) | [`29_step8b_la_lb_alignment.txt`](./29_step8b_la_lb_alignment.txt) — Plain-Text Step 8B Null-Calibrated Linear A <-> Linear B Alignment Report | `AUDITED` | `80a5cb222dc6` | 5.9 KB | `glypheion audit-la-lb-alignment` |
| Step 8C (Targeted Context Audit) | [`30_step8c_targeted_context_audit.json`](./30_step8c_targeted_context_audit.json) — Step 8C Targeted Audit of Knossos CRETE_ONLY Matches & Step 8A Strict Prefix-Swap Pairs | `AUDITED` | `41131cf0f20c` | 37.1 KB | `glypheion audit-targeted-contexts` |
| Step 8C (Targeted Context Audit TXT) | [`30_step8c_targeted_context_audit.txt`](./30_step8c_targeted_context_audit.txt) — Plain-Text Step 8C Targeted Context & Prefix-Swap Audit Report | `AUDITED` | `9e823945c5e7` | 5.5 KB | `glypheion audit-targeted-contexts` |
| Step 9A (All-Surface Joint Model) | [`31_step9a_all_surface_joint_model.json`](./31_step9a_all_surface_joint_model.json) — Step 9A All-Surface Joint Model (Hagia Triada Room Archives, 3,086 Carved Glyph Surfaces, MM/LM Chronology & 4-Script Graph) | `AUDITED` | `cfc690916204` | 9.7 KB | `glypheion audit-all-surface` |
| Step 9A (All-Surface Joint Model TXT) | [`31_step9a_all_surface_joint_model.txt`](./31_step9a_all_surface_joint_model.txt) — Plain-Text Step 9A All-Surface Joint Model Report | `AUDITED` | `1342e0d58ac9` | 5.1 KB | `glypheion audit-all-surface` |

## How to Verify Integrity

```bash
pytest tests/test_proofs.py
```

To rebuild this archive from freshly run local pipeline outputs:

```bash
glypheion export-proofs
```
