window.GLYPHEION_DATA = {
  "kpis": {
    "lb_acc": "71.4%",
    "lb_z": "+13.44σ",
    "mit_acc": "67.7%",
    "mit_z": "+11.14σ",
    "inpaint_markov_top5": "44.1%",
    "inpaint_ens_top5": "43.3%",
    "inpaint_markov_top1": "18.8%",
    "mdl_gain": "+275.0 bits",
    "mdl_z": "+5.91σ",
    "shannon_tokens_85": "239,376",
    "shannon_mult": "40.2×",
    "shannon_r2": "0.976"
  },
  "ht13_rows": [
    {
      "line": "L1",
      "word": "KA-U-DE-TA · VIN · TE",
      "key": "KA-U-DE-TA",
      "reading": "HEADER",
      "qty": null,
      "status": "header",
      "status_label": "Wine Ledger Header",
      "role": "Standardized Ration Disbursement (clustered with SA-RA₂, p=0.0050) + TE Bulk Assessment tag",
      "plain_english": "Opens the tablet with the commodity WINE (VIN) and transaction tag TE. Unsupervised Accounting Physics clustering places KA-U-DE-TA directly alongside SA-RA₂ (the Hagia Triada palace ration disbursement operator).",
      "cross_tablets": [
        "HT13 (unique header; TE appears on 55 tablets across Crete)"
      ],
      "algebra": "Governs the 6 recipient accounts below totaling KU-RO 130 ½."
    },
    {
      "line": "L2",
      "word": "RE-ZA",
      "key": "RE-ZA",
      "reading": "5 [½?]",
      "qty": 5.0,
      "status": "solved",
      "status_label": "DAMAGED → SOLVED: 5",
      "role": "Deficit Debtor (KI-RO Linked)",
      "plain_english": "GORILA and SigLA both flag a clay chip/damage dot on the trailing ½ fraction after 5. Because every other line and the KU-RO total (130 ½) are intact, exact rational algebra proves RE-ZA must be integer 5—not a scribe arithmetic error.",
      "cross_tablets": [
        "HT88 (KI-RO fig deficit, qty 6.0)",
        "KH86 (Khania)",
        "MDL Paradigm: RE-ZA / DU-RE-ZA / KI-RE-ZA"
      ],
      "algebra": "x(RE-ZA) = (130 + J) − (56 + 27 + J + 18 + 19 + 5) = 5 (fraction J cancels identically regardless of J’s value!)."
    },
    {
      "line": "L3",
      "word": "TE-TU",
      "key": "TE-TU",
      "reading": "56",
      "qty": 56.0,
      "status": "intact",
      "status_label": "Intact (Largest Share)",
      "role": "Multi-Department Official / Collector",
      "plain_english": "Receives the single largest wine allocation on HT 13 (56 units — 43% of the entire ledger). Recurs across 3 Hagia Triada administrative tablets spanning multiple transaction regimes.",
      "cross_tablets": [
        "HT13 (VIN 56)",
        "HT7a (personnel/admin)",
        "HT85b (Bulk Assessment)"
      ],
      "algebra": "Intact integer 56 verified in rational sum (5 + 56 + 27.5 + 18 + 19 + 5 = 130.5)."
    },
    {
      "line": "L4",
      "word": "TE-KI",
      "key": "TE-KI",
      "reading": "27 ½",
      "qty": 27.5,
      "status": "intact",
      "status_label": "Intact (Fraction J = ½)",
      "role": "Internal Ration Workshop / Recipient",
      "plain_english": "Carries the only intact Minoan fraction sign J (= ½, algebraically proven independently from HT 104: 2J = 1) among the 6 recipients, matching the ½ in the KU-RO total (130 ½). Co-occurs with DA-SI-*118 on HT 122a.",
      "cross_tablets": [
        "HT13 (VIN 27.5)",
        "HT122a (Total Ledger, co-occurring clique with DA-SI-*118)"
      ],
      "algebra": "27 + J where J = 1/2 (proven algebraically from HT 104: 45+J + 20+J + 29 = 95 ⇒ 2J = 1)."
    },
    {
      "line": "L5",
      "word": "KU-ZU-NI",
      "key": "KU-ZU-NI",
      "reading": "18",
      "qty": 18.0,
      "status": "bridge",
      "status_label": "Knossos Bridge (Kydonia)",
      "role": "Net Payer / Toponymic Town",
      "plain_english": "Morphological bridge to Knossos Linear B KU-DO-NI-JA (Kydonia, modern Chania in western Crete, attested on 11+ Knossos tablets). Demonstrates Minoan ZU (*79) ↔ Greek DO and the back-vowel u/o shift.",
      "cross_tablets": [
        "HT13 (VIN 18)",
        "HT85a (co-occurring clique with DA-SI-*118)",
        "MDL Paradigm: KU-ZU-NI / KU-ZU-NA / PI-KU-ZU",
        "Knossos LB: KU-DO-NI-JA (11 KN)"
      ],
      "algebra": "Intact integer 18."
    },
    {
      "line": "L6",
      "word": "DA-SI-*118",
      "key": "DA-SI-*118",
      "reading": "19",
      "qty": 19.0,
      "status": "mystery",
      "status_label": "Contains Undeciphered *118",
      "role": "Multi-Department Official / Collector",
      "plain_english": "Major Hagia Triada official/collector spanning 4 tablets and co-occurring with both KU-ZU-NI (HT 85a) and TE-KI (HT 122a). Contains undeciphered sign *118—which honestly failed our strict FWER wildcard permutation gate (p=0.768), so GLYPHEION refuses to guess its sound.",
      "cross_tablets": [
        "HT13 (VIN 19)",
        "HT85a (with KU-ZU-NI)",
        "HT99b",
        "HT122a (with TE-KI)"
      ],
      "algebra": "Intact integer 19. Sign *118 kept strictly undeciphered (FWER p=0.768 [NULL])."
    },
    {
      "line": "L7",
      "word": "I-DU-NE-SI",
      "key": "I-DU-NE-SI",
      "reading": "5",
      "qty": 5.0,
      "status": "intact",
      "status_label": "Intact (I-DU- Stem Family)",
      "role": "Internal Ration Workshop / Recipient",
      "plain_english": "Appears uniquely on HT 13 with 5 units of wine, carrying the productive Minoan suffix -SI (shared with sanctuary verb U-NA-KA-NA-SI) and belonging to the I-DU- morphological stem family.",
      "cross_tablets": [
        "HT13 (VIN 5)",
        "Stem family: I-DU-TI, I-DU-WI, I-DU-MA-I"
      ],
      "algebra": "Intact integer 5."
    },
    {
      "line": "L8",
      "word": "KU-RO",
      "key": "KU-RO",
      "reading": "130 ½",
      "qty": 130.5,
      "status": "total",
      "status_label": "TARGET SUM (BALANCED)",
      "role": "Grand-Total / Ledger Aggregator (35+ tablets)",
      "plain_english": "The proven Minoan summation word (“Total”), verified mathematically across 35 accounting tablets. Balances HT 13 to exact rational equality once RE-ZA’s clay chip is resolved.",
      "cross_tablets": [
        "35+ Linear A tablets (HT, PH, ZA)",
        "Compound: PO-TO-KU-RO (“Grand Total”) on HT122b & HT131b"
      ],
      "algebra": "5 + 56 + 27 ½ + 18 + 19 + 5 = 130 ½ (exact residual = 0)."
    }
  ],
  "lexicon": [
    {
      "word": "KU-RO",
      "functional_class": "Quantifier / Ledger Aggregator",
      "tier": "Tier 1: Proven Mathematical",
      "category": "math",
      "attestations": 34,
      "sites": [
        "Haghia Triada",
        "Phaistos",
        "Zakros"
      ],
      "commodities": [
        "*188",
        "*21F",
        "*21M",
        "*22F",
        "*301"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Exact summation total (35 tablets)"
    },
    {
      "word": "KI-RO",
      "functional_class": "Quantifier / Ledger Aggregator",
      "tier": "Tier 1: Proven Mathematical",
      "category": "math",
      "attestations": 11,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*188",
        "*23M",
        "*301",
        "*312",
        "*86"
      ],
      "paradigm_root": "KI-RO",
      "paradigm_forms": [
        "KI-RO",
        "A-KI-RO"
      ],
      "evidence": "Deficit / owed marker (13 tablets)"
    },
    {
      "word": "PO-TO-KU-RO",
      "functional_class": "Quantifier / Ledger Aggregator",
      "tier": "Tier 1: Proven Mathematical",
      "category": "math",
      "attestations": 2,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*346",
        "NI",
        "OLIV"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Grand total PO-TO- + KU-RO"
    },
    {
      "word": "DA-RO-PA",
      "functional_class": "Vessel Noun (HT 31/38 Picture-Locked)",
      "tier": "Tier 1: Physical Ideogram Anchor",
      "category": "vessel",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "CAP"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Direct vessel-drawing label on HT 31/38"
    },
    {
      "word": "PU-KO",
      "functional_class": "Vessel Noun (HT 31/38 Picture-Locked)",
      "tier": "Tier 1: Physical Ideogram Anchor",
      "category": "vessel",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*815"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Direct vessel-drawing label on HT 31/38"
    },
    {
      "word": "TI-SA",
      "functional_class": "Vessel Noun (HT 31/38 Picture-Locked)",
      "tier": "Tier 1: Physical Ideogram Anchor",
      "category": "vessel",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*815"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Direct vessel-drawing label on HT 31/38"
    },
    {
      "word": "TA-NA-TI",
      "functional_class": "Cretan Toponym / Knossos Anchor",
      "tier": "Tier 1: Exact Knossos Bridge",
      "category": "knossos",
      "attestations": 4,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*312",
        "*370"
      ],
      "paradigm_root": "TA-NA",
      "paradigm_forms": [
        "TA-NA-TI",
        "TA-NA-TE"
      ],
      "evidence": "Exact LB match (1 KN tablets)"
    },
    {
      "word": "DA-I-PI-TA",
      "functional_class": "Cretan Toponym / Knossos Anchor",
      "tier": "Tier 1: Exact Knossos Bridge",
      "category": "knossos",
      "attestations": 2,
      "sites": [
        "Zakros"
      ],
      "commodities": [
        "NI"
      ],
      "paradigm_root": "I-PI",
      "paradigm_forms": [
        "I-PI",
        "DA-I-PI-TA"
      ],
      "evidence": "Exact LB match (1 KN tablets)"
    },
    {
      "word": "KI-DA-RO",
      "functional_class": "Cretan Toponym / Knossos Anchor",
      "tier": "Tier 1: Exact Knossos Bridge",
      "category": "knossos",
      "attestations": 2,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": "KI-DA",
      "paradigm_forms": [
        "KI-DA",
        "KI-DA-RO",
        "KI-DA-TA"
      ],
      "evidence": "Exact LB match (1 KN tablets)"
    },
    {
      "word": "PA-I-TO",
      "functional_class": "Cretan Toponym / Knossos Anchor",
      "tier": "Tier 1: Exact Knossos Bridge",
      "category": "knossos",
      "attestations": 2,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*327"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Exact LB match (47 KN tablets)"
    },
    {
      "word": "A-TA-I-*301-WA-JA",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 11,
      "sites": [
        "Iouktas",
        "Kophinas",
        "Palaikastro",
        "Syme"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S1_OPENING_DEDICATION (p=0.0005 order gate)"
    },
    {
      "word": "I-TA-JA",
      "functional_class": "Cretan Toponym / Knossos Anchor",
      "tier": "Tier 1: Exact Knossos Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*304",
        "GRA",
        "NI",
        "VIN"
      ],
      "paradigm_root": "TA-JA",
      "paradigm_forms": [
        "TA-JA",
        "I-TA-JA",
        "PI-TA-JA"
      ],
      "evidence": "Exact LB match (2 KN tablets)"
    },
    {
      "word": "PA-RA-NE",
      "functional_class": "Cretan Toponym / Knossos Anchor",
      "tier": "Tier 1: Exact Knossos Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*306+MI",
        "GRA"
      ],
      "paradigm_root": "PA-RA",
      "paradigm_forms": [
        "PA-RA",
        "PA-RA-NE"
      ],
      "evidence": "Exact LB match (1 KN tablets)"
    },
    {
      "word": "SE-TO-I-JA",
      "functional_class": "Cretan Toponym / Knossos Anchor",
      "tier": "Tier 1: Exact Knossos Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Prassa"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Exact LB match (17 KN tablets)"
    },
    {
      "word": "SU-KI-RI-TA",
      "functional_class": "Cretan Toponym / Knossos Anchor",
      "tier": "Tier 1: Exact Knossos Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Phaistos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Exact LB match (6 KN tablets)"
    },
    {
      "word": "JA-SA-SA-RA-ME",
      "functional_class": "Liturgical Formula / Theonym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 7,
      "sites": [
        "Iouktas",
        "Palaikastro",
        "Platanos",
        "Psykhro"
      ],
      "commodities": [],
      "paradigm_root": "JA-SA-SA-RA",
      "paradigm_forms": [
        "JA-SA-SA-RA",
        "JA-SA-SA-RA-ME",
        "JA-SA-SA-RA-MA"
      ],
      "evidence": "Aligned to S4_THEONYM_CORE (p=0.0005 order gate)"
    },
    {
      "word": "SI-RU-TE",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 7,
      "sites": [
        "Iouktas",
        "Kophinas",
        "Syme",
        "Troullos"
      ],
      "commodities": [],
      "paradigm_root": "SI-RU",
      "paradigm_forms": [
        "SI-RU",
        "SI-RU-TE"
      ],
      "evidence": "Aligned to S7_CLOSING (p=0.0005 order gate)"
    },
    {
      "word": "I-PI-NA-MA",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 6,
      "sites": [
        "Apodoulou",
        "Iouktas",
        "Kophinas",
        "Troullos"
      ],
      "commodities": [],
      "paradigm_root": "I-PI-NA",
      "paradigm_forms": [
        "I-PI-NA-MA",
        "I-PI-NA-MI-NA"
      ],
      "evidence": "Aligned to S6_RITUAL_CLAUSE (p=0.0005 order gate)"
    },
    {
      "word": "I-DA",
      "functional_class": "Mountain / Sanctuary Toponym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 5,
      "sites": [
        "Nerokurou",
        "Palaikastro",
        "Zakros"
      ],
      "commodities": [
        "GRA"
      ],
      "paradigm_root": "I-DA",
      "paradigm_forms": [
        "I-DA",
        "I-DA-MI"
      ],
      "evidence": "Aligned to S2_SANCTUARY_GEO (p=0.0005 order gate)"
    },
    {
      "word": "U-NA-KA-NA-SI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 4,
      "sites": [
        "Iouktas",
        "Kophinas",
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S5_LITURGICAL_VERB (p=0.0005 order gate)"
    },
    {
      "word": "A-JA",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 3,
      "sites": [
        "Malia",
        "Petras",
        "Syme"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S1_OPENING_DEDICATION (p=0.0005 order gate)"
    },
    {
      "word": "I-DA-MA-TE",
      "functional_class": "Mountain / Sanctuary Toponym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 2,
      "sites": [
        "Arkhalkhori"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S2_SANCTUARY_GEO (p=0.0005 order gate)"
    },
    {
      "word": "I-PI-NA-MI-NA",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 2,
      "sites": [
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": "I-PI-NA",
      "paradigm_forms": [
        "I-PI-NA-MA",
        "I-PI-NA-MI-NA"
      ],
      "evidence": "Aligned to S6_RITUAL_CLAUSE (p=0.0005 order gate)"
    },
    {
      "word": "JA-JA",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 2,
      "sites": [
        "Palaikastro",
        "Syme"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S3_VARIABLE_DONOR (p=0.0005 order gate)"
    },
    {
      "word": "SA-SA-RA-ME",
      "functional_class": "Liturgical Formula / Theonym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 2,
      "sites": [
        "Knossos",
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S4_THEONYM_CORE (p=0.0005 order gate)"
    },
    {
      "word": "SI-RU",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 2,
      "sites": [
        "Haghia Triada",
        "Palaikastro"
      ],
      "commodities": [
        "*301"
      ],
      "paradigm_root": "SI-RU",
      "paradigm_forms": [
        "SI-RU",
        "SI-RU-TE"
      ],
      "evidence": "Aligned to S7_CLOSING (p=0.0005 order gate)"
    },
    {
      "word": "*301-WA",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S1_OPENING_DEDICATION (p=0.0005 order gate)"
    },
    {
      "word": "A-KA-NU-ZA-TI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Knossos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S3_VARIABLE_DONOR (p=0.0005 order gate)"
    },
    {
      "word": "A-NA-TI-*301-WA-JA",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S1_OPENING_DEDICATION (p=0.0005 order gate)"
    },
    {
      "word": "A-PA-KI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Knossos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S3_VARIABLE_DONOR (p=0.0005 order gate)"
    },
    {
      "word": "A-SA-SA-RA-ME",
      "functional_class": "Liturgical Formula / Theonym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S4_THEONYM_CORE (p=0.0005 order gate)"
    },
    {
      "word": "A-TA-I-*301-WA-E",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S1_OPENING_DEDICATION (p=0.0005 order gate)"
    },
    {
      "word": "DA-MA-TE",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Kythera"
      ],
      "commodities": [],
      "paradigm_root": "MA-TE",
      "paradigm_forms": [
        "DA-MA-TE",
        "MA-TE-RE",
        "MA-TE-TI"
      ],
      "evidence": "Aligned to S7_CLOSING (p=0.0005 order gate)"
    },
    {
      "word": "I-JA-TE",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Phaistos"
      ],
      "commodities": [],
      "paradigm_root": "I-JA",
      "paradigm_forms": [
        "I-JA",
        "I-JA-TE"
      ],
      "evidence": "Aligned to S7_CLOSING (p=0.0005 order gate)"
    },
    {
      "word": "I-NA-I-DA",
      "functional_class": "Mountain / Sanctuary Toponym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S2_SANCTUARY_GEO (p=0.0005 order gate)"
    },
    {
      "word": "I-NA-TA-I-ZU-DI-SI-KA",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S3_VARIABLE_DONOR (p=0.0005 order gate)"
    },
    {
      "word": "I-PI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": "I-PI",
      "paradigm_forms": [
        "I-PI",
        "DA-I-PI-TA"
      ],
      "evidence": "Aligned to S6_RITUAL_CLAUSE (p=0.0005 order gate)"
    },
    {
      "word": "JA-DI-KI-TU",
      "functional_class": "Mountain / Sanctuary Toponym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S2_SANCTUARY_GEO (p=0.0005 order gate)"
    },
    {
      "word": "JA-DI-WI",
      "functional_class": "Mountain / Sanctuary Toponym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Knossos"
      ],
      "commodities": [
        "NI",
        "OLE"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S2_SANCTUARY_GEO (p=0.0005 order gate)"
    },
    {
      "word": "JA-SA-RA-A-NA-NE",
      "functional_class": "Liturgical Formula / Theonym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Knossos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S4_THEONYM_CORE (p=0.0005 order gate)"
    },
    {
      "word": "JA-SA-SA-RA-MA",
      "functional_class": "Liturgical Formula / Theonym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Knossos"
      ],
      "commodities": [],
      "paradigm_root": "JA-SA-SA-RA",
      "paradigm_forms": [
        "JA-SA-SA-RA",
        "JA-SA-SA-RA-ME",
        "JA-SA-SA-RA-MA"
      ],
      "evidence": "Aligned to S4_THEONYM_CORE (p=0.0005 order gate)"
    },
    {
      "word": "JA-SA-U-NA-KA-NA-SI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S5_LITURGICAL_VERB (p=0.0005 order gate)"
    },
    {
      "word": "JA-TI-*321",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S3_VARIABLE_DONOR (p=0.0005 order gate)"
    },
    {
      "word": "KI-RU",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Milos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S7_CLOSING (p=0.0005 order gate)"
    },
    {
      "word": "SA-RA-ME",
      "functional_class": "Liturgical Formula / Theonym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": "SA-RA",
      "paradigm_forms": [
        "SA-RA",
        "SA-RA-ME",
        "SA-RA-RA"
      ],
      "evidence": "Aligned to S4_THEONYM_CORE (p=0.0005 order gate)"
    },
    {
      "word": "SI-PU",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S7_CLOSING (p=0.0005 order gate)"
    },
    {
      "word": "TA-NA-I-*301-U-TI-NU",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S1_OPENING_DEDICATION (p=0.0005 order gate)"
    },
    {
      "word": "TA-NA-MA-JE",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Petras"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S6_RITUAL_CLAUSE (p=0.0005 order gate)"
    },
    {
      "word": "TA-NU-MU-TI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Knossos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S3_VARIABLE_DONOR (p=0.0005 order gate)"
    },
    {
      "word": "TU-RU-SA",
      "functional_class": "Mountain / Sanctuary Toponym",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Kophinas"
      ],
      "commodities": [],
      "paradigm_root": "RU-SA",
      "paradigm_forms": [
        "RU-SA",
        "TU-RU-SA"
      ],
      "evidence": "Aligned to S2_SANCTUARY_GEO (p=0.0005 order gate)"
    },
    {
      "word": "U-NA-A",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Knossos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S5_LITURGICAL_VERB (p=0.0005 order gate)"
    },
    {
      "word": "U-NA-RU-KA-JA-SI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S5_LITURGICAL_VERB (p=0.0005 order gate)"
    },
    {
      "word": "U-NA-RU-KA-NA-SI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Iouktas"
      ],
      "commodities": [],
      "paradigm_root": "U-NA-RU-KA-NA",
      "paradigm_forms": [
        "U-NA-RU-KA-NA-SI",
        "U-NA-RU-KA-NA-TI"
      ],
      "evidence": "Aligned to S5_LITURGICAL_VERB (p=0.0005 order gate)"
    },
    {
      "word": "U-NA-RU-KA-NA-TI",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": "U-NA-RU-KA-NA",
      "paradigm_forms": [
        "U-NA-RU-KA-NA-SI",
        "U-NA-RU-KA-NA-TI"
      ],
      "evidence": "Aligned to S5_LITURGICAL_VERB (p=0.0005 order gate)"
    },
    {
      "word": "WA-PI-TI-NA-RA2",
      "functional_class": "Liturgical Ritual Verb / Clause",
      "tier": "Tier 1: Za Formula MSA Slot",
      "category": "ritual",
      "attestations": 1,
      "sites": [
        "Phaistos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Aligned to S6_RITUAL_CLAUSE (p=0.0005 order gate)"
    },
    {
      "word": "SA-RA2",
      "functional_class": "Header: Standardized Ration Disbursement",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 20,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*23M",
        "*304",
        "*304+PA",
        "*305",
        "*307"
      ],
      "paradigm_root": "SA-RA2",
      "paradigm_forms": [
        "SA-RA2",
        "A-SA-RA2"
      ],
      "evidence": "Init=10%, Bundle=1.9"
    },
    {
      "word": "*411-VS",
      "functional_class": "Header: Toponymic / Administrative Dispatch Header",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 15,
      "sites": [
        "Khania"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "KI-RI-TA2",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 2,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*23M",
        "GRA",
        "NI",
        "OLE",
        "VIN"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "LB KI-RI-TA-I (1 KN, TA2↔TA +I)"
    },
    {
      "word": "KU-ZU-NI",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 2,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "VIN"
      ],
      "paradigm_root": "KU-ZU",
      "paradigm_forms": [
        "KU-ZU-NI",
        "KU-ZU-NA",
        "PI-KU-ZU"
      ],
      "evidence": "LB KU-DO-NI-JO (2 KN, ZU↔DO +JO)"
    },
    {
      "word": "A-KI-RO",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Arkhalkhori"
      ],
      "commodities": [],
      "paradigm_root": "KI-RO",
      "paradigm_forms": [
        "KI-RO",
        "A-KI-RO"
      ],
      "evidence": "LB A-QI-RO (1 KN, KI↔QI)"
    },
    {
      "word": "A-RA-NA-RE",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "LB A-RA-NA-RO (1 KN, RE↔RO)"
    },
    {
      "word": "A-TA-DE",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Crete"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "LB A-TA-ZE-U (1 KN, DE↔ZE +U)"
    },
    {
      "word": "DA-TA-RA",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "NI"
      ],
      "paradigm_root": "TA-RA",
      "paradigm_forms": [
        "TA-RA",
        "DA-TA-RA",
        "PI-TA-RA"
      ],
      "evidence": "LB DA-TA-RA-MO (1 KN, +MO)"
    },
    {
      "word": "I-DA-A",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Kophinas"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "LB I-DA-I-JO (1 KN, A↔I +JO)"
    },
    {
      "word": "ME-KI-DI",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Zakros"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "LB ME-KI-TI (1 KN, DI↔TI)"
    },
    {
      "word": "MI-DA-RA",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Palaikastro"
      ],
      "commodities": [],
      "paradigm_root": "MI-DA",
      "paradigm_forms": [
        "MI-DA",
        "MI-DA-NI",
        "MI-DA-RA",
        "JA-MI-DA-RE"
      ],
      "evidence": "LB MI-SA-RA-JO (1 KN, DA↔SA +JO)"
    },
    {
      "word": "SA-MA-TI",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*414+A"
      ],
      "paradigm_root": "SA-MA",
      "paradigm_forms": [
        "SA-MA",
        "SA-MA-RO",
        "SA-MA-TI"
      ],
      "evidence": "LB SA-MA-TI-JA (1 KN, +JA)"
    },
    {
      "word": "SI-DA-RO",
      "functional_class": "Cretan Toponym / Morphological Twin",
      "tier": "Tier 2: Knossos Morphological Bridge",
      "category": "knossos",
      "attestations": 1,
      "sites": [
        "Gournia"
      ],
      "commodities": [],
      "paradigm_root": "SI-DA",
      "paradigm_forms": [
        "SI-DA-RO",
        "SI-DA-TE",
        "JA-SI-DA-RA"
      ],
      "evidence": "LB SI-TA-RO (3 KN, DA↔TA)"
    },
    {
      "word": "A-DU",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 10,
      "sites": [
        "Haghia Triada",
        "Khania",
        "Tylissos"
      ],
      "commodities": [
        "*301",
        "*304",
        "*306",
        "CYP",
        "GRA"
      ],
      "paradigm_root": "A-DU",
      "paradigm_forms": [
        "A-DU",
        "A-DU-RE"
      ],
      "evidence": "Init=70%, Bundle=1.1"
    },
    {
      "word": "I-RA2",
      "functional_class": "Header: Toponymic / Administrative Dispatch Header",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 8,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "KU-PA3-NU",
      "functional_class": "Header: Grand-Total / Deficit Aggregator",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 7,
      "sites": [
        "Haghia Triada",
        "Phaistos"
      ],
      "commodities": [
        "*21F",
        "*21M",
        "*22F",
        "*312",
        "*370"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=0%, Bundle=0.1"
    },
    {
      "word": "KA-PA",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 6,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*86",
        "CYP",
        "GRA",
        "NI"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=67%, Bundle=0.7"
    },
    {
      "word": "SI-KA",
      "functional_class": "Header: Toponymic / Administrative Dispatch Header",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 6,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "*409-VS",
      "functional_class": "Header: Toponymic / Administrative Dispatch Header",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 5,
      "sites": [
        "Khania",
        "Zominthos"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "DA-KA",
      "functional_class": "Header: Toponymic / Administrative Dispatch Header",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 5,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "*408-VS",
      "functional_class": "Header: Toponymic / Administrative Dispatch Header",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 4,
      "sites": [
        "Khania"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "*86-RO",
      "functional_class": "Header: Toponymic / Administrative Dispatch Header",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 4,
      "sites": [
        "Khania"
      ],
      "commodities": [],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "A-SE",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 4,
      "sites": [
        "Haghia Triada",
        "Zakros"
      ],
      "commodities": [
        "*22F",
        "*305",
        "*343",
        "*904",
        "VIN"
      ],
      "paradigm_root": "A-SE",
      "paradigm_forms": [
        "A-SE",
        "A-SE-JA"
      ],
      "evidence": "Init=67%, Bundle=0.0"
    },
    {
      "word": "JE-DI",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 4,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*346"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=75%, Bundle=0.0"
    },
    {
      "word": "SA-RO",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 4,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "OLE",
        "VIN"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=25%, Bundle=1.0"
    },
    {
      "word": "*188-DU",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 3,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*188",
        "*304+PA",
        "*312"
      ],
      "paradigm_root": "*188-DU",
      "paradigm_forms": [
        "*188-DU",
        "*188-DU-SE"
      ],
      "evidence": "Init=67%, Bundle=0.0"
    },
    {
      "word": "*21F-*118",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 3,
      "sites": [
        "Khania",
        "Zakros"
      ],
      "commodities": [
        "NI"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=67%, Bundle=0.3"
    },
    {
      "word": "*21F-TU-NE",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 3,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": "*21F-TU",
      "paradigm_forms": [
        "*21F-TU",
        "*21F-TU-NE"
      ],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "A-KA-RU",
      "functional_class": "Header: Toponymic / Administrative Dispatch Header",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 3,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": "KA-RU",
      "paradigm_forms": [
        "KA-RU",
        "A-KA-RU"
      ],
      "evidence": "Init=100%, Bundle=0.0"
    },
    {
      "word": "DA-QE-RA",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 3,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "NI"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=67%, Bundle=0.3"
    },
    {
      "word": "KA-KU-PA",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 3,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*188+KU",
        "*304+PA",
        "CYP"
      ],
      "paradigm_root": "KU-PA",
      "paradigm_forms": [
        "KU-PA",
        "KA-KU-PA",
        "KU-PA-JA"
      ],
      "evidence": "Init=100%, Bundle=0.3"
    },
    {
      "word": "PA-SE-JA",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 3,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*343"
      ],
      "paradigm_root": "PA-SE",
      "paradigm_forms": [
        "PA-SE",
        "PA-SE-JA"
      ],
      "evidence": "Init=67%, Bundle=0.0"
    },
    {
      "word": "QE-RA2-U",
      "functional_class": "Header: Grand-Total / Deficit Aggregator",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 3,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "GRA"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=33%, Bundle=0.3"
    },
    {
      "word": "U-*34-SI",
      "functional_class": "Header: Bulk Assessment / Tax Collection",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 2,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*188",
        "GRA"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=67%, Bundle=0.3"
    },
    {
      "word": "KA-U-DE-TA",
      "functional_class": "Header: Standardized Ration Disbursement",
      "tier": "Tier 2: Accounting Physics Cluster",
      "category": "header",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "VIN"
      ],
      "paradigm_root": null,
      "paradigm_forms": [],
      "evidence": "Init=100%, Bundle=1.0"
    },
    {
      "word": "JA-RU-MA-NE",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 1,
      "sites": [
        "Phaistos"
      ],
      "commodities": [],
      "paradigm_root": "RU-MA",
      "paradigm_forms": [
        "RU-MA",
        "KU-RU-MA",
        "RI-RU-MA",
        "RU-MA-TA",
        "JA-RU-MA-NE"
      ],
      "evidence": "Root RU-MA (5 forms)"
    },
    {
      "word": "KU-RU-MA",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*306+MI",
        "GRA"
      ],
      "paradigm_root": "RU-MA",
      "paradigm_forms": [
        "RU-MA",
        "KU-RU-MA",
        "RI-RU-MA",
        "RU-MA-TA",
        "JA-RU-MA-NE"
      ],
      "evidence": "Root RU-MA (5 forms)"
    },
    {
      "word": "RI-RU-MA",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*516"
      ],
      "paradigm_root": "RU-MA",
      "paradigm_forms": [
        "RU-MA",
        "KU-RU-MA",
        "RI-RU-MA",
        "RU-MA-TA",
        "JA-RU-MA-NE"
      ],
      "evidence": "Root RU-MA (5 forms)"
    },
    {
      "word": "RU-MA",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [
        "*21M"
      ],
      "paradigm_root": "RU-MA",
      "paradigm_forms": [
        "RU-MA",
        "KU-RU-MA",
        "RI-RU-MA",
        "RU-MA-TA",
        "JA-RU-MA-NE"
      ],
      "evidence": "Root RU-MA (5 forms)"
    },
    {
      "word": "RU-MA-TA",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": "RU-MA",
      "paradigm_forms": [
        "RU-MA",
        "KU-RU-MA",
        "RI-RU-MA",
        "RU-MA-TA",
        "JA-RU-MA-NE"
      ],
      "evidence": "Root RU-MA (5 forms)"
    },
    {
      "word": "KI-RA",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 2,
      "sites": [
        "Haghia Triada",
        "Zakros"
      ],
      "commodities": [
        "*188",
        "NI"
      ],
      "paradigm_root": "KI-RA",
      "paradigm_forms": [
        "KI-RA",
        "I-KI-RA",
        "SI-KI-RA",
        "KI-KI-RA-JA"
      ],
      "evidence": "Root KI-RA (4 forms)"
    },
    {
      "word": "KU-PA",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 5,
      "sites": [
        "Haghia Triada",
        "Khania",
        "Zakros"
      ],
      "commodities": [
        "*304+PA",
        "*516",
        "CYP",
        "NI",
        "OLIV"
      ],
      "paradigm_root": "KU-PA",
      "paradigm_forms": [
        "KU-PA",
        "KA-KU-PA",
        "KU-PA-JA"
      ],
      "evidence": "Root KU-PA (3 forms)"
    },
    {
      "word": "I-KI-RA",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": "KI-RA",
      "paradigm_forms": [
        "KI-RA",
        "I-KI-RA",
        "SI-KI-RA",
        "KI-KI-RA-JA"
      ],
      "evidence": "Root KI-RA (4 forms)"
    },
    {
      "word": "JA-MI-DA-RE",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": "MI-DA",
      "paradigm_forms": [
        "MI-DA",
        "MI-DA-NI",
        "MI-DA-RA",
        "JA-MI-DA-RE"
      ],
      "evidence": "Root MI-DA (4 forms)"
    },
    {
      "word": "KI-KI-RA-JA",
      "functional_class": "Inflected Administrative Stem",
      "tier": "Tier 2: MDL Inflectional Paradigm",
      "category": "paradigm",
      "attestations": 1,
      "sites": [
        "Haghia Triada"
      ],
      "commodities": [],
      "paradigm_root": "KI-RA",
      "paradigm_forms": [
        "KI-RA",
        "I-KI-RA",
        "SI-KI-RA",
        "KI-KI-RA-JA"
      ],
      "evidence": "Root KI-RA (4 forms)"
    }
  ],
  "za_alignment": [
    {
      "inscription_id": "PKZa11",
      "site": "Palaikastro",
      "is_za": true,
      "fixed_slots_matched": 6,
      "nw_score": 18.925,
      "slots": {
        "S1_OPENING_DEDICATION": "A-TA-I-*301-WA-E",
        "S2_SANCTUARY_GEO": "A-DI-KI-TE-TE",
        "S3_VARIABLE_DONOR": "PI-TE-RI / A-KO-A-NE",
        "S4_THEONYM_CORE": "A-SA-SA-RA-ME",
        "S5_LITURGICAL_VERB": "U-NA-RU-KA-NA-TI",
        "S6_RITUAL_CLAUSE": "I-PI-NA-MI-NA",
        "S7_CLOSING": "SI-RU"
      }
    },
    {
      "inscription_id": "IOZa2",
      "site": "Iouktas",
      "is_za": true,
      "fixed_slots_matched": 6,
      "nw_score": 18.1,
      "slots": {
        "S1_OPENING_DEDICATION": "A-TA-I-*301-WA-JA",
        "S2_SANCTUARY_GEO": "JA-DI-KI-TU",
        "S4_THEONYM_CORE": "JA-SA-SA-RA-ME",
        "S5_LITURGICAL_VERB": "U-NA-KA-NA-SI",
        "S6_RITUAL_CLAUSE": "I-PI-NA-MA",
        "S7_CLOSING": "SI-RU-TE"
      }
    },
    {
      "inscription_id": "TLZa1",
      "site": "Troullos",
      "is_za": true,
      "fixed_slots_matched": 5,
      "nw_score": 15.9,
      "slots": {
        "S1_OPENING_DEDICATION": "A-TA-I-*301-WA-JA",
        "S3_VARIABLE_DONOR": "O-SU-QA-RE",
        "S4_THEONYM_CORE": "JA-SA-SA-RA-ME",
        "S5_LITURGICAL_VERB": "U-NA-KA-NA",
        "S6_RITUAL_CLAUSE": "I-PI-NA-MA",
        "S7_CLOSING": "SI-RU-TE"
      }
    },
    {
      "inscription_id": "KOZa1",
      "site": "Kophinas",
      "is_za": true,
      "fixed_slots_matched": 5,
      "nw_score": 15.55,
      "slots": {
        "S1_OPENING_DEDICATION": "A-TA-I-*301-WA-JA",
        "S2_SANCTUARY_GEO": "TU-RU-SA",
        "S3_VARIABLE_DONOR": "DU-*314-RE",
        "S5_LITURGICAL_VERB": "U-NA-KA-NA-SI",
        "S6_RITUAL_CLAUSE": "I-PI-NA-MA",
        "S7_CLOSING": "SI-RU-TE"
      }
    },
    {
      "inscription_id": "PKZa12",
      "site": "Palaikastro",
      "is_za": true,
      "fixed_slots_matched": 4,
      "nw_score": 9.1,
      "slots": {
        "S1_OPENING_DEDICATION": "A-TA-I-*301-WA-JA",
        "S2_SANCTUARY_GEO": "A-DI-KI-TE",
        "S4_THEONYM_CORE": "RA-ME",
        "S5_LITURGICAL_VERB": "U-NA-RU-KA-JA-SI"
      }
    },
    {
      "inscription_id": "SYZa3",
      "site": "Syme",
      "is_za": true,
      "fixed_slots_matched": 3,
      "nw_score": 8.7,
      "slots": {
        "S1_OPENING_DEDICATION": "A-TA-I-*301-WA-JA",
        "S5_LITURGICAL_VERB": "SE-KA-NA-SI",
        "S7_CLOSING": "SI-RU-TE"
      }
    },
    {
      "inscription_id": "PKZa8",
      "site": "Palaikastro",
      "is_za": true,
      "fixed_slots_matched": 3,
      "nw_score": 8.65,
      "slots": {
        "S2_SANCTUARY_GEO": "JA-DI-KI-TE-TE-*307-PU2-RE",
        "S3_VARIABLE_DONOR": "TU-ME-I",
        "S5_LITURGICAL_VERB": "JA-SA-U-NA-KA-NA-SI",
        "S6_RITUAL_CLAUSE": "I-PI"
      }
    },
    {
      "inscription_id": "SYZa2",
      "site": "Syme",
      "is_za": true,
      "fixed_slots_matched": 3,
      "nw_score": 8.65,
      "slots": {
        "S1_OPENING_DEDICATION": "A-TA-I-*301-WA-JA",
        "S2_SANCTUARY_GEO": "JA-SU-MA-TU-OLIV",
        "S5_LITURGICAL_VERB": "U-NA-KA-NA-SI-OLE"
      }
    }
  ],
  "mdl_paradigms": [
    {
      "root": "RU-MA",
      "form_count": 5,
      "total_attestations": 5,
      "prefixes_observed": [
        "JA",
        "KU",
        "RI"
      ],
      "suffixes_observed": [
        "NE",
        "TA"
      ],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "RU-MA",
          "prefix": "",
          "root": "RU-MA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "KU-RU-MA",
          "prefix": "KU",
          "root": "RU-MA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "RI-RU-MA",
          "prefix": "RI",
          "root": "RU-MA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "RU-MA-TA",
          "prefix": "",
          "root": "RU-MA",
          "suffix": "TA",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "JA-RU-MA-NE",
          "prefix": "JA",
          "root": "RU-MA",
          "suffix": "NE",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "KI-RA",
      "form_count": 4,
      "total_attestations": 5,
      "prefixes_observed": [
        "I",
        "KI",
        "SI"
      ],
      "suffixes_observed": [
        "JA"
      ],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "KI-RA",
          "prefix": "",
          "root": "KI-RA",
          "suffix": "",
          "attestations": 2,
          "domain": "admin"
        },
        {
          "surface": "I-KI-RA",
          "prefix": "I",
          "root": "KI-RA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "SI-KI-RA",
          "prefix": "SI",
          "root": "KI-RA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "KI-KI-RA-JA",
          "prefix": "KI",
          "root": "KI-RA",
          "suffix": "JA",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "KU-RE",
      "form_count": 4,
      "total_attestations": 4,
      "prefixes_observed": [
        "QA",
        "QE"
      ],
      "suffixes_observed": [
        "JU"
      ],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "KU-RE",
          "prefix": "",
          "root": "KU-RE",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "KU-RE-JU",
          "prefix": "",
          "root": "KU-RE",
          "suffix": "JU",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "QA-KU-RE",
          "prefix": "QA",
          "root": "KU-RE",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "QE-KU-RE",
          "prefix": "QE",
          "root": "KU-RE",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "MI-DA",
      "form_count": 4,
      "total_attestations": 4,
      "prefixes_observed": [
        "JA"
      ],
      "suffixes_observed": [
        "NI",
        "RA",
        "RE"
      ],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "MI-DA",
          "prefix": "",
          "root": "MI-DA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "MI-DA-NI",
          "prefix": "",
          "root": "MI-DA",
          "suffix": "NI",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "MI-DA-RA",
          "prefix": "",
          "root": "MI-DA",
          "suffix": "RA",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "JA-MI-DA-RE",
          "prefix": "JA",
          "root": "MI-DA",
          "suffix": "RE",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "JA-SA-SA-RA",
      "form_count": 3,
      "total_attestations": 9,
      "prefixes_observed": [],
      "suffixes_observed": [
        "MA",
        "ME"
      ],
      "domains": [
        "both",
        "za_ritual"
      ],
      "forms": [
        {
          "surface": "JA-SA-SA-RA",
          "prefix": "",
          "root": "JA-SA-SA-RA",
          "suffix": "",
          "attestations": 1,
          "domain": "za_ritual"
        },
        {
          "surface": "JA-SA-SA-RA-ME",
          "prefix": "",
          "root": "JA-SA-SA-RA",
          "suffix": "ME",
          "attestations": 7,
          "domain": "both"
        },
        {
          "surface": "JA-SA-SA-RA-MA",
          "prefix": "",
          "root": "JA-SA-SA-RA",
          "suffix": "MA",
          "attestations": 1,
          "domain": "za_ritual"
        }
      ]
    },
    {
      "root": "KU-PA",
      "form_count": 3,
      "total_attestations": 9,
      "prefixes_observed": [
        "KA"
      ],
      "suffixes_observed": [
        "JA"
      ],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "KU-PA",
          "prefix": "",
          "root": "KU-PA",
          "suffix": "",
          "attestations": 5,
          "domain": "admin"
        },
        {
          "surface": "KA-KU-PA",
          "prefix": "KA",
          "root": "KU-PA",
          "suffix": "",
          "attestations": 3,
          "domain": "admin"
        },
        {
          "surface": "KU-PA-JA",
          "prefix": "",
          "root": "KU-PA",
          "suffix": "JA",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "SA-MA",
      "form_count": 3,
      "total_attestations": 6,
      "prefixes_observed": [],
      "suffixes_observed": [
        "RO",
        "TI"
      ],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "SA-MA",
          "prefix": "",
          "root": "SA-MA",
          "suffix": "",
          "attestations": 4,
          "domain": "admin"
        },
        {
          "surface": "SA-MA-RO",
          "prefix": "",
          "root": "SA-MA",
          "suffix": "RO",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "SA-MA-TI",
          "prefix": "",
          "root": "SA-MA",
          "suffix": "TI",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "RE-ZA",
      "form_count": 3,
      "total_attestations": 5,
      "prefixes_observed": [
        "DU",
        "KI"
      ],
      "suffixes_observed": [],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "RE-ZA",
          "prefix": "",
          "root": "RE-ZA",
          "suffix": "",
          "attestations": 3,
          "domain": "admin"
        },
        {
          "surface": "DU-RE-ZA",
          "prefix": "DU",
          "root": "RE-ZA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "KI-RE-ZA",
          "prefix": "KI",
          "root": "RE-ZA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "DI-KI",
      "form_count": 3,
      "total_attestations": 4,
      "prefixes_observed": [
        "A"
      ],
      "suffixes_observed": [
        "SE",
        "TE"
      ],
      "domains": [
        "admin",
        "za_ritual"
      ],
      "forms": [
        {
          "surface": "DI-KI",
          "prefix": "",
          "root": "DI-KI",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "DI-KI-SE",
          "prefix": "",
          "root": "DI-KI",
          "suffix": "SE",
          "attestations": 2,
          "domain": "admin"
        },
        {
          "surface": "A-DI-KI-TE",
          "prefix": "A",
          "root": "DI-KI",
          "suffix": "TE",
          "attestations": 1,
          "domain": "za_ritual"
        }
      ]
    },
    {
      "root": "KI-DA",
      "form_count": 3,
      "total_attestations": 4,
      "prefixes_observed": [],
      "suffixes_observed": [
        "RO",
        "TA"
      ],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "KI-DA",
          "prefix": "",
          "root": "KI-DA",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "KI-DA-RO",
          "prefix": "",
          "root": "KI-DA",
          "suffix": "RO",
          "attestations": 2,
          "domain": "admin"
        },
        {
          "surface": "KI-DA-TA",
          "prefix": "",
          "root": "KI-DA",
          "suffix": "TA",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "KU-ZU",
      "form_count": 3,
      "total_attestations": 4,
      "prefixes_observed": [
        "PI"
      ],
      "suffixes_observed": [
        "NA",
        "NI"
      ],
      "domains": [
        "admin"
      ],
      "forms": [
        {
          "surface": "KU-ZU-NI",
          "prefix": "",
          "root": "KU-ZU",
          "suffix": "NI",
          "attestations": 2,
          "domain": "admin"
        },
        {
          "surface": "KU-ZU-NA",
          "prefix": "",
          "root": "KU-ZU",
          "suffix": "NA",
          "attestations": 1,
          "domain": "admin"
        },
        {
          "surface": "PI-KU-ZU",
          "prefix": "PI",
          "root": "KU-ZU",
          "suffix": "",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    },
    {
      "root": "SA-RA",
      "form_count": 3,
      "total_attestations": 4,
      "prefixes_observed": [],
      "suffixes_observed": [
        "ME",
        "RA"
      ],
      "domains": [
        "admin",
        "za_ritual"
      ],
      "forms": [
        {
          "surface": "SA-RA",
          "prefix": "",
          "root": "SA-RA",
          "suffix": "",
          "attestations": 2,
          "domain": "admin"
        },
        {
          "surface": "SA-RA-ME",
          "prefix": "",
          "root": "SA-RA",
          "suffix": "ME",
          "attestations": 1,
          "domain": "za_ritual"
        },
        {
          "surface": "SA-RA-RA",
          "prefix": "",
          "root": "SA-RA",
          "suffix": "RA",
          "attestations": 1,
          "domain": "admin"
        }
      ]
    }
  ],
  "wanderwort_split": {
    "vessels": [
      {
        "stratum": "Pooled Med. Wanderwort",
        "anchors_tested": 8,
        "observed_mean": 0.7891,
        "null_mean": 0.6843,
        "z_score": 2.14,
        "p_value": 0.002499,
        "passed_p_005": true,
        "passed_p_01": true,
        "passed_p_05": true,
        "top_matches": [
          {
            "la_word": "PA-TA-QE",
            "category": "vessel",
            "ref_root": "pataka",
            "ref_gloss": "dish/vessel (Sem.) [Northwest]",
            "similarity": 0.9496
          },
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "kappu",
            "ref_gloss": "bowl (Hurr./Akk.) [Hurrian]",
            "similarity": 0.9244
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sappu",
            "ref_gloss": "bowl/basin (Ug. sp) [Northwest]",
            "similarity": 0.9244
          },
          {
            "la_word": "DA-RO-PA",
            "category": "vessel",
            "ref_root": "turubi",
            "ref_gloss": "jar (Hurr.) [Hurrian]",
            "similarity": 0.8488
          },
          {
            "la_word": "SU-PA3-RA",
            "category": "vessel",
            "ref_root": "sapli",
            "ref_gloss": "bowl/cup (Hurr.) [Hurrian]",
            "similarity": 0.8075
          }
        ]
      },
      {
        "stratum": "Northwest Semitic (Ugaritic)",
        "anchors_tested": 8,
        "observed_mean": 0.6835,
        "null_mean": 0.5262,
        "z_score": 2.25,
        "p_value": 0.013493,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": true,
        "top_matches": [
          {
            "la_word": "PA-TA-QE",
            "category": "vessel",
            "ref_root": "pataka",
            "ref_gloss": "dish/vessel (Sem.)",
            "similarity": 0.9496
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sappu",
            "ref_gloss": "bowl/basin (Ug. sp)",
            "similarity": 0.9244
          },
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "qubu",
            "ref_gloss": "cup/chalice (Ug. qb)",
            "similarity": 0.8488
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "qalla",
            "ref_gloss": "jug/pot (Sem.)",
            "similarity": 0.6667
          },
          {
            "la_word": "PU-KO",
            "category": "vessel",
            "ref_root": "pataka",
            "ref_gloss": "dish/vessel (Sem.)",
            "similarity": 0.5658
          }
        ]
      },
      {
        "stratum": "Anatolian (Luwian/Hittite)",
        "anchors_tested": 8,
        "observed_mean": 0.5927,
        "null_mean": 0.5177,
        "z_score": 1.83,
        "p_value": 0.025987,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": true,
        "top_matches": [
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "kupi",
            "ref_gloss": "cup/vessel (Hitt.)",
            "similarity": 0.8488
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sapi",
            "ref_gloss": "bowl (Anat.)",
            "similarity": 0.8488
          },
          {
            "la_word": "SU-PA3-RA",
            "category": "vessel",
            "ref_root": "huppar",
            "ref_gloss": "bowl/terrine (Hitt.)",
            "similarity": 0.6667
          },
          {
            "la_word": "TI-SA",
            "category": "vessel",
            "ref_root": "tapas",
            "ref_gloss": "bowl/vessel (Luw.)",
            "similarity": 0.5695
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "kupi",
            "ref_gloss": "cup/vessel (Hitt.)",
            "similarity": 0.5658
          }
        ]
      },
      {
        "stratum": "Hurrian",
        "anchors_tested": 8,
        "observed_mean": 0.5929,
        "null_mean": 0.4965,
        "z_score": 1.9,
        "p_value": 0.029985,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": true,
        "top_matches": [
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "kappu",
            "ref_gloss": "bowl (Hurr./Akk.)",
            "similarity": 0.9244
          },
          {
            "la_word": "DA-RO-PA",
            "category": "vessel",
            "ref_root": "turubi",
            "ref_gloss": "jar (Hurr.)",
            "similarity": 0.8488
          },
          {
            "la_word": "SU-PA3-RA",
            "category": "vessel",
            "ref_root": "sapli",
            "ref_gloss": "bowl/cup (Hurr.)",
            "similarity": 0.8075
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sapli",
            "ref_gloss": "bowl/cup (Hurr.)",
            "similarity": 0.619
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "kappu",
            "ref_gloss": "bowl (Hurr./Akk.)",
            "similarity": 0.6162
          }
        ]
      },
      {
        "stratum": "Pre-Greek Substrate",
        "anchors_tested": 8,
        "observed_mean": 0.5264,
        "null_mean": 0.463,
        "z_score": 1.53,
        "p_value": 0.068466,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "PA-TA-QE",
            "category": "vessel",
            "ref_root": "patane",
            "ref_gloss": "flat dish/bowl (Beekes)",
            "similarity": 0.7583
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "karabos",
            "ref_gloss": "vessel/shell (Furnee)",
            "similarity": 0.7225
          },
          {
            "la_word": "TI-SA",
            "category": "vessel",
            "ref_root": "depas",
            "ref_gloss": "goblet/cup (Beekes)",
            "similarity": 0.5695
          },
          {
            "la_word": "DA-RO-PA",
            "category": "vessel",
            "ref_root": "karabos",
            "ref_gloss": "vessel/shell (Furnee)",
            "similarity": 0.5314
          },
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "karabos",
            "ref_gloss": "vessel/shell (Furnee)",
            "similarity": 0.4961
          }
        ]
      },
      {
        "stratum": "Egyptian (Middle/New Kingdom)",
        "anchors_tested": 8,
        "observed_mean": 0.512,
        "null_mean": 0.4382,
        "z_score": 0.96,
        "p_value": 0.170415,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "kapu",
            "ref_gloss": "incense bowl (Eg. k3p)",
            "similarity": 0.9244
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "kapu",
            "ref_gloss": "incense bowl (Eg. k3p)",
            "similarity": 0.6162
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sapt",
            "ref_gloss": "vessel (Eg.)",
            "similarity": 0.6025
          },
          {
            "la_word": "SU-PA3-RA",
            "category": "vessel",
            "ref_root": "sapt",
            "ref_gloss": "vessel (Eg.)",
            "similarity": 0.5246
          },
          {
            "la_word": "TI-SA",
            "category": "vessel",
            "ref_root": "deseret",
            "ref_gloss": "red jar (Eg. dsrt)",
            "similarity": 0.4529
          }
        ]
      }
    ],
    "trade": [
      {
        "stratum": "Hurrian",
        "anchors_tested": 16,
        "observed_mean": 0.5151,
        "null_mean": 0.4605,
        "z_score": 2.09,
        "p_value": 0.005497,
        "passed_p_005": false,
        "passed_p_01": true,
        "passed_p_05": true,
        "top_matches": [
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "kappu",
            "ref_gloss": "bowl (Hurr./Akk.)",
            "similarity": 0.9244
          },
          {
            "la_word": "DA-RO-PA",
            "category": "vessel",
            "ref_root": "turubi",
            "ref_gloss": "jar (Hurr.)",
            "similarity": 0.8488
          },
          {
            "la_word": "SU-PA3-RA",
            "category": "vessel",
            "ref_root": "sapli",
            "ref_gloss": "bowl/cup (Hurr.)",
            "similarity": 0.8075
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sapli",
            "ref_gloss": "bowl/cup (Hurr.)",
            "similarity": 0.619
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "kappu",
            "ref_gloss": "bowl (Hurr./Akk.)",
            "similarity": 0.6162
          }
        ]
      },
      {
        "stratum": "Pre-Greek Substrate",
        "anchors_tested": 16,
        "observed_mean": 0.4673,
        "null_mean": 0.428,
        "z_score": 1.6,
        "p_value": 0.055472,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "PA-TA-QE",
            "category": "vessel",
            "ref_root": "patane",
            "ref_gloss": "flat dish/bowl (Beekes)",
            "similarity": 0.7583
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "karabos",
            "ref_gloss": "vessel/shell (Furnee)",
            "similarity": 0.7225
          },
          {
            "la_word": "SA-RA2",
            "category": "wine",
            "ref_root": "sikera",
            "ref_gloss": "fermented drink",
            "similarity": 0.6162
          },
          {
            "la_word": "TI-SA",
            "category": "vessel",
            "ref_root": "depas",
            "ref_gloss": "goblet/cup (Beekes)",
            "similarity": 0.5695
          },
          {
            "la_word": "SA-RO",
            "category": "wine",
            "ref_root": "sikera",
            "ref_gloss": "fermented drink",
            "similarity": 0.5658
          }
        ]
      },
      {
        "stratum": "Pooled Med. Wanderwort",
        "anchors_tested": 16,
        "observed_mean": 0.6505,
        "null_mean": 0.625,
        "z_score": 1.18,
        "p_value": 0.114943,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "PA-TA-QE",
            "category": "vessel",
            "ref_root": "pataka",
            "ref_gloss": "dish/vessel (Sem.) [Northwest]",
            "similarity": 0.9496
          },
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "kappu",
            "ref_gloss": "bowl (Hurr./Akk.) [Hurrian]",
            "similarity": 0.9244
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sappu",
            "ref_gloss": "bowl/basin (Ug. sp) [Northwest]",
            "similarity": 0.9244
          },
          {
            "la_word": "DA-RO-PA",
            "category": "vessel",
            "ref_root": "turubi",
            "ref_gloss": "jar (Hurr.) [Hurrian]",
            "similarity": 0.8488
          },
          {
            "la_word": "SU-PA3-RA",
            "category": "vessel",
            "ref_root": "sapli",
            "ref_gloss": "bowl/cup (Hurr.) [Hurrian]",
            "similarity": 0.8075
          }
        ]
      },
      {
        "stratum": "Anatolian (Luwian/Hittite)",
        "anchors_tested": 16,
        "observed_mean": 0.4679,
        "null_mean": 0.4468,
        "z_score": 0.93,
        "p_value": 0.190905,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "kupi",
            "ref_gloss": "cup/vessel (Hitt.)",
            "similarity": 0.8488
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sapi",
            "ref_gloss": "bowl (Anat.)",
            "similarity": 0.8488
          },
          {
            "la_word": "SU-PA3-RA",
            "category": "vessel",
            "ref_root": "huppar",
            "ref_gloss": "bowl/terrine (Hitt.)",
            "similarity": 0.6667
          },
          {
            "la_word": "TI-SA",
            "category": "vessel",
            "ref_root": "tapas",
            "ref_gloss": "bowl/vessel (Luw.)",
            "similarity": 0.5695
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "kupi",
            "ref_gloss": "cup/vessel (Hitt.)",
            "similarity": 0.5658
          }
        ]
      },
      {
        "stratum": "Northwest Semitic (Ugaritic)",
        "anchors_tested": 16,
        "observed_mean": 0.5216,
        "null_mean": 0.5176,
        "z_score": 0.11,
        "p_value": 0.45977,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "PA-TA-QE",
            "category": "vessel",
            "ref_root": "pataka",
            "ref_gloss": "dish/vessel (Sem.)",
            "similarity": 0.9496
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sappu",
            "ref_gloss": "bowl/basin (Ug. sp)",
            "similarity": 0.9244
          },
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "qubu",
            "ref_gloss": "cup/chalice (Ug. qb)",
            "similarity": 0.8488
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "qalla",
            "ref_gloss": "jug/pot (Sem.)",
            "similarity": 0.6667
          },
          {
            "la_word": "PU-KO",
            "category": "vessel",
            "ref_root": "pataka",
            "ref_gloss": "dish/vessel (Sem.)",
            "similarity": 0.5658
          }
        ]
      },
      {
        "stratum": "Egyptian (Middle/New Kingdom)",
        "anchors_tested": 16,
        "observed_mean": 0.4073,
        "null_mean": 0.4048,
        "z_score": 0.07,
        "p_value": 0.469265,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "QA-PA3",
            "category": "vessel",
            "ref_root": "kapu",
            "ref_gloss": "incense bowl (Eg. k3p)",
            "similarity": 0.9244
          },
          {
            "la_word": "KA-RO-PA3",
            "category": "vessel",
            "ref_root": "kapu",
            "ref_gloss": "incense bowl (Eg. k3p)",
            "similarity": 0.6162
          },
          {
            "la_word": "SU-PU",
            "category": "vessel",
            "ref_root": "sapt",
            "ref_gloss": "vessel (Eg.)",
            "similarity": 0.6025
          },
          {
            "la_word": "SU-PA3-RA",
            "category": "vessel",
            "ref_root": "sapt",
            "ref_gloss": "vessel (Eg.)",
            "similarity": 0.5246
          },
          {
            "la_word": "TI-SA",
            "category": "vessel",
            "ref_root": "deseret",
            "ref_gloss": "red jar (Eg. dsrt)",
            "similarity": 0.4529
          }
        ]
      }
    ],
    "core": [
      {
        "stratum": "Pre-Greek Substrate",
        "anchors_tested": 16,
        "observed_mean": 0.4136,
        "null_mean": 0.3829,
        "z_score": 1.11,
        "p_value": 0.129935,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "I-DA-A",
            "category": "ritual",
            "ref_root": "ida",
            "ref_gloss": "Mt. Ida sanctuary (Pre-Greek)",
            "similarity": 1.0
          },
          {
            "la_word": "KI-RI-TA2",
            "category": "grain",
            "ref_root": "krithe",
            "ref_gloss": "barley (Pre-Greek)",
            "similarity": 0.6538
          },
          {
            "la_word": "JA-DI-KI-TU",
            "category": "ritual",
            "ref_root": "dikte",
            "ref_gloss": "Mt. Dikte sanctuary (Pre-Greek)",
            "similarity": 0.6434
          },
          {
            "la_word": "SI-RU-TE",
            "category": "ritual",
            "ref_root": "dikte",
            "ref_gloss": "Mt. Dikte sanctuary (Pre-Greek)",
            "similarity": 0.425
          },
          {
            "la_word": "A-PA-RA-NE",
            "category": "grain",
            "ref_root": "kyparissos",
            "ref_gloss": "cypress (Beekes)",
            "similarity": 0.3731
          }
        ]
      },
      {
        "stratum": "Anatolian (Luwian/Hittite)",
        "anchors_tested": 16,
        "observed_mean": 0.4255,
        "null_mean": 0.4063,
        "z_score": 1.07,
        "p_value": 0.152924,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "KI-RI-TA2",
            "category": "grain",
            "ref_root": "kanta",
            "ref_gloss": "wheat (Hitt.)",
            "similarity": 0.6162
          },
          {
            "la_word": "A-SA-SA-RA-ME",
            "category": "ritual",
            "ref_root": "ashassara",
            "ref_gloss": "lady/queen *h2esh2-sara (Luwian proposal)",
            "similarity": 0.5917
          },
          {
            "la_word": "MI-NU-TE",
            "category": "grain",
            "ref_root": "kanta",
            "ref_gloss": "wheat (Hitt.)",
            "similarity": 0.5658
          },
          {
            "la_word": "JA-SA-SA-RA-ME",
            "category": "ritual",
            "ref_root": "ashassara",
            "ref_gloss": "lady/queen *h2esh2-sara (Luwian proposal)",
            "similarity": 0.51
          },
          {
            "la_word": "JA-SA-SA-RA-ME",
            "category": "ritual",
            "ref_root": "ashassara",
            "ref_gloss": "lady/queen *h2esh2-sara (Luwian proposal)",
            "similarity": 0.51
          }
        ]
      },
      {
        "stratum": "Hurrian",
        "anchors_tested": 16,
        "observed_mean": 0.3622,
        "null_mean": 0.3628,
        "z_score": -0.03,
        "p_value": 0.543728,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "KI-RI-TA2",
            "category": "grain",
            "ref_root": "kade",
            "ref_gloss": "barley/grain (Hurr.)",
            "similarity": 0.5658
          },
          {
            "la_word": "SI-RU-TE",
            "category": "ritual",
            "ref_root": "sarri",
            "ref_gloss": "king/lord (Hurrian)",
            "similarity": 0.5658
          },
          {
            "la_word": "SA-RA2",
            "category": "grain",
            "ref_root": "turi",
            "ref_gloss": "barley/flour (Hurr.)",
            "similarity": 0.4862
          },
          {
            "la_word": "A-SA-SA-RA-ME",
            "category": "ritual",
            "ref_root": "sarri",
            "ref_gloss": "king/lord (Hurrian)",
            "similarity": 0.4358
          },
          {
            "la_word": "MI-NU-TE",
            "category": "grain",
            "ref_root": "kade",
            "ref_gloss": "barley/grain (Hurr.)",
            "similarity": 0.3746
          }
        ]
      },
      {
        "stratum": "Northwest Semitic (Ugaritic)",
        "anchors_tested": 16,
        "observed_mean": 0.3696,
        "null_mean": 0.3864,
        "z_score": -0.72,
        "p_value": 0.753623,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "SA-RA2",
            "category": "grain",
            "ref_root": "saaru",
            "ref_gloss": "barley (Sem.)",
            "similarity": 0.9244
          },
          {
            "la_word": "SI-RU-TE",
            "category": "ritual",
            "ref_root": "atrt",
            "ref_gloss": "Asherah goddess (Ugaritic)",
            "similarity": 0.4375
          },
          {
            "la_word": "JA-DI-KI-TU",
            "category": "ritual",
            "ref_root": "atrt",
            "ref_gloss": "Asherah goddess (Ugaritic)",
            "similarity": 0.4313
          },
          {
            "la_word": "A-PA-RA-NE",
            "category": "grain",
            "ref_root": "daganu",
            "ref_gloss": "grain (Ug. dgn)",
            "similarity": 0.4211
          },
          {
            "la_word": "KI-RI-TA2",
            "category": "grain",
            "ref_root": "hittatu",
            "ref_gloss": "wheat (Ug. htt)",
            "similarity": 0.4158
          }
        ]
      },
      {
        "stratum": "Egyptian (Middle/New Kingdom)",
        "anchors_tested": 16,
        "observed_mean": 0.3035,
        "null_mean": 0.3174,
        "z_score": -0.72,
        "p_value": 0.792104,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "SI-RU-TE",
            "category": "ritual",
            "ref_root": "rdi",
            "ref_gloss": "give/dedicate (Egyptian)",
            "similarity": 0.5246
          },
          {
            "la_word": "I-DA-A",
            "category": "ritual",
            "ref_root": "rdi",
            "ref_gloss": "give/dedicate (Egyptian)",
            "similarity": 0.445
          },
          {
            "la_word": "SA-RA2",
            "category": "grain",
            "ref_root": "shema",
            "ref_gloss": "Upper Eg. grain (Eg. sm)",
            "similarity": 0.4195
          },
          {
            "la_word": "U-NA-KA-NA-SI",
            "category": "ritual",
            "ref_root": "ankh",
            "ref_gloss": "life (Egyptian)",
            "similarity": 0.3747
          },
          {
            "la_word": "A-SI-JA-KA",
            "category": "grain",
            "ref_root": "shema",
            "ref_gloss": "Upper Eg. grain (Eg. sm)",
            "similarity": 0.3425
          }
        ]
      },
      {
        "stratum": "Pooled Med. Wanderwort",
        "anchors_tested": 11,
        "observed_mean": 0.5119,
        "null_mean": 0.5119,
        "z_score": -0.0,
        "p_value": 1.0,
        "passed_p_005": false,
        "passed_p_01": false,
        "passed_p_05": false,
        "top_matches": [
          {
            "la_word": "I-DA-A",
            "category": "ritual",
            "ref_root": "ida",
            "ref_gloss": "Mt. Ida sanctuary (Pre-Greek) [Pre-Greek]",
            "similarity": 1.0
          },
          {
            "la_word": "JA-DI-KI-TU",
            "category": "ritual",
            "ref_root": "dikte",
            "ref_gloss": "Mt. Dikte sanctuary (Pre-Greek) [Pre-Greek]",
            "similarity": 0.6434
          },
          {
            "la_word": "A-SA-SA-RA-ME",
            "category": "ritual",
            "ref_root": "ashassara",
            "ref_gloss": "lady/queen *h2esh2-sara (Luwian proposal) [Anatolian]",
            "similarity": 0.5917
          },
          {
            "la_word": "SI-RU-TE",
            "category": "ritual",
            "ref_root": "sarri",
            "ref_gloss": "king/lord (Hurrian) [Hurrian]",
            "similarity": 0.5658
          },
          {
            "la_word": "JA-SA-SA-RA-ME",
            "category": "ritual",
            "ref_root": "ashassara",
            "ref_gloss": "lady/queen *h2esh2-sara (Luwian proposal) [Anatolian]",
            "similarity": 0.51
          }
        ]
      }
    ]
  },
  "shannon_curve": [
    {
      "label": "250 tablets (~2.6k tok)",
      "n_tablets": 250,
      "mean_tokens": 2505,
      "mean_unique_words": 342,
      "mean_active_signs": 55,
      "blind_vowel_accuracy_mean": 0.4223,
      "blind_vowel_accuracy_std": 0.0716,
      "kober_triplets_mean": 0.0,
      "cons_p15_mean": 0.3467,
      "replicates": 5
    },
    {
      "label": "LA Token-Matched (569 tab ≈ 5,948 tok)",
      "n_tablets": 569,
      "mean_tokens": 5815,
      "mean_unique_words": 791,
      "mean_active_signs": 63,
      "blind_vowel_accuracy_mean": 0.4897,
      "blind_vowel_accuracy_std": 0.0382,
      "kober_triplets_mean": 0.0,
      "cons_p15_mean": 0.3467,
      "replicates": 5
    },
    {
      "label": "1,000 tablets (~10.4k tok)",
      "n_tablets": 1000,
      "mean_tokens": 10310,
      "mean_unique_words": 1250,
      "mean_active_signs": 65,
      "blind_vowel_accuracy_mean": 0.5192,
      "blind_vowel_accuracy_std": 0.0614,
      "kober_triplets_mean": 2.8,
      "cons_p15_mean": 0.56,
      "replicates": 5
    },
    {
      "label": "LA Tablet-Matched (1,721 tab ≈ 18.0k tok)",
      "n_tablets": 1721,
      "mean_tokens": 18295,
      "mean_unique_words": 1976,
      "mean_active_signs": 65,
      "blind_vowel_accuracy_mean": 0.577,
      "blind_vowel_accuracy_std": 0.0589,
      "kober_triplets_mean": 9.6,
      "cons_p15_mean": 0.5733,
      "replicates": 5
    },
    {
      "label": "3,000 tablets (~31.3k tok)",
      "n_tablets": 3000,
      "mean_tokens": 31213,
      "mean_unique_words": 3030,
      "mean_active_signs": 68,
      "blind_vowel_accuracy_mean": 0.6591,
      "blind_vowel_accuracy_std": 0.0457,
      "kober_triplets_mean": 77.8,
      "cons_p15_mean": 0.56,
      "replicates": 5
    },
    {
      "label": "4,500 tablets (~47.0k tok)",
      "n_tablets": 4500,
      "mean_tokens": 47170,
      "mean_unique_words": 4037,
      "mean_active_signs": 69,
      "blind_vowel_accuracy_mean": 0.7136,
      "blind_vowel_accuracy_std": 0.0653,
      "kober_triplets_mean": 135.7,
      "cons_p15_mean": 0.5555,
      "replicates": 3
    },
    {
      "label": "Full Linear B (5,832 tab ≈ 60,929 tok)",
      "n_tablets": 5832,
      "mean_tokens": 60929,
      "mean_unique_words": 4847,
      "mean_active_signs": 70,
      "blind_vowel_accuracy_mean": 0.7143,
      "blind_vowel_accuracy_std": 0.0,
      "kober_triplets_mean": 190.0,
      "cons_p15_mean": 0.6,
      "replicates": 1
    }
  ]
};
