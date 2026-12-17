/* GATE: Only add CONFIRMED or clearly labeled SUGGESTIVE results that passed the pipeline's permutation and holdout gates.
   Every entry in window.GLYPHEION_DISCOVERIES is scoped by `script` ("linear-a", "linear-b", "cretan-hieroglyphic")
   so each script hub (/discoveries/linear-a, /discoveries/linear-b, /discoveries/cretan-hieroglyphic) renders its own
   strictly scoped progress meter and discoveries without mixing counts across scripts. */

window.GLYPHEION_SCRIPTS = [
  {
    id: "linear-a",
    name: "Linear A",
    subtitle: "Minoan Crete · c. 1800 to 1450 BCE · 1,721 inscriptions",
    role: "MAIN TARGET",
    status: "UNDECIPHERED",
    status_tone: "rose",
    href: "/discoveries/linear-a",
    image: "/img/scripts/linear_a_amh.jpg",
    image_alt: "Excavated Minoan Linear A clay tablets displayed at the Heraklion Archaeological Museum (Photo: Zde, CC BY-SA 4.0)",
    summary: "Europe's oldest unread writing system. Click inside to see our Linear A progress tracker, how simple receipt math balanced a 3,500-year-old wine tablet, what happened when we tested six ancient languages, and what it will take to read the rest.",
    progress_label: "Linear A Progress",
    progress_items: [
      { label: "Words with known meaning", value: "12 / 944", pct: 2.5, tone: "cyan" },
      { label: "Signs with confirmed values", value: "15 / 92", pct: 16.3, tone: "emerald" },
      { label: "Tablets balanced", value: "18 / 35", pct: 51.4, tone: "amber" },
      { label: "Languages tested", value: "6 tested (none matched)", pct: null, tone: "violet" }
    ],
    cta: "Explore Linear A Discoveries ->"
  },
  {
    id: "linear-b",
    name: "Linear B",
    subtitle: "Mycenaean Greece & Knossos · c. 1450 to 1200 BCE · 5,832 tablets",
    role: "BLIND ANSWER-KEY TEST",
    status: "DECIPHERED (1952)",
    status_tone: "emerald",
    href: "/discoveries/linear-b",
    image: "/img/scripts/linear_b_pylos_dark.jpg",
    image_alt: "Fire-baked Mycenaean Linear B clay tablet from the Palace of Nestor at Pylos (National Archaeological Museum, Athens · Photo: Sharon Mollerus, CC BY 2.0)",
    summary: "Our honest test run on solved ancient Greek. Before trusting any finding on unread Linear A, we erase every Greek letter from 5,832 Linear B tablets and check if our math can rebuild the script completely blind.",
    progress_label: "Blind Test Results on Solved Greek",
    progress_items: [
      { label: "Tablets tested", value: "5,832 tablets", pct: null, tone: "cyan" },
      { label: "Vowel chart rebuilt blind", value: "71.4% (50/70 signs)", pct: 71.4, tone: "emerald" },
      { label: "Greek words matched blind", value: "91.8% (844/919 words)", pct: 91.8, tone: "emerald" }
    ],
    cta: "See How We Test Our Math ->"
  },
  {
    id: "cretan-hieroglyphic",
    name: "Cretan Hieroglyphic & Future Scripts",
    subtitle: "Early Minoan Seals & Clay Bars · Plus Upcoming Scripts",
    role: "EARLIER SCRIPT + ROADMAP",
    status: "UNDECIPHERED",
    status_tone: "amber",
    href: "/discoveries/cretan-hieroglyphic",
    image: "/img/scripts/cretan_hieroglyphic_amh.jpg",
    image_alt: "Excavated Cretan Hieroglyphic clay bars and seals from Malia and Knossos at the Heraklion Archaeological Museum (Photo: Zde, CC BY-SA 4.0)",
    summary: "Crete's earlier picture writing (331 surviving seals and clay bars), plus the next unread scripts on our roadmap. Each new script gets its own page only after passing the same blind tests.",
    progress_label: "Current Status",
    progress_items: [
      { label: "Surviving records", value: "331 seals & clay bars", pct: null, tone: "cyan" },
      { label: "Shape link to Linear A", value: "No direct link found", pct: null, tone: "rose" },
      { label: "Up next", value: "Cypro-Minoan · Proto-Elamite", pct: null, tone: "amber" }
    ],
    cta: "Explore Script & Roadmap ->"
  }
];

window.GLYPHEION_PROGRESS_BASE = {
  script: "linear-a",
  total_clean_words: 944,
  total_core_signs: 92,
  total_kuro_tablets: 35,
  total_languages_tested: 6,

  // Linear A words with established meaning, place identity, or picture-labeled vessel identity
  confirmed_words: [
    "KU-RO",
    "PO-TO-KU-RO",
    "KI-RO",
    "PA-I-TO",
    "I-DA",
    "DI-KI-TE",
    "KU-ZU-NI",
    "QA-PA3",
    "SU-PU",
    "KA-RO-PA3",
    "PA-TA-QE",
    "SU-PA3-RA"
  ],

  // Linear A non-syllabic signs with algebraically solved fraction values (metrics/linear_a_accounting.json)
  // or unambiguous commodity picture meanings
  confirmed_signs: [
    "J (1/2)",
    "E (1/4)",
    "L2 (3/4)",
    "F (1/8)",
    "D (1/5)",
    "B (1/5)",
    "A (1/6)",
    "H (constrained)",
    "K (1/16)",
    "W (3/10)",
    "VIN (wine)",
    "GRA (grain)",
    "OLE (olive oil)",
    "NI (figs)",
    "VIR (people)"
  ],

  // 7 intact exact-sum + 11 uniquely solved damaged Linear A KU-RO tablets (metrics/linear_a_accounting.json)
  balanced_tablets: [
    "HT 9b",
    "HT 11b",
    "HT 25b",
    "HT 89",
    "HT 94b",
    "HT 104",
    "HT 117a",
    "HT 11a",
    "HT 13",
    "HT 27a",
    "HT 39",
    "HT 40",
    "HT 85a",
    "HT 100",
    "HT 102",
    "HT 110a",
    "HT 122b",
    "HT 127b"
  ],

  // Candidate Bronze Age families evaluated on Linear A pre-registered 20% holdout & semantic-slot checks (Phase 9)
  languages_tested: [
    "Hattic",
    "Hurrian",
    "Hittite / Luwian",
    "Northwest Semitic",
    "Egyptian",
    "Pre-Greek (Beekes)"
  ]
};

window.GLYPHEION_DISCOVERIES = [
  {
    id: "ht13-wine-ledger",
    script: "linear-a",
    date: "2026-12-10",
    title: "Why a 3,500-year-old wine receipt seemed wrong",
    status: "CONFIRMED",
    featured: true,
    lead: true,
    image: "/assets/ht13_photo_dark.jpg",
    image_alt: "Excavated photograph of Minoan Linear A wine tablet HT 13 (HM 7, Hagia Triada)",
    summary: "For decades, six wine entries on a Cretan clay receipt seemed to add up to 131 while the total at the bottom said 130.5. Simple subtraction proves a chipped corner created the extra half mark, and local-context models restore missing broken-edge signs 41%–51% of the time across unseen tablets.",
    why_it_matters: "Anyone can verify the receipt math by hand in 30 seconds, proving the clerk was right and showing why lightweight local-context models thrive on scarce clay where a scratch-trained Transformer starves.",
    evidence_link: "/discoveries/ht13-wine-ledger",
    cta: "Read the HT 13 Story ->",
    stats: "130.5 = 130.5 exact · 41%–51% top-5 missing-sign recovery (5-fold CV)"
  },
  {
    id: "minoan-mirror",
    script: "linear-a",
    date: "2026-12-17",
    title: "Minoan is one language—and built backward from early Greek",
    status: "CONFIRMED",
    extra_pill: "54 SHA-256 Proofs",
    featured: true,
    image: "/img/scripts/linear_a_amh.jpg",
    image_alt: "Excavated Minoan Linear A clay tablets at Heraklion AM beside a Mycenaean Linear B clay tablet from Pylos",
    summary: "Stone altars and clay receipts share one underlying Minoan sound system—and on matched ~885-word samples, Linear A flips early Greek's word-building backward (prefix-swapping vs. suffix-swapping). At Knossos, Greeks adapted Minoan names into -o while 7 of Linear A's top 8 two-syllable endings never appear in Greek.",
    why_it_matters: "Unites Steps 7D, 8A, and 8B into a hard typological and historical contact proof backed by 54 SHA-256 verified proof files and 105/105 passing tests—without claiming a bilingual translation.",
    evidence_link: "/discoveries/minoan-mirror",
    cta: "Read Minoan vs. Early Greek ->",
    stats: "One sound system · prefix vs suffix mirror · 0/5,122 top endings in LB"
  },
  {
    id: "palace-rosters",
    script: "linear-a",
    date: "2026-12-16",
    title: "Inside Minoan palace payrolls: repeating work rosters & regional hubs",
    status: "CONFIRMED",
    extra_pill: "16-Test Ledger",
    featured: true,
    image: "/img/scripts/linear_a_amh.jpg",
    image_alt: "Excavated Minoan Linear A clay accounting tablets and Cretan Hieroglyphic clay bars at the Heraklion Archaeological Museum",
    summary: "Mapping 3,880 clay lines uncovers five repeating palace rosters (linking HT 13 and a 3-name Zakros group), proves Khania, Zakros, and Hagia Triada specialized in different commodities even without HT's shadow, and catches a Khania clay sealing tag before it can be misread as a ledger total.",
    why_it_matters: "Unifies Steps 1A–5C into one deterministic, zero-LLM ledger backed by 34 SHA-256 verified proof files—showing both what survived strict shuffles and what our boundary stress tests caught.",
    evidence_link: "/discoveries/palace-rosters",
    cta: "Read the Palace Payroll Story ->",
    stats: "5 palace rosters · regional commodity hubs · 34 SHA-256 proofs"
  },
  {
    id: "word-anatomy",
    script: "linear-a",
    date: "2026-12-16",
    title: "How Minoan words actually work—even without a Rosetta Stone",
    status: "CONFIRMED",
    extra_pill: "Steps 6A–6D",
    featured: true,
    image: "/img/discoveries/chania_linear_a.jpg",
    image_alt: "Excavated Linear A clay tablet and roundel from Kastelli Hill, Khania alongside Linear A clay tablets from Heraklion AM",
    summary: "Tracking all 862 clay words across Crete shows shared words keep their exact tablet slot across cities while switching crops freely, confirms real prefixes, suffixes, and 10 two-word compounds, separates sealing nodules from 93.9%-numeric roster rows, and isolates Zakros's locked 3-tablet pair.",
    why_it_matters: "Maps how Minoan vocabulary actually operates without guessing a single English translation—backed by 42 SHA-256 verified proof files and explicit caveats on what stayed null.",
    evidence_link: "/discoveries/word-anatomy",
    cta: "Read How Minoan Words Work ->",
    stats: "61% cross-site slot lock · 93.9% vs 39.4% numerals · 42 SHA-256 proofs"
  },
  {
    id: "two-vocabularies",
    script: "linear-a",
    date: "2026-12-16",
    title: "Stone prayers vs. clay receipts: what actually holds up under audit",
    status: "SUGGESTIVE",
    extra_pill: "Pre-registered audit",
    featured: false,
    image: "/img/discoveries/minoan_stone_offering_amh.jpg",
    image_alt: "Carved Minoan stone ritual offering vessels beside excavated Linear A clay accounting tablets from the Heraklion Archaeological Museum",
    summary: "Carved stone offerings and clay palace receipts share only 3 words out of 747, but site-matched random splits show that tiny overlap is expected when 84% of words appear only once. What does survive strict testing is strong word-opening sign concentration on stone—while word length and word-role groupings remain suggestive (6%–8% confident coverage).",
    why_it_matters: "Stress-testing our own headline finding separates what truly holds up on carved stone from patterns driven by scarce one-off words and separate shrine vs. palace sites.",
    evidence_link: "/discoveries/two-vocabularies",
    cta: "Read the Audit Story ->",
    stats: "Stone opening signs confirmed · overlap null · 6%–8% confident roles"
  },
  {
    id: "no-language-match",
    script: "linear-a",
    date: "2026-12-15",
    title: "No known language matches Linear A",
    status: "NULL",
    extra_pill: "Power audited",
    featured: true,
    image: "/img/discoveries/chania_linear_a.jpg",
    image_alt: "Excavated Linear A clay tablet and roundel from Kastelli Hill, Chania (c. 1450 BCE · Photo: TimeTravelRome, CC BY 2.0)",
    summary: "We tested six proposed ancient languages plus two fake decoys using a blind matcher that easily spots early Greek. None of the six matched—and our power audit shows that with so little surviving Linear A text, only a large cognate match would reliably clear all five checks.",
    why_it_matters: "A fair blind test explains why decades of claimed translations fail under strict controls, while honestly showing what this small archive can and cannot rule out.",
    evidence_link: "/discoveries/no-language-match",
    cta: "Read the Language Test ->",
    stats: "0 of 6 matched · power audited (32% all-5-gate power at 40% share)"
  },
  {
    id: "rosetta-limit",
    script: "linear-a",
    date: "2026-12-14",
    title: "What it will take to read Linear A",
    status: "CONFIRMED",
    featured: true,
    image: "/img/discoveries/rosetta_stone_bm.jpg",
    image_alt: "Close-up of the carved hieroglyphic script on the Rosetta Stone at the British Museum (Photo: Djehouty, CC BY-SA 4.0)",
    summary: "All readable Linear A ever found fits on roughly ten typed pages—so small that even solved Greek loses every repeating grammar clue when shrunk to that size. Reaching a fully blind read takes at least ~40× (and under saturating curves, ~40×–250×) more text, unless a bilingual stone turns up.",
    why_it_matters: "It turns 'unsolvable' into an audited scale bound and shows exactly what new discovery would unlock the language.",
    evidence_link: "/discoveries/rosetta-limit",
    cta: "See the Roadmap ->",
    stats: "At least ~40×–250× more text for a blind read (or 1 bilingual stone)"
  },
  {
    id: "mountain-prayers",
    script: "linear-a",
    date: "2026-12-12",
    title: "Stone altars & Minoan grammar",
    status: "CONFIRMED",
    featured: true,
    image: "/img/discoveries/minoan_stone_offering_amh.jpg",
    image_alt: "Carved Minoan stone ritual offering vessels (kernoi) from Crete at the Heraklion Archaeological Museum (Photo: Zde, CC BY-SA 4.0)",
    summary: "Across 59 carved stone altars from Crete's mountain shrines, Minoan follows one strict 7-word prayer order without ever scrambling the sequence. Its vocabulary breaks cleanly into word families and almost never ends a word in an '-o' sound.",
    why_it_matters: "Even before translating every word, we can map how Minoan built sentences and sounded different from Greek.",
    evidence_link: "/discoveries/mountain-prayers",
    cta: "Read story ->",
    stats: "100% 7-word order · 118 word families · rare -o endings"
  },
  {
    id: "trade-cups-vs-isolate",
    script: "linear-a",
    date: "2026-12-12",
    title: "Some cup names may be trade loanwords",
    status: "SUGGESTIVE",
    featured: false,
    image: "/img/discoveries/minoan_kamares_vessels_amh.jpg",
    image_alt: "Excavated Minoan Kamares ware pottery cups, jugs, and amphorae at the Heraklion Archaeological Museum (Photo: Bernard Gagnon, CC BY-SA 3.0)",
    summary: "On Tablet HT 31, names written right above drawings of fancy cups and jars show a suggestive resemblance to neighboring Mediterranean trade words, though only a small handful survive.",
    why_it_matters: "Just like English borrows 'carafe' or 'coffee', imported luxury names can be a tempting false trail if mistaken for native grammar.",
    evidence_link: "/discoveries/trade-cups-vs-isolate",
    cta: "Read note ->",
    stats: "Small sample (suggestive trade overlap on HT 31 cups)"
  },
  {
    id: "palace-economy",
    script: "linear-a",
    date: "2026-12-11",
    title: "Cretan cities & palace rations",
    status: "CONFIRMED",
    featured: true,
    image: "/img/civ/minoan_knossos.jpg",
    image_alt: "The ancient Minoan palace of Knossos on Crete",
    summary: "Cross-checking Minoan tablets against later Knossos Greek records confirms 13 shared Cretan town names (like Phaistos and Kydonia) and uncovers a steady 2-to-1 grain-to-olive-oil ration rule at Hagia Triada.",
    why_it_matters: "Even without a dictionary, repeating names and food ratios show how ancient Cretan storerooms worked day to day.",
    evidence_link: "/discoveries/palace-economy",
    cta: "Read story ->",
    stats: "13 shared Cretan names · 2-to-1 grain-to-oil ratio"
  },
  {
    id: "blind-linear-b",
    script: "linear-b",
    date: "2026-12-08",
    title: "How we know the method works",
    status: "METHOD",
    status_label: "PROOF OF METHOD",
    featured: true,
    lead: true,
    image: "/img/scripts/linear_b_pylos_dark.jpg",
    image_alt: "Fire-baked Mycenaean Linear B clay tablet excavated at Pylos",
    summary: "Before touching unread Linear A, we erased every Greek letter from 5,832 solved Linear B tablets and proved our math recovers 71.4% of the vowel chart and 91.8% of Greek words completely blind.",
    why_it_matters: "Passing a blind exam on solved Greek is the only reason to trust our roadmap and null results on unread Linear A.",
    evidence_link: "/discoveries/blind-linear-b",
    cta: "See How We Tested It ->",
    stats: "71.4% vowel chart blind · 91.8% Greek words blind"
  }
];
