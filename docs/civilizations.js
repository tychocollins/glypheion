/* GLYPHEION Civilizations Registry
   Structured so additional civilizations (Cypro-Minoan, Etruscan, Indus Valley,
   Linear Elamite, Rongorongo, Egypt) can be added as standalone entries once analyzed.
   Every image below is stored locally in /img/civ/ or /assets/ and is verified
   Public Domain or Creative Commons from Wikimedia Commons or lineara.xyz (PD). */

window.GLYPHEION_CIVILIZATIONS = [
  {
    id: "minoan",
    name: "Minoan Crete",
    dates: "c. 1800 to 1450 BCE",
    span_bce: [1800, 1450],
    region: "Crete (Knossos, Phaistos, Hagia Triada, Zakros)",
    status: "UNDECIPHERED",
    status_tone: "rose",
    has_data: true,
    card_image: "/img/civ/minoan_bull_leaping.jpg",
    hero_image: "/img/civ/minoan_bull_leaping.jpg",
    hero_alt: "The Bull-Leaping fresco from Knossos showing acrobats vaulting over a charging bull on a vivid blue ground",
    hero_position: "center 32%",
    image_credit: {
      author: "Zde",
      license: "CC BY-SA 4.0",
      source_url: "https://commons.wikimedia.org/wiki/File:Bull_leaping_fresco,_Knossos,_1600-1450_BC,_AMH,_258362.jpg",
      caption: "The Bull-Leaping fresco from the Palace of Knossos (c. 1450 BCE, Heraklion Archaeological Museum). Note: like several famous Knossos wall paintings, this panel was heavily restored around the surviving ancient plaster fragments by Swiss artist Emile Gillieron in the early 1900s."
    },
    tagline: "Europe's first palace civilization: sea traders who painted charging bulls and swimming dolphins on unfortified walls, then vanished behind 1,721 clay records nobody can read.",
    scripts: [
      { name: "Linear A", status: "UNDECIPHERED" },
      { name: "Cretan Hieroglyphic", status: "UNDECIPHERED" }
    ],
    map_pins: [
      { label: "Khania", x: 142, y: 169, lx: 118, ly: 151, align: "end", primary: false },
      { label: "Knossos", x: 188, y: 168, lx: 188, ly: 145, align: "middle", primary: true },
      { label: "Hagia Triada", x: 171, y: 179, lx: 145, ly: 207, align: "end", primary: true },
      { label: "Phaistos", x: 179, y: 182, lx: 201, ly: 207, align: "start", primary: false },
      { label: "Zakros", x: 237, y: 177, lx: 256, ly: 158, align: "start", primary: false }
    ],
    story_intro: "Long before Athens or Sparta existed, an island people in the southern Aegean built multi-story stone palaces with indoor plumbing, vibrant wall paintings, and ships that sailed all the way to Egypt. We do not even know what they called themselves.",
    story_chapters: [
      {
        label: "Chapter 01",
        title: "Palaces without city walls",
        body: [
          "Walk through the Bronze Age Mediterranean around 1700 BCE and nearly every major city is wrapped in thick stone fortifications. Crete was different. Its grand centers at Knossos, Phaistos, Malia, and Zakros stood open to the hills and the sea, built around sunlit central courtyards rather than battlements.",
          "Their power floated on wooden hulls. Egyptian tomb paintings from the 15th century BCE depict emissaries called the Keftiu arriving from the islands in the sea, carrying distinctive Minoan copper ingots, painted jars, and bull-shaped ceremonial vessels. At home, court art celebrated leaping acrobats vaulting clean over charging bulls, bare-breasted priestesses and goddess figures, saffron gatherers, and sea life painted across plaster walls."
        ],
        image: {
          src: "/img/civ/minoan_ladies_blue.jpg",
          alt: "The Ladies in Blue wall painting from Knossos showing three elaborately dressed Minoan women",
          title: "The Ladies in Blue (Knossos, c. 1600 to 1450 BCE)",
          caption: "Painted court women wearing patterned open bodices and beaded hairbands. Restoration note: only a few small plaster fragments survived the ruins; most of the faces and outlines were reconstructed by Emile Gillieron in the early 1900s.",
          author: "Carole Raddato",
          license: "CC BY-SA 2.0",
          source_url: "https://commons.wikimedia.org/wiki/File:The_%27Ladies_in_Blue%27_fresco,_from_Knossos,_1600-1450_BC,_Heraklion_Archaeological_Museum.jpg"
        }
      },
      {
        label: "Chapter 02",
        title: "Arthur Evans digs up Knossos and borrows a myth",
        body: [
          "In March 1900, British archaeologist Arthur Evans bought a hillside outside Heraklion and hired dozens of local workers to dig. Within weeks, his trenches exposed a sprawling labyrinth of storerooms, staircases, gypsum thrones, and shattered frescoes. He named the civilization 'Minoan' after the legendary King Minos of Greek mythology.",
          "It is worth separating legend from evidence here. King Minos, the Minotaur, and the Labyrinth are much later Greek myths, not historical records. Even the vivid ruins visitors walk through today carry Evans's fingerprint: he hired Swiss artists Emile Gillieron and his son to rebuild concrete colonnades and paint sweeping restorations around small surviving fresco fragments. Modern archaeologists study those fragments carefully to tell ancient paint from 20th-century guesswork."
        ],
        image: {
          src: "/img/civ/minoan_knossos.jpg",
          alt: "Reconstructed red columns and bull relief at the North Portico of Knossos Palace",
          title: "North Portico at Knossos",
          caption: "The red tapered columns and charging-bull relief overlooking the northern entrance. Restoration note: these concrete columns and painted plaster panels were reconstructed by Arthur Evans and Emile Gillieron in the early 1900s.",
          author: "Bernard Gagnon",
          license: "CC BY-SA 3.0",
          source_url: "https://commons.wikimedia.org/wiki/File:Knossos_-_North_Portico_02.jpg"
        }
      },
      {
        label: "Chapter 03",
        title: "Volcanic ash, fire, and the fall of 1450 BCE",
        body: [
          "Sometime around 1600 BCE, the volcanic island of Thera (modern Santorini), roughly 70 miles north of Crete, blew apart in one of the largest eruptions in human history. Ash drifted across eastern Crete and giant waves battered the northern coast. The Minoans rebuilt and kept trading for generations, yet the shock weakened their island network.",
          "Then, around 1450 BCE, catastrophe swept Crete itself. Nearly every Minoan palace and villa, including Hagia Triada, Phaistos, and Zakros, burned to the ground. Only Knossos kept operating, and when its new scribes picked up styluses to tally grain and flocks, they were no longer writing Minoan. They were writing Linear B, an early form of Greek brought by Mycenaean rulers from the mainland."
        ],
        image: {
          src: "/img/civ/minoan_ht_sarcophagus.jpg",
          alt: "Painted limestone sarcophagus from Hagia Triada showing a bull sacrifice and double-flute musician",
          title: "The Hagia Triada Sarcophagus (c. 1400 BCE)",
          caption: "A rare, genuinely preserved Minoan-Mycenaean ritual painting without 1900s overpainting. It shows a bound bull on an offering table, a musician playing double flutes, and priestesses pouring offerings.",
          author: "ArchaiOptix",
          license: "CC BY-SA 4.0",
          source_url: "https://commons.wikimedia.org/wiki/File:Painting_on_limestone_sarcophagus_of_religious_rituals_from_Hagia_Triada_-_Heraklion_AM_-_08.jpg"
        }
      },
      {
        label: "Chapter 04",
        title: "1,721 clay records nobody can read",
        body: [
          "Those fires left behind an accidental time capsule. Minoan scribes pressed their daily receipts into damp, unbaked clay, planning to recycle the mud once the harvest was tallied. When the palaces burned, the flames baked hundreds of those wet tablets into ceramic stone, preserving them for 3,500 years.",
          "Today roughly 1,721 Linear A inscriptions survive: wine ledgers from Hagia Triada, pottery lists with tiny drawings of cups, and stone offering tables carried up Crete's sacred mountain peaks. Cracking even their structure matters because Minoan is Europe's oldest unread voice, a lost Mediterranean language spoken before Greek arrived on the island."
        ],
        image: {
          src: "/assets/ht13_clay_cutout.png",
          alt: "Clay Linear A wine ledger tablet HT 13 excavated from Hagia Triada",
          title: "Tablet HT 13 from Hagia Triada (c. 1450 BCE)",
          caption: "A palm-sized Minoan wine ledger tracking six recipients and a total of 130.5 units. Click on the homepage to hover directly over every carved word on this clay slab.",
          author: "lineara.xyz / GORILA archive",
          license: "Public domain",
          source_url: "https://github.com/mwenge/lineara.xyz",
          is_cutout: true
        }
      }
    ],
    gallery_title: "Art & Artifacts from Minoan Crete",
    gallery_subtitle: "Scroll across surviving frescoes, sacred objects, and enigmatic scripts. Every caption notes where 1900s restoration ends and ancient plaster begins.",
    gallery: [
      {
        src: "/img/civ/minoan_dolphins.jpg",
        title: "The Dolphin Fresco (Queen's Megaron)",
        note: "Blue dolphins and small fish swimming above sea urchins at Knossos. Heavily restored by Gillieron from scattered plaster fragments; scholars now debate whether it originally decorated a wall or a floor.",
        author: "ArchaiOptix",
        license: "CC BY-SA 4.0",
        source_url: "https://commons.wikimedia.org/wiki/File:Wall_painting_of_dolphins_from_Knossos_(Queen%C2%B4s_Megaron)_-_Heraklion_AM.jpg"
      },
      {
        src: "/img/civ/minoan_prince_lilies.jpg",
        title: "Prince of the Lilies (Knossos)",
        note: "Painted relief stucco in the Heraklion Museum. Restoration note: Gillieron assembled this figure from three separate plaster pieces that modern scholars believe may actually come from two or three different people (perhaps a boxer and a priestess).",
        author: "Gsimonov",
        license: "CC0",
        source_url: "https://commons.wikimedia.org/wiki/File:Knossos_%E2%80%94_Prince_of_the_Lilies.jpg"
      },
      {
        src: "/img/civ/minoan_phaistos_disc.jpg",
        title: "The Phaistos Disc (c. 1700 BCE)",
        note: "Found in 1908 at Phaistos Palace. Unlike handwritten Linear A, its 241 spiral signs were pressed into soft clay with reusable stamps, making it a one-of-a-kind unsolved puzzle with no other known examples.",
        author: "Gleb Simonov",
        license: "Public domain",
        source_url: "https://commons.wikimedia.org/wiki/File:Phaistos_Disc_%E2%80%94_Side_A.jpg"
      },
      {
        src: "/img/civ/minoan_bull_leaping.jpg",
        title: "Bull-Leaping Fresco (Taureador Panel)",
        note: "One of the finest wall panels from the East Wing of Knossos. Surviving ancient fragments are clearly visible as darker, crackled islands set into Gillieron's early-1900s painted plaster.",
        author: "Zde",
        license: "CC BY-SA 4.0",
        source_url: "https://commons.wikimedia.org/wiki/File:Bull_leaping_fresco,_Knossos,_1600-1450_BC,_AMH,_258362.jpg"
      },
      {
        src: "/img/civ/minoan_ladies_blue.jpg",
        title: "The Ladies in Blue",
        note: "Shows Minoan court fashion, intricate curls, and jewelry. Note the rough ancient plaster islands across the chests compared to the smooth early-1900s reconstructed faces above.",
        author: "Carole Raddato",
        license: "CC BY-SA 2.0",
        source_url: "https://commons.wikimedia.org/wiki/File:The_%27Ladies_in_Blue%27_fresco,_from_Knossos,_1600-1450_BC,_Heraklion_Archaeological_Museum.jpg"
      },
      {
        src: "/img/civ/minoan_ht_sarcophagus.jpg",
        title: "Hagia Triada Sarcophagus",
        note: "Limestone coffin coated in painted plaster from a tomb near Hagia Triada (c. 1400 BCE). Because the painting survived mostly intact, it is one of our most reliable windows into real Bronze Age Cretan ritual.",
        author: "ArchaiOptix",
        license: "CC BY-SA 4.0",
        source_url: "https://commons.wikimedia.org/wiki/File:Painting_on_limestone_sarcophagus_of_religious_rituals_from_Hagia_Triada_-_Heraklion_AM_-_08.jpg"
      }
    ],
    script_specs: {
      sign_count: "~70 to 90 core syllable signs, plus dozens of picture signs for wine, grain, figs, olive oil, vessels, and fractions",
      writing_direction: "Left to right on almost all clay tablets and stone offering tables",
      corpus_size: "1,721 Linear A inscriptions (~7,500 signs total, ~5,948 cleanly readable) plus ~350 earlier Cretan Hieroglyphic seals and clay bars",
      sample_signs: [
        { glyph: "\u{1067E}", reading: "KU", note: "First syllable of KU-RO ('total') and KU-ZU-NI (linked to Kydonia)" },
        { glyph: "\u{10602}", reading: "RO", note: "Second syllable of KU-RO ('total') and KI-RO ('owed / deficit')" },
        { glyph: "\u{1064C}", reading: "KA", note: "Wheel-cross sign, the very first symbol carved on Tablet HT 13" },
        { glyph: "\u{10682}", reading: "VIN (Wine)", note: "Commodity picture sign for wine, the main item tallied on HT 13" }
      ]
    },
    what_we_know: [
      "Rough pronunciation of many signs: because Mycenaean Greek Linear B copied much of the Linear A sign list, we can sound out many Minoan syllables approximately, even though we rarely know what the words mean.",
      "Numbers and fractions: vertical strokes mark ones, horizontal bars or dots mark tens, circles mark hundreds, and specialized fraction signs track 1/2 (J), 1/5 (B, D), and 1/16 (K).",
      "Key accounting words: KU-RO means 'total', PO-TO-KU-RO means 'grand total', and KI-RO means 'deficit' or 'still owed'.",
      "Everyday commodities and place names: scribes drew unmistakable pictures for grain, wine, figs, olive oil, people, and cups, and recorded Cretan towns like PA-I-TO (Phaistos) and mountains like I-DA (Mount Ida)."
    ],
    whats_unknown: [
      "What language family Minoan belonged to: despite a century of claims linking it to Greek, Luwian, Semitic, Hurrian, or Egyptian, no proposed family survives strict statistical testing.",
      "What almost all everyday words mean: outside accounting terms, picture-labeled vessels, and a few Cretan place names, the vocabulary of Linear A remains untranslated.",
      "The exact meaning of the mountain-shrine prayers: we can align the 7-word ritual formula carved on stone offering tables, but we cannot translate its verbs or name the deity addressed as JA-SA-SA-RA-ME.",
      "Exact sound shifts between Minoan and Greek: Linear B was built to write Greek, so some Minoan consonants and vowels were likely flattened or merged when the Greeks borrowed the script."
    ],
    history: [
      { year: "1900", title: "Arthur Evans uncovers Knossos", detail: "Evans discovers three Bronze Age scripts on Crete and names them Cretan Hieroglyphic, Linear A, and Linear B." },
      { year: "1952", title: "Linear B is cracked, Linear A stays silent", detail: "Michael Ventris proves Linear B is Greek. Plugging those Greek sounds into Linear A produces words that are clearly not Greek." },
      { year: "1976 to 1985", title: "The GORILA reference archive is published", detail: "Louis Godart and Jean-Pierre Olivier publish line drawings and photographs of all known Linear A tablets across five volumes." },
      { year: "2020", title: "Minoan fractions solved", detail: "Michele Corazza, Silvia Ferrara, and colleagues use mathematical constraints to pin down the Minoan fraction system, including J = 1/2 and B = 1/5." },
      { year: "2026", title: "Open corpora and GLYPHEION permutation audits", detail: "Digitized archives (lineara.xyz, SigLA, kaphtor) let GLYPHEION test grammar, trade loanwords, palace ratios, and candidate languages against thousands of random shuffles." }
    ],
    findings: [
      {
        title: "HT 13 Chipped-Clay Wine Receipt Solved",
        verdict: "CONFIRMED",
        metric: "130.5 = 130.5 exact",
        what_it_means: "The famous mismatch on Tablet HT 13 was not a scribe math error; a broken corner made a plain 5 look like 5.5.",
        detail: "Setting up the ledger sum algebraically cancels the fraction J on both sides, proving RE-ZA must be integer 5 (5 + 56 + 27.5 + 18 + 19 + 5 = 130.5).",
        href: "/discoveries/ht13-wine-ledger"
      },
      {
        title: "Minoan Prefixes, Suffixes & Mountain Prayers",
        verdict: "CONFIRMED",
        metric: "+275 bits saved (p = 0.000999)",
        what_it_means: "Even without knowing what the words mean, math proves Minoan bent words with both prefixes and suffixes and carved mountain prayers in a strict 7-word order.",
        detail: "Grammar compression across 944 clean words finds 15 prefixes, 18 suffixes, and 118 word families, while stone altars follow 100% slot order (p = 0.0005).",
        href: "/discoveries/mountain-prayers"
      },
      {
        title: "Imported Luxury Cup Names vs. Native Isolate Words",
        verdict: "CONFIRMED",
        metric: "Cups p = 0.0025 vs. Core p = 1.00",
        what_it_means: "Minoans borrowed foreign trade names for fancy metal cups and bowls, while their own everyday and religious words match no known neighboring language.",
        detail: "Picture-labeled vessel words on HT 31 and HT 38 match Eastern Mediterranean trade words, whereas native ritual and domestic words fail every family tested.",
        href: "/discoveries/trade-cups-vs-isolate"
      },
      {
        title: "Palace Ration Ratios & Cretan Town Names",
        verdict: "CONFIRMED",
        metric: "2:1 Grain-to-Oil (r = +0.87, p = 0.003)",
        what_it_means: "Hagia Triada's palace accountants handed out twice as much grain as olive oil or figs, and recorded the exact same Cretan towns Greeks later used at Knossos.",
        detail: "Cross-corpus matching finds 13 multi-sign Cretan town and name anchors (z = +8.72 sigma) alongside steady 2:1 palace ration rules.",
        href: "/discoveries/palace-economy"
      },
      {
        title: "The Hard Math Limit Without a Rosetta Stone",
        verdict: "CONFIRMED",
        metric: "~239,000 symbols needed (40x more)",
        what_it_means: "Only ~6,000 readable Minoan symbols survive on Earth today, far too few for any algorithm to crack the whole language without new tablets or a bilingual text.",
        detail: "Downsampling solved Linear B shows that at Linear A's tiny size, blind grammar grids drop to zero inflectional triplets (R^2 = 0.976).",
        href: "/discoveries/rosetta-limit"
      },
      {
        title: "Pre-Registered Test of 6 Candidate Language Families",
        verdict: "NULL",
        metric: "0/6 families pass holdout + semantic check",
        what_it_means: "None of the six proposed language families (Hattic, Hurrian, Hittite/Luwian, Semitic, Egyptian, or Pre-Greek) holds up when tested blind on held-out tablets.",
        detail: "Using the same decipherment solver that recovered 91.8% of Linear B Greek, every candidate language fails strict out-of-sample and meaning-slot checks (p_holm = 1.0).",
        href: "/rejected"
      }
    ],
    explore_links: [
      { label: "Touch Interactive HT 13 Tablet ->", href: "/", primary: true },
      { label: "Browse Minoan Dictionary ->", href: "/dictionary", primary: false },
      { label: "Open 3D Symbol Galaxy ->", href: "/galaxy", primary: false },
      { label: "Read All 6 Discoveries ->", href: "/discoveries", primary: false }
    ]
  },
  {
    id: "mycenaean",
    name: "Mycenaean Greece",
    dates: "c. 1450 to 1200 BCE",
    span_bce: [1450, 1200],
    region: "Mainland Greece (Mycenae, Pylos, Thebes, Tiryns) & Knossos",
    status: "DECIPHERED",
    status_tone: "emerald",
    has_data: true,
    card_image: "/img/civ/mycenaean_lion_gate.jpg",
    hero_image: "/img/civ/mycenaean_lady_fresco.jpg",
    hero_alt: "The Mycenaean Lady fresco from Mycenae showing a noblewoman holding a necklace on dark painted plaster",
    hero_position: "center 24%",
    image_credit: {
      author: "Unknown photographer (National Archaeological Museum, Athens)",
      license: "Public domain",
      source_url: "https://commons.wikimedia.org/wiki/File:La_Dame_de_Myc%C3%A8nes,_fresco.jpg",
      caption: "The 'Mycenaean Lady' (La Dame de Mycenes, 13th century BCE), an original painted plaster fresco from Mycenae showing Minoan artistic influence inside a mainland citadel. Unlike many Knossos panels, this fragment survives without 1900s overpainting."
    },
    tagline: "The bronze-armored kingdoms remembered in Homer's epics: palace fires baked their clay ledgers brick-hard, and a 30-year-old architect cracked their script in 1952.",
    scripts: [
      { name: "Linear B (Mycenaean Greek)", status: "DECIPHERED" }
    ],
    map_pins: [
      { label: "Thebes", x: 135, y: 76, lx: 162, ly: 60, align: "start", primary: false },
      { label: "Mycenae", x: 110, y: 108, lx: 76, ly: 93, align: "end", primary: true },
      { label: "Tiryns", x: 114, y: 118, lx: 152, ly: 116, align: "start", primary: false },
      { label: "Pylos", x: 76, y: 134, lx: 56, ly: 156, align: "end", primary: true },
      { label: "Knossos (Linear B)", x: 188, y: 168, lx: 210, ly: 150, align: "start", primary: false }
    ],
    story_intro: "Centuries before Homer sang of Achilles and the Trojan War, real fortress kings ruled mainland Greece from hilltop citadels built of boulders so huge that later Greeks swore giants had stacked them.",
    story_chapters: [
      {
        label: "Chapter 01",
        title: "Citadels of gold and Homer's bronze-age memory",
        body: [
          "Unlike the open courtyards of Minoan Crete, Mycenaean palaces at Mycenae, Tiryns, Pylos, and Thebes were guarded by massive stone walls, bronze spears, chariots, and helmets stitched from dozens of sliced wild boar tusks. They admired Minoan artistry and borrowed its fresco style and writing system, yet their society revolved around warrior elites and tightly controlled palace economies.",
          "In 1876, German businessman-turned-excavator Heinrich Schliemann dug inside the walls of Mycenae and broke into deep royal shaft graves packed with gold weapons, jewelry, and hammered death masks. Holding up one bearded gold face, he famously declared he had gazed upon the face of King Agamemnon. Modern dating separates legend from evidence: the mask is real Mycenaean royal gold, but it was buried around 1550 to 1500 BCE, roughly 300 years too early for any historical Trojan War."
        ],
        image: {
          src: "/img/civ/mycenaean_mask_agamemnon.jpg",
          alt: "Gold funeral Mask of Agamemnon excavated at Mycenae by Heinrich Schliemann",
          title: "The 'Mask of Agamemnon' (Mycenae, c. 1550 to 1500 BCE)",
          caption: "Beaten gold funerary mask from Grave Circle A (National Archaeological Museum, Athens). Legend vs. evidence: Schliemann linked it to Homer's King Agamemnon, but archaeology dates it three centuries earlier.",
          author: "Gleb Simonov",
          license: "Public domain",
          source_url: "https://commons.wikimedia.org/wiki/File:Athens_%E2%80%94_Mask_of_Agamemnon.jpg"
        }
      },
      {
        label: "Chapter 02",
        title: "The palace fires that saved the tablets",
        body: [
          "Around 1200 BCE, the Mycenaean palace world collapsed in a wave of fires, unrest, and abandonment. At the Palace of Nestor in Pylos, scribes had been tracking bronze rations, rowers sent to watch the coast, and furniture lists right up to the final days before the complex burned.",
          "Irony saved their archive. Just like on Crete, Mycenaean clerks wrote on wet, sun-dried clay meant to be wiped clean at the end of the year. When the palaces went up in flames, the intense heat kiln-fired more than 5,800 clay tablets across Pylos, Knossos, Mycenae, and Thebes into indestructible ceramic, freezing the last season of Mycenaean life down to the names of individual shepherds and smiths."
        ],
        image: {
          src: "/img/civ/mycenaean_pylos_tablet.jpg",
          alt: "Fire-baked clay Linear B tablet excavated at the Palace of Nestor in Pylos",
          title: "Fire-Baked Linear B Tablet from Pylos (c. 1200 BCE)",
          caption: "Clay accounting tablet preserved by the fire that destroyed the Palace of Nestor. Notice the horizontal ruled lines and crisp syllable signs pressed into soft mud with a bone or reed stylus.",
          author: "Sharon Mollerus",
          license: "CC BY 2.0",
          source_url: "https://commons.wikimedia.org/wiki/File:NAMA_Linear_B_tablet_of_Pylos.jpg"
        }
      },
      {
        label: "Chapter 03",
        title: "Alice Kober's index cards and Ventris's 1952 breakthrough",
        body: [
          "For fifty years, nobody knew what language Linear B hid, and Arthur Evans insisted it could not possibly be Greek. In the 1940s, Brooklyn College classicist Alice Kober quietly broke the back of the problem without guessing a single sound. Working on hand-cut index cards with 180,000 sign counts, she noticed words changing their endings in triplets (like Latin nouns changing case) and proved that signs sharing the same consonant or vowel could be arranged into a clean mathematical grid. Sadly, Kober died in 1950 at age 43 before seeing the final payoff.",
          "Two years later, Michael Ventris, a 30-year-old British architect who had been fascinated by Crete since hearing Arthur Evans speak as a schoolboy, expanded Kober's grid, tested Cretan town names like Knossos and Amnisos, and plugged the resulting sounds into Pylos tablets. To his own astonishment, recognizable Greek words tumbled out: 'tripods', 'shepherds', 'wine', and Greek gods like Zeus and Poseidon. Collaborating with linguist John Chadwick, Ventris confirmed the decipherment in 1952, pushing written Greek back 500 years before Homer. Tragically, he died in a car crash in 1956 at just 34."
        ],
        image: {
          src: "/img/civ/mycenaean_warrior_vase.jpg",
          alt: "The Warrior Vase from Mycenae showing marching Bronze Age soldiers in horned helmets",
          title: "The Warrior Vase (Mycenae, c. 1200 BCE)",
          caption: "Painted mixing bowl found on the acropolis of Mycenae depicting armed soldiers marching off to war just before the Bronze Age palaces fell (National Archaeological Museum, Athens).",
          author: "Sharon Mollerus",
          license: "CC BY 2.0",
          source_url: "https://commons.wikimedia.org/wiki/File:Large_Krater_with_Armored_Men_Departing_for_Battle,_Mycenae_acropolis,_12th_century_BC_(3402016857).jpg"
        }
      },
      {
        label: "Chapter 04",
        title: "Why Linear B is GLYPHEION's answer key",
        body: [
          "Because scholars cracked Linear B seventy years ago, it gives us the single most valuable thing in computational decipherment: an honest blind exam. Before GLYPHEION is allowed to make any claim about unread Linear A, we wipe every Greek letter off all 5,832 Linear B tablets, scramble the signs into meaningless numbers, and make our code rediscover Kober's triplets, Ventris's vowel grid, and Greek words completely blind.",
          "Recent archaeology keeps reminding us how deeply Minoan and Mycenaean worlds intertwined. In 2015, excavators at Pylos uncovered the intact tomb of the 'Griffin Warrior' (c. 1450 BCE), packed with Minoan-crafted gold rings and carved sealstones, proving that mainland elites treasured Cretan art and symbols even as they adapted Crete's writing system for Greek."
        ],
        image: {
          src: "/img/civ/mycenaean_fresco_mural.jpg",
          alt: "Mycenaean fresco fragment showing a figure in a boar's-tusk helmet holding a griffin",
          title: "Helmeted Figure with a Griffin (Mycenae, 13th c. BCE)",
          caption: "Original painted plaster fragment from Mycenae combining two iconic Aegean motifs: a mainland boar's-tusk warrior helmet and a Minoan-inspired winged griffin (National Archaeological Museum, Athens).",
          author: "George E. Koronaios",
          license: "CC BY-SA 4.0",
          source_url: "https://commons.wikimedia.org/wiki/File:Mural_fragment_from_Mycenae_at_the_National_Archaeological_Museum_of_Athens_on_October_26,_2021.jpg"
        }
      }
    ],
    gallery_title: "Art & Artifacts from Mycenaean Greece",
    gallery_subtitle: "Fortress gates, royal gold, boar's-tusk armor, and the fire-baked clay records that proved Bronze Age mainlanders spoke Greek.",
    gallery: [
      {
        src: "/img/civ/mycenaean_lion_gate.jpg",
        title: "The Lion Gate at Mycenae (c. 1250 BCE)",
        note: "Main entrance to the citadel of Mycenae. Two sculpted lionesses flank a Minoan-style column above a 20-ton stone lintel, marking the seat of one of Late Bronze Age Greece's strongest palaces.",
        author: "Andy Hay",
        license: "CC BY 2.0",
        source_url: "https://commons.wikimedia.org/wiki/File:Path_upto_the_Lion_Gate,_Mycenae_(28693130016).jpg"
      },
      {
        src: "/img/civ/mycenaean_boar_helmet.jpg",
        title: "Boar's-Tusk Warrior Helmet",
        note: "Built from dozens of split wild boar tusks sewn onto a leather cap, requiring 30 to 40 hunted boars per helmet. Homer accurately described this centuries-old armor in Book 10 of the Iliad.",
        author: "Jebulon",
        license: "CC0",
        source_url: "https://commons.wikimedia.org/wiki/File:Boars%27s_tusk_helmet_NAMA6568_Athens_Greece1.jpg"
      },
      {
        src: "/img/civ/mycenaean_mask_agamemnon.jpg",
        title: "The 'Mask of Agamemnon'",
        note: "Excavated by Heinrich Schliemann in 1876 from a royal shaft grave at Mycenae. Real 16th-century BCE gold craftsmanship, though centuries older than the legendary Trojan War.",
        author: "Gleb Simonov",
        license: "Public domain",
        source_url: "https://commons.wikimedia.org/wiki/File:Athens_%E2%80%94_Mask_of_Agamemnon.jpg"
      },
      {
        src: "/img/civ/mycenaean_pylos_tablet.jpg",
        title: "Pylos Linear B Clay Tablet",
        note: "An everyday palace inventory accidentally kiln-fired when Pylos burned around 1200 BCE. Pylos tablets like PY Ta 641 (listing three-legged tripods, ti-ri-po-de) sealed Ventris's decipherment beyond doubt.",
        author: "Sharon Mollerus",
        license: "CC BY 2.0",
        source_url: "https://commons.wikimedia.org/wiki/File:NAMA_Linear_B_tablet_of_Pylos.jpg"
      },
      {
        src: "/img/civ/mycenaean_warrior_vase.jpg",
        title: "The Warrior Vase",
        note: "Late Mycenaean ceramic krater painted with a line of bearded soldiers carrying spears and shields as a woman waves behind them, dating to the turbulent final decades before the palaces fell.",
        author: "Sharon Mollerus",
        license: "CC BY 2.0",
        source_url: "https://commons.wikimedia.org/wiki/File:Large_Krater_with_Armored_Men_Departing_for_Battle,_Mycenae_acropolis,_12th_century_BC_(3402016857).jpg"
      },
      {
        src: "/img/civ/mycenaean_lady_fresco.jpg",
        title: "The Mycenaean Lady (La Dame de Mycenes)",
        note: "Original 13th-century BCE wall painting from the Cult Center at Mycenae showing a poised woman (possibly a goddess or high priestess) holding a beaded necklace.",
        author: "Unknown (NAMA Athens)",
        license: "Public domain",
        source_url: "https://commons.wikimedia.org/wiki/File:La_Dame_de_Myc%C3%A8nes,_fresco.jpg"
      }
    ],
    script_specs: {
      sign_count: "~87 syllable signs (mostly consonant + vowel pairs like pa, te, ko) plus >100 picture signs for people, livestock, weapons, chariots, and grain",
      writing_direction: "Left to right across ruled horizontal lines on palm-leaf and page-shaped clay tablets",
      corpus_size: "5,832+ clay tablets and inscribed jars (largest archives at Knossos, Pylos, Thebes, Mycenae, and Tiryns)",
      sample_signs: [
        { glyph: "\u{10035}", reading: "ti", note: "Opens ti-ri-po ('tripod') on Pylos tablet PY Ta 641, the famous proof of Greek" },
        { glyph: "\u{1002D}", reading: "po", note: "Third syllable of ti-ri-po ('tripod') and po-se-da-o ('Poseidon')" },
        { glyph: "\u{10000}", reading: "a", note: "Double-axe vowel sign borrowed directly from Minoan Linear A" },
        { glyph: "\u{10080}", reading: "VIR (Man)", note: "Stick-figure picture sign counting rowers, bronzesmiths, and palace workers" }
      ]
    },
    what_we_know: [
      "The language is Mycenaean Greek: the oldest written Greek ever found, recorded roughly 500 years before the Greek alphabet and Homer's poems.",
      "How the palaces worked: tablets name the king (wa-na-ka, later Greek anax), military leader (ra-wa-ke-ta), bronze smiths, textile workers, and taxes owed village by village.",
      "Early Greek gods: tablets record offerings of oil, honey, and livestock to Zeus (di-we), Hera (e-ra), Poseidon (po-se-da-o), Athena (a-ta-na), and Dionysus (di-wo-nu-so).",
      "How the script fell short for Greek: because Linear B was adapted from Minoan Linear A, it struggled with Greek consonant clusters and could not tell L from R, or P from B and PH."
    ],
    whats_unknown: [
      "Literature, laws, and letters: no Mycenaean poems, treaties, or histories survive. If scribes wrote those on papyrus or parchment, they rotted away millennia ago; only fire-baked clay receipts survived.",
      "Exact pronunciation of ~15 rare signs: a handful of uncommon Linear B syllables appear too rarely to pin down with total certainty.",
      "Pre-Greek Cretan words inside Knossos tablets: many local Cretan personal names, herbs, and place names recorded by Knossos scribes remain non-Greek holdovers from Minoan.",
      "Why the palaces burned around 1200 BCE: tablets from Pylos mention 'watchers guarding the coast', hinting at sudden danger, but the clay never tells us who struck or what caused the broader Bronze Age Collapse."
    ],
    history: [
      { year: "1876", title: "Schliemann uncovers Mycenae's royal gold", detail: "Heinrich Schliemann excavates Grave Circle A at Mycenae, revealing a wealthy Bronze Age Greece older than Homer." },
      { year: "1939", title: "Carl Blegen discovers the Pylos archive", detail: "Excavations at the Palace of Nestor uncover over 1,000 fire-baked Linear B tablets on the Greek mainland, giving codebreakers enough text to solve the script." },
      { year: "1943 to 1950", title: "Alice Kober maps the hidden grammar", detail: "Without guessing sounds, Kober discovers inflectional word triplets and builds the first vowel-consonant grid on hand-cut index cards." },
      { year: "1952", title: "Michael Ventris & John Chadwick crack Linear B", detail: "Ventris solves the grid at age 30 and discovers the script is Greek; Blegen's tripod tablet PY Ta 641 confirms the reading in 1953." },
      { year: "2026", title: "GLYPHEION's blind zero-leakage control", detail: "Linear B serves as our strict truth test: every algorithm must crack scrambled Linear B blind before we trust it on Linear A." }
    ],
    findings: [
      {
        title: "Blind 5-Vowel Grid Recovery (Zero Greek Labels)",
        verdict: "CONFIRMED",
        metric: "71.4% accuracy (50/70 signs, z = +13.44 sigma)",
        what_it_means: "After erasing every Greek letter and scrambling the signs into random IDs, GLYPHEION still rebuilt over 70% of Ventris's vowel chart from scratch.",
        detail: "Automated Kober-triplet detection recovered 190 inflectional triplets and passed both static code-leakage audits and random UUID scrambling (p = 0.000999).",
        href: "/discoveries/blind-linear-b"
      },
      {
        title: "Blind Cognate Matching Against Ancient Greek",
        verdict: "CONFIRMED",
        metric: "91.8% cognate recovery (844/919, z = +58.52 sigma)",
        what_it_means: "When our language-matching engine is given the right language (Greek), it nails over 9 out of 10 known words completely blind, proving it works when a real match exists.",
        detail: "Our Phase 9 minimum-cost flow solver passed the >=60% pre-registered gate on MIT CSAIL's NeuroDecipher benchmark (p = 0.000999 vs. 1,000 shuffles).",
        href: "/discoveries/blind-linear-b"
      },
      {
        title: "MIT CSAIL NeuroDecipher Vowel Benchmark",
        verdict: "CONFIRMED",
        metric: "67.7% vowel accuracy (z = +11.14 sigma)",
        what_it_means: "Our blind grammar solver holds up even on a much smaller independent academic test set of 919 Greek word pairs.",
        detail: "Reproduces vowel-sharing structure on MIT's published Linear B-Greek dataset without neural training or phonetic hints (p = 0.000999).",
        href: "/discoveries/blind-linear-b"
      },
      {
        title: "Knossos Shared Cretan Town & Name Bridge",
        verdict: "CONFIRMED",
        metric: "13 exact shared names (z = +8.72 sigma)",
        what_it_means: "Mycenaean scribes at Knossos kept writing the exact same local Cretan towns (like Phaistos) and family names that Minoan clerks had written generations earlier.",
        detail: "Cross-checking 1,721 Linear A tablets against 5,832 Linear B tablets confirms strong Cretan-only continuity (PA-I-TO: 47 Knossos tablets, 0 on the mainland).",
        href: "/discoveries/palace-economy"
      },
      {
        title: "Downsampling Curve: Why Linear B Was Solvable",
        verdict: "CONFIRMED",
        metric: "R^2 = 0.976 (+22.5% accuracy per 10x text)",
        what_it_means: "Ventris succeeded partly because fire preserved tens of thousands of Linear B words; shrink Linear B down to Linear A's tiny size and even Greek becomes uncrackable blind.",
        detail: "Subsampling Linear B from 57,000 down to 5,948 tokens causes Kober triplets to vanish to 0.0, directly measuring why Linear A hits an information wall.",
        href: "/discoveries/rosetta-limit"
      }
    ],
    explore_links: [
      { label: "Read the Blind Linear B Proof ->", href: "/discoveries/blind-linear-b", primary: true },
      { label: "See the Rosetta Math Limit ->", href: "/discoveries/rosetta-limit", primary: false },
      { label: "Compare with Minoan Crete ->", href: "/civ?id=minoan", primary: false },
      { label: "Open 3D Symbol Galaxy ->", href: "/galaxy", primary: false }
    ]
  }
];
