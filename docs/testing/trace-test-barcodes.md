# Barcodes for testing research traces (2026-12-02)

Each product is on Open Food Facts with an English ingredient list (checked on the product API on
2026-12-02). Each one has 1–3 ingredients the **local** database doesn't know, and nothing close
enough by embedding to be matched without research. A scan researches at most 3 new names
(`scan_max_new_research`), so every name below should get a `checked research` trace.

Production may already know a few of these names (from scans made there), so expect the odd
product to be fully cached. Open `/p/<barcode>` on the site, or scan it.

## Ones that exercise the allergen checks

| Barcode | Product | New ingredient(s) | What to look for |
|---|---|---|---|
| 0818094000079 | Rockstar Energy Drink | milk thistle extract | milk thistle is a plant: no milk allergen should be asked for or shown (fixed in 5e6462d; before that the page said "Contains milk") |
| 0743659188728 | Promax Protein Bar | soy nuts | was "Not scored" until the supplement fix (OFF also files protein bars under supplements). Needs soybeans. "nuts" also asks for tree nuts as "possible" (the site's bare-"nut" rule), so this may be a second false positive |
| 0786560557122 | MET-Rx Protein bar | whey protein hydrolysate | needs milk |
| 0786560582001 | MET-Rx Protein Bar | ground peanuts | needs peanuts |
| 0648912001090 | Olive Tree Vegan Mac 'N Cheese | durum semolina pasta | needs wheat **and** gluten (`wheat_brings_gluten`) |
| 0846548088434 | Nature's Garden Probiotic Keto Snack Mix | dry roasted macadamia (plus a garbled "unzelnuts") | needs tree nuts |
| 0850026196931 | 1st Phorm Collagen | hydrolyzed fish collagen peptides, cod, pangasius | **won't score**: OFF lists it only as a supplement, and supplements aren't scored |
| 0660217820527 | Vegan cheese twists | corn protein extract | needs corn |
| 0850004207413 | Beyond Burger | maize vinegar | needs corn ("maize"), and the stored name must keep "maize" |
| 0609722647243 | C Nature Roasted Seaweed Snack | laver, seasame oil (misspelled) | the misspelling won't trigger the sesame check. Does the model flag sesame anyway? |

## Ones that exercise the source-unclear checks and plain research

| Barcode | Product | New ingredient(s) |
|---|---|---|
| 0898220011780 | California Gold Nutrition collagen | stearic acid. **Won't score**: OFF lists it only as a supplement |
| 0818480012327 | Gummies | beef gelatine |
| 0842232020018 | Nuts for Cheese Vegan Cheese | koji spores |
| 0602573189047 | Hot sauce | mustard bran |
| 0860008350817 | Sunday Supper Vegan Lasagna | chickpea protein |
| 0852629004583 | Beyond Burger plant-based patties | red lentil protein |
| 0842234007031 | Gardein Ultimate Plant-Based Burger | textured pea protein |
| 0810057290312 | Beyond Burger plant-based burgers | beet extract |
| 0888849000708 | Protein bar | lo han guo |
| 0859466005230 | Energy Drink | brewed organic guayusa |
| 0853152006075 | Protein bar | yerba mate extract |
| 0810113510569 | Gorilla Mind Electrolyte Drink | magnesium bisglycinate chelate |
| 0853004004624 | Energy drink | coconut water concentrate (coconut is not a tree nut) |
| 0842595106596 | C4 Energy Drink | betaine anhydrous, l-citrulline, n-acetyl-l-tyrosine (3 new: the most a scan researches) |

## In LangSmith

- Filter runs by name `checked research`. With the default `IB_RESEARCH_CHECKS=shadow` you'll see
  `failed_checks`, but `attempts` is always 1.
- After setting `retry`, filter `answers_differ = true` to see the pairs to grade.
- A rescan of the same barcode is answered from the database: the research happens only once.

## No barcode

Open `/add/no-barcode` (or "No barcode? Scan the ingredients" on the home page), photograph any
ingredient list and give the product a name. The product is saved as `nb-` plus 12 hex characters
(made from its cleaned ingredient names) and its traces share a thread named after that id. Add the
same label again to see "Is it one of these?"; "No, it's a different product" saves it as `…-2`.
