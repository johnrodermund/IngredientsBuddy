# Which source does this product use? (per-product ingredient sources) — Design

Date: 2026-12-07
Status: approved 2026-12-08

## Intent and the why

Our knowledge base knows what an ingredient *can* be made from (maltodextrin → corn, wheat,
potato, tapioca). It does not know what one product's maker *actually* uses. A hiring manager who
saw the site asked how we'd add "where is this ingredient sourced for this product". The owner
chose the meaning: **source material** (corn or wheat), not geography and not supplier.

A shopper taps an ingredient with more than one possible source and learns which source this
product uses, with the evidence, or learns plainly that nobody says. The owner's stance: start with
what is publicly knowable, cite every claim, make "unknown" a valid answer, and test it against a
gold set of products with known sources.

## Goals

- For each ingredient on a product that has more than one possible source material, show a
  **source line**: the stated source and where it was stated, or "the label doesn't say".
- **Label layer (free, no AI):** when the label states the source ("maltodextrin (corn)",
  "lecithin (soy)"), record it and show it at once.
- **Label-stated sources narrow the allergen section** (owner's decision): "maltodextrin (corn)"
  removes the wheat "may contain" that came only from maltodextrin's other possible sources.
- **Web layer (on demand):** a shopper can ask us to check the web for one ingredient's source, or
  for all ingredients the label leaves open. Findings are saved with a quoted line and a link,
  shown as unreviewed until the owner approves them.
- Every claim is stored as its own row so it can be queried, exported and graded.
- A **gold set** of products with known sources, used to grade both layers before the web check
  goes live.

## Non-goals

- Geography (country or region of origin) and supplier names.
- Web findings changing anything: not the allergen section, not the score, not the knowledge base,
  even after the owner approves them (owner's decision).
- Ingredients with an undisclosed source and no listed source materials ("natural flavors",
  "spices"). No source line and no web check for them in this version. *(My call: makers almost
  never publish this, so checks would cost money to return "not found".)*
- Contacting makers, paid product databases, accounts, notifications.

## Anti-goals (a failure even if it works)

- **A narrowed flag that hides a real allergen.** Narrowing happens only from the label, only for
  the ingredient that states the source, and only removes flags that came from that ingredient's
  unstated source materials. Any doubt: keep the flag.
- A web finding presented as our verified answer, or without a source.
- "Not found" reading as "this ingredient has no such source". It means "we found no statement".
- Sourcing checks using the scan research budget or the allergen check budget.
- Web page text acting as instructions to the agent, or shown unescaped.

## Approaches (storage)

1. **No storage for label sources, JSON blob for web checks.** Smallest, but not queryable, awkward
   to export, and grading a gold set means digging through JSON.
2. **One claims table plus a small run table (chosen by the owner).** One row per claim; the run
   table only tracks the web check's run. Queryable, exportable, each row gradable, and the
   "label narrows, web never does" rule is one filter on one column.
3. **Columns on the product.** One answer per ingredient only; breaks on "corn and/or wheat" and on
   disagreeing sources; nowhere for quote, link or review status.

Today's per-product link is `product_ingredient` (barcode, ingredient_id), rewritten in
`build_result` and used by `rescore_products_with`. It has no room for evidence, so claims get
their own table; the label-row rewrite sits next to the `product_ingredient` rewrite.
(`product.ingredient_names`, migration 0011, is only a text array for matching no-barcode
products.)

## How it works

### Which ingredients get a source line

An ingredient on a product is **eligible** when its knowledge-base record has
`source_unclear = true` **and** lists two or more `source_materials` (maltodextrin, modified food
starch, dextrose, lecithin, vegetable oil, gelatin, sugar, vinegar). Everything else gets no line
and is never narrowed: salt, water, single-source ingredients, undisclosed-source ingredients, and
records where `source_unclear` is false. *(My call, for safety: when `source_unclear` is false the
listed sources may be constituents (soy sauce: soybeans, wheat) and today's code flags every one
as "contains"; narrowing there could hide a real allergen.)*

**Decided with the owner (2026-12-08):** fermentation ingredients (citric acid, xanthan gum,
lactic acid) are `source_unclear = false` by the research prompt, so they get no source line in
this version. Display-only lines for them are a possible later addition.

### Label layer

- The parser already keeps a parenthetical as the item's `note` ("maltodextrin (corn)" → note
  "corn"; "vegetable oil (soybean and/or canola)" → note "soybean and/or canola").
- One pure function, `stated_sources(parsed item, ingredient info) -> list[str]`, returns the
  ingredient's `source_materials` that the label states, after `normalize_source`. Both the
  allergen code and the row writer call it, so they can never disagree.
- **Strict match** *(my call)*: the item's own parenthetical must consist **only** of source words
  from that ingredient's `source_materials` and the connectors "and", "or", "and/or". Anything
  else in it means no match: "(wheat free)", "(not from corn)", "(contains wheat)", "(for
  color)", "(non-GMO corn)". This misses some true statements; that is the safe side.
- **Component headers are not source statements.** The parser merges a header into the note
  ("Corn Chips: corn, maltodextrin, salt" gives maltodextrin the note "corn chips"). Only the
  item's own parenthetical counts. If the parser can't tell the two apart cheaply, the builder
  keeps them apart in `ParsedIngredient`; a merged note that isn't purely source words never
  matches anyway.
- **Names that state their source** ("soy lecithin", "corn starch") resolve to ingredients whose
  record is `source_unclear = false`, so they are not eligible and need no line.
- **"and/or":** every named source counts; the stated set is all of them.
- **Comma lists are out of scope.** "vegetable oil (soybean, canola)" parses as a parent with
  sub-items; the leaves are resolved and shown as ingredients already, and their allergens are
  already right. No source line for the parent in this version. *(My call.)*
- **A source the knowledge base doesn't list** ("maltodextrin (rice)"): no narrowing. The row is
  still written with `matched = false` (see Data) so the admin page can list knowledge-base gaps.
  Nothing is written to the `ingredient` table and `needs_review` is not touched. Unmatched rows
  from unreviewed shopper submissions are left out of that list. *(My call.)*
- At scan and rescore time, the product's `evidence = 'label'` rows are deleted and rewritten from
  the current parse. They need no review. This applies to every product source (Open Food Facts,
  USDA, shopper's photo). *(My call: a photo-read label already decides the whole ingredient list
  on that page, so its notes get the same trust and the same "from a shopper's photo, not yet
  reviewed" banner.)*

### Allergen narrowing (rule B)

In `check_allergens`, for an item whose `stated_sources` is non-empty:

- `research_hits` is given only the stated sources as its source terms, with `unclear` false when
  exactly one source is stated and true when several are.
- The label-text scan is unchanged, and it already treats a source word in a note as a definite
  hit. So "vegetable oil (soybean and/or canola)" shows soy as **contains**, as it does today.
  Narrowing never downgrades a flag the label text raises. *(My call: the safe side.)*
- The ingredient's research `allergens_possible` entries are kept **unless** the allergen maps
  only to that ingredient's unstated source materials. (Maltodextrin's possible "wheat" exists
  because wheat is a possible source; with "(corn)" stated it is dropped. A possible allergen with
  no link to any source material stays.)
- The ingredient's research `allergens` (definite) are never dropped.
- Nothing else changes: label text, allergen statements, Open Food Facts allergen and traces data,
  and every other ingredient still add their flags. Narrowing can only remove a flag that this one
  ingredient's unstated sources contributed.
- The allergen "because" lines say why: "maltodextrin: source stated on label (corn)".
- Rescoring all products after this ships uses the existing no-AI rescore path.

### Web layer

Modelled on the allergen web check (`allergen_check.py`, spec 2026-12-03); reuse its structure,
client, search tool handling, citation-by-index rule, tracing and wait page.

- **Starting:** on a scored product page, each eligible ingredient with no label-stated source
  shows "Could be corn, wheat, potato or tapioca. The label doesn't say." and a button **Check the
  web**. One button for the section checks all open ingredients. POST
  `/p/<code>/source-check` (form: `ingredient`, empty for all), then 303 to
  `/p/<code>/source-check/<id>`.
- **Reuse:** a finished, non-failed check for the same product and scope from the last 30 days is
  reused (an "all" check answers a single-ingredient request). A running one is joined.
- **Limits** (settings): 3 per shopper per day, 30 per day site-wide, and its own daily dollar
  budget (`source_check_daily_usd`, default 2.00), all separate from allergen checks and from scan
  research.
- **The check:** a search call, then a small structuring call, as in the allergen check. Input:
  product name, brand, barcode, the ingredient(s) in scope and each one's possible source
  materials, passed as data inside tags. For each ingredient the structured output is
  `{ingredient, sources: [one of that ingredient's source_materials...], citations: [index...],
  note}`. The model may only choose from the listed source materials and may only cite by index;
  code builds quote, URL and title from the citations. A source with no valid citation is dropped.
- **What counts as a source:** the maker's own site, product page, FAQ or allergen statement, and
  retailer listings showing the label. Not forums, not other apps' computed data, not Open Food
  Facts.
- **Model:** the allergen check's models and search tool, via its own settings. *(My call.)*
- **Result:** each cited source becomes an `evidence = 'web'` claim row, status `unreviewed`. An
  ingredient with no finding gets no row; the finished check itself records that we looked.
- **Which claims count** *(my calls)*: for each ingredient, only claims from the **latest finished
  check that covered it** are shown and exported. Older claims stay in the table as history.
  - All of an ingredient's latest claims rejected: the line reads "The label doesn't say." with no
    button until the 30-day reuse window ends (a new check would likely find the same page).
  - The label later states a source: the label line is shown, that ingredient's web claims are
    hidden, and the check is flagged if they disagree.
- **Disagreement:** a check is flagged when a web claim names a source the label did not state for
  an ingredient whose label does state one. (Possible only on re-checks after a label change;
  cheap to compute.) A web source whose allergen is not on our page at all is also flagged.
  *(My call on both.)*

### Showing results

Per eligible ingredient, in the ingredient breakdown:

```
 Maltodextrin      step 4 · cosmetic
   Source: corn (stated on the label)

 Soy lecithin      step 3 · functional
   Source: soy (named on the label)

 Modified starch   step 4 · cosmetic
   Source: could be corn, wheat, potato or tapioca. The label doesn't say.
   [Check the web]

 Dextrose          step 3 · cosmetic
   Source: corn, according to brandx.com  ·  unreviewed web check, not verified by us
   "Our dextrose is derived from corn."  (checked Dec 7, 2026)

 Sugar             step 3 · cosmetic
   Source: could be cane or beet. The label doesn't say.
   We checked the web on Dec 7, 2026 and found no statement.
```

- A web line always carries **unreviewed web check, not verified by us** or **reviewed by us**.
  Rejected claims are hidden.
- A web line never changes the allergen section. Where a web source would matter for an allergen,
  the line adds: "This does not change the allergen list above."
- The check's progress page uses the shared wait panel ("usually under a minute").

### Owner review

Admin, **Source checks** (`/admin/source-checks`): newest first, flagged ones on top; product,
ingredient, claimed source, quote, link, cost. Approve or reject **per claim**, with an "approve
all in this check" button. Same CSRF and Basic-auth pattern as the other admin pages.

### Data (migration 0012)

`product_ingredient_source`, one row per claim:

| Column | Notes |
|---|---|
| id | |
| barcode | the product (indexed) |
| ingredient_id | the knowledge-base ingredient |
| label_name | the ingredient's name as parsed from this label |
| source_material | normalised |
| matched | true when it is one of the ingredient's `source_materials`; false rows (label only) never narrow and are never shown publicly |
| evidence | `label` or `web` |
| quote | label: the note or name text; web: the cited text |
| url, title | web only |
| status | web: `unreviewed`, `reviewed`, `rejected`; label: null |
| check_id | web only → `source_check.id` |
| created_at, reviewed_at, review_note | |

`source_check`, one row per web run, copied from `allergen_check` without `result_json`: id,
barcode, scope (ingredient id or null for all), status (`running`, `done`, `failed`), created_at,
finished_at, client_hash, model, flagged (bool), searches, cost_usd, error. One running check per
product and scope (partial unique index, as today). On app start, rows running for more than 5
minutes become failed.

### Open data

The export gains a product-sources file: all label claims and **reviewed** web claims (barcode,
ingredient, source material, evidence, URL). Unreviewed and rejected web claims are not exported.
*(My call.)*

### Gold set and evaluation

- No product gold set exists yet (`benchmark/gold` is the ingredient-research set). The builder
  drafts about 30 candidates from our own product data and the owner confirms the right answer for
  each: some whose label states the source, some whose maker states it on the web, and some where
  nobody states it (the right answer is "not found"). Stored under `benchmark/gold-sources/`.
  *(My call.)*
- **Label layer:** does not wait for the gold set. It ships with hand-written tests for the
  matching rule and for narrowing (a flag that must drop, flags that must stay, every "no match"
  form above). The label cases in the gold set are added as tests when it exists.
- **Web layer:** before going live, run the check on the gold set and report, per model option:
  correct sources found, wrong sources claimed, "found" on a nobody-states-it product, and cost
  per check. A wrong claimed source is the failure that matters most.

## Decided with the owner

- "Sourced" means source material.
- A source stated on the label narrows allergen flags; web findings never do.
- Storage: one claims table plus a run table.
- Fermentation ingredients are left out of this version.

## Left to the builder

- Prompt wording, schema field names, the agent's search strategy, and which model wins the gold-set
  comparison.
- How "the parenthetical looks like a source we don't list" is detected for `matched = false`
  rows, and whether the admin gap list needs a dismiss button.
- Whether the parser change to keep header and parenthetical apart needs a
  `RESULT_LOGIC_VERSION` bump.
- Page styling, the admin page layout, export file format, test structure.
