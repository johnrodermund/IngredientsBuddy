# Source map: where a product and its ingredients come from — Design

Date: 2026-12-08
Status: draft, awaiting the owner's approval
Builds on: `2026-12-07-ingredient-source-design.md` (branch `feat/ingredient-source`)

## Intent and the why

The owner wants a shopper to **see the location a product and its ingredients came from, if
possible**: a map on the product page with the places pointed out, and for every place a plain
statement of how sure we are.

The ingredient-source work answers "which crop" (corn or wheat). This answers "where". Geography was
a non-goal there; it is the whole point here.

The hard fact behind the design: for most US products nobody publishes this. So the feature is as
much about saying honestly what kind of knowledge each point is as it is about the map.

## What we measured (2026-12-08)

Open Food Facts search API, US products, fields `origins` and `manufacturing_places`:

| Sample | Either field filled | Notes |
|---|---|---|
| 100 most popular US products | 24% (origins 19%, manufacturing 12%) | most values are just "United States" |
| 200 most recently edited US products | about 5% | |

Values are free text typed by volunteers: country names in several languages ("etats-unis"), states
and cities ("Plano, Texas, USA"), lists ("Italy, Asia, India"), and junk ("Unknown", "Unspecified",
a company's mailing address in the origins field). The samples are small: Open Food Facts put most
search pages behind an account, so only these pages could be read. The dev database holds 6
products and stores neither field, so it could not be used.

Not measured: how often makers state an ingredient's origin on the web. Expect it to be rare; the
gold-set evaluation below is where it gets measured.

## Goals

- A **"Where this comes from"** section on every scored product page: a map with numbered points
  and, under it, the same points as a list. The list is the real content; the map illustrates it.
- Points from three kinds of knowledge:
  1. **Stated for this product by Open Food Facts**: its origin-of-ingredients and
     manufacturing-place fields.
  2. **Stated by the maker**, found by an on-demand, cited, owner-reviewed web check (an "origin
     check", built like the source check).
  3. **Typical growing regions** of the ingredient's source crop, from a small table we keep.
- Every point carries one of the owner's four **accuracy ratings**.
- An **explainer page** that says what the ratings mean and maps the typical growing regions of the
  ten most-seen ingredients.
- No third-party requests from the shopper's browser, no JavaScript for the map, no API keys.

## Non-goals

- Supplier names, farms, factories' street addresses, routes or distances.
- Pan, zoom or tap-a-pin interaction.
- Geocoding arbitrary text. A place is a country, a US state, or one of a few named regions.
- The **"expected"** rating being used. It stays in the legend, marked "not used yet"
  (owner's decision).
- Origin findings changing anything else: not the score, not allergens, not the knowledge base.
- Reviewing or correcting Open Food Facts' place fields in our admin. *(My call: corrections belong
  in Open Food Facts.)*
- Place data from USDA FoodData Central or from shoppers' label photos. *(My call: neither carries
  it today.)*

## Anti-goals (a failure even if it works)

- **A shopper reading a typical growing region as this product's known origin.** Generic points are
  drawn differently, listed in their own group under their own heading, and every one says "not
  about this product".
- A maker's head-office or "distributed by" address shown as where the product was made or grown.
- A web finding shown without its quote and link, or shown as verified before the owner reviewed it.
- "We found no statement" reading as "it comes from nowhere in particular" or as "it's from the US".
- The origin check going live before it has been graded on a gold set.
- Origin checks spending the scan research, allergen check or source check budgets.
- The shopper's browser contacting a map or geocoding service.

## The accuracy ratings (agreed with the owner)

| Rating | What earns it | Where it comes from in this version |
|---|---|---|
| **Confirmed source** | The label or the maker states the place for this product, and the owner has reviewed it | a **reviewed** origin-check claim (quote and link) |
| **Most likely** | The place is stated for this product, but we haven't verified it | Open Food Facts origin and manufacturing fields; **unreviewed** origin-check claims |
| **Expected** | Nobody states it; inferred from what we know about this product | not used yet |
| **Generic** | Where the crop is typically grown; says nothing about this product | the growing-regions table |

The rating is never stored. One pure function derives it from the kind of evidence and the review
status, so a point's rating cannot drift from its evidence.

## Approaches (drawing the map)

1. **A picture drawn by our server (chosen by the owner).** Bundled public-domain outlines
   (Natural Earth), drawn as SVG. No JavaScript, no tiles, no outside requests; points sit on a
   country, state or region, which is as precise as the data is. No pan or zoom.
2. **Self-hosted interactive map (Leaflet).** Pan, zoom and popups, for about 150 KB of JavaScript
   and a second code path; zooming suggests street-level precision we don't have.
3. **Interactive map with OpenStreetMap tiles.** Every shopper's browser would fetch tiles from a
   third party. Ruled out on privacy.

## How it works

### Places (`places.py`, pure)

- A bundled **gazetteer**: every country (English name, ISO code, and the aliases the samples
  showed: "usa", "u.s.a.", "etats-unis", "états-unis", "méxico", Open Food Facts tags such as
  `en:united-states`), the 50 US states plus DC (name; two-letter code only after a comma or next
  to a US name, so "IN" and "OR" are not read from ordinary words), and the named regions the
  growing-regions table uses (for example "US Midwest", "West Africa", "Southeast Asia").
- A `Place` has a key (`us`, `us-mn`, `region:us-midwest`), a display name, a kind (`country`,
  `state`, `region`) and one latitude/longitude where its point is drawn (a centroid; for the US,
  the lower 48's).
- `resolve(text) -> list[Place]`: split on commas, semicolons and " and "; match each part against
  the gazetteer after lower-casing and trimming; drop parts that are junk ("unknown",
  "unspecified", "n/a", "various"). When a part is a state and another part is its country, keep
  only the state. A part that matches nothing is returned separately as **unmatched text**.
- Unmatched text never gets a point. In the list it shows as text only when it is 60 characters or
  shorter and has no digits (so mailing addresses are dropped); otherwise it is ignored.
  *(My call.)*
- No network, no model. The gazetteer is a data file in the package with a test that every key the
  growing-regions table uses resolves.

### Open Food Facts fields

- `off.py` asks for `origins`, `origins_tags`, `manufacturing_places` and
  `manufacturing_places_tags`. `OffProduct` gains `origins: list[str]` and
  `manufacturing_places: list[str]`, each the tag list when present, else the free text split on
  commas, trimmed, capped at 10 entries of 120 characters.
- `Product` gains two text-array columns of the same names (migration, next free number after
  `feat/ingredient-source`'s). `_apply`, `_as_off_product` and `_merge` carry them; a change in
  them does **not** clear the stored result (they are not part of the score).
- Products already stored get the fields at their next refresh (`refresh_days`, 90). No backfill
  command in this version. *(My call: the map still shows generic points meanwhile.)*
- Meaning, as Open Food Facts defines the fields: `origins` is "origin of ingredients" for the
  whole product (not which ingredient); `manufacturing_places` is where it was made or packed. The
  page words them "Ingredients from" and "Made in".
- A product whose data came only from USDA or a shopper has no such fields and shows none.

### Growing regions (`content/growing_regions.yaml`)

- A hand-kept table: one entry per source crop or animal source (corn, wheat, soybeans, sugar cane,
  sugar beets, rice, oats, potatoes, cassava, palm, canola, sunflower, cocoa, coffee, milk, eggs,
  and others as needed to cover the top ingredients), each with up to **five** places (gazetteer
  keys), a one-line note, and at least one **reference** (USDA or FAO production statistics, with
  URL and year).
- The builder drafts it from those public statistics; the owner reviews the file before it ships.
  No model writes it at run time.
- Rule for picking places: the largest producers worldwide by the cited statistics, and, where the
  United States is one of them, its main producing region or states in place of the country point.
- Matching an ingredient to an entry uses the ingredient's source material through the same
  normalisation the source work uses (`sourcing.same_source`).
- **Which ingredients get generic points on a product page** *(my calls)*:
  - only an ingredient whose source crop is known: exactly one `source_materials` entry, or a
    source stated on the label, or a reviewed web source claim;
  - an ingredient with several possible crops and none stated gets no generic points (showing every
    crop's regions would stack a guess on a guess);
  - at most the first **five** such ingredients in label order, and each crop once.

### The map (`mapdraw.py`, pure, plus static files)

- Two base maps, built once by a script from Natural Earth's public-domain 1:110m countries and US
  states files and committed as static SVG: `map-world.svg` and `map-us.svg`. The script and the
  projection parameters live in the repo so the files can be rebuilt. Downloading the Natural Earth
  files is a one-time step that needs the owner's OK when the plan is executed.
- The page embeds the base map by reference (a cached static file) and draws the markers inline in
  an SVG with the same view box. `mapdraw` turns a place's latitude/longitude into x/y with the
  same projection the script used; a test pins a few known places to their positions.
- **World map** always. **US map** as well when two or more points are US states or US regions.
- Markers are numbered and the numbers match the list. Shape, not only colour, carries the rating:
  filled circle for confirmed, filled circle with a ring for most likely, hollow dashed circle for
  generic. Points that fall on the same spot are offset slightly so each number is readable.
- The SVG has `role="img"` and a text alternative naming the count of points; everything on the map
  is also in the list.

### The product page section

Placed after the allergen sections, before the comparison. Sketch:

```
Where this comes from

 [ world map with numbered points ]      [ US map when it helps ]

 Stated for this product
  1 ● Oats: Canada                         Confirmed source
        "Our oats are grown in Canada."  brandx.com  (reviewed by us, Dec 9, 2026)
  2 ◉ Made in: Minnesota, United States    Most likely
        from Open Food Facts, entered by volunteers; not verified by us
  3 ◉ Ingredients from: United States      Most likely
        from Open Food Facts, entered by volunteers; not verified by us

 Typical growing regions (not about this product)
  4 ○ Corn (maltodextrin): US Midwest      Generic
  5 ○ Cocoa (cocoa butter): West Africa    Generic
        Where these crops are usually grown. This product's may come from elsewhere.

 What the ratings mean →                   [Check where the ingredients come from]
```

- **Nothing stated** (the common case): the first group is replaced by "Neither the label data nor
  the maker says where this product or its ingredients come from." The generic group still shows.
- **Nothing at all** (no stated place, no ingredient with a known crop in the table): the section
  shows that sentence and the link to the explainer, and no map.
- **Unreviewed web claim:** rated most likely, with "unreviewed web check, not verified by us" and
  its quote and link. **Rejected:** hidden.
- **Disagreement** (Open Food Facts says one country, a maker claim says another): both are shown,
  each with its rating and its source; the origin check is flagged for the owner.
- A stated place that is only text (unmatched) is listed without a number and without a marker,
  with "not shown on the map".
- The section is computed when the page is rendered, from the product's columns, its origin claims
  and the table. It is not part of the stored result, so no result version bump and no rescore.
- Fixed wording: the four rating names exactly as the owner gave them; "not about this product";
  "from Open Food Facts, entered by volunteers; not verified by us"; "unreviewed web check, not
  verified by us"; "reviewed by us"; "not shown on the map"; "We checked the web on <date> and
  found no statement of where this comes from."

### The explainer page (`/where-it-comes-from`)

- Linked from the product section ("What the ratings mean") and the site footer.
- Contents: what the map shows; the four ratings with one example each ("expected" marked "not
  used yet"); where the data comes from and why most products say nothing; then **typical growing
  regions for the ten most-seen ingredients**, each with a small world map, its places, the note
  and the reference link.
- "Top ten" *(agreed in conversation)*: ingredients ordered by `Ingredient.times_seen`, keeping
  only researched ones with exactly one source material that has an entry in the table, so
  "natural flavors" and "carbonated water" don't take slots. Two ingredients sharing a crop both
  count, shown together under the crop. Fewer than ten qualifying: show what there is.
- Every point on this page is generic and the page says so at the top.

### The origin check (web, on demand)

Built like the source check (`source_check.py`, `source_checks.py`); reuse its client, search and
citation helpers, limits, wait page and tracing by import.

- **Starting:** one button per product, "Check where the ingredients come from". POST
  `/p/<code>/origin-check`, then 303 to `/p/<code>/origin-check/<id>`. One scope only: the whole
  product. *(My call: per-ingredient checks would multiply cost for the same search.)*
- **What it asks:** where the product is made, and where each of the first **eight** ingredients
  (label order, skipping water and salt) is grown or produced.
- **What counts:** the maker's own site, product page, FAQ or sourcing statement, and retailer
  listings showing the label ("Product of Italy"). Not forums, not other apps, not Open Food Facts.
- **Never inferred:** the prompt forbids taking a place from a head-office, "distributed by" or
  contact address, from where the brand was founded, or from what is usual for the crop.
- **Structured output:** per finding `{subject: ingredient id, or 0 for the product itself,
  kind: "grown" | "made", place: text, citations: [index...]}`. Code builds quote, link and title
  from the citations, as today. A finding is **dropped** unless the place (or a gazetteer alias of
  it) appears in a cited quote, and unless its subject is in scope.
- **Result:** each kept finding becomes an origin claim row, status `unreviewed`, with the place as
  stated and the gazetteer key when it resolves. No finding: no row; the finished check records
  that we looked.
- **Which claims count:** those of the product's latest finished check. Older ones stay as history.
- **Re-checks** *(my call, the source check's rule)*: while the latest finished check has any claim
  that is not rejected, no new check can be started for that product and the button is not shown,
  so a reviewed claim is never replaced or downgraded by a later run. Only the owner rejecting it
  removes it. When the latest check found nothing, or all its claims were rejected, a new check can
  be started once the 30-day reuse window ends.
- **Reuse and limits:** a finished check from the last 30 days is reused; a running one is joined.
  Its own settings: `origin_check_model`, `origin_check_max_searches` (5),
  `origin_checks_per_client_per_day` (3), `origin_checks_per_day` (**default 0: off**),
  `origin_check_daily_usd` (2.00), `origin_check_reuse_days` (30). With the daily count at 0 the
  button is not shown and the routes answer 404, as the source check does.
- **Model:** `claude-haiku-5-5` through its own setting, the same as the allergen and source
  checks. *(My call, following the project's existing checks; the owner can name another.)*
- **Flagged for review** *(my call)* when a "made" claim's country is not among the countries of
  the product's `manufacturing_places`, or when a "grown" claim's country differs from `origins`
  and `origins` names exactly one country. Empty or unresolved Open Food Facts fields never flag.
- **Not live until graded.** See the gold set below.

### Owner review

Admin, **Origin checks** (`/admin/origin-checks`, in the admin nav): newest first, flagged on top;
product, subject, kind, place, quote, link, cost. Approve or reject per claim, "approve all in this
check". Same CSRF and Basic-auth pattern as the source checks page. *(My call: its own page rather
than a second list on the source checks page; the tables and actions are separate.)*

### Data

`product`: `origins text[]`, `manufacturing_places text[]`.

`product_origin_claim`, one row per web claim:

| Column | Notes |
|---|---|
| id | |
| barcode | the product (indexed, cascade) |
| ingredient_id | null when the claim is about the product itself |
| label_name | the ingredient's name on this label; null for the product |
| kind | `grown` or `made` |
| place_text | the place as stated, at most 80 characters |
| place_key | gazetteer key, or null when it did not resolve |
| quote, url, title | from the citation |
| status | `unreviewed`, `reviewed`, `rejected` |
| check_id | → `origin_check.id` |
| created_at, reviewed_at, review_note | |

`origin_check`, one row per run, shaped like `source_check` without `scope` and `covered`: id,
barcode, status (`running`, `done`, `failed`), created_at, finished_at, client_hash, model, flagged,
searches, cost_usd, error. One running check per product (partial unique index). Stale running rows
fail on app start, as today.

Open Food Facts places are not copied into the claims table; they are read from the product row.
*(My call: they are rewritten at every fetch and need no review.)*

### Open data

- New file `product-origins.jsonl`: **reviewed** origin claims only (barcode, ingredient or null,
  kind, place, place key, URL).
- New file `growing-regions.json`: the table with its references.
- The products file gains `origins` and `manufacturing_places` as received from Open Food Facts
  (already under the ODbL like the rest of that file).
- Unreviewed and rejected claims are never exported.

### Gold set and evaluation

- `benchmark/gold-origins/`: about 30 products: some whose maker states where the product is made,
  some whose maker states an ingredient's origin, and some where nobody states anything (the right
  answer is "not found").
- Drafting works as it does for the source gold set *(my call)*: a CLI command lists candidate
  products from the configured database (name, brand, barcode, the ingredients a check would ask
  about) with the answers left blank, and the owner fills in each answer with its link. The builder
  does not research answers.
- A grading module and CLI command modelled on `source_gold.py`, with the same worst-case cost
  bound printed before a run.
- Before the origin check is switched on, report: correct places found, **wrong places claimed**
  (the failure that matters most), "found" on a nobody-states-it product, and cost per check.
- The map, the Open Food Facts points, the generic points and the explainer page do **not** wait
  for this; they use no model.

## Decided with the owner

- The purpose: see where a product and its ingredients came from, if possible.
- The four ratings and what earns each (table above).
- Generic points appear on product pages, as a visibly separate group.
- "Expected" is held back; it stays in the legend.
- The map is a picture drawn by our server (approach 1).

## My calls (not yet confirmed by the owner)

- Built-in gazetteer; unmatched text listed without a point, long or numeric text dropped.
- Explainer page in the first version; "top ten" as defined above.
- Origin check: separate button, whole product only, first eight ingredients, own limits and
  budget, default off, Haiku.
- Generic points only for ingredients with a known crop; five ingredients at most.
- A separate admin page; separate tables.
- No re-check while a product has claims that are not rejected; the flagging rule; the gold set is
  drafted by a command and answered by the owner.
- No backfill of existing products; no review of Open Food Facts fields.
- What the open data export gains.

## Left to the builder

- Projections, base map styling, marker sizes and the offset rule for overlapping points.
- Gazetteer file format and the full alias list; which named regions exist.
- Prompt wording and schema field names for the origin check.
- Page styling, admin layout, test structure, migration numbering after rebasing onto
  `feat/ingredient-source`.
