# Gold set for the origin web check

The origin web check ("Check where the ingredients come from" on a product page) looks for where a
product is made and where its ingredients are grown, as its maker or a retailer listing states it.
This folder holds our own products with the right answer for each, so the check can be measured
before shoppers see it (spec: `docs/superpowers/specs/2026-12-08-source-map-design.md`, "Gold set
and evaluation"). Aim for about 30 answered products: some whose maker states where the product is
made, some whose maker states where an ingredient comes from, and some where nobody states anything
(the right answer is "not found").

## The origin check stays off until an eval is reviewed

`IB_ORIGIN_CHECKS_PER_DAY` defaults to 0, which means off: no button on product pages and
`POST /p/<code>/origin-check` returns 404. Leave it at 0 (do not set it in `deploy/.env`) until
`ib eval-origin-gold` has been run on about 30 answered records and the owner has read the report.
The number that matters most is **wrong places claimed**: a place the check shows that the maker
does not state. Read every one it lists.

Open Food Facts places ("Ingredients from", "Made in") and the typical growing regions are not
affected: they need no web check.

## Files

- `candidates.jsonl`: drafted by `ib draft-origin-gold`; every `expected` is `null`.
- `gold.jsonl`: the owner's copy of the candidates with answers filled in. The eval reads only the
  file you give it.
- Eval reports (`--out`), if you keep them.

## 1. Draft

```
ib draft-origin-gold                                # up to 60 products, to benchmark/gold-origins/candidates.jsonl
ib draft-origin-gold --limit 80 --out other.jsonl
```

Reads the database in `IB_DATABASE_URL` (point it at the database whose products you want) and makes
no AI calls. Only products in our open data are drafted, most recently scanned first. Each one lists
the subjects the check asks about: the product itself first (`"ingredient_id": 0`), then the first
eight researched ingredients in label order, skipping water and salt. It drafts more than 30 so you
can pick the ones you can settle. It never overwrites an existing file.

## 2. Fill

Copy `candidates.jsonl` to `gold.jsonl`. For each product you want in the set, look it up (the
maker's site, its FAQ or sourcing page, a retailer listing showing the label) and set `expected` on
**every** subject:

- a list of the places stated, each `{"kind": ..., "place_key": ...}`:
  - `"kind": "made"`: where the product is made. Only the product (subject 0) takes it.
  - `"kind": "grown"`: where an ingredient is grown or produced.
  - `place_key`: a key from `src/ingredientsbuddy/content/places.yaml`: a country's two-letter code
    (`"it"`, `"co"`), or a US state (`"us-mn"`). Use the place exactly as the maker states it: a
    state when the maker names the state, the country when it names only the country. List several
    places when the maker names several, even in one country (`"us-mn"` and `"us-wi"`). A region
    with no single country (`"region:europe"`) is refused.
  - add `"url"` with the page that states it, so the answer can be checked later (the eval ignores it);
- `[]`: nobody states it (the right answer is "not found");
- leave `null` while you have not answered. A record with any `null` subject is skipped by the eval,
  so you can answer a few at a time; delete the products you can't settle.

A claim is **correct** only when its place key is exactly one of your keys for that subject and kind.
A claim in the same country under another key (Texas when you answered Minnesota, Minnesota when you
answered `"us"`, or "USA" when you answered Minnesota) is never correct; it is counted apart, as
**same country, different place**. A claim the check could not tie to a gazetteer place (no
`place_key`) is never correct.

Before it builds a client or spends anything, the eval refuses a file with malformed JSON, a record
missing any of `barcode`, `name`, `brand`, `ingredients_text` or `subjects` (`name`, `brand` and
`ingredients_text` may be `null`, but must be there), a barcode twice, the product not first, a
subject listed twice, a `kind` other than `made`/`grown`, `grown` on the product, an unknown
`place_key`, the same `place_key` twice for one subject and kind, or no answered records at all; the
error names the line.

One record (one line in the file; shown wrapped):

```json
{"barcode": "0743659188728", "name": "Snack", "brand": "Brandx", "ingredients_text": "oats, sugar, cocoa, salt",
 "subjects": [
  {"ingredient_id": 0, "label_name": "", "expected": [{"kind": "made", "place_key": "it", "url": "https://brandx.example/about"}]},
  {"ingredient_id": 12, "label_name": "oats", "expected": [{"kind": "grown", "place_key": "ca"}]},
  {"ingredient_id": 13, "label_name": "sugar", "expected": []},
  {"ingredient_id": 14, "label_name": "cocoa", "expected": [{"kind": "grown", "place_key": "co"}]}]}
```

## 3. Run the eval (spends money)

```
ib eval-origin-gold benchmark/gold-origins/gold.jsonl                  # prints the worst case, runs nothing
export ANTHROPIC_API_KEY=...
ib eval-origin-gold benchmark/gold-origins/gold.jsonl --yes --out benchmark/gold-origins/report-haiku.json
ib eval-origin-gold benchmark/gold-origins/gold.jsonl --yes --model claude-sonnet-5-5 --out benchmark/gold-origins/report-sonnet.json
```

It runs the real origin check (one per answered product) the same way the site does, with
`IB_ORIGIN_CHECK_MODEL` (default `claude-haiku-5-5`) or `--model` as the search model. It prints how
many records are answered and skipped and the worst-case cost, and runs only with `--yes`. Only priced
`claude-*` models are accepted.

The report counts, per distinct (subject, kind, place key) the check claimed (pages naming the same
place count once; Minnesota and Texas count as two):

- **wrong places claimed**: a claim for a subject whose `expected` is not `[]`, in none of the
  answered countries for that kind (or with no place key). This is the failure that matters most;
- **same country, different place**: a claim whose key is not one of your keys but whose country is
  (another state, a state of your country, or the country of your state). It is printed on the line
  right after the wrong places: it is not correct, and the map would show a place you did not
  answer, so read these too;
- **found where nobody states it**: a claim for a subject whose `expected` is `[]`;
- **correct**: a claim whose place key and kind are one of your answers for that subject;
- **missed**: one of your answers no claim has exactly;

and the total cost and cost per check. Every claim is listed under its count with its quote's page,
the correct ones too, so you can read what stands behind each one; every missed answer is listed.
Products whose check failed are listed with the error.

Expect **missed** to be high. The check trades recall for precision on purpose: it keeps a place
only when the quoted text states it right after an origin cue ("made in", "product of", "grown
in", ...), with no negation before it and no address line in the quote. Statements such as "Made by
hand in Italy" or "Our coffee comes from Colombia" yield no claim. Missed answers mean the page says
less than the maker does; wrong places mean the page says something false.

When the owner is satisfied with a model, set `IB_ORIGIN_CHECK_MODEL` to it and set
`IB_ORIGIN_CHECKS_PER_DAY` to a positive number in `deploy/.env`, then recreate the app container, to
turn the origin check on.
