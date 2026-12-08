# Gold set for the ingredient source web check

The web check ("Check the web" on a product page) looks for which source material an ingredient
comes from, for example whether a product's maltodextrin is made from corn or wheat. This folder
holds about 30 of our own products with the right answer for each, so the check can be measured
before shoppers see it (spec: `docs/superpowers/specs/2026-12-07-ingredient-source-design.md`,
"Gold set and evaluation").

## The web check stays off until the eval is reviewed

Do not turn the web check on for the live site until `ib source-gold eval` has been run on a filled
gold set and the owner has read its report. Production starts with it off: `deploy/compose.prod.yml`
sets `IB_SOURCE_CHECKS_PER_DAY` to 0 unless `deploy/.env` sets it, so leave it out of `deploy/.env`
until then (see `deploy/README.md`). The app's own default (30) applies only outside that compose file.

With 0, the "Check the web" buttons are hidden and `POST /p/<code>/source-check` returns 404. Label
sources ("stated on the label") are not affected: they need no web check.

## Files

- `candidates.jsonl`: drafted by `ib source-gold draft`; every `expected` is `null`.
- `gold.jsonl`: the owner's copy of the candidates with every `expected` filled in. The eval reads
  only this file.
- Eval reports (`--out`), if you keep them.

## 1. Draft

```
ib source-gold draft            # about 30 products, written to benchmark/gold-sources/candidates.jsonl
ib source-gold draft --n 40 --out other.jsonl
```

Reads the database in `IB_DATABASE_URL` (point it at the database whose products you want) and makes
no AI calls. About a third are `"kind": "label"` products, whose label states an ingredient's source
(their `label_states` shows what it says); the rest are `"kind": "open"` products, whose label leaves
it open. Only products in our open data are drafted. It never overwrites an existing file.

## 2. Fill

Copy `candidates.jsonl` to `gold.jsonl`. For every ingredient, look up the product (the maker's site,
its FAQ or allergen statement, a retailer listing showing the label) and set `expected`:

- `["corn"]`: the source material(s) stated, spelled as in that ingredient's `source_materials`;
- `[]`: nobody states it (the right answer is "not found").

Remove products you can't settle. Before it builds a client or spends anything, the eval refuses a
file with any `expected` still `null`, a value in `expected` that is not one of that ingredient's
`source_materials` (exact spelling) or listed twice, a record missing a key, a barcode twice, or no
products at all; the error names the line.

One record (one line in the file):

```json
{"barcode": "0743659188728", "name": "Snack", "brand": "Brandx", "ingredients_text": "maltodextrin, sugar, salt",
 "kind": "open",
 "ingredients": [{"ingredient_id": 12, "ingredient": "maltodextrin", "label_name": "maltodextrin",
                  "source_materials": ["corn", "wheat", "potato", "tapioca"], "label_states": [],
                  "expected": ["corn"]}]}
```

## 3. Run the eval (spends money)

```
export ANTHROPIC_API_KEY=...
ib source-gold eval --model claude-haiku-5-5 --gold benchmark/gold-sources/gold.jsonl --out benchmark/gold-sources/report-haiku.json
ib source-gold eval --model claude-sonnet-5-5 --gold benchmark/gold-sources/gold.jsonl --out benchmark/gold-sources/report-sonnet.json
```

It runs the real web check (one check per product, over all its gold ingredients) with `--model` as
the search model, the same way the site does. It prints the worst-case cost before it starts and does
not ask before running. The `--gold` path is required. Only priced `claude-*` models are accepted.

The report counts, per distinct (ingredient, source material) the check claimed:

- **correct**: a claimed source that is in `expected`;
- **wrong source**: a claimed source not in a non-empty `expected`. This is the failure that matters
  most; each one is listed with its pages;
- **missed**: an expected source the check did not claim;
- **false found**: a claimed source on an ingredient whose `expected` is `[]`;

and the total cost and cost per check. Products whose check failed are listed with the error.

When the owner is satisfied with a model, set `IB_SOURCE_CHECK_MODEL` to it and set
`IB_SOURCE_CHECKS_PER_DAY` to a positive number (e.g. 30) in `deploy/.env`, then recreate the app
container, to turn the web check on.
