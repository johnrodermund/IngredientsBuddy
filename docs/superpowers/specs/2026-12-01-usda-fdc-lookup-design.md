# USDA FoodData Central as a second product source

Date: 2026-12-01. Size: small change (short design). First of three pieces of work:
(1) this, (2) the photo flow for unknown products, (3) the review queue for submissions.

## Intent

Fewer scans end at "we couldn't find this product". Open Food Facts (OFF) is our only
product source today; its US coverage is incomplete. USDA FoodData Central's Branded Foods
data (~450k US products with UPC, ingredients and nutrition, public domain / CC0) fills many
of those gaps at no licence cost. It is also the name search the photo flow (piece 2) will
use to identify a product from its label.

## Goals / non-goals / anti-goals

- Goal: a barcode OFF doesn't have, or has without an ingredient list, gets scored from USDA
  data when USDA has it.
- Goal: a name/brand search function (USDA) that piece 2 can call.
- Non-goal: bulk import of the USDA dataset (possible later if traffic outgrows the API).
- Non-goal: sending anything back to OFF or USDA.
- Anti-goal: USDA data silently overriding OFF data, or a result page that doesn't say where
  its data came from.

## Approaches

- **A. Live lookup via the FDC API (chosen by the owner).** On a miss, query FDC by barcode,
  save the answer in `product` like an OFF fetch. Quick to build, no extra disk, also serves
  name search. Costs: ~1,000 requests/hour per API key, depends on FDC being up.
- B. Bulk import of the Branded Foods download, refreshed quarterly. No outside calls at scan
  time and our own name search, but ~1 GB+ more disk on the Lightsail box and a refresh job.
  Not now; nothing in A blocks moving to B later.

## Decided

- Lookup order: our database → OFF → USDA. OFF stays first (NOVA, category tree, allergen
  tags, photos). USDA is used when OFF has no product, or a product with no ingredient list.
- In the second case (OFF product without ingredients) the USDA ingredients, nutrition and
  serving size fill the gaps; OFF's other fields stay.
- Each product records its source (`off`, `usda`, or `off+usda`). Result pages and the about
  page credit USDA FoodData Central when its data was used.
- USDA products are scored by the same pipeline. NOVA is estimated (as when OFF lacks it).
- USDA's `brandedFoodCategory` is mapped to OFF category tags by a small config file so the
  category comparison works; unmapped categories show "No comparison available".
- `recheck_wanted` also tries USDA, so wanted barcodes USDA covers drop off the list.
- API key from the environment (`FDC_API_KEY`), never hardcoded. Limits in config.

## Builder's calls (marked as mine, for the owner to check)

- New module `fdc.py` next to `off.py`, returning the same `OffProduct`-shaped record (or a
  shared product-record type) so `products.py` treats both sources alike.
- USDA nutrients are converted to OFF-style `nutriments` keys (`fat_100g`, `sugars_100g`,
  `added-sugars_100g`, `sodium_100g`, …) so `per_100g`/`panel_limits` work unchanged. Branded
  foods report per 100 g/ml; `labelNutrients` (per serving) is the fallback.
- Barcode matching tries the GTIN padded to 12, 13 and 14 digits (FDC stores some with
  leading zeros). Exact `gtinUpc` match only; no fuzzy barcode matches.
- When FDC is down or rate-limited, scans behave as today (OFF result or "not found"); FDC
  failures never block a scan.
- Migration adds `product.source` (default `off` for existing rows). Open-data export gains
  the `source` field; USDA rows are fine to export (public domain).
- `RESULT_LOGIC_VERSION` is not bumped (scoring unchanged).

## Left to the builder

- The exact FDC request shape (`/foods/search` with `dataType=Branded` vs a GTIN filter),
  which name-search function signature piece 2 needs, and the first version of the category
  mapping file (start with the ~50 most common USDA branded categories).
- Before building: measure how many current `wanted_barcode` rows USDA resolves, to confirm
  the payoff.
