# USDA FoodData Central Lookup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When Open Food Facts lacks a product (or its ingredient list), look the barcode up live in USDA FoodData Central and score it from that data.

**Architecture:** A new `fdc.py` client returns the same `OffProduct` record `off.py` does, so `products.py` merges the two sources in one helper (`_lookup`) used by `get_product` and `recheck_wanted`. `product.source` records where the data came from; result pages, the footer and the open-data export credit USDA when used. FDC is optional: with no API key it is never called.

**Tech Stack:** Python 3, httpx, respx (tests), SQLAlchemy + Alembic, Postgres, FastAPI/Jinja, Typer, PyYAML.

**Spec:** `docs/superpowers/specs/2026-12-01-usda-fdc-lookup-design.md`

## Global Constraints

- Lookup order: our database → OFF → USDA. OFF data is never overridden by USDA; USDA only fills a missing product or a missing ingredient list (with its nutrition and serving size).
- `product.source` is one of `off`, `usda`, `off+usda`; existing rows become `off`.
- FDC failures (timeout, 4xx/5xx, 429, bad JSON) never block a scan: log a warning, behave as if FDC had nothing.
- API key from the environment only. Project convention: settings field `fdc_api_key`, env var `IB_FDC_API_KEY` (the spec said `FDC_API_KEY`; the `IB_` prefix is every setting's convention). Unset → FDC disabled, no requests.
- Exact barcode match only (leading zeros ignored); no fuzzy matches.
- `RESULT_LOGIC_VERSION` is not bumped.
- Copy: credit line is exactly `Product data: USDA FoodData Central (public domain)`.
- Run tests with: `uv run pytest` (the test Postgres from `compose.yml` must be up).

## Review Focus

- FDC's search is full-text: a GTIN query can return other products. Only a food whose `gtinUpc`, stripped of leading zeros, equals the scanned digits stripped of leading zeros is accepted (Task 1 test `test_fetch_ignores_non_exact_gtin`).
- Several FDC records share one GTIN (re-published labels): the one with the latest `publishedDate` wins (Task 1 test `test_fetch_picks_latest_published`).
- FDC rate limit (429), timeout or server error during a scan: the scan answers exactly as it would without FDC (Task 1 `test_fetch_failure_returns_none`, Task 3 `test_fdc_down_scan_unchanged`).
- An FDC record with blank `ingredients` must not turn a "no ingredients" product into a scored one with empty text (Task 1 `test_blank_ingredients_become_none`, Task 3 `test_usda_without_ingredients_stays_wanted`).
- Unit mismatches: FDC sodium is in mg, OFF stores grams; energy may come as kJ. Wrong units silently break the comparison and the sodium cap (Task 1 `test_nutrients_converted_to_off_keys`).

---

### Task 1: FDC client and category mapping

**Files:**
- Create: `src/ingredientsbuddy/fdc.py`
- Create: `src/ingredientsbuddy/fdc_categories.yaml`
- Modify: `src/ingredientsbuddy/config.py` (add settings)
- Modify: `src/ingredientsbuddy/off.py` (add `source` field to `OffProduct`)
- Create: `tests/fixtures/fdc_search_bread.json`
- Test: `tests/test_fdc.py`

**Interfaces:**
- Produces:
  - `Settings.fdc_api_key: str | None = None`, `Settings.fdc_timeout_s: float = 5.0`
  - `OffProduct.source: str = "off"` (last field, defaulted so existing callers are unchanged)
  - `class FdcClient(settings: Settings, http: httpx.Client | None = None)`
    - `fetch(self, barcode: str) -> OffProduct | None` — exact GTIN match, `source="usda"`; None when not found or on any failure.
    - `search(self, query: str, limit: int = 5) -> list[OffProduct]` — name/brand search for piece 2; `[]` on failure.
  - `make_fdc_client(settings: Settings, http: httpx.Client | None = None) -> FdcClient | None` — None when `fdc_api_key` is unset.
  - `FDC_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"`

Request: `GET FDC_SEARCH_URL` with params `api_key`, `query=<digits>`, `dataType=Branded`, `pageSize=25` (fetch) or `pageSize=limit` (search). Record fields used: `gtinUpc`, `description`, `brandName` (else `brandOwner`), `ingredients`, `servingSize`, `servingSizeUnit`, `brandedFoodCategory`, `publishedDate`, `foodNutrients[] {nutrientNumber, unitName, value}` (Branded values are per 100 g/ml).

Mapped `OffProduct`: `barcode` = the scanned barcode passed in; `name` = `description` title-cased only if it is all upper case; `categories` from the YAML; `serving_quantity` = `servingSize` when `servingSizeUnit` is `g`/`GRM`/`ml`/`MLT` (case-insensitive), else None; `nova_group=None`, `product_type="food"`, `allergens=[]`, `traces=[]`, `image_url=None`.

Nutrient map (FDC `nutrientNumber` → OFF key, factor to OFF unit):

| nutrientNumber | OFF key | conversion |
|---|---|---|
| 208 | `energy-kcal_100g` | KCAL as is; if unit is kJ, ÷ 4.184 |
| 204 | `fat_100g` | g |
| 606 | `saturated-fat_100g` | g |
| 605 | `trans-fat_100g` | g |
| 205 | `carbohydrates_100g` | g |
| 269 | `sugars_100g` | g |
| 539 | `added-sugars_100g` | g |
| 291 | `fiber_100g` | g |
| 203 | `proteins_100g` | g |
| 307 | `sodium_100g` | MG ÷ 1000 → g |

Unit handling is by `unitName` (G, MG ÷1000, UG ÷1e6, KCAL, kJ ÷4.184); unknown units are skipped.

`fdc_categories.yaml`: `brandedFoodCategory` string → list of OFF tags, broad to specific (the same order as `off_categories`, so `pick_category`'s reversed walk works), e.g.

```yaml
"Breads & Buns": ["en:cereals-and-potatoes", "en:breads"]
"Soda": ["en:beverages", "en:carbonated-drinks", "en:sodas"]
```

Fill in the ~50 most common US branded categories; every tag used must exist in `data/category_averages.csv`. Unmapped → `[]`.

- [ ] **Step 1: Write the fixture and failing tests**

`tests/fixtures/fdc_search_bread.json`: an FDC search response with three foods: (a) `gtinUpc "012345678905"`, `publishedDate "2024-03-01"`, `brandedFoodCategory "Breads & Buns"`, ingredients `"WHOLE WHEAT FLOUR, WATER, YEAST, SALT"`, servingSize 28 `g`, nutrients 307 = 400 MG, 204 = 3.5 G, 208 = 250 KCAL, 539 = 4 G; (b) same GTIN, `publishedDate "2022-01-01"`, ingredients `"OLD RECIPE"`; (c) `gtinUpc "112345678905"`, a different product.

```python
# tests/test_fdc.py — uses respx like tests/test_products.py
def test_fetch_ignores_non_exact_gtin(fdc_mock, client):
    # the mock returns all three foods for any query (FDC search is full-text);
    # none has this GTIN, so nothing is accepted
    assert client.fetch("0012345678900") is None

def test_fetch_matches_with_leading_zeros(fdc_mock, client):
    p = client.fetch("0012345678905")
    assert p is not None and p.barcode == "0012345678905" and p.source == "usda"

def test_fetch_picks_latest_published(fdc_mock, client):
    assert client.fetch("012345678905").ingredients_text.startswith("WHOLE WHEAT FLOUR")

def test_nutrients_converted_to_off_keys(fdc_mock, client):
    n = client.fetch("012345678905").nutriments
    assert n["sodium_100g"] == pytest.approx(0.4)
    assert n["fat_100g"] == 3.5 and n["energy-kcal_100g"] == 250 and n["added-sugars_100g"] == 4

def test_kj_energy_converted(...):  # 208 with unitName "kJ", value 1046 → ≈ 250 kcal

def test_category_mapped_and_serving(fdc_mock, client):
    p = client.fetch("012345678905")
    assert p.categories == ["en:cereals-and-potatoes", "en:breads"] and p.serving_quantity == 28
    assert p.nova_group is None and p.product_type == "food" and p.image_url is None

def test_blank_ingredients_become_none(...):  # ingredients "  " → ingredients_text is None

@pytest.mark.parametrize("response", [429, 500, "timeout", "not json"])
def test_fetch_failure_returns_none(response, ...):  # fetch → None, search → []

def test_no_api_key_means_no_client(settings_without_key):
    assert make_fdc_client(settings_without_key) is None

def test_search_returns_products(fdc_mock, client):
    assert [p.source for p in client.search("whole wheat bread")] == ["usda"] * 3

def test_category_tags_exist_in_averages():
    # every tag in fdc_categories.yaml appears in data/category_averages.csv column category_tag
```

Fixture `client` builds `FdcClient` from settings with `fdc_api_key="test-key"` (`settings.model_copy(update=...)`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fdc.py -v`
Expected: FAIL (`ModuleNotFoundError: ingredientsbuddy.fdc`)

- [ ] **Step 3: Add the settings and `OffProduct.source`, then implement `fdc.py` and the YAML as specified above**

Load the YAML once at import (as `scoring/nova.py` loads its markers). Catch `httpx.HTTPError`, `ValueError` and unexpected shapes inside `fetch`/`search`, log `log.warning("USDA FoodData Central unavailable: %s", exc)`, return None / `[]`. Never log the API key (it is a query param: log the exception message, not the URL).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_fdc.py -v` then `uv run pytest`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/ingredientsbuddy/fdc.py src/ingredientsbuddy/fdc_categories.yaml src/ingredientsbuddy/config.py src/ingredientsbuddy/off.py tests/test_fdc.py tests/fixtures/fdc_search_bread.json
git commit -m "feat: USDA FoodData Central client (exact GTIN lookup, name search, category map)"
```

---

### Task 2: Coverage check command (gate before wiring it in)

**Files:**
- Modify: `src/ingredientsbuddy/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `make_fdc_client`, `FdcClient.fetch` (Task 1); `WantedBarcode` model.
- Produces: `ib fdc-coverage [--limit 500]` — read-only; prints `checked N, found in USDA F (with ingredients I)`. Writes nothing. Exits 1 with `IB_FDC_API_KEY is not set` when there is no key.

- [ ] **Step 1: Write the failing tests** — `test_fdc_coverage_counts` (two wanted rows, one found by a respx-mocked FDC with ingredients → output contains `checked 2, found in USDA 1 (with ingredients 1)`, and `wanted_barcode` still has 2 rows); `test_fdc_coverage_needs_key` (exit code 1, message above).
- [ ] **Step 2: Run** `uv run pytest tests/test_cli.py -k fdc_coverage -v` — Expected: FAIL (no such command)
- [ ] **Step 3: Implement `fdc_coverage_cmd(limit: int = 500)`** — most-requested wanted rows first (`times_requested desc`); try each `normalize_barcode` candidate.
- [ ] **Step 4: Run** `uv run pytest tests/test_cli.py -v` — Expected: PASS
- [ ] **Step 5: Commit** — `git commit -m "feat: ib fdc-coverage, read-only check of wanted barcodes against USDA"`
- [ ] **Step 6: STOP — owner gate.** Ask the owner to run `ib fdc-coverage` on the server (with `IB_FDC_API_KEY` set) and report the numbers. Continue to Task 3 only on their go-ahead.

---

### Task 3: Source column and merged lookup

**Files:**
- Create: `migrations/versions/0006_product_source.py`
- Modify: `src/ingredientsbuddy/models.py` (`Product.source`)
- Modify: `src/ingredientsbuddy/products.py` (`_lookup`, `_apply`, `get_product`, `recheck_wanted`)
- Modify: `src/ingredientsbuddy/scan.py` (`ScanDeps.fdc`, `run_scan` passes it)
- Modify: `src/ingredientsbuddy/web/app.py` (`build_default_deps` builds the client)
- Modify: `src/ingredientsbuddy/cli.py` (`recheck-wanted` passes the client)
- Test: `tests/test_products.py`, `tests/test_scan.py`, `tests/test_schema.py`

**Interfaces:**
- Consumes: `FdcClient`, `make_fdc_client`, `OffProduct.source` (Task 1).
- Produces:
  - `Product.source: Mapped[str]` — Text, not null, `server_default="off"`; check constraint `source in ('off','usda','off+usda')` named `product_source`.
  - `_lookup(off: OffClient, fdc: FdcClient | None, candidates: list[str]) -> OffProduct | None` in `products.py`: OFF first (`_fetch_any`); if OFF has a product with ingredients, return it (FDC not called). Otherwise ask FDC with each candidate; if FDC has ingredients: no OFF product → the USDA record; OFF product without ingredients → the OFF record with `ingredients_text`, `nutriments`, `serving_quantity` taken from USDA, `categories` from USDA only when OFF's are empty, `source="off+usda"`. Else return OFF's record (or None). `OffUnavailable` still propagates as today.
  - `_apply` also sets `product.source = off_product.source`; a source change counts as `changed` (result cleared).
  - `get_product(session, off, code, now, fdc: FdcClient | None = None)` and `recheck_wanted(session, off, now, limit=100, fdc: FdcClient | None = None)` — both use `_lookup` (stale path uses `[cached.barcode]`).
  - `ScanDeps.fdc: FdcClient | None = None` (last field).

Migration 0006 follows `0005_needs_review.py`'s style: add column with server default `'off'`, add the check constraint; downgrade drops both.

- [ ] **Step 1: Write the failing tests**

```python
def test_off_complete_never_calls_fdc(...):          # FDC route.called is False
def test_not_in_off_found_in_usda(...):              # status "fetched", source "usda", WantedBarcode row absent
def test_off_without_ingredients_filled_from_usda(...):
    # OFF fixture with ingredients_text_en "" and categories ["en:breads"]
    # → source "off+usda", ingredients from USDA, off_categories still ["en:breads"], nova_group kept
def test_usda_without_ingredients_stays_wanted(...): # status "not_found"/"no_ingredients" as today, wanted row present
def test_fdc_down_scan_unchanged(...):               # FDC 500 → same status and rows as with fdc=None
def test_stale_usda_product_refetched_from_usda(...):# fetched_at NOW-91d, OFF 404, FDC newer ingredients → updated, result cleared
def test_recheck_wanted_resolves_via_usda(...):      # returns 1, wanted row deleted, product source "usda"
def test_run_scan_scores_usda_product(...):          # tests/test_scan.py: deps with fdc → ScanResult, nova_estimated True
def test_product_source_defaults_off(...):           # tests/test_schema.py: plain insert → source "off"; bad value → IntegrityError
```

- [ ] **Step 2: Run** `uv run pytest tests/test_products.py tests/test_scan.py tests/test_schema.py -v` — Expected: new tests FAIL
- [ ] **Step 3: Write the migration and model column; implement `_lookup` and wire `fdc` through `get_product`, `recheck_wanted`, `ScanDeps`, `run_scan`, `build_default_deps` (`make_fdc_client(settings, off_http)` reusing the same httpx client) and the `recheck-wanted` command**
- [ ] **Step 4: Run** `uv run alembic upgrade head` against the test DB, then `uv run pytest` — Expected: all PASS
- [ ] **Step 5: Commit** — `git commit -m "feat: fall back to USDA FoodData Central when Open Food Facts lacks a product or its ingredients"`

---

### Task 4: Credit the source

**Files:**
- Modify: `src/ingredientsbuddy/scan.py` (`ScanResult.source`)
- Modify: `src/ingredientsbuddy/web/templates/result.html`, `base.html`, `open_data.html`, `not_scorable.html`
- Modify: `src/ingredientsbuddy/opendata.py` (export `source`; README/licence text)
- Test: `tests/test_web.py`, `tests/test_opendata.py`, `tests/test_scan.py`

**Interfaces:**
- Consumes: `Product.source` (Task 3).
- Produces: `ScanResult.source: str = "off"` (last field; `from_json` uses `d.get("source", "off")`, so stored results keep working without a version bump). `build_result` sets it from `product.source`.

Copy (exact):
- Result page, under the product data, when source contains `usda`: `Product data: USDA FoodData Central (public domain)`; when it contains `off`: the existing Open Food Facts credit stays.
- Footer (`base.html`), new line after the OFF one: `<p><a href="https://fdc.nal.usda.gov/" rel="noopener">Product data: USDA FoodData Central (public domain)</a></p>`
- `open_data.html`: after the OFF sentence, `Some product data comes from <a href="https://fdc.nal.usda.gov/" rel="noopener">USDA FoodData Central</a>, which is in the public domain.`
- `not_scorable.html` not-found heading text stays; the body becomes `Barcode {{ code }} isn't in Open Food Facts{% if usda_checked %} or USDA FoodData Central{% endif %} yet, …` (`usda_checked` = `deps.fdc is not None`).
- Export: `source` added to each product in `products.jsonl` (append to the exported fields, not to `PRODUCT_OFF_FIELDS`, whose name means OFF-copied); README lists it and the USDA credit.

- [ ] **Step 1: Write the failing tests** — `test_result_credits_usda` (a usda product's page contains the USDA credit and not the OFF image caption), `test_result_off_only_has_no_usda_credit`, `test_old_stored_result_without_source_loads` (`from_json` on a dict lacking `source` → `"off"`), `test_footer_credits_usda`, `test_export_includes_source`, `test_not_found_mentions_usda_when_enabled`.
- [ ] **Step 2: Run** `uv run pytest tests/test_web.py tests/test_opendata.py tests/test_scan.py -v` — Expected: new tests FAIL
- [ ] **Step 3: Implement the field, templates, export field and README line**
- [ ] **Step 4: Run** `uv run pytest` — Expected: all PASS
- [ ] **Step 5: Commit** — `git commit -m "feat: credit USDA FoodData Central on results, footer and open data"`

---

## Deploy note (for the owner, after merge)

Set `IB_FDC_API_KEY` in `deploy/.env` on the server (free key from api.data.gov), run `alembic upgrade head`, restart. Without the key the site behaves exactly as before.
