# No-Barcode Products Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Shoppers can score food that has no barcode by photographing its ingredients; the product is saved under an ID made from its cleaned ingredient names, and a later scan of the same label finds it after the shopper confirms.

**Architecture:** A new `nobarcode.py` owns the `nb-` ID, the stored name list, near-matching and saving. The existing add flow (`web/add.py`, `add.html`, `add.js`) handles the reserved code `no-barcode` as a branch of its current handlers, so photos, reading, drafts and limits are reused unchanged. A no-barcode product is an ordinary `product` row (`source="user"`) keyed by its `nb-` ID, so the product page, submissions queue, tracing, Recent scans and allergen checks work through the existing `barcode` column.

**Tech Stack:** FastAPI + Jinja2, SQLAlchemy 2, Alembic, Postgres, pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-no-barcode-products-design.md`

## Global Constraints

- ID format: `nb-` + first 12 hex chars of SHA-256 of the sorted, de-duplicated, `normalize_name`d top-level ingredient names joined with `|`; collisions with a different product get `-2`, `-3`, ... Pattern: `^nb-[0-9a-f]{12}(-[0-9]+)?$`.
- The reserved add-flow code is `no-barcode` (URLs `/add/no-barcode`, `/add/no-barcode/read`, `/add/no-barcode/save`).
- Near match: Jaccard of name sets ≥ `no_barcode_match_threshold` (config, default `0.8`), or same normalized product name; at most 3 candidates; an exact ID match is a candidate too, never auto-opened.
- `nb-` products never trigger an Open Food Facts or USDA call.
- Photos are never stored or traced; unreviewed names never enter the shared ingredient database (unchanged add-flow rules).
- Same limits as the add flow: `label_reads_per_hour`, `label_saves_per_day`.
- Product name is required for no-barcode saves; length cap is the existing `MAX_LEN["product_name"]`.

## Review Focus

1. A label whose top-level names all normalize to nothing (e.g. only "[?]" or punctuation) must be refused with the existing "unreadable" message, not saved under the hash of an empty list.
2. Two saves of the same new ingredient list at the same moment must produce two rows (`nb-x`, `nb-x-2`), never one row filled twice.
3. `thread_key("nb-…")` must not reduce the hex to its digits (it would collide with a real barcode's LangSmith thread).
4. An expired or tampered draft token on the "No, it's a different product" resubmit must give the expired-page message, not a 500.
5. A product name made of HTML must render escaped on the match page and the product page.

Each line has a test in the task that owns it (Task 1: 3; Task 2: 1, 2; Task 3: 4, 5).

---

### Task 1: The `nb-` ID and barcode-free lookups

**Files:**
- Create: `src/ingredientsbuddy/nobarcode.py`
- Create: `migrations/versions/0011_product_ingredient_names.py`
- Modify: `src/ingredientsbuddy/models.py` (Product), `src/ingredientsbuddy/off.py` (`normalize_barcode`, `thread_key`), `src/ingredientsbuddy/products.py` (`get_product`), `src/ingredientsbuddy/config.py`, `.env.example`
- Test: `tests/test_no_barcode.py`

**Interfaces:**
- Produces:
  - `NO_BARCODE = "no-barcode"`; `NB_RE`; `is_nb_id(code: str) -> bool`
  - `ingredient_names(ingredients_text: str) -> list[str]` (sorted, unique, normalized top-level names; `[]` when none)
  - `base_id(names: list[str]) -> str` (`nb-` + 12 hex)
  - `Product.ingredient_names: Mapped[list[str] | None]` (ARRAY(Text), nullable)
  - `Settings.no_barcode_match_threshold: float = 0.8`

- [ ] **Step 1: Write the failing tests**

```python
def test_same_names_any_order_or_case_give_same_id():
    a = ingredient_names("Tomatoes, Vinegar, Salt.")
    b = ingredient_names("salt,  vinegar , tomatoes")
    assert a == b == ["salt", "tomatoes", "vinegar"] and base_id(a) == base_id(b)
    assert NB_RE.match(base_id(a)) and len(base_id(a)) == 15

def test_sub_ingredients_do_not_change_id():
    assert base_id(ingredient_names("sauce (water, sugar), salt")) == base_id(ingredient_names("sauce, salt"))

def test_is_nb_id():
    assert is_nb_id("nb-3f9a1c2b7d4e") and is_nb_id("nb-3f9a1c2b7d4e-2")
    assert not is_nb_id("0743659188728") and not is_nb_id("nb-xyz") and not is_nb_id("no-barcode")

def test_normalize_barcode_accepts_nb_ids():
    assert normalize_barcode("nb-3f9a1c2b7d4e") == ["nb-3f9a1c2b7d4e"]

def test_thread_key_keeps_nb_id_whole():  # Review Focus 3
    assert thread_key("nb-3f9a1c2b7d4e") == "nb-3f9a1c2b7d4e"

def test_get_product_never_calls_outside_for_nb(session, off):
    # stored nb product, fetched_at far in the past (stale): served from DB, the `off` respx mock records no call (`off.calls` / route `call_count` == 0)
    # unknown nb id: status "not_found", no outside call
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/Scripts/python -m pytest tests/test_no_barcode.py -q`
Expected: FAIL (`ModuleNotFoundError: ingredientsbuddy.nobarcode`)

- [ ] **Step 3: Implement**
  - `ingredient_names`: `parse_ingredients` top-level names → `normalize_name` → drop empty and implausible (`is_plausible_name`) → `sorted(set(...))`.
  - `normalize_barcode`: return `[code]` when `is_nb_id(code)`, before the digit logic. `thread_key`: return `code` when `is_nb_id(code)`.
  - `get_product`: for an `nb-` code return `ProductLookup(cached, "cached")` (stamping `last_scanned_at`) or `ProductLookup(None, "not_found")` without calling `_lookup`.
  - Migration 0011 adds nullable `product.ingredient_names text[]`; document the new setting in `.env.example`.

- [ ] **Step 4: Run the tests to see them pass**

Run: `.venv/Scripts/python -m pytest tests/test_no_barcode.py tests/test_products.py tests/test_scan.py -q`
Expected: PASS

- [ ] **Step 5: Commit** — `feat: nb- ids for products with no barcode`

---

### Task 2: Matching and saving

**Files:**
- Modify: `src/ingredientsbuddy/nobarcode.py`, `src/ingredientsbuddy/submissions.py`
- Test: `tests/test_no_barcode.py`

**Interfaces:**
- Consumes: Task 1's `ingredient_names`, `base_id`, `is_nb_id`, `Product.ingredient_names`.
- Produces:
  - `find_matches(session, names: list[str], product_name: str | None, limit: int = 3) -> list[Product]` — `nb-` products only, exact-ID first, then by Jaccard descending; includes same-normalized-name products.
  - `save_no_barcode(session, fields: SavedFields, read_json: dict, model: str, cost_usd: float, client_hash: str, now: datetime) -> Product` — raises `SubmissionRefused("unreadable_words")` when `UNREAD` is in the text or `ingredient_names` is empty; commits.
  - In `submissions.py`: `_add_submission(session, barcode, fields, read_json, model, cost_usd, client_hash, now, filled)` extracted from `save_submission` (no behaviour change there).

- [ ] **Step 1: Write the failing tests**

```python
def test_save_creates_user_product_with_names_and_pending_submission(session)
    # product.barcode == base_id(...), source "user", product_type "food", ingredient_names set,
    # one LabelSubmission pending for that id

def test_second_save_of_same_list_gets_suffix(session)   # Review Focus 2 (sequential form)
    # two saves -> ids base and base-2; the first row's name is unchanged

def test_concurrent_insert_conflict_takes_next_suffix(session, monkeypatch)  # Review Focus 2
    # make the first INSERT hit an existing row created between "pick id" and insert
    # (insert the row yourself after patching the id picker); result id ends with "-2"

def test_empty_names_refused(session)   # Review Focus 1
    # ingredients_text "[?], ." -> SubmissionRefused("unreadable_words"); no product row

def test_find_matches_exact_near_and_name(session)
    # stored: A ["salt","tomatoes","vinegar"], B ["garlic","oil"], C name "Mom's BBQ" ["x"]
    # names ["salt","tomatoes","vinegar"] -> [A]; names + "sugar" (3/4 = 0.75) -> []
    # 5 shared of 6 (0.83) -> found; product_name "moms bbq" -> C; never more than 3

def test_owner_edit_recomputes_names_but_keeps_id(session)
    # update_pending / approve with new ingredients_text: ingredient_names changes, barcode doesn't
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/Scripts/python -m pytest tests/test_no_barcode.py -q`
Expected: FAIL (`find_matches` / `save_no_barcode` not defined)

- [ ] **Step 3: Implement**
  - Id picking: start at `base_id`, then `-2`, `-3`… skipping existing rows; insert with `insert(Product).values(...).on_conflict_do_nothing().returning(Product.barcode)`; if nothing returned, try the next suffix (cap 50, then `SubmissionRefused("pending_exists")`).
  - `find_matches`: load `nb-` products (`Product.barcode.like("nb-%")`) with `ingredient_names` and name; score in Python (fine at this scale).
  - Normalized product name: lowercase, letters and digits only.
  - `_owner_apply`: when `is_nb_id(product.barcode)`, set `product.ingredient_names = ingredient_names(fields.ingredients_text)`.

- [ ] **Step 4: Run the tests to see them pass**

Run: `.venv/Scripts/python -m pytest tests/test_no_barcode.py tests/test_submissions.py -q`
Expected: PASS

- [ ] **Step 5: Commit** — `feat: save and match no-barcode products`

---

### Task 3: The no-barcode add flow

**Files:**
- Modify: `src/ingredientsbuddy/web/add.py`, `web/templates/add.html`, `web/templates/home.html`
- Create: `web/templates/add_match.html`
- Test: `tests/test_no_barcode_web.py` (reuse `env`, `read`, `save_form` from `test_add_web`)

**Interfaces:**
- Consumes: Task 2's `find_matches`, `save_no_barcode`; Task 1's `NO_BARCODE`, `ingredient_names`.
- Produces: routes `GET /add/no-barcode`, `POST /add/no-barcode/read`, `POST /add/no-barcode/save` (form field `different=1` skips the match step).

- [ ] **Step 1: Write the failing tests**

```python
def test_home_links_to_no_barcode(env):
    assert 'href="/add/no-barcode"' in env.client.get("/").text

def test_page_has_required_name_and_no_barcode_copy(env):
    html = env.client.get("/add/no-barcode").text
    assert 'action="/add/no-barcode/save"' in html and 'name="name"' in html and "required" in html
    assert "Barcode no-barcode" not in html and "openfoodfacts" not in html

def test_read_works_without_lookup(env):
    r = read(env.client, code="no-barcode")
    assert r.status_code == 200 and "token" in r.json() and not env.off.calls  # respx records no OFF call

def test_save_without_name_refused(env)            # 400, add_error page
def test_save_new_product_redirects_to_nb_page(env, session)   # 303 -> /p/nb-…, page shows score + "No barcode"
def test_same_label_again_shows_match_page(env, session)
    # save once; read+save again same text -> 200 add_match.html listing the first product's name,
    # a link to its /p/nb-… page, and a "different product" form carrying the token and fields
def test_different_product_saves_with_suffix(env, session)   # resubmit with different=1 -> /p/nb-…-2
def test_expired_token_on_resubmit(env)            # Review Focus 4: bad token + different=1 -> 400 expired message
def test_match_page_escapes_name(env, session)     # Review Focus 5: name "<script>x</script>" not raw
def test_save_rate_limit_applies(env)              # 11th save today -> 429 (label_saves_per_day=10)
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/Scripts/python -m pytest tests/test_no_barcode_web.py -q`
Expected: FAIL (404s / missing link)

- [ ] **Step 3: Implement**
  - In each add handler, `if code == NO_BARCODE:` skip `normalize_barcode` and `still_missing`; the draft token is bound to `"no-barcode"`.
  - Save: name required (`refuse(400, "Please give the product a name.")`); unless `different == "1"`, call `find_matches`; with matches render `add_match.html` (status 200) carrying every submitted field as hidden inputs plus `different=1`; otherwise `save_no_barcode` and redirect to `/p/{product.barcode}`. The save rate-limit slot is taken only when a row is actually saved.
  - `add.html`: when `code == "no-barcode"`, intro copy "No barcode? Photograph the ingredient list…", no OFF link, `required` on the name input.
  - `home.html`: link "No barcode? Scan the ingredients" under the scanner.
  - `add_match.html`: "Is it one of these?" — each candidate: name, brand, first 80 chars of ingredients, "not yet reviewed" when unreviewed, "Yes, this one" link; then the "No, it's a different product" form (`data-wait="save-wait"`).

- [ ] **Step 4: Run the tests to see them pass**

Run: `.venv/Scripts/python -m pytest tests/test_no_barcode_web.py tests/test_add_web.py -q`
Expected: PASS

- [ ] **Step 5: Commit** — `feat: add products with no barcode from label photos`

---

### Task 4: No-barcode products everywhere else

**Files:**
- Modify: `src/ingredientsbuddy/web/app.py` (`product_page`, template filter), `web/templates/result.html`, `web/templates/admin/submissions.html`, `src/ingredientsbuddy/allergen_check.py` (`_search_prompt`), `docs/testing/trace-test-barcodes.md`
- Test: `tests/test_no_barcode_web.py`, `tests/test_allergen_check_agent.py`

**Interfaces:**
- Consumes: Task 1's `is_nb_id`.
- Produces: Jinja test `nb` (`{% if r.barcode is nb %}`).

- [ ] **Step 1: Write the failing tests**

```python
def test_unknown_nb_id_is_404(env):
    assert env.client.get("/p/nb-000000000000").status_code == 404

def test_product_page_says_no_barcode(env, session)
    # saved nb product page: "No barcode" shown, "barcode nb-" not shown, allergen-check form present

def test_admin_submissions_tag_no_barcode(env, session)   # "No barcode" next to the nb submission

def test_allergen_prompt_omits_nb_barcode():
    # ProductFacts("nb-3f9a1c2b7d4e", ...) -> prompt has no "<barcode>" line; a real barcode still does

def test_nb_product_kept_out_of_recent_until_approved(env, session)
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/Scripts/python -m pytest tests/test_no_barcode_web.py tests/test_allergen_check_agent.py -q`
Expected: FAIL

- [ ] **Step 3: Implement**
  - `product_page`: when `is_nb_id(code)` and no product row exists, return `page(..., "not_scorable.html", status=404, reason="invalid_barcode", code=code, add_url="")` (or the existing 404 page if there is one).
  - `result.html` line 8 and the admin submissions row: `No barcode` when `is nb`.
  - `_search_prompt`: omit the `<barcode>` line for `nb-` ids.
  - Add a "No barcode" row to `docs/testing/trace-test-barcodes.md` describing how to try the flow.

- [ ] **Step 4: Run the whole suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all pass

- [ ] **Step 5: Commit** — `feat: no-barcode products on product, admin and allergen-check pages`
