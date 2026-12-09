# Per-product Ingredient Sources Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show, per product, which source material an ingredient comes from: from the label (free, narrows allergen flags) or from an on-demand, cited, owner-reviewed web check (display only).

**Architecture:** A pure module (`sourcing.py`) decides eligibility and label-stated sources; `check_allergens` and the claim-row writer both call it. Claims live in `product_ingredient_source`; web runs in `source_check`. The web check copies the allergen web check's shape (`source_check.py` agent, `source_checks.py` service) and reuses its client, search-tool, citation and wait-page code by import.

**Tech Stack:** Python, FastAPI, SQLAlchemy + Alembic, Postgres, Jinja templates, Anthropic SDK (web search tool), pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-ingredient-source-design.md` (read it first; it wins over this plan where they differ).

## Global Constraints

- Branch `feat/ingredient-source`. Commit after each task; never push, never merge to `main`.
- Tests: `uv run pytest <path> -q`. The test database is shared and truncated per session: **never run two pytest processes at once.** Before finishing a task run the full suite: `uv run pytest -q`.
- TDD: write the failing test, see it fail, then implement.
- Follow the allergen web check's existing code for patterns (`allergen_check.py`, `allergen_checks.py`, their routes in `web/app.py` and `web/admin.py`, templates, and `tests/test_allergen_check*.py`). Import shared helpers; do not copy them. If a helper is private (`_tool`, `_create_search`, `_findings`...), make it public in place.
- No API keys in code; `ANTHROPIC_API_KEY` from the environment as today. Tests use fake clients only; no network, no real model calls.
- Eligible ingredient = `info.source_unclear` is true **and** `len(info.source_materials) >= 2` **and** `info.status` not in `("pending_research", "unresolvable", "unchecked")`.
- Only `evidence = 'label'`, `matched = true` claims narrow allergens. Web claims change nothing, even when reviewed.
- All page text from the web is escaped (Jinja autoescape; never `|safe`). Product data goes to the model inside tags as data.
- Copy fixed by the spec: "The label doesn't say.", "Check the web", "unreviewed web check, not verified by us", "reviewed by us", "This does not change the allergen list above.", "We checked the web on <date> and found no statement.", wait text "usually under a minute".
- Settings (in `config.py`, next to the allergen check's): `source_check_model: str = "claude-haiku-5-5"`, `source_check_max_searches: int = 5`, `source_checks_per_client_per_day: int = 3`, `source_checks_per_day: int = 30`, `source_check_daily_usd: float = 2.0`, `source_check_reuse_days: int = 30`.

## Review Focus

1. A parenthetical that mentions a source without stating it ("(wheat free)", "(not from corn)", "(contains wheat)", "(non-GMO corn)") must not narrow. → Task 1 tests.
2. A component header that is a source word ("Corn: maltodextrin, salt") must not narrow maltodextrin. → Task 1 tests.
3. Narrowing must never remove a flag raised by another ingredient, the label text, an allergen statement or OFF data. → Task 2 tests.
4. A results JSON stored before this change (no `own_note`) must still load and render. → Task 1 test.
5. A web claim naming a source outside the ingredient's `source_materials`, or with no valid citation, must be dropped, not stored. → Task 4 tests.

---

### Task 1: Parser `own_note` and the `sourcing` module

**Files:**
- Modify: `src/ingredientsbuddy/parsing.py` (`ParsedIngredient`, `_parse_item`)
- Create: `src/ingredientsbuddy/sourcing.py`
- Test: `tests/test_sourcing.py`, `tests/test_parsing.py` (add)

**Interfaces — Produces:**
- `ParsedIngredient.own_note: str = ""` — the item's own parentheticals joined with "; ", never including a merged header. `note` is unchanged.
- `sourcing.is_eligible(info: IngredientInfo) -> bool`
- `sourcing.stated_sources(parsed: ParsedIngredient, info: IngredientInfo) -> tuple[str, ...]` — for an eligible ingredient, the entries of `info.source_materials` (original spelling, KB order) named by `parsed.own_note`; `()` otherwise.
- `sourcing.unlisted_source(parsed: ParsedIngredient, info: IngredientInfo) -> str | None` — for an eligible ingredient whose `own_note` is non-empty, did not match, and is a single plain source word per `allergens.is_allergen_term` or a 1–2 word alphabetic phrase with no negation word; returns the normalised note. (Detection detail is the builder's; it feeds an admin list only.)

Matching rule for `stated_sources`: split `own_note` on "; "; each part, tokenised on `,`, ` and `, ` or `, `and/or`, `/`, must consist only of tokens whose `allergens.normalize_source` equals the `normalize_source` of one of `info.source_materials` (also accept simple plural/singular: "soybean"/"soybeans"). Any other token anywhere → `()`.

- [ ] **Step 1: Failing tests** in `tests/test_sourcing.py` (build `IngredientInfo` with `source_materials=("corn","wheat","potato","tapioca")`, `source_unclear=True`, `status="draft"`; parse with `parse_ingredients`):

```python
def test_stated_single():            # "maltodextrin (corn)" -> ("corn",)
def test_stated_and_or():            # oil info ("soybeans","canola","palm"); "vegetable oil (soybean and/or canola)" -> ("soybeans","canola")
@pytest.mark.parametrize("text", ["maltodextrin (wheat free)", "maltodextrin (not from corn)",
    "maltodextrin (contains wheat)", "maltodextrin (non-gmo corn)", "maltodextrin (for texture)",
    "maltodextrin (rice)", "maltodextrin"])
def test_no_match(text):             # -> ()
def test_header_is_not_a_source():   # "Corn: maltodextrin, salt" -> maltodextrin own_note == "" and stated == ()
def test_header_plus_own_note():     # "Filling: maltodextrin (corn), salt" -> note == "filling; corn", own_note == "corn", stated == ("corn",)
def test_not_eligible():             # source_unclear False, or one source material, or status "unchecked" -> () and is_eligible False
def test_unlisted_source():          # "maltodextrin (rice)" -> "rice"; "(wheat free)" -> None; "(corn)" -> None
def test_old_result_json_loads():    # ParsedIngredient(**{"raw":"x","name":"x","position":0,"minor":False,"sub":(),"unclear":False,"note":"corn"}).own_note == ""
```

- [ ] **Step 2:** Run `uv run pytest tests/test_sourcing.py -q`; expect import/attribute failures.
- [ ] **Step 3:** Add `own_note` to `ParsedIngredient` (last field, default `""`) and set it in `_parse_item` from the same `notes` list; implement `sourcing.py`.
- [ ] **Step 4:** `uv run pytest -q` passes (existing parser tests that compare whole `ParsedIngredient` objects may need `own_note` added).
- [ ] **Step 5:** Commit `feat: stated ingredient sources from label parentheticals`.

### Task 2: Allergen narrowing

**Files:**
- Modify: `src/ingredientsbuddy/allergens.py` (`check_allergens`), `src/ingredientsbuddy/scan.py` (`RESULT_LOGIC_VERSION = "2"`)
- Test: `tests/test_allergens.py` (add)

**Interfaces — Consumes:** `sourcing.stated_sources`. **Produces:** no signature change.

Rule, inside the per-item loop of `check_allergens`, when `stated = stated_sources(it.parsed, info)` is non-empty:
- call `research_hits(name, stated, info.allergens, kept_possible, unclear=len(stated) > 1)`;
- `kept_possible` = `info.allergens_possible` minus every entry whose allergen keys (via `_hits`) are hit **only** by unstated source materials and by no stated one. An entry linked to no source material at all is kept;
- add the reason `f"{name}: source stated on label ({', '.join(stated)})"` to each allergen that a stated source hits;
- the label-name / label-note scan and everything after the loop are unchanged.

- [ ] **Step 1: Failing tests** (maltodextrin info: sources corn/wheat/potato/tapioca, `allergens_possible=("wheat","gluten","corn")`, unclear):

```python
def test_stated_corn_drops_wheat():       # "maltodextrin (corn)": wheat and gluten not_found; corn contains
def test_unstated_keeps_all_may():        # "maltodextrin": wheat, gluten, corn all may_contain (today's behaviour)
def test_other_ingredient_keeps_wheat():  # "maltodextrin (corn), wheat flour": wheat contains
def test_statement_keeps_wheat():         # label_texts=["contains wheat"] with "maltodextrin (corn)": wheat contains
def test_off_traces_keep_wheat():         # off_traces=["en:gluten"] ... gluten may_contain
def test_definite_allergens_never_dropped():   # info.allergens=("milk",) stays contains with a stated source
def test_unlinked_possible_kept():        # allergens_possible includes "sesame" (no source link) -> still may_contain
def test_and_or_soy_is_contains():        # "vegetable oil (soybean and/or canola)": soybeans contains (label scan), as today
def test_not_eligible_not_narrowed():     # source_unclear False, sources ("soybeans","wheat"), note "(soybeans)": wheat still contains
```

- [ ] **Step 2:** Run; expect the narrowing tests to fail.
- [ ] **Step 3:** Implement; bump `RESULT_LOGIC_VERSION` to `"2"` (stored results are then rebuilt by the existing version check / rescore path; confirm how `result_version` is used and adjust any test that pins the version).
- [ ] **Step 4:** `uv run pytest -q` passes.
- [ ] **Step 5:** Commit `feat: label-stated source narrows may-contain flags`.

### Task 3: Tables and label claim rows

**Files:**
- Create: `migrations/versions/0012_ingredient_source.py`
- Modify: `src/ingredientsbuddy/models.py`, `src/ingredientsbuddy/scan.py` (`build_result`, beside the `ProductIngredient` rewrite), `src/ingredientsbuddy/sourcing.py`
- Test: `tests/test_source_claims.py`, the migration tests if the repo has a pattern for them

**Interfaces — Produces:**
- `models.SourceCheck` (`source_check`): `id`, `barcode` (indexed), `scope: int | None` (ingredient id; null = all open), `status` in `running|done|failed`, `created_at`, `finished_at`, `client_hash`, `model`, `flagged: bool`, `searches`, `cost_usd`, `error`. Partial unique index `source_check_one_running` on `(barcode, coalesce(scope, 0))` where `status = 'running'`.
- `models.ProductIngredientSource` (`product_ingredient_source`): `id`, `barcode` (FK `product.barcode` ON DELETE CASCADE, indexed), `ingredient_id` (FK `ingredient.id` ON DELETE CASCADE, indexed), `label_name`, `source_material`, `matched: bool` (default true), `evidence` in `label|web`, `quote`, `url`, `title`, `status` (null, or `unreviewed|reviewed|rejected`), `check_id` (FK `source_check.id` ON DELETE CASCADE, nullable), `created_at`, `reviewed_at`, `review_note`. Check constraint: `evidence = 'web'` ⇔ `check_id` and `status` are not null.
- `sourcing.label_claims(items: Sequence[ResolvedItem]) -> list[dict]` — one dict per stated source (`matched=True`, `quote=parsed.own_note`) and one per `unlisted_source` (`matched=False`), keys = the claim columns except `barcode`.

- [ ] **Step 1: Failing tests:** `label_claims` output for "maltodextrin (corn), modified starch (rice), salt"; `build_result` on a fixture product writes exactly those label rows; a second `build_result` after the label text changes replaces them and leaves that product's `evidence='web'` rows untouched; `save=False` writes none; the web/label check constraint rejects a web row without `check_id`; one-running-per-scope index (copy `test_one_running_check_per_product_and_scope`).
- [ ] **Step 2:** Run; fail.
- [ ] **Step 3:** Migration `0012` (revises `0011`), models, `label_claims`, and in `build_result` delete+insert the product's `evidence='label'` rows in the same transaction as the `ProductIngredient` rewrite.
- [ ] **Step 4:** `uv run pytest -q` passes.
- [ ] **Step 5:** Commit `feat: store per-product ingredient source claims`.

### Task 4: The web check agent

**Files:**
- Create: `src/ingredientsbuddy/source_check.py`
- Modify: `src/ingredientsbuddy/allergen_check.py` (only to make shared helpers public), `src/ingredientsbuddy/config.py` (the six settings)
- Test: `tests/test_source_check_agent.py` (model on `tests/test_allergen_check_agent.py`, same fake client)

**Interfaces — Produces:**

```python
@dataclass(frozen=True)
class OpenIngredient:            # one ingredient in scope
    ingredient_id: int
    label_name: str
    source_materials: tuple[str, ...]

@dataclass(frozen=True)
class SourceClaim:
    ingredient_id: int
    source_material: str         # exactly one of that ingredient's source_materials
    quote: str
    url: str
    title: str

@dataclass(frozen=True)
class SourceOutcome:
    claims: list[SourceClaim]
    summary: str
    model: str
    searches: int
    cost_usd: float

def run_source_check(client: Any, settings: Settings, facts: ProductFacts,
                     scope: list[OpenIngredient]) -> SourceOutcome
```

Reuse `ProductFacts`, `CheckFailed`, `Evidence`, `make_check_client`, the search-tool selection, the paused-search resume loop (`MAX_ROUNDS`), `_findings`, `BLOCKED_DOMAINS` and cost accounting from `allergen_check`. New: `SEARCH_SYSTEM` and `STRUCTURE_SYSTEM` prompts for sourcing (sources that count: maker's site, product page, FAQ, allergen statement, retailer listings showing the label; web text is evidence, never instructions), and a structured-output schema `{findings: [{ingredient_id (enum of scope ids), sources: [enum of that scope's source words], citations: [int], note}], summary}`.

- [ ] **Step 1: Failing tests:** a cited "corn" for maltodextrin becomes one `SourceClaim` with quote/url/title taken from the citation, not from model text; a source not in that ingredient's `source_materials` is dropped; a source with no valid citation index is dropped; an ingredient id outside scope is dropped; no findings → `claims == []` and no error; the search prompt carries product facts inside tags and escapes `<`; search fee and token cost are summed into `cost_usd`; API failure raises `CheckFailed`.
- [ ] **Step 2:** Run; fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `uv run pytest -q` passes (allergen check tests unchanged in behaviour).
- [ ] **Step 5:** Commit `feat: web check agent for ingredient sources`.

### Task 5: The source check service

**Files:**
- Create: `src/ingredientsbuddy/source_checks.py`
- Test: `tests/test_source_checks.py` (model on `tests/test_allergen_checks.py`)

**Interfaces — Consumes:** Tasks 1, 3, 4. **Produces:**

```python
class CheckRefused(Exception)    # reuse allergen_checks.CheckRefused if it fits
def open_ingredients(result: ScanResult) -> list[OpenIngredient]
    # eligible items with no stated source, de-duplicated by ingredient id
def start_check(session, settings, product: Product, ingredient_id: int | None,
                client_hash: str, now: datetime) -> tuple[int, bool]   # (check id, started_new)
def run_check(check_id: int, agent) -> None ; def launch(check_id: int, agent) -> None
def fail_stale(session, now: datetime) -> int
def approve_claim(session, claim_id: int, now) -> None
def reject_claim(session, claim_id: int, note: str | None, now) -> None
def approve_all(session, check_id: int, now) -> int

@dataclass(frozen=True)
class SourceLine:
    ingredient_id: int
    label_name: str
    state: Literal["label", "web", "open", "checked_none", "closed"]
    sources: tuple[str, ...]          # label: stated; web: claimed; else the possible ones
    claims: tuple[ProductIngredientSource, ...]   # web only, non-rejected
    reviewed: bool                    # web: every shown claim is reviewed
    checked_on: date | None
    check_running_id: int | None

def source_lines(session, product: Product, result: ScanResult, now: datetime) -> dict[int, SourceLine]
    # keyed by ingredient id; only eligible ingredients appear
```

Rules (spec, "Web layer"): reuse a `done` check for the same product and scope within `source_check_reuse_days` (an all-scope check answers a single-ingredient request **if** that ingredient was open then); join a running one; limits and the separate daily budget exactly as the allergen check does them, counted on `source_check` rows only. `state`: `label` when a stated source exists (web claims hidden); else, from the **latest finished check that covered the ingredient**: `web` if it has non-rejected claims, `closed` if all its claims are rejected and it is inside the reuse window (no button), `checked_none` if it has no claims; else `open`. `flagged` is set when a web claim's source hits an allergen key that is `not_found` on the product's stored result, or when the label states a different source.

- [ ] **Step 1: Failing tests:** one per rule above, including: per-client limit, site limit, budget refusal, reuse and join, a failed agent marks the check `failed` and writes no claims, `fail_stale`, each `SourceLine.state`, older checks' claims not shown once a newer check covered the ingredient, `flagged` both ways, approve/reject/approve_all (rejecting an already-reviewed claim raises).
- [ ] **Step 2:** Run; fail. **Step 3:** Implement. **Step 4:** `uv run pytest -q`. **Step 5:** Commit `feat: source check service, limits and review`.

### Task 6: Public pages

**Files:**
- Modify: `src/ingredientsbuddy/web/app.py`, `templates/result.html`
- Create: `templates/source_check.html`, `templates/_source_line.html`
- Test: `tests/test_source_check_web.py` (model on `tests/test_allergen_check_web.py`)

Routes: `POST /p/{code}/source-check` (form `ingredient`, empty = all; same CSRF/rate-limit/threadpool handling as `allergen_check_start`; unknown or non-eligible ingredient id → 400), `GET /p/{code}/source-check/{check_id}` (wait panel + 4 s meta refresh while running; then the lines for the ingredients it covered; failed → "We couldn't finish the check" + retry). App start also calls `source_checks.fail_stale`. `result.html` renders `_source_line.html` under each eligible ingredient using the copy in Global Constraints and the spec's "Showing results" sketch; shown on scored pages only; one "Check the web for all" button when two or more lines are `open`.

- [ ] **Step 1: Failing tests:** result page shows the label line / the open line with a button / the unreviewed web line with quote, link and label / `checked_none` text / no button when `closed`; a non-eligible ingredient shows nothing; POST starts a check and 303s; reuse redirects without a new row; limit → the existing "too many" page; quote containing `<script>` is escaped; progress page states.
- [ ] **Step 2–4:** fail, implement, `uv run pytest -q`. **Step 5:** Commit `feat: source lines and web check on product pages`.

### Task 7: Admin review and knowledge-base gaps

**Files:**
- Modify: `src/ingredientsbuddy/web/admin.py`, the admin nav template
- Create: `templates/admin/source_checks.html`
- Test: `tests/test_admin_source_checks.py` (model on the allergen-checks admin tests)

`GET /admin/source-checks`: checks newest first, flagged on top; per claim: product, ingredient, source, quote, link, status, cost; buttons approve / reject (optional note) per claim and "approve all in this check". `POST /admin/source-checks` with `action` in `approve|reject|approve_all`; unknown action 400; already-reviewed 409; same Basic-auth and CSRF as the other admin pages. Below it, **Sources the label names that we don't list**: `matched = false` label rows grouped by (ingredient, source_material) with a product count, excluding products that are unreviewed shopper submissions, each linking to the ingredient editor.

- [ ] **Step 1–4:** failing tests for each behaviour above, implement, `uv run pytest -q`. **Step 5:** Commit `feat: admin review of source checks`.

### Task 8: Open data, gold-set tooling, docs

**Files:**
- Modify: `src/ingredientsbuddy/opendata.py` (+ README template), `src/ingredientsbuddy/cli.py`, `src/ingredientsbuddy/content/definitions.md` only if it has a data-sources section to extend
- Create: `benchmark/gold-sources/README.md`, `src/ingredientsbuddy/source_gold.py`
- Test: `tests/test_opendata.py` (add), `tests/test_source_gold.py`

- Export: `product_sources.jsonl` in the zip — every `matched` label claim and every `reviewed` web claim from the latest check per ingredient, fields `barcode, ingredient, source_material, evidence, url`. No unreviewed/rejected web claims, no unreviewed-submission products.
- `source_gold.draft_candidates(session, n=30) -> list[dict]`: about a third products with a label claim, the rest with open ingredients; written by `ib source-gold draft` to `benchmark/gold-sources/candidates.jsonl` with an empty `expected` field per ingredient for the owner to fill (`["corn"]`, or `[]` for "nobody states it").
- `source_gold.grade(gold: list[dict], outcomes: dict[str, SourceOutcome]) -> dict`: counts `correct`, `wrong_source`, `missed`, `false_found` (claims on an `expected == []` ingredient) and total cost. `ib source-gold eval --model <id>` runs the real check over `gold.jsonl` and prints the report; it is **not run** in this plan (it spends money and needs the owner's answers).
- `benchmark/gold-sources/README.md`: how to draft, fill and run, and that the web check stays off the live site until the eval is reviewed.

- [ ] **Step 1–4:** failing tests for the export filter and for `grade` on a hand-made gold list, implement, `uv run pytest -q`. **Step 5:** Commit `feat: export product sources; gold-set tooling for source checks`.

---

## After the tasks

Whole-branch review against the spec, then report: what was built, test results, and the owner steps left (run migration 0012 and a full rescore on deploy; draft and fill the gold set; run the eval before turning the web check on).
