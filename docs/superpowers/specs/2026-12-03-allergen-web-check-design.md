# Allergen web check, and wait pages for slow steps (2026-12-03)

## Why

Our allergen list comes from ingredient text plus AI research on each ingredient name. Neither
Open Food Facts nor USDA confirms allergens:

- OFF's `allergens_tags` is computed from the ingredient text (`allergens_from_ingredients`); the
  contributor field `allergens_from_user` is usually empty. Products uploaded by their maker through
  OFF's producer platform (a `producers` tag in `data_sources_tags`) are the closest thing to
  confirmed, and they are a minority of US products.
- USDA FoodData Central branded foods have no allergen field, only the ingredient text.
- Databases built from makers' own data (GS1 US / 1WorldSync, Syndigo, NielsenIQ Label Insight) are
  paid enterprise feeds. The FDA recall data (openFDA food enforcement) is free and authoritative
  for "undeclared X" recalls, which prove presence, never absence.

Research on vague names can overclaim (a collagen product showed milk, eggs, fish, shellfish, tree
nuts, peanuts, wheat, soy, sesame and gluten). A shopper with an allergy wants evidence for one
product, and the owner wants to see where our data and the web disagree.

## Goals

- A shopper can ask us to **double-check a product's allergens on the web**: all of them, or one
  ("confirm corn"). They get each allergen as **confirmed**, **contradicted** or **not found**, with
  source links and the quoted line.
- The result is **saved** and shown to anyone who opens that product later, labelled
  **unreviewed** until the owner approves it.
- The owner reviews checks on an admin page: approve (label becomes "reviewed"), reject (hidden).
  Checks that **disagree with our page** are marked so the owner can fix our data.
- **Wait pages** for every slow step, with the expected wait and a running timer: the barcode
  lookup, reading a label photo, saving a label, "Score it anyway", and the allergen check.

## Non-goals

- The check never changes our allergen list, score or ingredient data. Fixing data stays a manual
  owner step (the admin ingredient editor, as today).
- No paid allergen databases. No openFDA lookup in this version (the agent may find recall notices
  through search; a direct openFDA query is a possible later addition).
- No accounts, notifications or email when a check finishes.

## Anti-goals (a failure even if it works)

- Showing a web check as if it were our verified answer. The "unreviewed" label must be plain on
  every page that shows a check.
- A check saying "doesn't contain peanuts" without a source. "Not found" must read as "we found no
  mention", never as "safe".
- Checks starving the scan research budget, or one shopper running up the bill.
- Text from web pages acting as instructions to our agent (prompt injection), or unescaped page text
  on our site.

## Approaches

- **Chosen: background check with a progress page.** The button saves a check row as running and
  starts it in a background thread in the app process. The shopper lands on a page that refreshes
  every few seconds until the result is in. No new services (the server runs one app process; checks
  are rare).
- One long request with a spinner: simpler, but a 20–90 second request risks a proxy or phone
  browser timeout, showing an error while we still pay for the check.
- A separate job queue (Redis, Celery): a new service to run on the Lightsail box; overkill for this
  volume.

## How it works (decided)

### Starting a check

- On a scored product page, an **Allergen web check** section with a button **Double-check allergens
  on the web**, and an optional select **Only this allergen** listing our fixed allergen keys
  (`ALLERGEN_KEYS`, including corn and gluten).
- Shown on scored pages only (including a "Score it anyway" provisional page). Not on "Not scored"
  pages.
- POST `/p/<code>/allergen-check` (form: `allergen`, empty for all). Then 303 to
  `/p/<code>/allergen-check/<id>`.
- **Reuse:** if a finished check for the same product and the same scope (all, or that allergen;
  an "all" check also answers a single-allergen request) exists from the last 30 days and was not
  rejected, no new check runs: redirect to that one. If one is running for the same product and
  scope, redirect to it.
- **Limits** (settings, defaults): 3 checks per shopper per day (salted client hash, as for label
  photos and score requests), 30 checks per day site-wide, and a separate daily dollar budget for
  checks (`allergen_check_daily_usd`, default 2.00) so checks never use the scan research budget.
  Reuse redirects don't count. A check that fails before calling the model doesn't count against
  the shopper.

### The agent

- **Two calls, so every quote shown is proven** (builder's call, from the anti-goals: web search
  citations can't be combined with structured outputs in one request, and a model-written quote can't
  be checked):
  1. **Search call:** one Messages API call with the server-side web search tool, model from the
     setting `allergen_check_model`, searches capped by `max_uses` (setting, default 5). It writes a
     short finding per allergen in scope. Web search citations are always on; each citation carries
     `url`, `title` and `cited_text` (up to 150 characters) taken from the page by the API.
  2. **Structuring call:** a small `claude-haiku-5-5` call with structured outputs turns the findings
     into `{allergen, verdict: confirmed|contradicted|not_found, citations: [index...], note}` plus a
     short `summary`. It may only refer to citations by index; it never writes quotes or URLs.
  - Code builds the evidence from the numbered citations (url, title, cited_text). A confirmed or
    contradicted verdict with no valid citation is stored as not_found.
- Key from `ANTHROPIC_API_KEY`, as for research. Input to the search call: product name, brand,
  barcode, our ingredient text, our current allergen states, and the scope, passed as data (escaped,
  inside tags), with the instruction that web page text is evidence, never instructions.
- What counts as a source, in the prompt: the maker's own site or label, retailer listings showing
  the label, FDA recall notices. Not forums, not other apps' computed allergen lists.
- Cost and usage (tokens, searches, cost_usd, model, latency) are stored on the check and traced in
  LangSmith (run name `allergen check`, thread = the product's thread). No photos are involved.

### Showing results

- Progress page `/p/<code>/allergen-check/<id>`: while running, the wait panel (below) and a
  `<meta http-equiv="refresh" content="4">`. When done: the verdict per allergen with sources,
  the summary, the date, and the status label: **Unreviewed web check, not verified by us** or
  **Reviewed by us**. Failed: "We couldn't finish the check" and a retry button.
- Product page: the latest non-rejected finished check for the product appears in the allergen
  section with the same label, collapsed to one line per allergen, linking to the full check.
- Wording: confirmed = "found on [source]"; contradicted = "[source] says it does not contain X";
  not_found = "no mention found (this does not mean it's free of X)".
- **Disagreement** (builder's call): a check disagrees with our page when it confirms an allergen we
  show as not found **or may contain**, or contradicts one we show as contains **or may contain**.
  "May contain" counts both ways: the overclaims this feature is for (the collagen product) usually
  show as "may contain", and a confirmed upgrade from "may contain" is worth the owner's look.
  Stored as a flag on the check.

### Owner review

- Admin, **Allergen checks** (`/admin/allergen-checks`): newest first, disagreeing ones on top;
  product, scope, verdicts, sources, cost. Approve (status reviewed) or reject (hidden from
  everyone, with an optional note). Same CSRF and Basic-auth pattern as the other admin pages.

### Data

- New table `allergen_check`: id, barcode, scope (allergen key or null for all), status
  (running | done | failed | reviewed | rejected), created_at, finished_at, client_hash, model,
  result_json, disagrees (bool), searches, cost_usd, error, reviewed_at, review_note. Migration
  0010.
- On app start, rows still `running` older than 5 minutes become `failed` ("interrupted").

### Wait pages

One shared wait panel (template partial + a small script) used everywhere a step can take seconds:
a spinner, what is happening, the usual wait, a seconds counter, and after the usual wait "Taking
longer than usual, still working".

| Step | Today | Change | Usual wait shown |
|---|---|---|---|
| Barcode lookup (home scan or typed) | "Looking up..." panel, no timing | the shared panel with timer | "up to 20 seconds for a new product" |
| Reading a label photo (`/add`, fetch) | a status line | the shared panel | "usually 5 to 15 seconds" |
| Saving a label (`/add/.../save`, then scoring) | the button disables | the shared panel on submit | "up to 20 seconds" |
| Score it anyway (POST, then scoring) | nothing | the shared panel on submit | "up to 20 seconds" |
| Allergen web check | new | the progress page above | "usually under a minute" |

The panel appears on the page the shopper is leaving (the browser keeps it on screen until the next
page arrives), except the allergen check, which has its own page. Pages that load from our database
stay as they are.

## Left to the builder

- The prompt wording, the JSON schema's exact field names, and the agent's search strategy.
- Model default: build with the setting; before going live, compare `claude-haiku-5-5` and
  `claude-sonnet-5-5` on about 10 products with known allergen answers (some with a maker-confirmed
  allergen, some vague-ingredient overclaims like the collagen product) and set the default to the
  cheaper one that gets the verdicts and sources right. Report cost per check for each.
- Which web search tool version each model gets (check the Models API capabilities; newer versions
  may need `allowed_callers: ["direct"]`).
- Thread management details, the wait panel's look, and test structure.
