# IngredientsBuddy — Design

Date: 2026-11-25
Status: approved 2026-11-25

## Intent and the why

"Processed" and "ultra-processed" have become everyday worries, but the words
have no agreed meaning. The answer changes depending on who you ask. The
most-cited framework, NOVA, sorts foods by whether they were made
industrially. That puts plain supermarket wholemeal bread in the same group
as soda (NOVA 4). Experts applying NOVA to the same product also often
disagree.

The owner has a background in food and chemistry. They want a public tool
that gives a quick, easy-to-read and honest breakdown of a food product. The
tool is open about exactly what its words mean and about its own data. Its
processing score separates bread from soda, it shows NOVA alongside for
comparison, and every claim links back to sources.

Success: a member of the public scans a product's barcode and within seconds
sees what kind of food it is and how processed it is, on a scale they can
trace back to published definitions. They see how it compares to similar
products and whether it contains anything they've asked to avoid. A curious
reader can drill into each ingredient and its sources.

## Goals (first version)

- Accept a **barcode**, scanned with the phone's camera in the browser or
  typed in, for **US** food products.
- Identify the product's **food category** (e.g. "sandwich bread", "cola").
- Produce **our processing score** on a 1–4 scale, directly comparable to
  NOVA, and show **NOVA's group** alongside it, with a short note on why the
  two differ when they do.
- Show a **per-ingredient breakdown**: step on the source ladder, role
  (functional/cosmetic), one-line reason, source link, and review status.
- Show **nutrition stats against the category average**, e.g. "Added sugar
  12 g per 100 g, 4 g above the average for breakfast cereals."
- **Common allergens section** on every result: the US major allergens plus
  corn and gluten, each flagged, including ingredients *derived from* them
  (corn → dextrose, maltodextrin, corn syrup). Nothing about the user's own
  allergies is asked for or saved.
- Keep a **shared ingredient knowledge base**. Each ingredient is researched
  once, stored, and reused for every later scan. Name variants ("ascorbic
  acid", "vitamin C", "E300"/"INS 300") resolve to one entry.
- **Open data:** publish the ingredient knowledge base and derived data for
  anyone to download, in keeping with "show your work" (and as the Open Food
  Facts licence requires for derived data).
- A public **Definitions** page explaining every term, with examples, why it
  may matter for health, and references. Every result links to it.
- A public **Recent scans** page: a gallery of products already scanned, so
  visitors can see how it works before trying it.
- **Keep running costs as low as possible.**

## Non-goals (for the first version)

- **Photos of ingredient labels.** Barcode only for now. Label photos are the
  planned next step (a cheap vision model reads the label). The design keeps
  room for it: the scan pipeline takes "an ingredient list plus nutrition"
  regardless of where it came from.
- Markets outside the US, and labels not in English.
- A text-message or WhatsApp channel. Planned later: a short summary reply
  plus a link to the full result on the website.
- User accounts, logins, or scan history per person.
- Non-food products (cosmetics, supplements, medicines).
- Ratings of overall healthiness or diet advice. The tool describes processing,
  composition and comparisons; it does not tell people what to eat.
- Native mobile apps.

## Anti-goals (would make this a failure even if it works)

- **A missed allergen.** The allergens section must never present "not found" as
  "safe". When an ingredient's source is unknown or ambiguous (e.g.
  "starch", "natural flavors", "vegetable oil"), it is flagged as *possibly
  containing* the allergen. Every allergens section carries a plain reminder
  to check the physical package. When in doubt, flag.
- **Scores that look arbitrary.** The score must be reproducible: the same
  ingredient list always produces the same score, and every score traces to
  written rules. The AI never decides the score directly.
- **Unreviewed AI claims presented as expert judgement.** Anything the owner
  hasn't reviewed is visibly marked as such.
- **Fake precision.** No made-up percentages. Where data is missing
  (ingredient amounts are never on US labels; some products lack an added-
  sugar figure), the result says so instead of guessing.
- **Exposing who scanned what.** Public pages show products, never people.

## Constraints

- Hosted on **AWS Lightsail**, using the **Claude API** (Anthropic, direct)
  for AI work (owner's choice, revised 2026-11-25 from Bedrock to cut cost and
  setup). The API key comes from the environment (`ANTHROPIC_API_KEY`), never
  hardcoded. All AI calls sit behind one small interface so a later move to
  Bedrock (or another provider) replaces one class.
- **Cost-minimised.** Target a small fixed monthly bill (roughly $5–15 for
  hosting) plus pay-per-use AI that is avoided wherever possible.
- Mobile-first website; barcode scanning must work in a phone's browser,
  including iPhone Safari (which lacks the built-in BarcodeDetector API, so a
  JavaScript decoding library is needed).
- **Product data comes from Open Food Facts** (free, open). Coverage of US
  products is good but incomplete: some barcodes won't be found, and some
  products lack an ingredient list or nutrition. Barcode-only means those
  scans can't be scored in the first version.
- **US labels:** ingredients are listed in descending order by weight with no
  amounts, so position is the only proportion signal and is approximate.
  Nutrition is given per serving; Open Food Facts usually also provides per
  100 g. Use per 100 g where available, otherwise convert using the serving
  size, otherwise omit the stat. US labels show **added sugars** separately,
  so "added vs total sugar" can be shown when the data has it.
- **Open Food Facts licence (ODbL):** attribution is required on result pages
  and the about page. Derived databases (category averages, copied product
  data) must be offered under the same open licence. The owner has chosen to
  publish the ingredient knowledge base openly as well.

## Approaches considered

1. **One app + one database (chosen).** A single web app on a small
   always-on AWS server, with one Postgres database holding ingredients,
   vector similarity search (pgvector), products, scans and category
   averages. Simplest to build and reason about; runs locally for
   development; portable off AWS. Cost: a small fixed monthly bill.
2. **Fully serverless** (Lambda, pay-per-use storage, a separate vector
   store). Near-$0 when idle and scales automatically, but more AWS pieces
   to wire together, and category averages across thousands of products are
   awkward without a real database. Not chosen.
3. **Bedrock Agents + Knowledge Bases.** Less code, but the default vector
   store behind Knowledge Bases (OpenSearch Serverless) costs hundreds of
   dollars a month, and the managed agent pushes the scoring towards the AI,
   which breaks the "score comes from written rules" anti-goal. Dropped.

The owner picked approach 1, with an instruction to reduce cost wherever
possible.

## The scoring model (decided with the owner)

Scoring asks two questions about each ingredient, then combines the answers.

### Question 1 — How far is this ingredient from its source? (the ladder)

| Step | Meaning | Examples |
|---|---|---|
| 1 | Unchanged | water, fresh fruit/veg, eggs, milk |
| 2 | Physically changed (milled, pressed, dried, fermented, cooked) | whole wheat flour, yeast, salt, cold-pressed oil, cheese |
| 3 | Extracted or refined | sugar, starch, protein isolates, refined oils |
| 4 | Chemically modified | modified starch, hydrogenated/interesterified fats, maltodextrin |
| 5 | Synthesised (made from scratch in a lab, no close natural counterpart in that form) | artificial sweeteners, synthetic colors, polysorbate emulsifiers |

### Question 2 — What is it doing in the product? (the role)

- **Functional:** preservation, food safety, leavening, acidity control for
  safety, nutrient fortification.
- **Cosmetic:** color, flavor, sweetness, texture/mouthfeel, appearance.

Cosmetic ingredients weigh more heavily. They are the hallmark of foods
engineered for appeal rather than for keeping or safety. The same substance
can have a different role in different products (e.g. citric acid as
preservative vs flavor). Role is stored per ingredient *with a default*.
*(Designer's call)* Overrides come only from written rules: the scoring
configuration may hold per-category role overrides (e.g. "citric acid in soft
drinks → cosmetic"), editable by the owner. The AI never sets a role during a
scan.

### Combining into the product score (1–4, comparable to NOVA)

The product score is calculated by deterministic code from the per-ingredient
ladder steps, roles, and list positions (earlier ingredients weigh more).
It is shown on the same 1–4 scale as NOVA so a result can read
**"NOVA 4 · Ours 2"**. *(Designer's call)* When Open Food Facts has no NOVA
group for a product, we compute one with Open Food Facts' published NOVA
rules and label it **"NOVA (estimated)"**.

Worked examples the rules must reproduce:

- **Whole wheat bread** (whole wheat flour, water, yeast, salt, trace
  ascorbic acid as a functional dough conditioner) → **Ours 2**, NOVA 4.
- **Cola** (carbonated water, high fructose corn syrup, caramel color,
  phosphoric acid, natural flavors, caffeine) → **Ours 4**, NOVA 4.

**Left to the owner, with the builder's help:** the exact weights and
thresholds. The builder implements the rules as a single, versioned,
data-driven configuration (not scattered code). The owner tunes it against
a set of reference products, and those products become regression tests.
Each stored result records which rules version produced it. Changing the
rules re-scores all saved products from stored data, with no AI calls.

## How it works

### The scan flow

1. **Capture (in the browser).** The user points the camera at the barcode
   (decoded in the browser, free, no AI) or types the number in. Only the
   barcode number is sent to the server, never an image.
2. **Look up the product.** Check our own `products` table first (repeat
   scans cost nothing). Otherwise fetch it from Open Food Facts: name,
   category, ingredient list, nutrition, allergens/traces fields, and NOVA
   group. Cache it.
3. **Not found, or no ingredient list:** say so plainly, invite the user to
   add the product to Open Food Facts (link to their app/site), and record the
   barcode on a "wanted" list so it's re-checked later and the owner can see
   what people are looking for.
4. **Split and normalise** the ingredient list into individual ingredients
   (handling sub-lists such as "enriched flour (wheat flour, niacin, …)",
   "contains 2% or less of:", and parenthetical notes). Open Food Facts'
   own parsed ingredient list may be used as a starting point.
5. **Resolve each ingredient against the knowledge base:**
   - Exact match on the normalised name or a stored alias → reuse.
   - Otherwise vector similarity search over stored names/aliases. A close
     match (above a tuned threshold) is reused and the new name saved as an
     alias. A borderline match may get a cheap AI yes/no confirmation
     (Claude Haiku 5.5).
   - Otherwise it's **new**: research it (below), store it, and continue.
6. **Score** with the rules engine. **Compare** nutrition with the category
   averages. **Check** the common allergens.
7. **Save** the result (for the Recent scans page and so repeat scans are
   free), and show it.

Cached products are re-fetched from Open Food Facts after 90 days, and every
result shows "data last checked <date>".

### Researching a new ingredient

A stronger model (Claude Sonnet 5.5 via the Claude API) drafts a structured record:
canonical name, aliases (including INS/E-number), ladder step with reasoning,
default role, **source materials** (e.g. maltodextrin → corn, wheat, potato,
tapioca), allergen links, a one-line plain-English description, and
reference links. The output follows a fixed schema and is validated before
storing. The record is published immediately and marked **"not yet
expert-reviewed"**.

Reference sources should be authoritative and checkable, with US sources
preferred: FDA's Substances Added to Food inventory and GRAS notices, the
eCFR (21 CFR), Codex INS listings, the Open Food Facts additives taxonomy,
and peer-reviewed papers. *(Designer's call)* The model may only cite
URLs on an allow-list of trusted domains, and our code checks each link
answers before storing it. Links must not be invented; an unverifiable link
is dropped.

### Seeding the knowledge base (cost reducer)

Before launch, pre-load (decided with the owner) **the food additives plus
the few thousand most common ingredients in US products**. Frequency comes
from the Open Food Facts US data. Seeding uses the Claude API's **Message Batches**,
which are half the price of normal calls. **Before running the seed, the
builder estimates its cost from a small sample run and shows the owner for a
go-ahead.** Most real scans then hit stored ingredients and need no research
at all.

### Owner review

A private, password-protected admin page shows:
- ingredients by status (unreviewed first, then most-scanned first). The
  owner can edit any field (step, role, sources, aliases, references,
  wording) and mark it **reviewed**. Edits re-score affected products
  automatically.
- the "wanted" list of barcodes that couldn't be scored.
The admin page is the only authenticated part of the site.

### Category averages

Built offline from the Open Food Facts data export, **US products only**: for
each category with enough products, store averages (and ideally medians and
spread) per 100 g for the nutrients shown, e.g. calories, total sugar, added
sugar, fat, saturated fat, sodium, fiber and protein. Refreshed occasionally
by a script, not live.

### Common allergens

Every result has a fixed **Common allergens** section *(owner's decision,
revised 2026-11-25: nothing is asked for or saved)*. It lists the US major
food allergens (milk, eggs, fish, shellfish, tree nuts, peanuts, wheat,
soybeans, sesame) plus corn and gluten. Matching uses each ingredient's stored
**source materials** and allergen links, not just its name, plus Open Food
Facts' `allergens` and `traces` fields (which carry "contains" and "may
contain" statements). Results use three states: **contains**, **may contain
/ source unclear**, and **not found in listed ingredients (always check the
package)**. There is never a "safe" state.

*(Designer's call)* Each allergen carries its synonyms and source materials
(gluten → wheat, barley, rye, malt; corn → maize, dextrose, maltodextrin,
corn syrup). Allergens found ("contains") or possible ("may contain") are
listed first; the rest are grouped as "not found in listed ingredients".
No custom entries in this version.

### Open data

*(Owner's decision; details are the builder's.)* A public download page
offers the ingredient knowledge base (including review status and rules
version) and the category averages under ODbL, refreshed regularly (e.g. a
weekly export served from the site itself). The rules configuration is published too, so anyone
can check how scores are calculated.

## What the user sees

### Result page (mobile)

```
 Brand X Whole Wheat Bread               [sandwich bread]
 ┌───────────────────────────────────────────────┐
 │  Ours 2  ·  NOVA 4      What's the difference? │
 └───────────────────────────────────────────────┘
 Common allergens   (always check the package)
   ⚠ Contains: wheat, gluten
   ? May contain: none
   Not found in listed ingredients: milk, eggs, fish, shellfish,
     tree nuts, peanuts, soybeans, sesame, corn

 Compared with other sandwich breads (per 100 g)
   Added sugar  3 g    2 g below average
   Sodium       450 mg about average
   Fiber        7 g    2.5 g above average

 Ingredients
   Whole wheat flour  step 2 · functional        ✓ reviewed
   Water              step 1
   Yeast              step 2 · functional        ✓ reviewed
   Salt               step 2 · functional
   Ascorbic acid      step 3 · functional (dough conditioner)  ◌ not yet reviewed
   (tap any ingredient for its reason and sources)

 Data last checked Nov 25, 2026
 How we score · Definitions · Open data · Product data: Open Food Facts (ODbL)
```

### Other pages

- **Home:** a scan button, a box to type a barcode, and a short explanation;
  links to Definitions and Recent scans.
- **Definitions:** each term (processed, ultra-processed, each ladder step,
  functional vs cosmetic, how the score is combined, what NOVA is and how we
  differ), with examples, why it may matter for health, and references.
  Written by the owner. The builder provides the page and structure, and the
  owner provides the wording.
- **Recent scans:** one card per product (refreshed, not per scan), newest
  first, linking to its result page. No information about who scanned.
  All products come from Open Food Facts by barcode, so no moderation is
  needed in this version.
- **Ingredient page:** the full stored record for one ingredient, public, so
  results can link to it.
- **Open data:** download links and licence.

## Cost plan

- **Hosting:** one Lightsail instance (a fixed monthly bundle including
  storage, data transfer and a static IP; 2 GB memory plan to start), running
  the app **and** Postgres with pgvector on the same machine rather than a
  managed database. Lightsail's automatic daily snapshots are the backup, so
  no AWS keys live on the server. Expected roughly $10–15/month.
- **AI is the last resort, in this order:** our products table → Open Food
  Facts → stored ingredients (exact, then vector) → AI. Repeat scans of a
  product cost nothing. Barcode-only means there are no vision-model costs at
  all in this version.
- **Cheapest model that works:** Claude Haiku 5.5 for borderline yes/no
  alias checks; Claude Sonnet 5.5 only for researching a genuinely new
  ingredient.
- **Embeddings:** a small open embedding model running on the server (no
  per-call fee). Expected traffic is low at launch, so one small instance is
  assumed to be enough *(designer's call)*.
- **Batch mode** for seeding and bulk re-research. **Prompt caching** for the
  fixed instructions sent with every research call.
- **Usage cap:** with barcode-only, the only per-scan AI cost is researching
  new ingredients. A global daily spending ceiling stops new research once
  reached; scans then show any unresearched ingredient as "pending research"
  and score with what's known, saying so. A per-device/IP rate limit on
  scans guards against abuse. The exact numbers are to be set later with the
  owner. The builder makes them configurable.

## Technology (builder's calls, stated for review)

- **Python + FastAPI**, server-rendered HTML with a little JavaScript for the
  camera and barcode decoding. Python suits the data work (Open Food Facts
  import, averages) and local embeddings.
- **Postgres + pgvector** on the same instance.
- **Claude API** via the official `anthropic` Python SDK, key from
  `ANTHROPIC_API_KEY`, behind an `IngredientLLM` interface (Bedrock later
  means adding one class).
- Model IDs and all limits in configuration, not code.

## Decided with the owner

- Website first; text-message channel later.
- **Barcode only** for the first version; label photos next.
- **US products, English.**
- AWS Lightsail, Claude API (Bedrock as a later upgrade), approach 1,
  minimise cost.
- Two-question scoring (ladder + role), output on NOVA's 1–4 scale, NOVA
  shown alongside.
- New ingredients: AI's call shown immediately, marked "not yet
  expert-reviewed"; the owner reviews over time.
- Results identify the food category and compare stats with similar
  products.
- A fixed common-allergens section on every result; nothing about the
  user's allergies is saved.
- Public Recent scans gallery.
- Upfront, referenced definitions of every term.
- **Open data:** the knowledge base is published openly.
- **Seed** additives plus common US ingredients, after a cost estimate.

## Left to the builder

- Exact scoring weights and thresholds (as configuration, tuned with the
  owner against reference products).
- The vector-match threshold and when a borderline match gets an AI check.
- Ingredient-list parsing details.
- Whether research verifies references via web fetch or a curated source list
  (links must never be invented).
- Open-data export format and schedule.
- Page styling.
- Minimum product count for a category average to be shown.
