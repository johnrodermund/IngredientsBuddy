# Products with no barcode

Date: 2026-12-03. Size: project (full design).

## Intent

Shoppers have food with an ingredient list but no barcode: sauces from a local maker, deli and bakery
items, farmers' market jars, things bought loose. Today the app can only start from a barcode, so these
can't be scored. This adds "No barcode? Scan the ingredients": the shopper photographs the ingredients
panel, the app reads it the way the add flow already does, the shopper names the product, and gets a
score. The product is then saved, so the next person who scans the same label finds it instead of adding
a duplicate.

Why (owner's words): "there needs to be an option for scan food with no barcode (i have sauces and other
things with ingredients but no barcode)".

## What the owner decided (in this conversation)

- **Open to everyone**, not only the owner.
- **The shopper gives the product name**.
- **The product is stored under an ID made from its ingredients**, "so if we scan the same thing the same
  id is created and found". Refined in conversation and approved ("Yes, write it up"): the ID comes from
  the *cleaned ingredient names*, not the raw label text (raw text differs between photos), plus a
  near-match fallback that asks the shopper "Is this *X*?".
- Flow, review and privacy follow the existing label-photo add flow
  (`2026-12-01-label-photo-submissions-design.md`): photos are cropped on the phone, read by Claude Haiku,
  never stored or traced; the shopper checks the text before saving; the result shows straight away as
  "not yet reviewed"; the owner approves or rejects it in the existing submissions queue.

## Goals

1. From the home page, a shopper with a no-barcode product gets a score in one short flow (photo, check
   text, name, score), on iPhone Safari and Android Chrome.
2. Scanning the same label again finds the saved product: the same ingredient names give the same ID,
   and a label that read slightly differently is offered as a likely match.
3. Two different products are never merged without a person saying yes.
4. The owner reviews these like any other shopper submission.

## Non-goals

- Searching for a product by name. Shoppers find a saved product by scanning its label again (or from
  Recent scans once it is approved).
- Attaching a barcode to a no-barcode product later, or merging two no-barcode products. (The owner can
  reject a duplicate.)
- Sending anything to Open Food Facts.

## Anti-goals (failure even if it "works")

- An ID that could ever equal a real barcode, so that a barcode scan opens a no-barcode product or the
  reverse.
- Silently showing product A's score for product B because their ingredient lists match (e.g. two brands
  of "tomatoes, vinegar, salt").
- Storing or tracing a photo, or putting unreviewed names into the shared ingredient database (same rule
  as the add flow).

## Constraints

- Reuse the add flow's pieces: `labels.read_label`, the signed draft between reading and saving, the
  check form, `submissions.save_submission` and the admin queue, the wait panels, and the same limits
  (`label_reads_per_hour=6`, `label_saves_per_day=10` per client hash).
- Products are keyed by `product.barcode` (text primary key) everywhere: product page, tracing threads,
  score requests, allergen checks. A no-barcode product uses the same column with its own ID, so all of
  those work without new tables.

## Approaches

Considered:

1. **Hash of the raw label text.** Simple, but two photos of the same jar rarely give identical text
   (line breaks, punctuation, a misread letter), so the same product would get a new ID almost every time.
   Rejected.
2. **Hash of the cleaned ingredient names, plus a near-match question (chosen).** The names are parsed
   and normalized the way scans already do it, so photo noise mostly disappears; what's left (one name
   read differently or missed) is caught by comparing name sets with saved no-barcode products and asking
   the shopper.
3. **A random ID, matched only by the name the shopper types.** Names are typed differently by
   different people ("Mom's BBQ", "moms bbq sauce"), so re-finding would rely on fuzzy name search.
   Rejected as the main key; the typed name is still used as a secondary match signal.

## Design

### The ID

- Parse the checked ingredient text with `parsing.parse_ingredients`, take the top-level names,
  `normalize_name` each, drop empties, de-duplicate, sort, join with `|`, SHA-256, keep the first 12 hex
  characters: `nb-3f9a1c2b7d4e`.
- Sorted so a reordered read gives the same ID. Top-level only, so a missed sub-ingredient in brackets
  doesn't change it.
- The `nb-` prefix can't be a barcode (barcodes are digits only), so the two never collide.
- When the shopper says a matching product is a *different* product, the new one gets the next free
  suffix: `nb-3f9a1c2b7d4e-2`, `-3`, ...
- The sorted name list is stored on the product (new column `product.ingredient_names text[]`, set only
  for no-barcode products) for near-matching.

### The flow

1. **Home page**: a "No barcode? Scan the ingredients" link under the scanner, to `/add/no-barcode`.
2. **Photos**: the add page as it is today (ingredients panel required, nutrition and front optional),
   with copy that doesn't mention a barcode. Same consent line and cropping.
3. **Check page**: the add flow's check form, with **Product name** required (prefilled from the front
   photo when the reader found one; the add flow's existing 200-character cap) and brand optional. Category as today.
4. **Match step** (on save, before anything is stored): look for saved no-barcode products that are
   - the exact ID, or
   - near: Jaccard similarity of the name sets ≥ 0.8, or the same normalized product name.

   If any are found, show up to 3 as "Is it one of these?" with name, brand, first ingredients and a
   reviewed/unreviewed label. "Yes, this one" opens that product's page; nothing is saved. "No, it's a
   different product" saves a new product (suffixing the ID if it collided). With no candidates, save
   straight away.
5. **Save**: `save_submission` stores the product (`source="user"`, `product_type="food"`) and a pending
   `LabelSubmission`, skipping the "barcode must be wanted" rule for `nb-` IDs. The shopper lands on
   `/p/nb-...` with the score, marked "from a shopper's photo, not yet reviewed".

   - Two saves racing for the same new ID must never fill each other's row (today's insert-or-fill is
     for barcodes only): for `nb-` IDs a conflict takes the next free suffix instead.
   - The ID is fixed once created. If the owner edits the ingredients in review, `ingredient_names` is
     recomputed so near-matching uses the current list, but the ID and URL stay the same.

### Everywhere a barcode was assumed

- `/p/{code}` accepts `nb-` IDs (pattern `^nb-[0-9a-f]{12}(-[0-9]+)?$`) and never calls Open Food Facts
  or USDA for them; an unknown `nb-` ID is a 404.
- The product page shows "No barcode" where it shows the barcode.
- The allergen web check works on them; its prompt leaves out the barcode line.
- Score it anyway doesn't apply (they're always food).
- Recent scans and the open-data download leave them out until approved, as for any submission.

### Owner review

The existing submissions queue, with a "No barcode" tag. Approve runs the normal research and makes the
product public; reject deletes the product (it's `source="user"`, so `reject` already does that).

### Limits and abuse

Same per-client limits as the add flow. The match step costs nothing (no AI call). Product name and brand
are trimmed and length-capped, and shown escaped.

## Left to the builder

- How the add routes are shared between `/add/{code}` and `/add/no-barcode` (one handler with an optional
  barcode, or two thin routes).
- Exact copy on the match page, within the meaning above.
- Whether the Jaccard threshold lives in config (default 0.8).

## Calls I made (owner can overrule)

- Near-match threshold 0.8, at most 3 candidates shown.
- Exact ID matches are still confirmed by the shopper, never opened automatically, because two brands can
  share an ingredient list.
- No name search in this version.
- Rejecting a no-barcode submission deletes the product, as for other shopper-created products.
