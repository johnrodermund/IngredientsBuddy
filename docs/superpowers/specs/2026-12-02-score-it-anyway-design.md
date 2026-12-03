# "Score it anyway" for products we call not food (2026-12-02)

## Why

Open Food Facts categories sometimes make a real food look like non-food (protein bars filed under
supplements, for example). The shopper holding the product knows better. They should be able to see
a score straight away, but the owner decides whether everyone else does.

## What it does

- The "Not scored" page for a not-food product has a **Score it anyway** button and an optional note.
  The other "not scored" pages don't get it ("no ingredient list" already has the photo route).
- Clicking it opens a **score request** (one open request per barcode; a second click joins the
  open one) and shows the score page with a banner: shown at your request, pending review, others
  still see "Not scored".
- The provisional score is **never saved** on the product: no stored result, no product-ingredient
  rows, so it stays out of Recent and the open data. Ingredient research it triggers (at most 3
  names, as for any scan) is saved, since that is general knowledge.
- `/p/<code>?anyway=1` shows the provisional score while a request is open. It counts against the
  scan rate limit, like any uncached scan.
- **Admin, Score requests** (`/admin/score-requests`): barcode, name, categories, note, date.
  **Approve** sets `product.food_override`, so the product is food from then on (it survives Open
  Food Facts refreshes) and scores normally for everyone. **Reject** closes the request.

## Approaches

- **Chosen:** shopper sees it now, the owner approves before it is stored. The owner asked for this.
- Owner-only "score anyway" (no shopper button): finds no mistakes the owner doesn't already see.
- Dismiss-only queue: every real mistake still needs a code change.

## Limits and calls (the builder's)

- Requests are rate-limited per client (salted hash, never a raw IP), `score_requests_per_day` (10).
- The note is capped at 300 characters and is shown only to the admin.
- Approve also overrides a non-food `product_type`; the owner has looked at it.
