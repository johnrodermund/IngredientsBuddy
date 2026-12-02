# One LangSmith thread per barcode; allergen summary under the score

Approved in conversation on 2026-12-02 (small change: short design).

## Why
- Follow one product end to end in LangSmith: scan → not found → photo read → saved → approved.
- Shoppers see allergens without scrolling past the ingredient list.

## Tracing
- Every root run for a product carries `metadata.thread_id = thread_key(barcode)`: digits,
  zero-padded to 13, so a UPC-A scan and its stored EAN-13 form share one thread.
- Roots: `scan`, `label read`, `label saved`, `submission approved`, `submission rejected`.
- `Open Food Facts lookup` and `USDA lookup` are child steps (result: found / not found /
  no ingredients / failed), recorded only inside an open trace, so page views make no stray traces.
- The label read records the code, photo count, model, token counts, label/readability flags and
  the HTTP status. Never the photos, never the label text (the response body), never what the
  shopper typed. The Anthropic client for labels stays unwrapped.
- Background retry research stays in its own traces (no single product).
- Approaches: (a) thread metadata on root runs (chosen, LangSmith's own thread grouping);
  (b) one long-lived parent run across requests (rejected: runs span days and separate HTTP
  requests); (c) trace the label client with hidden inputs (rejected: one setting away from
  storing photos).

## Allergen summary
- `_allergen_summary.html`, included between the score box and Ingredients, built from the same
  groups as the full `#allergens` section: "Contains: … · May contain: …", "some ingredients not
  yet checked" when any are unchecked, and a "See allergen details ↓" link to `#allergens`.
- With nothing found it still shows ("No common allergens found in listed ingredients"), so a
  missing line is never read as safe. Ingredient names stay in the full section.
