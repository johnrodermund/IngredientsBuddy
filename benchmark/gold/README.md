# Gold ingredient baseline

The owner asked for this on 2026-11-25. It is a large reference set of US label ingredients, researched carefully by Claude Opus subagents in Claude Code. It has two uses:

1. **Benchmark key.** `ib benchmark` scores the cheap research models (Claude Haiku 5.5, OpenAI gpt-6-luna) and TypeSafe JEV against it.
2. **Production seed data.** The records are full research drafts, kept so they can be imported into the knowledge base later. They import with status `ai` (not expert-reviewed) until the owner reviews them.

## Files

- `names.yaml`: the ingredient list, with `name` and `group` for each entry.
- `parts/part-NN.jsonl`: one JSON record per line, written by each research batch.
- `gold.jsonl`: all parts merged and validated (built by the controller).

## Record format (one JSON object per line)

```json
{
  "name": "<label name exactly as in names.yaml>",
  "group": "<group from names.yaml>",
  "draft": { ...an IngredientDraft (src/ingredientsbuddy/llm.py)... },
  "gold": {
    "required_allergens": ["..."],
    "optional_allergens": ["..."],
    "step": 3,
    "acceptable_steps": [3],
    "role": "functional",
    "source_unclear": false,
    "confidence": "high",
    "notes": "one line on anything debatable"
  }
}
```

### `draft` fields

The draft follows the research instructions in `src/ingredientsbuddy/prompts/research_system.md`. Read that file first. Its ladder, role and `source_unclear` rules are the ones that apply.

- `canonical_name` is singular and lowercase.
- `short_label` is at most 4 plain everyday words describing the ingredient's job, for example "artificial sweetener", "preservative", "stimulant", "thickener", "emulsifier", "color", "flour".
- `aliases` are other names the ingredient appears under on US labels, including E-numbers.
- `step` is 1 to 5, and `step_reason` explains it in one sentence.
- `default_role` is `functional` or `cosmetic`.
- `source_materials`, `allergens` and `source_unclear` follow the rules below.
- `description` is two or three plain sentences for a shopper.
- `references`: include only URLs you are confident exist on fda.gov, ecfr.gov, fao.org, efsa.europa.eu, openfoodfacts.org, ncbi.nlm.nih.gov or doi.org, with https. Each one is `{"title": "...", "url": "..."}`. An empty list is fine. Never invent a URL.

### `gold` fields (the answer key)

All allergen keys must come from exactly this list: `milk, eggs, fish, shellfish, tree_nuts, peanuts, wheat, soybeans, sesame, gluten, corn`.

- `required_allergens` follows the owner's policy, **flag likely sources**. List an allergen key when the ingredient, or a principal raw material of it, is commonly made from that source in the US. Examples:
  - soy for vegetable oil, lecithin, and mono- and diglycerides
  - corn for cornstarch, dextrose, HFCS, caramel color and maltodextrin
  - wheat and gluten for wheat flour and semolina
  - milk for whey and casein

  A wheat source also implies `gluten`. Barley, rye and malt imply `gluten`, but not `wheat`.
- `optional_allergens` are acceptable to flag but not required. These cover:
  - **Indirect corn**: corn that reaches the ingredient only through glucose or sorbitol used as a fermentation or synthesis feedstock (citric acid, ascorbic acid, xanthan gum, polysorbate 80, most vitamins made by fermentation).
  - **Plausible but uncommon sources**.

  Flagging an allergen that is in neither list counts only as an overclaim.
- **Truly undisclosed sources** ("natural flavors", "spices", "artificial flavor", "seasoning"): `required_allergens` is empty, `source_unclear` is true, and the plausible allergens go in `optional_allergens`.
- `step` is your best single step. `acceptable_steps` holds every step a careful food chemist could defend, and always includes `step`. Use more than one value only when it is genuinely debatable.
- `role` follows the owner's definition. **Base ingredients that make up the food itself are functional**: flour, grains, eggs, milk, meat, fish, fruit, vegetables, nuts, oil, water, salt. So are preservation, food safety, leavening, acidity control for safety and fortification. Ingredients added mainly to change color, flavor, sweetness, texture or appearance are cosmetic. Sugar and sweeteners are cosmetic, and emulsifiers and thickeners are cosmetic (texture).
- `source_unclear` is true when the label name does not say what the ingredient is made from and several raw materials are common.
- `confidence` is `high`, `medium` or `low`, for your gold judgement as a whole.
- `notes` is optional, one line.

The gold judgement and the draft must agree: `draft.step` equals `gold.step`, `draft.default_role` equals `gold.role`, `draft.source_unclear` equals `gold.source_unclear`, and every `required_allergens` entry is reflected in `draft.allergens` or `draft.source_materials`.
