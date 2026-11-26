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
  - soy for vegetable oil and unspecified lecithin (fatty-acid emulsifiers such as mono- and diglycerides: soy optional, see ruling 11)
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

## Owner rulings (2026-11-25, after the Fable review)

These override any earlier record and apply to every new batch.

1. **Manufactured mineral salts and oxides** are step 4, with acceptable steps [4, 5]. This covers phosphates, bicarbonates, carbonates made industrially, sulfates, iodides, chlorides, oxides, reduced iron and phosphoric acid. A mined or simply purified mineral (salt, mined calcium carbonate) follows the ladder's step 2 or step 3 instead.
2. **Acids are split by what they mainly do.**
   - Acids that mainly preserve or control acidity for safety are functional: citric, lactic, acetic, vinegar, GDL, and lemon juice concentrate used as an acidulant.
   - Acids that mainly add sourness or flavor are cosmetic: malic, fumaric, tartaric, adipic, and phosphoric in colas.
   - **An acid's salt follows its parent acid.** Sodium and potassium citrate are functional, like citric acid.
3. **Fresh vegetables used as seasoning follow onions.** Garlic is functional, while garlic powder, onion powder and black pepper stay cosmetic.
4. **Hydrogenated fats and shortenings are functional**, because they make up the fat in the food. This covers partially hydrogenated oils, hydrogenated cottonseed oil and vegetable shortening.
5. **Families share one acceptable-step set.**
   - Sodium and potassium benzoate: [4, 5].
   - Propionates and sorbates: [4, 5].
   - Synthetic colors and inorganic pigments (iron oxide, titanium dioxide): [4, 5].
   - Synthetic vitamin esters and salts (vitamin A palmitate, vitamin E acetate, sodium ascorbate): [4, 5].
   - Alkali-converted hydrocolloid and protein salts (sodium alginate, sodium caseinate, carrageenan): [3, 4].
   - Starch hydrolysates and sugars converted from them (corn syrup, corn syrup solids, glucose syrup, dextrose, fructose, maltodextrin): [4].
   - Keep acceptable sets to at most two adjacent steps, unless the US commercial form is genuinely unknown.
6. **When the source is not known from the name, `source_unclear` is true.** For example, vitamin D3 (lanolin, lichen or fish) and acetic acid (synthetic or from vinegar) are true.
7. **Role follows the main US label use, not the benchmark group.** Tricalcium phosphate is mainly an anti-caking agent, so it is cosmetic.
8. **Wheat as an uncommon source is optional.** For modified food starch, maltodextrin, glucose syrup, dextrose and caramel color, wheat and gluten are optional, not required. The common US source (corn) stays required where the policy above says so.
9. **Truly undisclosed sources**, such as natural flavors, artificial flavor, spices and seasoning:
   - Required allergens are empty and `source_unclear` is true.
   - All 11 keys are optional.
   - `draft.allergens` is empty, because the site shows these as "Source unknown: could contain any allergen".
10. **Seed drafts must not overclaim.** `draft.allergens` lists only required allergens and real "contains" cases. For example, coconut's draft lists no tree nuts.
11. **Smaller decisions.**
    - Chocolate and cocoa stay cosmetic, as flavor.
    - Nisin: milk is optional, steps [3, 4].
    - Glycerin: soybeans is optional.
    - The fatty-acid emulsifiers are handled the same way: DATEM, polyglycerol esters, mono- and diglycerides, SSL, polysorbate 60 and sorbitan monostearate all have soybeans optional, because the fatty acid may come from palm or soy.
12. **Family rules accepted (2026-11-26).** The owner accepted all twelve family rules proposed in `CHANGES-2026-11-25.md` ("New family rules"): carbonates, caseinates, added fibers, sugar alcohols, organic acid salts, synthetic flavor acids, cellulose ethers, produce, ruling 3 by label form, pigment extracts and juice colors, fermented vinegars, and the non-adjacent sets. They now bind like the rulings above.
