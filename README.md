# IngredientsBuddy

Scan a US food barcode and see how processed the product is, what each ingredient is and where it comes from, how its nutrition compares with similar foods, and which common allergens it contains.

Live at **https://ingredientsbuddy.com**. No accounts, and nothing about a visitor's own allergies is stored.

## What it does

- **Processing score.** A 1 to 4 score for the product, shown beside its NOVA group with a note when the two differ.
- **Ingredient breakdown.** For every ingredient: what it is made from, whether its role is functional or cosmetic, the reason, a source link and whether a person has reviewed it.
- **Nutrition and allergens.** Nutrition against the average for the food's category, and a fixed list of common allergens, including ones that come from derived ingredients (corn in dextrose, for example).
- **Allergen web check.** A shopper can ask for a product's allergens to be double-checked on the web. Each one comes back as confirmed, contradicted or not found, with the source link and the quoted line. Results stay marked "unreviewed" until the owner approves them.
- **Products it does not know.** A shopper can add a missing product from photos of the label, with or without a barcode. A model reads the photos, the shopper checks the text, and the product is marked as unreviewed until the owner reviews it.

## How the AI parts are kept in check

- **Research once, reuse.** Each new ingredient is researched by a model once and saved to a shared knowledge base, so a scan of known ingredients makes no model calls.
- **Two model families.** The knowledge base was seeded by an OpenAI model and a Claude model. Where they disagreed, the entry went to a human review queue.
- **Strict output schemas.** Model output that does not match the schema is rejected.
- **Evidence or nothing.** The allergen check must quote the line that supports each finding.
- **Label text is data.** Text read from a shopper's photo is never treated as instructions.
- **Spend limits.** A daily spend ceiling and per-visitor rate limits. The seed run researched 1,319 ingredients for $0.88.
- **Tracing.** Every model call is traced in LangSmith under one thread per barcode ([docs/langsmith-tracing.md](docs/langsmith-tracing.md)).
- **A gold set.** 500 hand-checked records in `benchmark/gold` for measuring research quality.

## How it is built

- Python 3.13, FastAPI, server-rendered pages, Postgres with pgvector, Alembic migrations.
- One AWS Lightsail instance running Docker Compose: Postgres, the app and Caddy for TLS.
- Nightly database backups, and no client IP addresses logged or stored.
- About 930 tests.

Product data comes from [Open Food Facts](https://world.openfoodfacts.org) (Open Database Licence) and USDA FoodData Central.

## Run and deploy

Settings are read from the environment; copy `.env.example` and fill it in. No keys or passwords are in this repository.

[deploy/README.md](deploy/README.md) covers the full setup: creating the instance, the environment file, building the category averages, seeding the knowledge base, backups and updates.

The tests need the development database from `compose.yml` and run on Linux or WSL:

```
docker compose up -d db
uv run pytest
```

## How it was made

The first version went live two days after the first commit (25 and 26 November 2026). I directed AI coding agents (Claude Code) and spent my own time on the design, the review and the evals. The designs and plans for each feature are in [docs/superpowers](docs/superpowers).
