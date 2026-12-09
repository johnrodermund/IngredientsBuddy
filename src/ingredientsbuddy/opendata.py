"""Open data export: the one place that decides which ingredient, product and category fields are public.

Both the downloadable zip and the live `/open-data/*.json` routes use `serialize_ingredients` and
`serialize_category_averages`, so the field lists exist once. Products (ODbL share-alike, Ruling
R28) are exported with the fields copied from Open Food Facts and our result, but never when they
were fetched or scanned: `reviewed_at` is the only timestamp in the export. Product sources
(`serialize_product_sources`) and reviewed origin claims (`serialize_product_origins`) are exported
for the same products only. The growing-regions table (`serialize_growing_regions`) is exported
with a note saying it is an unverified draft while `growing.DRAFT` is set.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ingredientsbuddy import growing, origin_checks
from ingredientsbuddy.models import (
    CategoryAverage,
    Ingredient,
    IngredientAlias,
    Product,
    ProductIngredient,
    ProductIngredientSource,
    ProductOriginClaim,
)
from ingredientsbuddy.submissions import visible_clause
from ingredientsbuddy.scoring.engine import DEFAULT_RULES
from ingredientsbuddy.scoring.nova import DEFAULT_MARKERS
from ingredientsbuddy.source_checks import claim_current, latest_checks
from ingredientsbuddy.types import IngredientInfo

DEFAULT_OUT_DIR = Path(__file__).parent / "web" / "static" / "open-data"
ZIP_NAME = "ingredientsbuddy-open-data.zip"
CATEGORY_COLUMNS = ["category_tag", "label", "product_count", "stats_json"]
# Product fields copied from Open Food Facts. fetched_at and last_scanned_at are never exported:
# they would show when someone scanned a product.
PRODUCT_OFF_FIELDS = (
    "name",
    "brand",
    "off_categories",
    "ingredients_text",
    "nutriments",
    "serving_quantity",
    "allergens_tags",
    "traces_tags",
    "nova_group",
    "product_type",
    "image_url",
)
# Product place lists copied from Open Food Facts; exported as lists, empty when we have none.
PRODUCT_PLACE_FIELDS = ("origins", "manufacturing_places")
GROWING_REGIONS_ABOUT = (
    "Typical growing regions: where each source crop is usually grown. Says nothing about any one product."
)
# Emitted only while `growing.DRAFT` is set.
GROWING_REGIONS_NOTE = (
    "A draft written from public production statistics; the places and years have not "
    "been checked against the cited statistics yet, so they are not verified."
)
_README_GROWING_LISTED = {
    True: "Where each source crop is usually grown (a draft, not\n"
          "                          verified; says nothing about any one product).",
    False: "Where each source crop is usually grown (says nothing\n"
           "                          about any one product).",
}
_README_GROWING_DRAFT = (
    "This table is a draft: its places and years have not\n"
    "been checked against the cited statistics yet, so it is not verified. "
)


def growing_regions_note() -> str:
    """The note of growing-regions.json: what the table is, plus the draft note while it is one."""
    return f"{GROWING_REGIONS_ABOUT} {GROWING_REGIONS_NOTE}" if growing.DRAFT else GROWING_REGIONS_ABOUT


def readme(exported: str) -> str:
    """README.txt; its growing-regions lines say "draft" only while `growing.DRAFT` is set."""
    return README_TEMPLATE.format(
        exported=exported,
        growing_listed=_README_GROWING_LISTED[growing.DRAFT],
        growing_draft=_README_GROWING_DRAFT if growing.DRAFT else "",
    )
# Keys dropped from our stored result: data_checked_at is the product's fetch time.
_RESULT_PRIVATE_KEYS = ("data_checked_at",)

LICENSE_TEXT = """\
IngredientsBuddy open data
==========================

This database is made available under the Open Database License (ODbL) 1.0:
https://opendatacommons.org/licenses/odbl/1-0/

You are free to share, modify and use it, as long as you:
  - Attribute: credit IngredientsBuddy and Open Food Facts.
  - Share-Alike: release any adapted database under the ODbL.
  - Keep open: do not use technical measures that restrict others from using it.

Attribution for Open Food Facts
-------------------------------
The product records in products.jsonl (all fields except "result" and
"rules_version") are copied from Open Food Facts, and the category averages are
derived from Open Food Facts product data (https://world.openfoodfacts.org/),
which is made available under the ODbL 1.0.
Open Food Facts contributors, (c) Open Food Facts.

USDA FoodData Central
---------------------
Products whose "source" is "usda" or "off+usda" carry fields from USDA FoodData
Central's Branded Foods data (https://fdc.nal.usda.gov/), which is in the public
domain (CC0 1.0). For "off+usda", the ingredient list, nutrition and serving size
come from USDA and the other fields from Open Food Facts.
"""

README_TEMPLATE = """\
IngredientsBuddy open data
Exported: {exported}

Files
-----
ingredients.jsonl         One JSON object per line, one line per ingredient.
products.jsonl            One JSON object per line, one line per scored product.
product_sources.jsonl     One JSON object per line: which source material an
                          ingredient of a product comes from.
product-origins.jsonl     One JSON object per line: where a product is made, or
                          where one of its ingredients is grown, as stated on a
                          web page and reviewed by us.
growing-regions.json      {growing_listed}
category_averages.csv     Nutrition averages per Open Food Facts category.
rules.yaml                The scoring rules (the only input to the score).
nova_markers.yaml         Markers used to estimate a NOVA group.
LICENSE.txt               ODbL 1.0 notice, Open Food Facts and USDA attribution.

ingredients.jsonl fields
------------------------
id                Numeric id, stable within one export.
canonical_name    The ingredient's standard name.
short_label       A plain-word name for its job (e.g. "artificial sweetener"), or null.
aliases           Other names that resolve to this ingredient.
step              Processing step 1-5 (1 unchanged ... 5 synthesised), or null.
role              "functional" or "cosmetic" default role, or null.
primary_function  Why food makers add it (e.g. "thickener_stabilizer"), or null.
                  The AI role is derived from it through rules.yaml role_by_function.
step_reason       Why the step was chosen.
description       Plain-language description.
source_materials  What the ingredient is made from.
allergens         Allergens it is, or is almost always made from (shown as
                  "contains").
allergens_possible
                  Allergens it may come from (one of several sources, or the
                  source is undisclosed; shown as "may contain").
source_unclear    True when the source material is ambiguous.
references        Sources, as a list of objects (title, url, and "check":
                  "unverified-structural" when the link was not checked).
status            "reviewed" (expert-reviewed), "ai" (not yet expert-reviewed)
                  or "pending_research".
reviewed_at       When an expert reviewed it (ISO 8601), or null. This is the
                  only timestamp in the export.

products.jsonl fields
---------------------
barcode           The product's barcode as Open Food Facts stores it.
name, brand, off_categories, ingredients_text, nutriments, serving_quantity,
allergens_tags, traces_tags, nova_group, product_type
                  Copied from Open Food Facts (ODbL), as of our last fetch; for
                  products from USDA, see source.
image_url         Open Food Facts front photo URL, or null (the photo itself is
                  licensed CC BY-SA by Open Food Facts contributors).
origins           Open Food Facts "origin of ingredients" for the whole product
                  (not which ingredient): tags such as "en:united-states" or the
                  free text split on commas. A list of at most 10 entries of at
                  most 120 characters each (the first 10, each cut to 120),
                  empty when Open Food Facts has none. Entered by volunteers; not
                  verified by us.
manufacturing_places
                  Open Food Facts "manufacturing or processing places": where the
                  product was made or packed, in the same form and with the same
                  limits as origins.
source            Where the product data came from: "off" (Open Food Facts),
                  "usda" (USDA FoodData Central, public domain), "off+usda"
                  (Open Food Facts, with the ingredient list, nutrition and serving
                  size from USDA FoodData Central), "user" (added by a shopper from
                  photos of the label, then reviewed) or "off+user" (Open Food Facts,
                  with the fields it lacked filled by a reviewed shopper submission).
                  Shopper submissions are exported only once reviewed.
result            Our result: score, contributions, ingredients, allergens and
                  nutrition comparison (see How we score on the site).
rules_version     The rules version the result was calculated with, plus "+logic" and the
                  version of the code that built it.

product_sources.jsonl fields
----------------------------
Only for products in products.jsonl, and only ingredients still on the product.
barcode           The product's barcode, as in products.jsonl.
ingredient        The ingredient's canonical_name, as in ingredients.jsonl.
source_material   What this product's ingredient is made from (e.g. "corn"),
                  one of the ingredient's source_materials.
evidence          "label": stated on the product's label, as in "maltodextrin
                  (corn)". "web": stated on a web page (the maker's site or a
                  retailer listing) found by our web check and reviewed by us.
                  Web findings we have not reviewed, or turned down, are left
                  out, and so is any web finding for an ingredient whose label
                  states its source.
url               The web page that states it (evidence "web"), or null. A source
                  stated on several pages has one line per page.

product-origins.jsonl fields
----------------------------
Only for products in products.jsonl, and only claims from the product's latest
finished web check that we reviewed and that quote a web page (an http or https
link). Claims we have not reviewed, or turned down, are left out.
barcode           The product's barcode, as in products.jsonl.
ingredient        The ingredient's canonical_name, as in ingredients.jsonl, or
                  null when the claim is about the product itself.
kind              "made": where the product is made. "grown": where the
                  ingredient is grown.
place             The place as our web check recorded it.
place_key         Our key for the place (e.g. "us-mn", "region:us-midwest"),
                  or null when we could not match the place.
url               The web page that states it. A place stated on several pages
                  has one line per page.

growing-regions.json fields
---------------------------
A JSON object: "note" (what the table is) and "regions", a list with one
object per source crop. {growing_draft}It says
where a crop is usually grown, never where any one product's comes from.
crop              The crop or animal source (e.g. "corn").
names             The crop first, then other spellings of it.
places            Largest producers first, each {{key, name}}; key as in
                  product-origins.jsonl place_key.
note              One line about the crop.
references        Statistics cited, each {{title, url}}; the title ends with the
                  year the ranking reflects.

category_averages.csv columns
-----------------------------
category_tag      Open Food Facts category tag.
label             Readable category name.
product_count     Number of products the averages are based on.
stats_json        JSON object: nutrient -> {{mean, median, n}}, per 100 g
                  (n = products with that nutrient).

No scan or visitor data is included: no scan or fetch times, no counts of how
often anything was scanned, nothing about who scanned.
"""


def serialize_ingredients(session: Session) -> list[dict[str, Any]]:
    """Every ingredient: IngredientInfo fields, aliases, status and reviewed_at; nothing else."""
    aliases: dict[int, list[str]] = {}
    for iid, name in session.execute(
        select(IngredientAlias.ingredient_id, IngredientAlias.name).order_by(IngredientAlias.name)
    ):
        aliases.setdefault(iid, []).append(name)
    rows = session.scalars(select(Ingredient).order_by(Ingredient.canonical_name)).all()
    out: list[dict[str, Any]] = []
    for ing in rows:
        info = dataclasses.asdict(IngredientInfo.from_orm(ing))
        for key in ("source_materials", "allergens", "allergens_possible", "references"):
            info[key] = list(info[key])
        info["aliases"] = aliases.get(ing.id, [])
        info["reviewed_at"] = ing.reviewed_at.isoformat() if ing.reviewed_at else None
        out.append(info)
    return out


def serialize_products(session: Session) -> list[dict[str, Any]]:
    """Every product with a result: barcode, the copied Open Food Facts fields, our result."""
    rows = session.scalars(
        select(Product).where(Product.result.is_not(None), visible_clause()).order_by(Product.barcode)
    )
    out: list[dict[str, Any]] = []
    for p in rows:
        row: dict[str, Any] = {"barcode": p.barcode}
        for field in PRODUCT_OFF_FIELDS:
            value = getattr(p, field)
            row[field] = float(value) if field == "serving_quantity" and value is not None else value
        for field in PRODUCT_PLACE_FIELDS:
            row[field] = list(getattr(p, field) or [])
        row["source"] = p.source
        result = dict(p.result or {})
        for key in _RESULT_PRIVATE_KEYS:
            result.pop(key, None)
        row["result"] = result
        row["rules_version"] = p.rules_version
        out.append(row)
    return out


def serialize_product_sources(session: Session) -> list[dict[str, Any]]:
    """Which source material an exported product's ingredients come from: matched label claims and
    reviewed web claims. A label claim is one row per (barcode, ingredient, source_material) however
    often the label repeats it; a web claim is one row per page (url) that states it.

    Only products `serialize_products` exports, and only ingredients still on the product
    (product_ingredient rows). A web claim counts only from the ingredient's latest finished check
    that covered it (`source_checks.latest_checks`, the same rule the product page uses), only while
    the knowledge base still backs it (`source_checks.claim_current`: the ingredient is still eligible
    and still lists the source), and never for an ingredient whose label states a source: the label
    wins.
    """
    claim = ProductIngredientSource
    rows = session.execute(
        select(claim, Ingredient)
        .join(Product, Product.barcode == claim.barcode)
        .join(Ingredient, Ingredient.id == claim.ingredient_id)
        .join(
            ProductIngredient,
            (ProductIngredient.barcode == claim.barcode) & (ProductIngredient.ingredient_id == claim.ingredient_id),
        )
        .where(
            Product.result.is_not(None),
            visible_clause(),
            claim.matched.is_(True),
            or_(claim.evidence == "label", claim.status == "reviewed"),
        )
        .order_by(claim.barcode, claim.id)
    ).all()
    by_product: dict[str, list[tuple[ProductIngredientSource, Ingredient]]] = {}
    for row, ingredient in rows:
        by_product.setdefault(row.barcode, []).append((row, ingredient))
    out: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for barcode, claims in by_product.items():
        stated = {c.ingredient_id for c, _ in claims if c.evidence == "label"}
        open_ids = {c.ingredient_id for c, _ in claims if c.evidence == "web" and c.ingredient_id not in stated}
        latest = {iid: check.id for iid, check in latest_checks(session, barcode, open_ids).items()}
        for c, ingredient in claims:
            web = c.evidence == "web"
            if web and (
                c.ingredient_id in stated or latest.get(c.ingredient_id) != c.check_id
                or not claim_current(ingredient, c.source_material)
            ):
                continue
            name = ingredient.canonical_name
            # Label rows can repeat (an ingredient listed twice): once each. Web rows: once per page.
            key = (barcode, name, c.evidence, c.source_material, (c.url or "") if web else "")
            out.setdefault(key, {
                "barcode": barcode,
                "ingredient": name,
                "source_material": c.source_material,
                "evidence": c.evidence,
                "url": c.url if web else None,
            })
    return [out[k] for k in sorted(out)]


def serialize_product_origins(session: Session) -> list[dict[str, Any]]:
    """Where an exported product is made or its ingredients are grown: the reviewed origin claims of
    the product's latest finished check (`origin_checks.latest_check`, the rule the product page
    uses). Only claims a shopper sees: rejected and unreviewed claims are left out, and so is a claim
    that is no finding (`origin_checks.is_finding`). One row per
    (barcode, ingredient, kind, place, place_key, url); sorted by barcode, ingredient, place, url.
    """
    claim = ProductOriginClaim
    rows = session.execute(
        select(claim, Ingredient.canonical_name)
        .join(Product, Product.barcode == claim.barcode)
        .outerjoin(Ingredient, Ingredient.id == claim.ingredient_id)
        .where(Product.result.is_not(None), visible_clause(), claim.status == "reviewed")
        .order_by(claim.barcode, claim.id)
    ).all()
    latest: dict[str, int | None] = {}
    out: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    for c, name in rows:
        if c.barcode not in latest:
            check = origin_checks.latest_check(session, c.barcode)
            latest[c.barcode] = check.id if check is not None else None
        if c.check_id != latest[c.barcode] or not origin_checks.is_finding(c):
            continue
        # The product's own claims (ingredient null) sort first.
        key = (c.barcode, name or "", c.place_text, c.url, c.kind, c.place_key or "")
        out.setdefault(key, {
            "barcode": c.barcode,
            "ingredient": name,
            "kind": c.kind,
            "place": c.place_text,
            "place_key": c.place_key,
            "url": c.url,
        })
    return [out[k] for k in sorted(out)]


def serialize_growing_regions() -> list[dict[str, Any]]:
    """The growing-regions table (`growing.entries()`, file order) with its references."""
    return [
        {
            "crop": e.crop,
            "names": list(e.names),
            "places": [{"key": p.key, "name": p.name} for p in e.places],
            "note": e.note,
            "references": [{"title": title, "url": url} for title, url in e.references],
        }
        for e in growing.entries()
    ]


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def serialize_category_averages(session: Session) -> list[dict[str, Any]]:
    rows = session.scalars(select(CategoryAverage).order_by(CategoryAverage.category_tag))
    return [
        {
            "category_tag": c.category_tag,
            "label": c.label,
            "product_count": c.product_count,
            "stats": c.stats,
        }
        for c in rows
    ]


def _categories_csv(categories: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CATEGORY_COLUMNS)
    for c in categories:
        stats = json.dumps(c["stats"], sort_keys=True)
        writer.writerow([c["category_tag"], c["label"], c["product_count"], stats])
    return buf.getvalue()


def export_open_data(session: Session, out_dir: Path) -> Path:
    """Write the open-data zip to out_dir/ingredientsbuddy-open-data.zip and return its path."""
    exported = datetime.now(UTC).strftime("%Y-%m-%d")
    files = {
        "ingredients.jsonl": _jsonl(serialize_ingredients(session)),
        "products.jsonl": _jsonl(serialize_products(session)),
        "product_sources.jsonl": _jsonl(serialize_product_sources(session)),
        "product-origins.jsonl": _jsonl(serialize_product_origins(session)),
        "growing-regions.json": json.dumps(
            {"note": growing_regions_note(), "regions": serialize_growing_regions()}, ensure_ascii=False, indent=2
        ) + "\n",
        "category_averages.csv": _categories_csv(serialize_category_averages(session)),
        "rules.yaml": DEFAULT_RULES.read_text(encoding="utf-8"),
        "nova_markers.yaml": DEFAULT_MARKERS.read_text(encoding="utf-8"),
        "LICENSE.txt": LICENSE_TEXT,
        "README.txt": readme(exported),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / ZIP_NAME
    # Build beside the target and swap in, so a failed export never leaves a half-written zip.
    with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as z:
            for name, text in files.items():
                z.writestr(name, text.encode("utf-8"))
        tmp_path.chmod(0o644)  # mkstemp makes it 0600; the web process may be another user
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return target


def export_date(zip_path: Path) -> datetime | None:
    """When the zip was exported (its mtime), or None if it does not exist yet."""
    if not zip_path.is_file():
        return None
    return datetime.fromtimestamp(zip_path.stat().st_mtime, UTC)
