"""Open data export: the one place that decides which ingredient and category fields are public.

Both the downloadable zip and the live `/open-data/*.json` routes use `serialize_ingredients` and
`serialize_category_averages`, so the field lists exist once. Nothing about products or scans is
exported, and `reviewed_at` is the only timestamp.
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

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingredientsbuddy.models import CategoryAverage, Ingredient, IngredientAlias
from ingredientsbuddy.scoring.engine import DEFAULT_RULES
from ingredientsbuddy.scoring.nova import DEFAULT_MARKERS
from ingredientsbuddy.types import IngredientInfo

DEFAULT_OUT_DIR = Path(__file__).parent / "web" / "static" / "open-data"
ZIP_NAME = "ingredientsbuddy-open-data.zip"
CATEGORY_COLUMNS = ["category_tag", "label", "product_count", "stats_json"]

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
The category averages are derived from product data from Open Food Facts
(https://world.openfoodfacts.org/), which is made available under the ODbL 1.0.
Open Food Facts contributors, (c) Open Food Facts.
"""

README_TEMPLATE = """\
IngredientsBuddy open data
Exported: {exported}

Files
-----
ingredients.jsonl         One JSON object per line, one line per ingredient.
category_averages.csv     Nutrition averages per Open Food Facts category.
rules.yaml                The scoring rules (the only input to the score).
nova_markers.yaml         Markers used to estimate a NOVA group.
LICENSE.txt               ODbL 1.0 notice and Open Food Facts attribution.

ingredients.jsonl fields
------------------------
id                Numeric id, stable within one export.
canonical_name    The ingredient's standard name.
aliases           Other names that resolve to this ingredient.
step              Processing step 1-5 (1 unchanged ... 5 synthesised), or null.
role              "functional" or "cosmetic" default role, or null.
step_reason       Why the step was chosen.
description       Plain-language description.
source_materials  What the ingredient is made from.
allergens         Allergens it can carry.
source_unclear    True when the source material is ambiguous.
references        Sources, as a list of objects.
status            "reviewed" (expert-reviewed), "ai" (not yet expert-reviewed)
                  or "pending_research".
reviewed_at       When an expert reviewed it (ISO 8601), or null. This is the
                  only timestamp in the export.

category_averages.csv columns
-----------------------------
category_tag      Open Food Facts category tag.
label             Readable category name.
product_count     Number of products the averages are based on.
stats_json        JSON object: nutrient -> {{mean, median}}, per 100 g.

No product, scan or visitor data is included.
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
        for key in ("source_materials", "allergens", "references"):
            info[key] = list(info[key])
        info["aliases"] = aliases.get(ing.id, [])
        info["reviewed_at"] = ing.reviewed_at.isoformat() if ing.reviewed_at else None
        out.append(info)
    return out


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
    jsonl = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in serialize_ingredients(session)
    )
    files = {
        "ingredients.jsonl": jsonl,
        "category_averages.csv": _categories_csv(serialize_category_averages(session)),
        "rules.yaml": DEFAULT_RULES.read_text(encoding="utf-8"),
        "nova_markers.yaml": DEFAULT_MARKERS.read_text(encoding="utf-8"),
        "LICENSE.txt": LICENSE_TEXT,
        "README.txt": README_TEMPLATE.format(exported=exported),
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
