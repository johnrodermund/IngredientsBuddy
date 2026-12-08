"""Static checks on the deploy files (no Docker needed)."""

import re
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"


def test_nightly_retry_pending_limit_is_300():
    unit = (DEPLOY / "systemd" / "ib-refresh.service").read_text(encoding="utf-8")
    assert "ib retry-pending --limit 300" in unit


def test_parquet_steps_stream_locally_and_kb_is_copied_to_the_server():
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    url = "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
    assert f"uv run ib build-categories --parquet {url}" in readme
    assert f"uv run ib build-seed-list --parquet {url}" in readme
    assert "urlretrieve" not in readme and "/app/data/food.parquet" not in readme  # no multi-GB download
    assert "ib export-kb" in readme
    # data/ is not in the image (.dockerignore) or the rsync: both files are copied into the volume
    assert "scp data/category_averages.csv data/kb.jsonl" in readme
    assert "cp $f app:/app/data/$f" in readme and "in the image once committed" not in readme
    assert "ibrun load-categories" in readme and "ibrun import-kb --path data/kb.jsonl" in readme
    assert "compose -f deploy/compose.prod.yml run --rm --no-deps app ib" in readme
    assert "build-categories" not in readme.replace("uv run ib build-categories", "")  # never on the live app


def test_updating_step_rescores():
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    updating = readme.split("## Updating", 1)[1].split("\n## ", 1)[0]
    assert "ib rescore-all" in updating


def test_rsync_line_excludes_secrets_and_working_notes():
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    line = next(ln for ln in readme.splitlines() if "rsync -a" in ln)
    for ex in ("--exclude .env", "--exclude deploy/.env", "--exclude .superpowers"):
        assert ex in line


def test_readme_warns_about_aaaa_records():
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    assert "AAAA" in readme and "IPv6" in readme


def test_backup_dumps_are_private():
    script = (DEPLOY / "backup.sh").read_text(encoding="utf-8")
    assert "umask 077" in script
    assert script.index("umask 077") < script.index("pg_dump")


def test_truncate_guard_refuses_non_test_databases():
    import pytest
    from conftest import require_test_database

    require_test_database("postgresql+psycopg://ib:ib@localhost:5433/ingredientsbuddy_test")
    for url in ("postgresql+psycopg://ib:ib@localhost:5433/ingredientsbuddy",
                "postgresql+psycopg://ib:ib@db:5432/ingredientsbuddy_testing"):
        with pytest.raises(RuntimeError, match="_test"):
            require_test_database(url)


def test_image_never_calls_the_hf_hub_at_runtime():
    dockerfile = (DEPLOY / "Dockerfile").read_text(encoding="utf-8")
    bake = dockerfile.index("TextEmbedding(model_name=")
    offline = dockerfile.index("ENV HF_HUB_OFFLINE=1")
    assert bake < offline  # the build step downloads the model; nothing after it may
    assert re.search(r"chown -R ib:ib [^\n]*/opt/fastembed", dockerfile)


def test_smoke_test_embeds_inside_the_app_container():
    smoke = (DEPLOY.parent / "tests" / "test_deploy_smoke.py").read_text(encoding="utf-8")
    assert "FastEmbedder().embed" in smoke and '"exec", "-T", "app"' in smoke


def test_env_example_values_match_the_settings_defaults():
    """deploy/.env is copied from .env.example: a stale value there silently overrides a safer default."""
    from pydantic import TypeAdapter

    from ingredientsbuddy.config import Settings

    checked = 0
    for line in (DEPLOY.parent / ".env.example").read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"IB_([A-Z0-9_]+)=(.*)", line.strip())
        if not m:
            continue
        field = Settings.model_fields.get(m.group(1).lower())
        if field is None or field.is_required():
            continue
        value = TypeAdapter(field.annotation).validate_python(m.group(2))
        assert value == field.default, f"IB_{m.group(1)}={m.group(2)} but the default is {field.default!r}"
        checked += 1
    assert checked >= 5


def test_updating_says_rescore_all_after_every_update():
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    updating = readme.split("## Updating", 1)[1].split("\n## ", 1)[0]
    assert "after every update" in updating and "free" in updating
    assert "Mark reviewed" in updating and "reviewed_at" in updating  # M9: re-tick to carry an edit


def test_web_source_check_is_off_by_default_in_production():
    """Paid web checks and unreviewed web claims stay off after deploy until the gold-set eval is
    reviewed: compose defaults IB_SOURCE_CHECKS_PER_DAY to 0 unless deploy/.env sets it."""
    import yaml

    compose = yaml.safe_load((DEPLOY / "compose.prod.yml").read_text(encoding="utf-8"))
    app = compose["services"]["app"]
    assert app["env_file"] == ".env"
    assert app["environment"]["IB_SOURCE_CHECKS_PER_DAY"] == "${IB_SOURCE_CHECKS_PER_DAY:-0}"
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    assert "`IB_SOURCE_CHECKS_PER_DAY`" in readme and "benchmark/gold-sources/README.md" in readme
