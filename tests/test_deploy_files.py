"""Static checks on the deploy files (no Docker needed)."""

from pathlib import Path

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"


def test_nightly_retry_pending_limit_is_300():
    unit = (DEPLOY / "systemd" / "ib-refresh.service").read_text(encoding="utf-8")
    assert "ib retry-pending --limit 300" in unit


def test_parquet_steps_run_in_a_throwaway_container():
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    assert "compose -f deploy/compose.prod.yml run --rm --no-deps app ib" in readme
    assert "ibrun build-categories --parquet" in readme and "ibrun build-seed-list --parquet" in readme
    rest = readme.replace("ibrun build-categories", "").replace("uv run ib build-categories", "")
    assert "ib build-categories" not in rest  # never exec into the live app


def test_updating_step_rescores():
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    updating = readme.split("## Updating", 1)[1].split("\n## ", 1)[0]
    assert "ib rescore-all" in updating
