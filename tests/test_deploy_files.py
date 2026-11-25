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
