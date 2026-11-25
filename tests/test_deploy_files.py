"""Static checks on the deploy files (no Docker needed)."""

from pathlib import Path

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"


def test_nightly_retry_pending_limit_is_300():
    unit = (DEPLOY / "systemd" / "ib-refresh.service").read_text(encoding="utf-8")
    assert "ib retry-pending --limit 300" in unit
