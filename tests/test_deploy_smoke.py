"""Production smoke test: build the image, start compose.prod.yml, hit /healthz through Caddy.

Opt-in (`uv run pytest -m docker tests/test_deploy_smoke.py -v`): needs Docker, builds the image,
pulls base images and binds host ports 80 and 443. Uses throwaway env values in deploy/.env and
removes that file again; it refuses to run if you already have a real deploy/.env.
"""

import subprocess
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = ["docker", "compose", "-p", "ib-smoke", "-f", "deploy/compose.prod.yml"]
ENV_FILE = ROOT / "deploy" / ".env"
THROWAWAY_ENV = """\
IB_DOMAIN=localhost
IB_DB_PASSWORD=smoke-test-password
IB_ADMIN_PASSWORD=smoke-test-admin
IB_OFF_USER_AGENT=IngredientsBuddy-smoke/0.1
IB_SITE_URL=https://localhost
ANTHROPIC_API_KEY=
"""

pytestmark = pytest.mark.docker


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*COMPOSE, *args], cwd=ROOT, check=check, capture_output=True, text=True, timeout=1800
    )


@pytest.fixture
def stack():
    if ENV_FILE.exists():
        pytest.fail(f"{ENV_FILE} exists; refusing to overwrite a real .env")
    ENV_FILE.write_text(THROWAWAY_ENV, encoding="utf-8")
    try:
        run("up", "-d", "--build")
        yield
    finally:
        run("down", "-v", "--remove-orphans", check=False)
        ENV_FILE.unlink(missing_ok=True)


EMBED_ONCE = (
    "from ingredientsbuddy.embeddings import FastEmbedder; "
    "print(len(FastEmbedder().embed(['salt'])[0]))"
)


def test_healthz_through_caddy(stack):
    # The baked model must load offline (HF_HUB_OFFLINE=1), as the app user, inside the app container.
    embed = run("exec", "-T", "app", "python", "-c", EMBED_ONCE, check=False)
    assert embed.returncode == 0 and embed.stdout.strip().endswith("384"), embed.stdout + embed.stderr
    deadline = time.monotonic() + 180
    last: object = None
    while time.monotonic() < deadline:
        try:
            r = httpx.get("https://localhost/healthz", verify=False, timeout=5)
            if r.status_code == 200:
                assert r.json() == {"ok": True}
                return
            last = r.status_code
        except httpx.HTTPError as e:
            last = e
        time.sleep(3)
    logs = run("logs", "--tail", "50", check=False).stdout
    pytest.fail(f"healthz never answered (last: {last!r})\n{logs}")
