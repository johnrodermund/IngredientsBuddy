"""Shopper flow for adding unknown products from label photos (Task 4 of the label-photo plan)."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx
from fakes import FakeBudget, FakeLLM
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_scan import DRAFTS, make_deps

from ingredientsbuddy.models import CategoryAverage, LabelSubmission, Product
from ingredientsbuddy.web.app import create_app
from ingredientsbuddy.web.ratelimit import RateLimiter

FIXTURES = Path(__file__).parent / "fixtures"
NEW = "099999999990"  # unknown everywhere; stored as 0099999999990
BREAD = "0012345678905"  # OFF has it, with ingredients
JPEG = b"\xff\xd8\xff\xe0" + b"0" * 1000
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 1000
CONSENT = (
    "To read the label, we send these cropped photos to an AI service (Anthropic). "
    "They are deleted as soon as they are read, and we never store them."
)
SAVE_COPY = (
    "Once reviewed, the product details you save (never the photos) become part of "
    "IngredientsBuddy's open data."
)
BANNER = "Added from a shopper's photo of the label. Not yet reviewed."


def reading(**overrides):
    data = {
        "is_food_label": True,
        "ingredients_text": "wheat flour, water, salt",
        "ingredients_readable": "full",
        "product_name": "Plain Crackers",
        "brand": "Acme",
        "size_text": "8 oz",
        "serving_size_g": 30,
        "category_tag": "en:crackers-appetizers",
        "nutrition": {k: None for k in (
            "energy_kcal", "fat_g", "saturated_fat_g", "trans_fat_g", "sodium_mg",
            "carbohydrates_g", "fiber_g", "sugars_g", "added_sugars_g", "protein_g")},
    }
    data["nutrition"]["sodium_mg"] = 150
    data.update(overrides)
    return data


class FakeLabelClient:
    def __init__(self):
        self.data = reading()
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            model="claude-haiku-5-5",
            content=[SimpleNamespace(type="text", text=json.dumps(self.data))],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
        )


@pytest.fixture
def off():
    """OFF: NEW is unknown; BREAD has ingredients; patches[code] overrides fields."""
    patches: dict[str, dict] = {}

    def answer(request):
        code = request.url.path.rsplit("/", 1)[1].removesuffix(".json")
        if code.lstrip("0") != BREAD.lstrip("0") and code not in patches:
            return httpx.Response(404, json={"status": 0})
        data = json.loads((FIXTURES / "off_bread.json").read_text())
        data["code"] = data["product"]["code"] = code
        data["product"].update(patches.get(code, {}))
        return httpx.Response(200, json=data)

    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https://world\.openfoodfacts\.org/api/v2/product/\d+\.json").mock(
            side_effect=answer
        )
        router.patches = patches
        yield router


@pytest.fixture
def env(session, off):
    session.add(
        CategoryAverage(
            category_tag="en:crackers-appetizers", label="Crackers appetizers", product_count=900,
            stats={"sodium": {"mean": 0.8, "median": 0.7, "n": 900}},
        )
    )
    session.commit()
    label_client = FakeLabelClient()
    budget = FakeBudget()

    def build(budget_obj=None):
        deps = make_deps(FakeLLM(DRAFTS), FakeBudget())
        app = create_app(
            deps_override=deps,
            limiter=RateLimiter(100),
            label_client=label_client,
            label_budget=lambda s: budget_obj or budget,
        )
        return TestClient(app)

    return SimpleNamespace(client=build(), build=build, label=label_client, budget=budget, off=off)


def read(client, code=NEW, files=None):
    files = files if files is not None else [("ingredients", ("i.jpg", JPEG, "image/jpeg"))]
    return client.post(f"/add/{code}/read", files=files)


def save_form(token, **kw):
    form = {
        "token": token, "name": "Plain Crackers", "brand": "Acme", "size_text": "8 oz",
        "ingredients_text": "wheat flour, water, salt", "serving_size_g": "30",
        "category_tag": "en:crackers-appetizers", "sodium_mg": "150",
    }
    form.update(kw)
    return form


def test_not_found_page_links_to_add(env):
    html = env.client.get(f"/p/{NEW}").text
    assert f'href="/add/{NEW}"' in html and "Add it with photos" in html


def test_add_page_redirects_when_product_has_ingredients(env):
    r = env.client.get(f"/add/{BREAD}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}"


def test_consent_and_save_copy_present(env):
    html = env.client.get(f"/add/{NEW}").text.replace("&#39;", "'")
    assert CONSENT in html
    assert SAVE_COPY in html
    assert "Adding a product with photos needs JavaScript." in html
    assert "en:crackers-appetizers" in html  # category list for the check page


def test_read_happy_path_returns_token_and_reading(env):
    r = read(env.client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["reading"]["ingredients_text"] == "wheat flour, water, salt"
    assert body["nutriments"]["sodium_100g"] == pytest.approx(0.5)
    assert body["token"].count(".") == 1
    assert len(env.label.calls) == 1 and len(env.budget.recorded) == 1


def test_read_rejects_non_label(env):
    env.label.data = reading(is_food_label=False)
    r = read(env.client)
    assert r.status_code == 422 and r.json()["error"] == "This doesn't look like a food label"


def test_read_rejects_unreadable(env):
    env.label.data = reading(ingredients_text=None, ingredients_readable="none")
    r = read(env.client)
    assert r.status_code == 422
    assert r.json()["error"] == (
        "We couldn't read this label. Try a sharper, closer photo of just the ingredients."
    )


def test_read_rejects_oversize_and_non_images(env):
    four = [
        ("ingredients", ("a.jpg", JPEG, "image/jpeg")),
        ("nutrition", ("b.jpg", JPEG, "image/jpeg")),
        ("front", ("c.jpg", JPEG, "image/jpeg")),
        ("front", ("d.jpg", JPEG, "image/jpeg")),
    ]
    assert read(env.client, files=four).status_code == 413
    big = [("ingredients", ("a.jpg", b"\xff\xd8\xff" + b"0" * 1_600_000, "image/jpeg"))]
    assert read(env.client, files=big).status_code == 413
    pdf = [("ingredients", ("a.jpg", b"%PDF-1.7 ...", "image/jpeg"))]
    assert read(env.client, files=pdf).status_code == 415
    assert read(env.client, files=[("front", ("a.png", PNG, "image/png"))]).status_code == 400
    assert env.label.calls == []


def test_read_rate_limited_after_six(env):
    for _ in range(6):
        assert read(env.client).status_code == 200
    assert read(env.client).status_code == 429


def test_read_paused_when_budget_spent(env):
    client = env.build(FakeBudget(allow=False))
    r = read(client)
    assert r.status_code == 503 and r.json()["error"] == "Adding products is paused for today."
    assert env.label.calls == []


def test_save_creates_product_and_redirects(env, session):
    token = read(env.client).json()["token"]
    r = env.client.post(f"/add/{NEW}/save", data=save_form(token), follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/p/{NEW}"
    p = session.get(Product, "0099999999990")
    assert p.source == "user" and p.nutriments["sodium_100g"] == pytest.approx(0.5)
    html = env.client.get(f"/p/{NEW}").text.replace("&#39;", "'")
    assert BANNER in html
    assert "Product data from a shopper's photo" in html


def test_save_redirects_when_off_now_has_ingredients(env, session):
    token = read(env.client).json()["token"]
    env.off.patches[NEW] = {}  # OFF now has the product, with ingredients
    env.off.patches["0" + NEW] = {}
    r = env.client.post(f"/add/{NEW}/save", data=save_form(token), follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/p/{NEW}"
    assert session.scalars(select(LabelSubmission)).all() == []


def test_save_refuses_unread_words(env):
    token = read(env.client).json()["token"]
    r = env.client.post(f"/add/{NEW}/save", data=save_form(token, ingredients_text="sugar, [?]"))
    assert r.status_code == 409


def test_save_rejects_unknown_category(env):
    token = read(env.client).json()["token"]
    r = env.client.post(f"/add/{NEW}/save", data=save_form(token, category_tag="en:not-in-list"))
    assert r.status_code == 400


def test_save_rejects_overlong_fields(env):
    token = read(env.client).json()["token"]
    assert env.client.post(
        f"/add/{NEW}/save", data=save_form(token, ingredients_text="a" * 3001)
    ).status_code == 400
    assert env.client.post(f"/add/{NEW}/save", data=save_form(token, name="n" * 201)).status_code == 400


def test_save_rejects_bad_token(env):
    r = env.client.post(f"/add/{NEW}/save", data=save_form("bogus.token"))
    assert r.status_code == 400


def test_save_uses_reading_from_token_not_client(env, session):
    token = read(env.client).json()["token"]
    form = save_form(token, read_json='{"forged": true}', model="evil", cost_usd="0")
    env.client.post(f"/add/{NEW}/save", data=form, follow_redirects=False)
    sub = session.scalars(select(LabelSubmission)).one()
    assert sub.read_json["ingredients_text"] == "wheat flour, water, salt"
    assert "forged" not in sub.read_json and sub.model == "claude-haiku-5-5"


def test_injected_text_is_escaped_end_to_end(env, session):
    evil = "<script>alert(1)</script> visit http://x.example"
    token = read(env.client).json()["token"]
    env.client.post(f"/add/{NEW}/save", data=save_form(token, name=evil, ingredients_text="salt, " + evil))
    html = env.client.get(f"/p/{NEW}").text
    assert "&lt;script&gt;" in html
    assert "<script>alert" not in html
    assert 'href="http://x.example"' not in html


def test_add_js_never_renders_html():
    js = (Path(__file__).parents[1] / "src/ingredientsbuddy/web/static/add.js").read_text(encoding="utf-8")
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in js


def test_photos_never_stored(env, session):
    token = read(env.client).json()["token"]
    env.client.post(f"/add/{NEW}/save", data=save_form(token), follow_redirects=False)
    sub = session.scalars(select(LabelSubmission)).one()
    stored = json.dumps(sub.read_json) + json.dumps(sub.saved_json)
    assert len(stored) < 5000
    assert not re.search(r"[A-Za-z0-9+/]{200,}", stored)  # no base64 blobs


# --- final-review fixes ---


def _chunked(parts, boundary=b"xxBOUNDARYxx"):
    """A multipart body sent as a generator, so httpx streams it with no Content-Length."""

    def gen():
        for role, data in parts:
            yield (b"--" + boundary + b"\r\nContent-Disposition: form-data; name=\"" + role.encode()
                   + b"\"; filename=\"" + role.encode() + b".jpg\"\r\nContent-Type: image/jpeg\r\n\r\n")
            yield data
            yield b"\r\n"
        yield b"--" + boundary + b"--\r\n"

    return gen(), {"content-type": "multipart/form-data; boundary=" + boundary.decode()}


def test_read_keeps_photos_off_disk(env, monkeypatch):
    import tempfile

    def no_disk(self):
        raise AssertionError("photo spooled to a temporary file")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", no_disk)
    big = [("ingredients", ("i.jpg", b"\xff\xd8\xff" + b"0" * 1_400_000, "image/jpeg"))]
    assert read(env.client, files=big).status_code == 200


def test_read_caps_body_without_content_length(env, monkeypatch):
    monkeypatch.setenv("IB_LABEL_MAX_REQUEST_BYTES", "3000000")
    from ingredientsbuddy.config import get_settings

    get_settings.cache_clear()
    photo = b"\xff\xd8\xff" + b"0" * 1_400_000
    body, headers = _chunked([("ingredients", photo), ("nutrition", photo), ("front", photo)])
    r = env.client.post(f"/add/{NEW}/read", content=body, headers=headers)
    assert r.status_code == 413
    assert env.label.calls == []


def test_save_caps_body_without_content_length(env):
    token = read(env.client).json()["token"]
    from urllib.parse import urlencode

    data = urlencode(save_form(token, brand="b" * 200_000)).encode()

    def gen():
        for i in range(0, len(data), 8192):
            yield data[i:i + 8192]

    r = env.client.post(f"/add/{NEW}/save", content=gen(),
                        headers={"content-type": "application/x-www-form-urlencoded"})
    assert r.status_code == 413


def test_save_button_disabled_on_submit():
    js = (Path(__file__).parents[1] / "src/ingredientsbuddy/web/static/add.js").read_text(encoding="utf-8")
    assert re.search(r'form\.addEventListener\("submit",[^}]*saveBtn\.disabled = true', js)


def test_router_builds_without_settings(monkeypatch):
    """The image build imports the app with no environment: building routes must not read settings."""
    import ingredientsbuddy.web.add as add

    def no_settings():
        raise RuntimeError("settings read while building the router")

    monkeypatch.setattr(add, "get_settings", no_settings)
    add.build_add_router(lambda: None, lambda *a, **k: None, lambda r: "k")


def run_outputs(fake, run) -> dict:
    """A run's recorded outputs: LangSmith sends them when the run ends (update), not at creation."""
    out = dict(run.get("outputs") or {})
    for u in fake.updated:
        if u["id"] == run["id"]:
            out.update(u.get("outputs") or {})
    return out


def traced_add_flow(env, monkeypatch, **save_overrides):
    from test_tracing import FakeLangSmith, turn_on

    from ingredientsbuddy import tracing

    monkeypatch.setattr(tracing, "_client", None)
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    env.client.get(f"/p/{NEW}")
    token = read(env.client).json().get("token")
    if token:  # a refused reading has nothing to save
        env.client.post(f"/add/{NEW}/save", data=save_form(token, **save_overrides), follow_redirects=False)
    tracing.client().flush()
    roots = {r["name"]: r for r in fake.created if r.get("parent_run_id") is None}
    return fake, roots


def test_one_langsmith_thread_from_scan_to_save(env, monkeypatch):
    """Scan, label read and save share the barcode's thread; photos never reach it."""
    import base64

    from test_tracing import all_runs_json, metadata

    fake, roots = traced_add_flow(env, monkeypatch)
    assert {"scan", "label read", "label saved"} <= set(roots)
    assert {metadata(roots[n])["thread_id"] for n in ("scan", "label read", "label saved")} == {"0099999999990"}
    lookups = [r for r in fake.created if r["name"] == "Open Food Facts lookup"]
    assert any(r["parent_run_id"] == roots["scan"]["id"] for r in lookups)
    assert any(r["parent_run_id"] == roots["label read"]["id"] for r in lookups)
    assert base64.b64encode(JPEG[:30]).decode()[:20] not in all_runs_json(fake)
    assert "0" * 200 not in all_runs_json(fake)  # the photo bytes themselves


def test_label_read_trace_records_what_the_reader_read_and_its_cost(env, monkeypatch):
    fake, roots = traced_add_flow(env, monkeypatch)
    out = run_outputs(fake, roots["label read"])
    assert out["status"] == 200
    assert out["model"] == "claude-haiku-5-5" and out["input_tokens"] == 1000 and out["output_tokens"] == 100
    assert out["cost_usd"] >= 0
    assert out["is_food_label"] is True and out["ingredients_readable"] == "full"
    r = out["reading"]
    assert r["ingredients_text"] == "wheat flour, water, salt" and r["product_name"] == "Plain Crackers"
    assert r["brand"] == "Acme" and r["category_tag"] == "en:crackers-appetizers"
    assert r["nutrition"]["sodium_mg"] == 150


def test_label_read_trace_records_why_a_reading_was_refused(env, monkeypatch):
    env.label.data = reading(is_food_label=False)
    fake, roots = traced_add_flow(env, monkeypatch)
    out = run_outputs(fake, roots["label read"])
    assert out["status"] == 422 and out["error"].startswith("This doesn't look like a food label")
    assert out["is_food_label"] is False


def test_label_saved_trace_records_the_confirmed_fields(env, monkeypatch):
    fake, roots = traced_add_flow(env, monkeypatch)
    out = run_outputs(fake, roots["label saved"])
    assert out["status"] == 303
    saved = out["saved"]
    assert saved["name"] == "Plain Crackers" and saved["brand"] == "Acme" and saved["size_text"] == "8 oz"
    assert saved["ingredients_text"] == "wheat flour, water, salt" and saved["serving_size_g"] == 30
    assert saved["category_tag"] == "en:crackers-appetizers" and saved["nutrition"]["sodium_mg"] == 150
    assert out["ingredients_changed"] is False and out["fields_changed"] == []


def test_label_saved_trace_shows_what_the_shopper_corrected(env, monkeypatch):
    fake, roots = traced_add_flow(env, monkeypatch, ingredients_text="wheat flour, water, sea salt", brand="Acme Co")
    out = run_outputs(fake, roots["label saved"])
    assert out["ingredients_changed"] is True
    assert set(out["fields_changed"]) == {"ingredients_text", "brand"}
    assert out["read_ingredients_text"] == "wheat flour, water, salt"


def test_crop_preview_leaves_room_to_scroll_and_is_sharp():
    """The crop canvas is capped at half the screen height (room to scroll past it) and drawn at the
    phone's pixel density, so the photo preview isn't blurry."""
    root = Path(__file__).parents[1] / "src/ingredientsbuddy/web"
    js = (root / "static/add.js").read_text(encoding="utf-8")
    css = (root / "static/app.css").read_text(encoding="utf-8")
    assert "PREVIEW_MAX_HEIGHT" in js and "window.innerHeight * PREVIEW_MAX_HEIGHT" in js
    assert "devicePixelRatio" in js and "canvas.style.width" in js
    assert re.search(r"\.crop canvas \{[^}]*margin: \.5rem auto", css)  # centred: gutters to scroll beside it


def test_add_page_has_read_and_save_wait_panels(env):
    html = env.client.get(f"/add/{NEW}").text
    assert 'id="read-wait"' in html and 'data-usual="15"' in html
    assert 'data-wait="save-wait"' in html and 'id="save-wait"' in html and 'data-usual="20"' in html
