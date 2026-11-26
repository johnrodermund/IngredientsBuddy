import re
from base64 import b64encode

import pytest
from sqlalchemy import select
from test_scan import BREAD
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.models import Ingredient, IngredientAlias, Product, WantedBarcode


def basic(user="admin", password="test-admin-password"):
    return {"Authorization": "Basic " + b64encode(f"{user}:{password}".encode()).decode()}


@pytest.fixture
def client(make_client):  # noqa: F811
    return make_client()


@pytest.fixture
def admin_client(client):
    client.headers.update(basic())
    return client


def get_ing(session, name):
    session.expire_all()
    return session.scalars(select(Ingredient).where(Ingredient.canonical_name == name)).one()


def token_of(html):
    return re.search(r'name="csrf" value="([^"]+)"', html).group(1)


def form_for(ing, csrf, **over):
    data = {
        "csrf": csrf,
        "step": str(ing.step),
        "default_role": ing.default_role,
        "step_reason": ing.step_reason or "",
        "description": ing.description or "",
        "source_materials": ", ".join(ing.source_materials),
        "allergens": ", ".join(ing.allergens),
        "allergens_possible": ", ".join(ing.allergens_possible),
        "primary_function": ing.primary_function or "",
        "aliases": "",
        "references": "",
    }
    data.update(over)
    return {k: v for k, v in data.items() if v is not None}


def scan_and_open(admin_client, session, name):
    admin_client.get(f"/p/{BREAD}")
    ing = get_ing(session, name)
    html = admin_client.get(f"/admin/ingredients/{ing.id}").text
    return ing, token_of(html)


def test_admin_requires_password(client):
    for path in ("/admin", "/admin/ingredients", "/admin/wanted", "/admin/ingredients/1"):
        r = client.get(path)
        assert r.status_code == 401 and "Basic" in r.headers["www-authenticate"]
    assert client.get("/admin", headers=basic(password="nope")).status_code == 401
    assert client.get("/admin", headers=basic(user="root")).status_code == 401
    assert client.get("/admin", headers=basic(password="tést")).status_code == 401


def test_admin_pages_are_noindex(admin_client):
    r = admin_client.get("/admin")
    assert r.status_code == 200
    assert 'name="robots" content="noindex' in r.text
    assert "noindex" in r.headers["x-robots-tag"]


def test_index_counts_by_status(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    get_ing(session, "yeast").status = "reviewed"
    session.commit()
    html = admin_client.get("/admin").text
    assert re.search(r"reviewed[^0-9]*1\b", html)
    assert re.search(r"AI-researched[^0-9]*4\b", html)


def test_unreviewed_sorted_first(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    water = get_ing(session, "water")
    water.status, water.times_seen = "reviewed", 99
    session.commit()
    get_ing(session, "salt").times_seen = 50
    session.commit()
    get_ing(session, "yeast").times_seen = 10
    session.commit()
    html = admin_client.get("/admin/ingredients").text
    order = [html.index(f">{n}</a>") for n in ("salt", "yeast", "water")]
    assert order == sorted(order)
    only = admin_client.get("/admin/ingredients?status=reviewed").text
    assert ">water</a>" in only and ">salt</a>" not in only


def test_wanted_sorted_by_times_requested(admin_client, session):
    session.add_all(
        [
            WantedBarcode(barcode="111", reason="not_found", times_requested=2),
            WantedBarcode(barcode="222", reason="no_ingredients", times_requested=9),
        ]
    )
    session.commit()
    html = admin_client.get("/admin/wanted").text
    assert html.index("222") < html.index("111")


def test_review_marks_and_rescores(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "ascorbic acid")
    assert ing.step == 3
    before = session.scalars(select(Product)).one().result
    r = admin_client.post(
        f"/admin/ingredients/{ing.id}",
        data=form_for(ing, csrf, step="2", reviewed="on"),
        follow_redirects=False,
    )
    assert r.status_code == 303
    page = admin_client.get(r.headers["location"]).text
    assert "1 products re-scored" in page
    ing = get_ing(session, "ascorbic acid")
    assert ing.step == 2 and ing.status == "reviewed" and ing.reviewed_at is not None
    product = session.scalars(select(Product)).one()
    steps = {i["info"]["canonical_name"]: i["info"]["step"] for i in product.result["items"]}
    assert steps["ascorbic acid"] == 2
    assert product.result != before
    public = admin_client.get(f"/p/{BREAD}").text
    assert re.search(r">\s*reviewed\s*<", public)


def test_resave_reviewed_keeps_status_and_date_unless_ticked(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "yeast")
    admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, reviewed="on"))
    first = get_ing(session, "yeast").reviewed_at
    admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, step_reason="edit"))
    again = get_ing(session, "yeast")
    assert again.status == "reviewed" and again.reviewed_at == first
    assert again.step_reason == "edit"
    admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, reviewed="on"))
    assert get_ing(session, "yeast").reviewed_at > first


def test_unticked_stays_ai(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "yeast")
    admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, step="3"))
    after = get_ing(session, "yeast")
    assert after.status == "ai" and after.reviewed_at is None and after.step == 3


def test_edit_all_fields(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    r = admin_client.post(
        f"/admin/ingredients/{ing.id}",
        data=form_for(
            ing,
            csrf,
            default_role="cosmetic",
            description="NaCl",
            source_materials="sea, rock",
            allergens="",
            source_unclear="on",
            references="Salt facts | https://example.org/salt\n\n",
        ),
    )
    assert r.status_code == 200
    s = get_ing(session, "salt")
    assert s.default_role == "cosmetic" and s.description == "NaCl"
    assert s.source_materials == ["sea", "rock"] and s.source_unclear is True
    assert s.references == [{"title": "Salt facts", "url": "https://example.org/salt"}]


def test_aliases_add_embed_and_remove(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    admin_client.post(
        f"/admin/ingredients/{ing.id}",
        data=form_for(ing, csrf, aliases="salt\nSodium Chloride\ntable salt"),
    )
    session.expire_all()
    rows = {
        a.name: a
        for a in session.scalars(
            select(IngredientAlias).where(IngredientAlias.ingredient_id == ing.id)
        )
    }
    assert {"salt", "sodium chloride", "table salt"} <= set(rows)
    assert rows["sodium chloride"].embedding is not None
    # Remove "table salt"; the canonical alias survives even with its line deleted.
    admin_client.post(
        f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, aliases="sodium chloride")
    )
    session.expire_all()
    names = set(
        session.scalars(select(IngredientAlias.name).where(IngredientAlias.ingredient_id == ing.id))
    )
    assert "table salt" not in names and "salt" in names and "sodium chloride" in names


def test_alias_owned_by_other_ingredient_is_an_error(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    r = admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, aliases="yeast"))
    assert r.status_code == 400 and "another ingredient" in r.text


@pytest.mark.parametrize(
    "over, message",
    [
        ({"step": "9"}, "Step must be"),
        ({"step": "abc"}, "Step must be"),
        ({"default_role": "magic"}, "Role must be"),
        ({"primary_function": "magic"}, "Function must be"),
        ({"references": "T | https://x.example | maybe"}, "link not checked"),
        ({"references": "T | https://www.fda.gov/x | link not checked"}, "eCFR"),
        ({"allergens": "milk, mustard"}, "mustard"),
        ({"allergens_possible": "soy, celery"}, "celery"),
        ({"references": "Bad | http://example.org"}, "https://"),
        ({"references": "no pipe https://example.org"}, "title | https://"),
    ],
)
def test_invalid_input_rerenders_with_error(admin_client, session, over, message):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    r = admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, **over))
    assert r.status_code == 400 and message in r.text
    assert 'name="csrf"' in r.text
    assert get_ing(session, "salt").step == 2  # unchanged


def test_invalid_input_keeps_typed_values(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    r = admin_client.post(
        f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, step="9", description="typed text")
    )
    assert "typed text" in r.text


def test_post_requires_csrf_token(admin_client, session):
    ing, _ = scan_and_open(admin_client, session, "salt")
    for bad in (None, "wrong"):
        r = admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, bad, step="4"))
        assert r.status_code == 403
    assert get_ing(session, "salt").step == 2


def test_post_requires_auth(client, session):
    client.get(f"/p/{BREAD}")
    ing = get_ing(session, "salt")
    assert client.post(f"/admin/ingredients/{ing.id}", data={"step": "4"}).status_code == 401


def test_missing_ingredient_404(admin_client):
    assert admin_client.get("/admin/ingredients/99999").status_code == 404
    assert admin_client.post("/admin/ingredients/99999", data={"csrf": "x"}).status_code == 404


def test_admin_not_in_public_listings(admin_client):
    admin_client.get(f"/p/{BREAD}")
    assert "/admin" not in admin_client.get("/recent").text


def test_edit_is_committed_before_rescore(admin_client, session, monkeypatch):
    from fastapi.testclient import TestClient

    from ingredientsbuddy.web import admin as admin_module

    ing, csrf = scan_and_open(admin_client, session, "salt")

    def boom(*args, **kwargs):
        raise RuntimeError("rescore failed")

    monkeypatch.setattr(admin_module, "rescore_products_with", boom)
    tolerant = TestClient(admin_client.app, raise_server_exceptions=False, headers=basic())
    r = tolerant.post(
        f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, step="4", reviewed="on")
    )
    assert r.status_code == 500
    saved = get_ing(session, "salt")  # session.expire_all() inside: fresh read
    assert saved.step == 4 and saved.status == "reviewed"


def _pending(session):
    ing = Ingredient(canonical_name="mystery", status="pending_research")
    session.add(ing)
    session.commit()
    return ing


def test_pending_edit_becomes_ai_and_blank_selects(admin_client, session):
    ing = _pending(session)
    html = admin_client.get(f"/admin/ingredients/{ing.id}").text
    csrf = token_of(html)
    for field in ("step", "default_role"):
        select = re.search(rf'<select name="{field}">(.*?)</select>', html, re.S).group(1)
        assert re.search(r'<option value="" selected>', select)
    data = {"csrf": csrf, "step": "3", "default_role": "cosmetic", "description": "mine"}
    r = admin_client.post(f"/admin/ingredients/{ing.id}", data=data)
    assert r.status_code == 200
    after = get_ing(session, "mystery")
    assert after.status == "ai" and after.step == 3 and after.default_role == "cosmetic"
    assert after.description == "mine" and after.reviewed_at is None


def test_pending_edit_with_reviewed_ticked(admin_client, session):
    ing = _pending(session)
    csrf = token_of(admin_client.get(f"/admin/ingredients/{ing.id}").text)
    data = {"csrf": csrf, "step": "2", "default_role": "functional", "reviewed": "on"}
    admin_client.post(f"/admin/ingredients/{ing.id}", data=data)
    assert get_ing(session, "mystery").status == "reviewed"


@pytest.mark.parametrize("over", [{"step": ""}, {"default_role": ""}])
def test_blank_step_or_role_is_invalid(admin_client, session, over):
    ing = _pending(session)
    csrf = token_of(admin_client.get(f"/admin/ingredients/{ing.id}").text)
    data = {"csrf": csrf, "step": "2", "default_role": "functional", "description": "typed"}
    data.update(over)
    r = admin_client.post(f"/admin/ingredients/{ing.id}", data=data)
    assert r.status_code == 400 and "typed" in r.text
    assert get_ing(session, "mystery").status == "pending_research"


def test_empty_admin_password_denies_everyone(client, monkeypatch):
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("IB_ADMIN_PASSWORD", "")
    get_settings.cache_clear()
    for headers in (basic(password=""), basic(), {}):
        assert client.get("/admin", headers=headers).status_code == 401


def test_short_label_edit_round_trips(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    html = admin_client.get(f"/admin/ingredients/{ing.id}").text
    assert 'name="short_label" ' in html and 'value="salt label"' in html
    r = admin_client.post(f"/admin/ingredients/{ing.id}",
                          data=form_for(ing, csrf, short_label="  seasoning  "))
    assert r.status_code == 200
    assert get_ing(session, "salt").short_label == "seasoning"
    assert 'value="seasoning"' in admin_client.get(f"/admin/ingredients/{ing.id}").text
    admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, short_label=""))
    assert get_ing(session, "salt").short_label is None


# --- Task 18: possible allergens, primary function, unchecked links ------------------------


def test_edit_page_shows_possible_allergens_and_function(admin_client, session):
    ing, _ = scan_and_open(admin_client, session, "salt")
    ing.allergens_possible = ["soybeans", "eggs"]
    ing.primary_function = "base_food"
    session.commit()
    html = admin_client.get(f"/admin/ingredients/{ing.id}").text
    assert 'name="allergens_possible"' in html and 'value="soybeans, eggs"' in html
    assert 'name="primary_function"' in html
    assert '<option value="base_food" selected>' in html and '<option value="emulsifier">' in html


def test_save_possible_allergens_and_function(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    r = admin_client.post(
        f"/admin/ingredients/{ing.id}",
        data=form_for(ing, csrf, allergens="milk", allergens_possible="soybeans, eggs", primary_function="emulsifier"),
    )
    assert r.status_code == 200
    s = get_ing(session, "salt")
    assert s.allergens == ["milk"] and s.allergens_possible == ["soybeans", "eggs"]
    assert s.primary_function == "emulsifier"
    r = admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, primary_function=""))
    assert get_ing(session, "salt").primary_function is None


def test_unchecked_reference_note_survives_a_resave(admin_client, session):
    ing, _ = scan_and_open(admin_client, session, "salt")
    url = "https://www.ecfr.gov/current/title-21/section-184.1"
    ing.references = [{"title": "21 CFR 184.1", "url": url, "check": "unverified-structural"}]
    session.commit()
    html = admin_client.get(f"/admin/ingredients/{ing.id}").text
    line = f"21 CFR 184.1 | {url} | link not checked"
    assert line in html
    admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, token_of(html), references=line))
    assert get_ing(session, "salt").references == [
        {"title": "21 CFR 184.1", "url": url, "check": "unverified-structural"}
    ]



def test_unknown_allergen_keeps_typed_input(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    r = admin_client.post(f"/admin/ingredients/{ing.id}",
                          data=form_for(ing, csrf, allergens="milk, mustard", description="typed text"))
    assert r.status_code == 400 and 'value="milk, mustard"' in r.text and "typed text" in r.text
    assert get_ing(session, "salt").allergens == []


def test_allergen_keys_and_words_are_saved_as_the_11_keys(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    r = admin_client.post(f"/admin/ingredients/{ing.id}",
                          data=form_for(ing, csrf, allergens="tree_nuts, Tree Nuts, soy, Dairy",
                                        allergens_possible="Wheat, maize"))
    assert r.status_code == 200
    saved = get_ing(session, "salt")
    assert saved.allergens == ["tree_nuts", "soybeans", "milk"]
    assert saved.allergens_possible == ["wheat", "corn"]


def test_allergen_word_that_is_not_one_of_the_11_keys_is_rejected(admin_client, session):
    ing, csrf = scan_and_open(admin_client, session, "salt")
    r = admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, csrf, allergens="whey"))
    assert r.status_code == 400 and "Unknown allergen" in r.text and 'value="whey"' in r.text
    assert get_ing(session, "salt").allergens == []


# --- Task 19: the seeding review list -----------------------------------------------------


def _flag(session, name, note, seen=0):
    ing = get_ing(session, name)
    ing.needs_review, ing.review_note, ing.times_seen = True, note, seen
    session.commit()


def test_needs_review_rows_come_first_and_filter(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    get_ing(session, "salt").times_seen = 50
    session.commit()
    _flag(session, "yeast", "step: luna 2 / haiku 3")
    html = admin_client.get("/admin/ingredients").text
    assert html.index(">yeast</a>") < html.index(">salt</a>")  # flagged beats more often seen
    assert "/admin/ingredients?review=1" in html and "Needs review" in html
    only = admin_client.get("/admin/ingredients?review=1").text
    assert ">yeast</a>" in only and ">salt</a>" not in only and "(needs review)" in only
    index = admin_client.get("/admin").text
    assert "1 ingredient needs review" in index


def test_edit_page_shows_review_note_and_reviewed_save_clears_flag(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    _flag(session, "yeast", "allergens: haiku also flags soybeans")
    ing = get_ing(session, "yeast")
    html = admin_client.get(f"/admin/ingredients/{ing.id}").text
    assert "Needs review" in html and "allergens: haiku also flags soybeans" in html
    admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, token_of(html), step_reason="x"))
    assert get_ing(session, "yeast").needs_review is True  # an unticked save keeps it on the list
    admin_client.post(f"/admin/ingredients/{ing.id}", data=form_for(ing, token_of(html), reviewed="on"))
    after = get_ing(session, "yeast")
    assert after.needs_review is False and after.status == "reviewed"
    assert after.review_note == "allergens: haiku also flags soybeans"  # kept as a record
    assert ">yeast</a>" not in admin_client.get("/admin/ingredients?review=1").text
    page = admin_client.get(f"/admin/ingredients/{ing.id}").text
    assert "already reviewed" in page


def test_review_note_is_escaped_and_never_public(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    _flag(session, "yeast", "<script>xyzzy</script>")
    ing = get_ing(session, "yeast")
    assert "<script>xyzzy</script>" not in admin_client.get(f"/admin/ingredients/{ing.id}").text
    assert "xyzzy" not in admin_client.get(f"/ingredient/{ing.id}").text


def test_review_list_filters_by_disagreement_kind(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    _flag(session, "yeast", "step: luna 2 / haiku 3; allergens: haiku also flags wheat")
    _flag(session, "salt", "role: luna functional (base_food) / haiku cosmetic (flavor)")
    html = admin_client.get("/admin/ingredients").text
    assert "/admin/ingredients?review=allergens" in html
    only = admin_client.get("/admin/ingredients?review=allergens").text
    assert ">yeast</a>" in only and ">salt</a>" not in only
    assert "haiku also flags wheat" in only  # the note shows in the list
    roles = admin_client.get("/admin/ingredients?review=role").text
    assert ">salt</a>" in roles and ">yeast</a>" not in roles
    steps = admin_client.get("/admin/ingredients?review=step").text
    assert ">yeast</a>" in steps and ">salt</a>" not in steps
    index = admin_client.get("/admin").text
    assert "1 with allergen disagreements" in index
