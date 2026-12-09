"""The typical growing regions table: where each source crop is usually grown."""

import pytest

from ingredientsbuddy import growing


def test_entry_for_spellings():
    assert growing.entry_for("corn").crop == "corn"
    assert growing.entry_for("Maize").crop == "corn"
    beets = growing.entry_for("sugar beets")
    assert beets is not None
    assert growing.entry_for("sugar beet") is beets
    assert growing.entry_for("tapioca").crop == "cassava"
    assert growing.entry_for("palm").crop == "oil palm"
    assert growing.entry_for("milk").crop == "cow's milk"
    assert growing.entry_for("sugarcane").crop == "sugar cane"


def test_unknown_crop():
    assert growing.entry_for("phosphate rock") is None
    assert growing.entry_for("") is None
    assert growing.entry_for("   ") is None


def test_file_is_valid():
    entries = growing.entries()
    assert entries
    crops = [e.crop for e in entries]
    assert len(crops) == len(set(crops))
    for e in entries:
        assert 1 <= len(e.places) <= 5, e.crop
        assert all(p is not None for p in e.places), e.crop
        assert e.names[0] == e.crop
        assert e.note.strip(), e.crop
        assert e.references, e.crop
        assert all(url.startswith("https://") for _, url in e.references), e.crop
        assert all(title.strip() for title, _ in e.references), e.crop


def test_starting_crops_present():
    crops = {e.crop for e in growing.entries()}
    assert crops >= {
        "corn", "wheat", "soybeans", "sugar cane", "sugar beets", "rice", "oats", "potatoes",
        "cassava", "oil palm", "canola", "sunflower", "cocoa", "coffee", "cow's milk", "eggs",
        "peanuts", "tomatoes", "oranges", "apples",
    }


def test_corn_is_us_region():
    corn = growing.entry_for("corn")
    assert any(p.country == "us" and p.kind in ("state", "region") for p in corn.places)
    assert all(p.key != "us" for p in corn.places)


def test_no_entry_uses_the_us_country_point():
    for e in growing.entries():
        assert all(p.key != "us" for p in e.places), e.crop


GOOD = """
- crop: kale
  names: [borecole]
  places: ["us-ca"]
  note: Mostly grown in California.
  references:
    - {title: USDA NASS, url: "https://www.nass.usda.gov/", year: 2022}
"""


def test_loader_accepts_a_good_file(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(GOOD, "utf-8")
    (kale,) = growing._load(path)
    assert kale.names == ("kale", "borecole")
    assert kale.places[0].key == "us-ca"
    assert kale.references == (("USDA NASS (2022)", "https://www.nass.usda.gov/"),)


@pytest.mark.parametrize(
    "bad",
    [
        GOOD.replace('["us-ca"]', '["atlantis"]'),
        GOOD.replace('["us-ca"]', '["us"]'),
        GOOD.replace('["us-ca"]', "[]"),
        GOOD.replace('["us-ca"]', '["cn", "in", "br", "ar", "ua", "ru"]'),
        GOOD.replace("Mostly grown in California.", '""'),
        GOOD.replace("https://www.nass", "http://www.nass"),
        GOOD.replace(", year: 2022", ""),
        GOOD + GOOD.replace("crop: kale", "crop: cabbage"),  # borecole twice
        GOOD + GOOD.replace("[borecole]", "[]"),  # kale twice
        GOOD.replace('["us-ca"]', '"us-ca"'),  # places not a list
        GOOD.replace("[borecole]", "borecole"),  # names not a list
        GOOD.replace(
            '- {title: USDA NASS, url: "https://www.nass.usda.gov/", year: 2022}', "- USDA NASS"
        ),  # reference not a mapping
        GOOD.replace("    - {title", "    {title"),  # references a mapping, not a list
    ],
)
def test_bad_file_names_the_crop(tmp_path, bad):
    path = tmp_path / "g.yaml"
    path.write_text(bad, "utf-8")
    with pytest.raises(ValueError, match="kale|cabbage"):
        growing._load(path)


def test_entry_that_is_not_a_mapping(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(GOOD + "- kale\n", "utf-8")
    with pytest.raises(ValueError, match="not a mapping"):
        growing._load(path)
