"""Tests for build_arm_b.py that need no network, GPU or model."""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from build_arm_b import (ROOT, allowed_title, crawl_category, read_rows, split_by_page,  # noqa: E402
                         get_test_destinations, write_rows)


def test_test_destinations_are_excluded():
    excluded = get_test_destinations(ROOT / "configs" / "wikivoyage.yaml")
    assert "Varanasi" in excluded and "Hampi" in excluded
    assert not allowed_title("Varanasi", excluded, [])
    assert not allowed_title("Jaipur/Old City", excluded, [])        # district sub-page of a test destination
    assert allowed_title("Jodhpur", excluded, [])
    assert allowed_title("Jaipur Division", excluded, [])             # region page: kept, overlap check guards it
    assert not allowed_title("Aurangabad (disambiguation)", excluded, ["disambiguation"])


def test_crawl_category_follows_subcategories_and_continuation():
    tree = {
        "Category:India": [{"ns": 0, "title": "Delhi"}, {"ns": 14, "title": "Category:South"}],
        "Category:South": [{"ns": 0, "title": "Kochi"}, {"ns": 14, "title": "Category:Kerala"},
                           {"ns": 14, "title": "Category:India"}],  # a loop must not hang
        "Category:Kerala": [{"ns": 0, "title": "Munnar"}, {"ns": 0, "title": "Thekkady"}],
    }

    def fake_get(params):
        members = tree[params["cmtitle"]]
        if params["cmtitle"] == "Category:Kerala":  # two result pages
            if "cmcontinue" not in params:
                return {"query": {"categorymembers": members[:1]}, "continue": {"cmcontinue": "x"}}
            return {"query": {"categorymembers": members[1:]}}
        return {"query": {"categorymembers": members}}

    assert crawl_category("Category:India", 5, fake_get, pause=0) == ["Delhi", "Kochi", "Munnar", "Thekkady"]
    assert crawl_category("Category:India", 1, fake_get, pause=0) == ["Delhi", "Kochi"]


def test_split_by_page_keeps_pages_apart_and_sizes():
    pairs = [{"title": f"P{i // 10}", "en": f"e{i}", "hi": f"h{i}"} for i in range(200)]
    train, dev = split_by_page(pairs, dev_size=25, train_size=100, seed=1)
    assert len(dev) == 25 and len(train) == 100
    assert not {p["title"] for p in train} & {p["title"] for p in dev}
    assert split_by_page(pairs, 25, 100, 1) == (train, dev)  # reproducible


def test_tsv_round_trip_with_tabs_quotes_and_backslashes(tmp_path):
    path = tmp_path / "x.tsv"
    rows = [{"id": "a", "hi": 'वह "होटल" में \\ है'}, {"id": "b", "hi": "सरल"}]
    write_rows(path, rows[:1], ["id", "hi"], mode="a")
    write_rows(path, rows[1:], ["id", "hi"], mode="a")  # appending must not repeat the header
    assert read_rows(path) == rows


def test_config_sizes_match_arm_a():
    cfg = yaml.safe_load(open(ROOT / "configs" / "finetune_arm_b.yaml", encoding="utf-8"))
    assert cfg["name"] == "arm_b"
    assert cfg["train_size"] == 13754 and cfg["dev_size"] == 500
    assert cfg["target_sentences"] > cfg["train_size"] + cfg["dev_size"]


def test_extra_filters_for_region_pages():
    from build_arm_b import extra_reject_reason

    assert extra_reject_reason("24.777272 94.063219 2 Andro (ꯑꯟꯗ꯭ꯔꯣ) — housing a 2000-year-old fireplace.") == "coordinates"
    assert extra_reject_reason("The temple is called மீனாட்சி அம்மன் கோவில் by locals.") == "non_latin"
    assert extra_reject_reason("Many believe dying here brings moksha, mukti or nirvāṇa.") is None
    assert extra_reject_reason("Tickets cost ₹40 and the fort opens at 9:30AM.") is None
