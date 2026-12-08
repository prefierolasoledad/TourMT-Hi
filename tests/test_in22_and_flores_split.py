"""IN22 tourism loader, IN22 overlap check and FLORES source split - without network or models."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402
from check_in22_overlap import find_overlaps  # noqa: E402
from flores_by_source import source_of  # noqa: E402

GEN = (("id", "domain", "eng_Latn", "hin_Deva", "mai_Deva"),
       ({"id": 1, "domain": "Tourism", "eng_Latn": "The fort opens at nine.", "hin_Deva": "किला नौ बजे खुलता है।",
         "mai_Deva": "किला नौ बजे खुजैत अछि।"},
        {"id": 2, "domain": "news", "eng_Latn": "x", "hin_Deva": "y", "mai_Deva": "z"}))
CONV = (("id", "domain", "eng_Latn", "hin_Deva", "mai_Deva"),
        ({"id": 7, "domain": "tourism", "eng_Latn": "Is the hotel near the station?",
          "hin_Deva": "क्या होटल स्टेशन के पास है?", "mai_Deva": ""},))


@pytest.fixture
def fake_in22(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "in22_table", lambda name: GEN if name == "gen" else CONV)
    monkeypatch.setattr(data, "IN22_EXCLUDE", tmp_path / "exclude.txt")
    return tmp_path / "exclude.txt"


def test_in22_tourism_only_tourism_rows_and_prefixed_ids(fake_in22):
    ids, src, ref = data.load_pair("in22_tourism", "test", "en", "hi")
    assert ids == ["gen-1", "conv-7"] and src[0] == "The fort opens at nine."
    assert data.load_pair("in22_tourism", "test", "en", "mai")[0] == ["gen-1"]  # empty Maithili skipped


def test_in22_exclusion_file(fake_in22):
    fake_in22.write_text("conv-7\n", encoding="utf-8")
    assert data.load_pair("in22_tourism", "test", "en", "hi")[0] == ["gen-1"]


def test_in22_wrong_layout_fails_loudly(monkeypatch):
    monkeypatch.setattr(data, "in22_table", lambda name: (("id", "text"), ({"id": 1, "text": "a"},)))
    with pytest.raises(ValueError, match="columns are"):
        data.in22_tourism("en")


def test_find_overlaps_names_the_sentence():
    test = {"gen-1": {"en": "The old fort opens every day at nine in the morning for visitors."},
            "conv-7": {"hi": "क्या होटल स्टेशन के पास है?"}}
    pairs = [("arm_b/train", "The old fort opens every day at nine in the morning for visitors and guides.", "क"),
             ("arm_a/train", "Unrelated sentence about trains.", "क्या होटल स्टेशन के पास है?")]
    found = find_overlaps(test, pairs)
    assert found == {"gen-1": "arm_b/train (near_dup)", "conv-7": "arm_a/train (exact)"}


def test_flores_source_labels():
    assert source_of({"domain": "wikivoyage"}) == "wikivoyage"
    assert source_of({"url": "https://en.wikinews.org/wiki/X"}) == "wikinews"
    assert source_of({"url": "https://en.wikibooks.org/wiki/Wikijunior:Dinosaurs"}) == "wikijunior"
    assert source_of({}) == "unknown"
