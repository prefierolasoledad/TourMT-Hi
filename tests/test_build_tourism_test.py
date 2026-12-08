import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from build_tourism_test import build, categories, check_rows, missing_numbers, origin_tag  # noqa: E402


def row(i, keep="1", hindi="मंदिर सुबह 6 बजे खुलता है।", category="prices_times", notes="own", english=None):
    return {"id": f"tour{i:05d}", "english": english or "The temple opens at 6 AM.", "keep": keep,
            "category": category, "hindi": hindi, "minutes": "2", "notes": notes, "destination": "Agra",
            "region": "north", "has_number": "1", "source_url": "u", "revision_id": "1"}


def test_origin_tag():
    assert origin_tag("A") == "A" and origin_tag("a+b") == "A+B" and origin_tag("OWN, fixed price") == "own"
    assert origin_tag("A=B") == "A=B" and origin_tag("B checked twice") == "B"
    assert origin_tag("Agra spelling?") == "" and origin_tag("") == ""


def test_missing_numbers_accepts_devanagari_digits_and_separators():
    assert missing_numbers("Entry ₹1,200 from 9:30", "प्रवेश ₹1200, ९:३० से") == []
    assert missing_numbers("Open 6AM to 9PM", "सुबह 6 बजे से") == ["9"]


def test_check_rows_errors_and_warnings():
    cats = categories()
    rows = [row(1), row(2, hindi=""), row(3, category=""), row(4, keep="yes"), row(5, hindi="The temple opens"),
            row(6, hindi="मंदिर सुबह खुलता है।"), row(7, notes="looks fine")]
    errors, warnings = check_rows(rows, "hindi", cats, "shortlist")
    text = "\n".join(errors)
    assert "tour00003: kept but no category" in text
    assert "tour00004: keep must be" in text
    assert "tour00005: hindi is not in Devanagari" in text
    assert "tour00001" not in text and "tour00002" not in text  # unfinished is not an error in --check
    assert any("tour00006" in w and "['6']" in w for w in warnings)
    assert any("tour00007" in w and "origin tag" in w for w in warnings)


def test_build_merges_maithili_only_when_both_kept():
    you = [row(1, notes="A+B"), row(2), row(3, keep="0")]
    mai = [{"id": "tour00001", "english": you[0]["english"], "keep": "1", "maithili": "मंदिर भोरे 6 बजे खुजैत अछि।",
            "minutes": "3"},
           {"id": "tour00002", "english": you[1]["english"], "keep": "0", "maithili": ""},
           {"id": "tour00003", "english": you[2]["english"], "keep": "1", "maithili": "किछु"}]
    out, stats = build(you, mai, allow_partial=False)
    assert [r["id"] for r in out] == ["tour00001", "tour00002"]
    assert out[0]["mai"] and not out[1]["mai"] and out[0]["ref_origin"] == "A+B"
    assert stats["with_maithili"] == 1 and stats["skipped"]["maithili_translated_but_you_dropped"] == 1


def test_build_refuses_unfinished_unless_partial():
    you = [row(1), row(2, hindi="")]
    with pytest.raises(ValueError):
        build(you, [], allow_partial=False)
    out, stats = build(you, [], allow_partial=True)
    assert len(out) == 1 and stats["skipped"]["kept_without_hindi"] == 1


def test_build_detects_changed_english():
    you = [row(1)]
    mai = [{"id": "tour00001", "english": "Something else.", "keep": "1", "maithili": "किछु"}]
    with pytest.raises(ValueError):
        build(you, mai, allow_partial=False)


def test_read_tsv_handles_excel_files(tmp_path):
    from build_tourism_test import read_tsv

    content = "id\tkeep\tmaithili\tnotes\r\nt1\t1\tमंदिर\r\nt2\t0\t\t\r\n"
    for enc, bom in [("utf-16", b""), ("utf-8", b"\xef\xbb\xbf"), ("utf-8", b"")]:
        p = tmp_path / f"s_{enc}_{len(bom)}.tsv"
        p.write_bytes(bom + content.encode(enc))
        rows = read_tsv(p)
        assert rows == [{"id": "t1", "keep": "1", "maithili": "मंदिर", "notes": ""},
                        {"id": "t2", "keep": "0", "maithili": "", "notes": ""}]


def test_built_file_loads_for_every_direction(tmp_path, monkeypatch):
    """The file build() makes is what translate.py reads: en-mai uses only rows with Maithili."""
    import csv

    import data
    from build_tourism_test import OUT_COLUMNS

    you = [row(1), row(2)]
    mai = [{"id": "tour00001", "english": you[0]["english"], "keep": "1", "maithili": "मंदिर भोरे 6 बजे खुजैत अछि।"}]
    out, _ = build(you, mai, allow_partial=False)
    path = tmp_path / "tourism_test.tsv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(out)
    monkeypatch.setattr(data, "TOURISM_TSV", path)
    assert data.load_pair("tourism", "test", "en", "hi")[0] == ["tour00001", "tour00002"]
    assert data.load_pair("tourism", "test", "en", "mai")[0] == ["tour00001"]
    assert data.load_pair("tourism", "test", "hi", "en")[1][0].startswith("मंदिर")
