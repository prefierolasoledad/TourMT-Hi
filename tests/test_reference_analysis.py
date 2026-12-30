"""Reference analysis: automatic origin, tag check and effort, on fake rows."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import reference_analysis as ra  # noqa: E402


def row(i, hindi, a, b, notes="", keep="1", cat="food"):
    return {"id": f"t{i}", "keep": keep, "hindi": hindi, ra.A: a, ra.B: b, "notes": notes, "category": cat}


def test_auto_origin_is_exact_match_only():
    assert ra.auto_origin("क ख", "क  ख", "ग") == "A"
    assert ra.auto_origin("ग", "क", "ग") == "B"
    assert ra.auto_origin("क", "क", "क") == "A=B"
    assert ra.auto_origin("क ख", "क ग", "क घ") == "edited"


def test_tag_problem():
    assert ra.tag_problem("A", "A") == "" and ra.tag_problem("A", "A=B") == ""
    assert "differs" in ra.tag_problem("A", "edited")
    assert "identical" in ra.tag_problem("own", "B")
    assert ra.tag_problem("", "edited") == "" and ra.tag_problem("A+B", "edited") == ""


def test_analyse_counts_and_effort():
    rows = [row(1, "क ख", "क ख", "ग", "A"), row(2, "नया", "क", "ग", "own"), row(3, "x", "y", "z", "B"),
            row(4, "क", "क", "क", keep="0")]
    rep = ra.analyse(rows, {"hindi_references": {"total_hours_self_reported": [1, 2]}})
    assert rep["sentences_decided"] == 4 and rep["sentences_kept"] == 3
    assert rep["auto_origin"] == {"A": 1, "edited": 2}
    assert list(rep["tag_problems"]) == ["t3"]
    assert rep["effort"]["minutes_per_kept_sentence"] == [20.0, 40.0]


def test_write_draft_match_adds_only_one_column(tmp_path):
    p = tmp_path / "shortlist.tsv"
    cols = ["id", "keep", "hindi", ra.A, ra.B, "notes"]
    p.write_text("\t".join(cols) + "\n" + "t1\t1\tक\tक\tग\tA\n" + "t2\t0\t\tक\tग\t\n", encoding="utf-8")
    assert ra.write_draft_match(p) == {"A": 1, "": 1}
    assert ra.write_draft_match(p) == {"A": 1, "": 1}  # running again does not add a second column
    rows = ra.read_tsv(p)
    assert list(rows[0]) == cols + ["draft_match"] and rows[0]["notes"] == "A"
