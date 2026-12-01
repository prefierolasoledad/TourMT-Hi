import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from make_maithili_sheet import balanced_order, status  # noqa: E402

CATS = ["food", "transport", "history", "accommodation"]


def test_balanced_order_keeps_all_rows_and_balances_the_top():
    rows = [{"id": f"t{i:03d}", "category_guess": CATS[i % 4], "english": f"s{i}"} for i in range(100)]
    out = balanced_order(rows, seed=1)
    assert sorted(r["id"] for r in out) == sorted(r["id"] for r in rows)
    top = out[:20]
    assert all(sum(r["category_guess"] == c for r in top) == 5 for c in CATS)
    assert balanced_order(rows, seed=1) == out  # reproducible


def test_status_counts_overlap_with_your_keeps():
    sheet = [{"id": "a", "keep": "1", "maithili": "x"}, {"id": "b", "keep": "1", "maithili": "y"},
             {"id": "c", "keep": "1", "maithili": ""}, {"id": "d", "keep": "0", "maithili": ""},
             {"id": "e", "keep": "", "maithili": ""}]
    shortlist = [{"id": "a", "keep": "1"}, {"id": "b", "keep": "0"}, {"id": "c", "keep": "1"},
                 {"id": "d", "keep": ""}, {"id": "e", "keep": ""}]
    s = status(sheet, shortlist)
    assert s["speaker_decided"] == 4 and s["speaker_kept"] == 3 and s["translated"] == 2
    assert s["kept_by_both"] == 2
    assert s["translated_and_you_dropped"] == 1
    assert s["translated_waiting_for_your_decision"] == 0
