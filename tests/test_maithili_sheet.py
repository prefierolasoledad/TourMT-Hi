import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from make_maithili_sheet import pick  # noqa: E402


def test_pick_only_kept_and_balanced():
    rows = [{"id": f"t{i:03d}", "keep": "1" if i % 4 else "0", "category": ["food", "transport", "history"][i % 3],
             "english": f"s{i}"} for i in range(120)]
    chosen = pick(rows, 30, seed=1)
    assert len(chosen) == 30
    assert all(r["keep"] == "1" for r in chosen)
    counts = {c: sum(r["category"] == c for r in chosen) for c in ("food", "transport", "history")}
    assert max(counts.values()) - min(counts.values()) <= 1
    assert pick(rows, 30, seed=1) == chosen  # reproducible


def test_pick_uses_guess_when_category_empty():
    rows = [{"id": "t1", "keep": "1", "category": "", "category_guess": "food", "english": "x"}]
    assert pick(rows, 5, seed=1)[0]["category"] == "food"
