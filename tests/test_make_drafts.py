"""Tests for make_drafts.py file handling (no GPU, no downloads)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from make_drafts import DRAFT_COLUMNS, merge_into_shortlist, read_tsv, update_drafts, write_tsv  # noqa: E402

COLS = ["id", "english", "keep", "category", "hindi", "minutes", "notes"]


def _shortlist(path):
    rows = [{"id": "t1", "english": "The fort opens at 9.", "keep": "1", "category": "prices_times",
             "hindi": "किला 9 बजे खुलता है।", "minutes": "2", "notes": "my own"},
            {"id": "t2", "english": "Take the ferry.", "keep": "", "category": "", "hindi": "", "minutes": "",
             "notes": ""}]
    write_tsv(path, COLS, rows)
    return rows


def test_drafts_go_before_hindi_and_own_work_is_kept(tmp_path):
    sl, dr = tmp_path / "shortlist.tsv", tmp_path / "drafts.tsv"
    before = _shortlist(sl)
    update_drafts(dr, ["t1", "t2"], ["The fort opens at 9.", "Take the ferry."], DRAFT_COLUMNS[0], ["A1", "A2"])
    update_drafts(dr, ["t1", "t2"], ["The fort opens at 9.", "Take the ferry."], DRAFT_COLUMNS[1], ["B1", "B2"])
    assert merge_into_shortlist(sl, dr) == (2, 0)
    cols, rows = read_tsv(sl)
    assert cols == ["id", "english", "keep", "category", *DRAFT_COLUMNS, "hindi", "minutes", "notes"]
    for b, r in zip(before, rows):
        assert all(r[c] == b[c] for c in COLS)  # your columns are untouched
    assert rows[0][DRAFT_COLUMNS[0]] == "A1" and rows[1][DRAFT_COLUMNS[1]] == "B2"
    merge_into_shortlist(sl, dr)  # merging twice does not duplicate columns
    assert read_tsv(sl)[0] == cols


def test_merge_refuses_changed_english(tmp_path):
    sl, dr = tmp_path / "shortlist.tsv", tmp_path / "drafts.tsv"
    _shortlist(sl)
    update_drafts(dr, ["t1"], ["Something else."], DRAFT_COLUMNS[0], ["A1"])
    with pytest.raises(ValueError):
        merge_into_shortlist(sl, dr)


def test_draft_text_cannot_break_the_tsv(tmp_path):
    dr = tmp_path / "drafts.tsv"
    update_drafts(dr, ["t1"], ["x"], DRAFT_COLUMNS[0], ["line one\nline\ttwo"])
    assert read_tsv(dr)[1][0][DRAFT_COLUMNS[0]] == "line one line two"
