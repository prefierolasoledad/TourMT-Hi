"""Human-evaluation sheet maker and scorer, on fake data in a temporary folder (no real ratings)."""
import csv
import json
import sys
from argparse import Namespace
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import human_eval as he  # noqa: E402

openpyxl = pytest.importorskip("openpyxl")

ROWS = [{"id": f"t{i:02d}", "en": f"Sentence {i}.", "category": c}
        for i, c in enumerate(["food"] * 5 + ["transport"] * 5 + ["history"] * 5)]


def test_pick_sentences_balanced_and_reproducible():
    a = he.pick_sentences(ROWS, 7, seed=1)
    assert len(a) == 7 and len({r["id"] for r in a}) == 7
    assert sorted(Counter(r["category"] for r in a).values()) == [2, 2, 3]
    assert [r["id"] for r in a] == [r["id"] for r in he.pick_sentences(ROWS, 7, seed=1)]


def test_identical_outputs_are_shown_once_and_names_hidden():
    picked = ROWS[:2]
    outputs = {"it2-200m": {"t00": "क", "t01": "ख"}, "lora-a-s42": {"t00": "क ", "t01": "ग"},
               "lora-b-s42": {"t00": "क", "t01": "घ"}}
    sheet, key = he.build_items(picked, outputs, seed=3)
    assert [r["item"] for r in sheet] == [1, 2, 2, 2]
    assert key[0]["systems"] == "it2-200m,lora-a-s42,lora-b-s42"
    assert sorted(k["systems"] for k in key[1:]) == ["it2-200m", "lora-a-s42", "lora-b-s42"]
    assert sheet[1]["english"] == "Sentence 1." and sheet[2]["english"] == ""
    assert not any(s in str(row) for row in sheet for s in he.SYSTEMS)


def test_parse_errors():
    assert he.parse_errors("name, NUM; omit") == ({"NAME", "NUM", "OMIT"}, [])
    assert he.parse_errors("NAMES") == (set(), ["NAMES"])


def test_kappas():
    assert he.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert he.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert he.weighted_kappa([], []) is None


def test_score_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(he, "OUT_DIR", tmp_path)
    monkeypatch.setattr(he, "KEY", tmp_path / "key.tsv")
    monkeypatch.setattr(he, "RESULTS", tmp_path / "human_eval.json")
    outputs = {s: {r["id"]: f"{s} {r['id']}" for r in ROWS} for s in he.SYSTEMS}
    sheet, key = he.build_items(ROWS[:4], outputs, seed=0)
    with open(he.KEY, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "id", "category", "output", "systems"], delimiter="\t")
        w.writeheader()
        w.writerows(key)
    # fake ratings: arm B outputs get 5, all others 3; rater 2 identical -> perfect agreement
    for rater in he.RATERS:
        rows = [{**r, "adequacy": 5 if k["systems"] == "lora-b-s42" else 3, "fluency": 4,
                 "errors": "" if k["systems"] == "lora-b-s42" else "NUM"} for r, k in zip(sheet, key)]
        he.write_xlsx(tmp_path / f"{rater}.xlsx", rows)
    he.score(Namespace(allow_partial=False))
    rep = json.loads(he.RESULTS.read_text(encoding="utf-8"))
    assert rep["systems"]["lora-b-s42"]["adequacy"] == 5 and rep["systems"]["it2-200m"]["adequacy"] == 3
    assert rep["systems"]["it2-200m"]["errors_per_100"] == {"NUM": 100.0}
    assert rep["vs_baseline"]["lora-b-s42"]["adequacy"]["better"] == 4
    assert rep["agreement"]["fluency"]["exact"] == 1.0


def test_bad_rating_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(he, "OUT_DIR", tmp_path)
    monkeypatch.setattr(he, "KEY", tmp_path / "key.tsv")
    outputs = {s: {r["id"]: s for r in ROWS} for s in he.SYSTEMS}
    sheet, key = he.build_items(ROWS[:1], outputs, seed=0)
    he.write_xlsx(tmp_path / "rater1.xlsx", [{**sheet[0], "adequacy": "7", "errors": "TYPO"}] + sheet[1:])
    problems, _ = he.check_sheet(he.read_sheet(tmp_path / "rater1.xlsx"), [{k: str(v) for k, v in x.items()} for x in key], "rater1")
    assert any("not 1-5" in p for p in problems) and any("unknown error code" in p for p in problems)
