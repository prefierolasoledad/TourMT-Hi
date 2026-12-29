"""FLORES control set: sentence picking and scoring, on fake data (no FLORES download, no models)."""
import json
import sys
from argparse import Namespace
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import flores_control as fc  # noqa: E402

ROWS = [{"id": str(i), "source": fc.SOURCES[i % 3], "english": f"Sentence {i}."} for i in range(60)]


def test_pick_balanced_and_reproducible():
    a = fc.pick(ROWS, 50, seed=42)
    assert len(a) == 50 and len({r["id"] for r in a}) == 50
    assert sorted(Counter(r["source"] for r in a).values()) == [16, 17, 17]
    assert [r["id"] for r in a] == [r["id"] for r in fc.pick(ROWS, 50, seed=42)]


def test_score_on_fake_data(tmp_path, monkeypatch):
    pytest.importorskip("sacrebleu")
    openpyxl = pytest.importorskip("openpyxl")
    monkeypatch.setattr(fc, "ROOT", tmp_path)
    monkeypatch.setattr(fc, "SHEET", tmp_path / "sheet.xlsx")
    monkeypatch.setattr(fc, "RESULTS", tmp_path / "out.json")
    monkeypatch.setattr(fc, "TOURISM_SHORTLIST", tmp_path / "shortlist.tsv")
    monkeypatch.setattr(fc, "SYSTEMS", ["it2-200m"])
    words = ["किला", "सुबह", "नौ", "बजे", "खुलता", "है", "टिकट", "पचास", "रुपये", "का"]

    def sent(i, k=0):  # deterministic Hindi-ish sentence, k shifts some words
        return " ".join(words[(i + j + k * (j % 2)) % len(words)] for j in range(6))

    def write_run(name, ids, hyps, refs):
        d = tmp_path / "outputs" / name
        d.mkdir(parents=True)
        for f, lines in (("ids.txt", ids), ("hyp.txt", hyps), ("ref.txt", refs)):
            (d / f).write_text("\n".join(lines), encoding="utf-8")

    f_ids = [str(i) for i in range(5)]
    write_run("it2-200m_flores-devtest_en-hi", f_ids, [sent(i) for i in range(5)], [sent(i, 1) for i in range(5)])
    t_ids = [f"t{i}" for i in range(5)]
    write_run("it2-200m_tourism-test_en-hi", t_ids, [sent(i) for i in range(5)], [sent(i, 2) for i in range(5)])
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(fc.SHEET_COLUMNS)
    for i in f_ids:
        ws.append([i, "wikinews", "x", sent(int(i)), sent(int(i)), sent(int(i)), ""])  # your Hindi == hyp
    wb.save(fc.SHEET)
    cols = ["id", "keep", "hindi", *fc.DRAFT_COLUMNS]
    lines = ["\t".join(cols)] + ["\t".join([t, "1", sent(i, 2), sent(i), sent(i)]) for i, t in enumerate(t_ids)]
    fc.TOURISM_SHORTLIST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fc.score(Namespace(allow_partial=True, n_samples=20))
    rep = json.loads(fc.RESULTS.read_text(encoding="utf-8"))
    row = rep["systems"]["it2-200m"]
    assert row["flores50_your_refs"] == 100.0  # hyp identical to "your" FLORES Hindi
    assert row["gap_same_translator"] == round(row["tourism_your_refs"] - 100.0, 2)
    assert len(row["gap_ci95"]) == 2 and rep["n_flores"] == 5
