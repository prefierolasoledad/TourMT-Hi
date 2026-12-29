"""FLORES control set: your own Hindi for 50 FLORES devtest sentences, made EXACTLY like the tourism references
(post-editing draft A = IndicTrans2-1B and draft B = NLLB-200 3.3B, or writing your own).

Why: the tourism test scores 3-4 chrF++ below FLORES. But the tourism references are yours and the FLORES
references are by professional translators - part of the gap could be translation STYLE, not the domain.
Scoring the models on FLORES against YOUR references removes that difference:
    gap (same translator) = chrF++(FLORES-50, your refs) - chrF++(tourism, your refs)
If this gap is still ~3-4 points, the domain gap is real; if it shrinks to ~0, it was mostly style.

Stages:
    select  (Colab; FLORES+ is gated)   50 devtest sentences, ~17 per source (Wikinews / Wikijunior /
                                        Wikivoyage), fixed seed -> data/flores_control/selection.tsv
    drafts  (Colab GPU, like notebook 04)  --draft b (Colab Python) / --draft a (venv-eval)
    sheet   (anywhere)                  data/flores_control/flores_control.xlsx for you to fill in
    score   (laptop or Colab, CPU)      after you filled the `hindi` column -> results/flores_control.json

No translation of the evaluated systems is needed: their FLORES devtest outputs already exist in outputs/.
The FLORES references are NOT shown in the sheet (so they cannot influence your Hindi).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_drafts import DRAFT_COLUMNS, DRAFT_MODELS, read_tsv, update_drafts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data" / "flores_control"
SELECTION = DIR / "selection.tsv"
DRAFTS = DIR / "drafts.tsv"
SHEET = DIR / "flores_control.xlsx"
RESULTS = ROOT / "results" / "flores_control.json"
TOURISM_SHORTLIST = ROOT / "data" / "tourism_test" / "shortlist.tsv"
SHEET_COLUMNS = ["id", "source", "english", *DRAFT_COLUMNS, "hindi", "notes"]
SYSTEMS = ["it2-200m", "nllb600m", "lora-a-s42", "lora-a-s43", "lora-a-s44", "lora-b-s42", "lora-b-s43", "lora-b-s44"]
SOURCES = ["wikinews", "wikijunior", "wikivoyage"]


# ---------------------------------------------------------------- select
def pick(rows: list[dict], n: int, seed: int) -> list[dict]:
    """rows: {id, source, english}. ~n/3 per source (remainder to random sources), random inside each."""
    rng = random.Random(seed)
    by_src = {s: sorted((r for r in rows if r["source"] == s), key=lambda r: int(r["id"])) for s in SOURCES}
    quota = {s: n // len(SOURCES) for s in SOURCES}
    for s in rng.sample(SOURCES, n % len(SOURCES)):
        quota[s] += 1
    picked = [r for s in SOURCES for r in rng.sample(by_src[s], quota[s])]
    rng.shuffle(picked)
    return picked


def select(args) -> None:
    from datasets import load_dataset

    from flores_by_source import FLORES_REPO, source_of

    ds = load_dataset(FLORES_REPO, "eng_Latn", split="devtest")
    rows = [{"id": str(r["id"]), "source": source_of(r), "english": r["text"]} for r in ds]
    if SELECTION.exists() and not args.force:
        sys.exit(f"{SELECTION.name} exists already (use --force only before any drafts or Hindi exist).")
    picked = pick(rows, args.n, args.seed)
    DIR.mkdir(parents=True, exist_ok=True)
    with open(SELECTION, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "source", "english"], delimiter="\t")
        w.writeheader()
        w.writerows(picked)
    print(f"{len(picked)} FLORES devtest sentences -> {SELECTION}: {dict(Counter(r['source'] for r in picked))}")


# ---------------------------------------------------------------- drafts
def drafts(args) -> None:
    from make_drafts import translate

    _, rows = read_tsv(SELECTION)
    rows = rows[: args.limit] if args.limit else rows
    m = DRAFT_MODELS[args.draft]
    print(f"Draft {args.draft}: {m['model']} for {len(rows)} sentences")
    texts = translate(args.draft, [r["english"] for r in rows], 16)
    for r, t in list(zip(rows, texts))[:3]:
        print(f"\nEN: {r['english']}\nHI: {t}")
    if args.limit:
        print("\n(--limit: quick test, nothing saved)")
        return
    update_drafts(DRAFTS, [r["id"] for r in rows], [r["english"] for r in rows], m["column"], texts)
    meta_path = DIR / "drafts_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta[m["column"]] = {**m, "num_beams": 4, "n_sentences": len(texts), "made_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved column {m['column']} in {DRAFTS}")


# ---------------------------------------------------------------- sheet
def read_sheet(path: Path) -> list[dict]:
    from openpyxl import load_workbook

    ws = load_workbook(path, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    cell = lambda v: "" if v is None else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip())  # noqa: E731
    return [dict(zip(head, map(cell, r))) for r in rows[1:] if any(v not in (None, "") for v in r)]


def sheet(args) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font

    if SHEET.exists() and any(r.get("hindi") for r in read_sheet(SHEET)):
        sys.exit(f"{SHEET.name} already contains your Hindi: not overwritten.")
    _, sel = read_tsv(SELECTION)
    _, dr = read_tsv(DRAFTS)
    by_id = {d["id"]: d for d in dr}
    missing = [r["id"] for r in sel if not all(by_id.get(r["id"], {}).get(c) for c in DRAFT_COLUMNS)]
    if missing:
        sys.exit(f"{len(missing)} sentences have no drafts yet (run the drafts stage for a and b): {missing[:5]}")
    wb = Workbook()
    ws = wb.active
    ws.title = "flores_control"
    ws.append(SHEET_COLUMNS)
    for r in sel:
        ws.append([r["id"], r["source"], r["english"], *[by_id[r["id"]][c] for c in DRAFT_COLUMNS], "", ""])
    widths = {"id": 6, "source": 11, "english": 55, DRAFT_COLUMNS[0]: 50, DRAFT_COLUMNS[1]: 50, "hindi": 55, "notes": 20}
    for i, col in enumerate(SHEET_COLUMNS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = widths[col]
        ws.cell(1, i).font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    wb.save(SHEET)
    print(f"{len(sel)} sentences -> {SHEET}")


# ---------------------------------------------------------------- score
def chrf(hyps: list[str], refs: list[str]) -> float:
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2).corpus_score(hyps, [refs]).score


def bootstrap_gap(a_h, a_r, b_h, b_r, n_samples: int, seed: int) -> list[float]:
    """95% CI of chrF++(a) - chrF++(b) for two DIFFERENT sentence sets (each resampled on its own)."""
    rng = random.Random(seed)
    gaps = []
    for _ in range(n_samples):
        ia = [rng.randrange(len(a_h)) for _ in a_h]
        ib = [rng.randrange(len(b_h)) for _ in b_h]
        gaps.append(chrf([a_h[i] for i in ia], [a_r[i] for i in ia]) - chrf([b_h[i] for i in ib], [b_r[i] for i in ib]))
    gaps.sort()
    return [round(gaps[int(0.025 * n_samples)], 2), round(gaps[int(0.975 * n_samples) - 1], 2)]


def run_outputs(run: str) -> dict[str, tuple[str, str]]:
    from evaluate import read_lines

    d = ROOT / "outputs" / run
    return {i: (h, r) for i, h, r in zip(read_lines(d / "ids.txt"), read_lines(d / "hyp.txt"), read_lines(d / "ref.txt"))}


def score(args) -> None:
    from evaluate import make_normalizer

    norm, _ = make_normalizer("hi", True)
    mine = {r["id"]: r for r in read_sheet(SHEET) if r.get("hindi")}
    if not mine:
        sys.exit("No Hindi in the sheet yet.")
    if len(mine) < 50 and not args.allow_partial:
        sys.exit(f"Only {len(mine)}/50 sentences have Hindi (use --allow_partial for an interim result).")
    ids = sorted(mine, key=int)
    _, short = read_tsv(TOURISM_SHORTLIST)
    t_refs = {r["id"]: r for r in short if r.get("keep") == "1" and r.get("hindi")}
    report = {"n_flores": len(ids), "n_tourism": len(t_refs), "systems": {}}
    # how close YOUR references stayed to the drafts, on both sets (comparable post-editing?)
    for col in DRAFT_COLUMNS:
        report[f"your_refs_vs_{col}"] = {
            "flores": round(chrf([norm(mine[i][col]) for i in ids], [norm(mine[i]["hindi"]) for i in ids]), 2),
            "tourism": round(chrf([norm(r[col]) for r in t_refs.values()], [norm(r["hindi"]) for r in t_refs.values()]), 2)}
    print(f"FLORES control: {len(ids)} sentences with your Hindi; tourism: {len(t_refs)}")
    print("Draft vs your reference (chrF++), FLORES / tourism:",
          {c: tuple(v.values()) for c, v in report.items() if c.startswith("your_refs")})
    print(f"\n{'system':<12}{'FLORES-50 prof':>15}{'FLORES-50 yours':>16}{'tourism yours':>14}{'gap (same translator)':>23}")
    for s in SYSTEMS:
        try:
            fl = run_outputs(f"{s}_flores-devtest_en-hi")
            to = run_outputs(f"{s}_tourism-test_en-hi")
        except FileNotFoundError:
            continue
        f_h = [norm(fl[i][0]) for i in ids]
        f_prof = [norm(fl[i][1]) for i in ids]
        f_mine = [norm(mine[i]["hindi"]) for i in ids]
        t_ids = [i for i in to if i in t_refs]
        t_h, t_r = [norm(to[i][0]) for i in t_ids], [norm(to[i][1]) for i in t_ids]
        row = {"flores50_professional_refs": round(chrf(f_h, f_prof), 2), "flores50_your_refs": round(chrf(f_h, f_mine), 2),
               "tourism_your_refs": round(chrf(t_h, t_r), 2)}
        row["gap_same_translator"] = round(row["tourism_your_refs"] - row["flores50_your_refs"], 2)
        if s in ("it2-200m", "nllb600m") and args.n_samples:
            row["gap_ci95"] = bootstrap_gap(t_h, t_r, f_h, f_mine, args.n_samples, 12345)
        report["systems"][s] = row
        ci = f"  CI {row['gap_ci95']}" if "gap_ci95" in row else ""
        print(f"{s:<12}{row['flores50_professional_refs']:>15.2f}{row['flores50_your_refs']:>16.2f}"
              f"{row['tourism_your_refs']:>14.2f}{row['gap_same_translator']:>+23.2f}{ci}")
    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n-> {RESULTS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("drafts")
    p.add_argument("--draft", choices=sorted(DRAFT_MODELS), required=True)
    p.add_argument("--limit", type=int)
    sub.add_parser("sheet")
    p = sub.add_parser("score")
    p.add_argument("--allow_partial", action="store_true")
    p.add_argument("--n_samples", type=int, default=1000, help="bootstrap samples for the gap CI (0 = skip)")
    args = parser.parse_args()
    {"select": select, "drafts": drafts, "sheet": sheet, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
