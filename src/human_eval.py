"""Blind human evaluation of en->hi tourism translations (plan: RQ3 error types, and a human check of RQ2).

    make   pick ~100 test sentences (same number from every category, fixed seed), put the outputs of the
           original IndicTrans2-200M, arm A and arm B (seed 42, chosen before looking at any output) under
           each English sentence in random order, without model names, and write one Excel sheet per rater.
           Identical outputs are shown ONCE, so they always get the same score and nobody rates twice.
    score  read the filled sheets, map every rating back to the system(s) behind it and report:
           mean adequacy / fluency per system, errors per type, arm vs original (paired bootstrap),
           and how much the two raters agree (weighted kappa; kappa per error type).

The key (which output came from which system) is in data/human_eval/key.tsv. Raters must not open it.

Usage (laptop):
    python src/human_eval.py make                 # data/human_eval/rater1.xlsx, rater2.xlsx, key.tsv
    python src/human_eval.py score                # after rating -> results/human_eval.json
    python src/human_eval.py score --allow_partial  # progress report while rating
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_TSV = ROOT / "data" / "tourism_test" / "tourism_test.tsv"
OUT_DIR = ROOT / "data" / "human_eval"
KEY = OUT_DIR / "key.tsv"
RESULTS = ROOT / "results" / "human_eval.json"
SYSTEMS = ["it2-200m", "lora-a-s42", "lora-b-s42"]
BASELINE = "it2-200m"
RATERS = ["rater1", "rater2"]
SHEET_COLUMNS = ["item", "id", "english", "output", "hindi_translation", "adequacy", "fluency", "errors", "notes"]
RATER_COLUMNS = ["adequacy", "fluency", "errors", "notes"]
ERROR_CODES = {
    "NAME": "a name of a person, place, temple, dish... is wrong or badly written in Devanagari",
    "TERM": "a cultural, religious, food or travel term is wrong, missing or unnatural",
    "NUM": "a number, price, time, date, distance or unit is wrong",
    "MEAN": "wrong meaning: a word or phrase is mistranslated",
    "OMIT": "something in the English is missing in the Hindi",
    "ADD": "the Hindi adds something that is not in the English",
    "GRAM": "grammar: gender, agreement, case, word order",
    "REG": "register / style: too formal, too Sanskritised or unnatural for a traveller",
    "OTHER": "anything else (write what in notes)",
}
ADEQUACY = {5: "all the meaning of the English", 4: "almost all; a small slip", 3: "the main meaning, but parts are wrong or missing",
            2: "only a little of the meaning", 1: "none, or the opposite meaning"}
FLUENCY = {5: "perfect, natural Hindi", 4: "good Hindi with small issues", 3: "understandable but unnatural",
           2: "hard to understand", 1: "not understandable"}


# ---------------------------------------------------------------- make
def read_test() -> list[dict]:
    with open(TEST_TSV, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_outputs(system: str) -> dict[str, str]:
    d = ROOT / "outputs" / f"{system}_tourism-test_en-hi"
    ids = (d / "ids.txt").read_text(encoding="utf-8").split("\n")
    hyp = (d / "hyp.txt").read_text(encoding="utf-8").split("\n")
    return {i: h for i, h in zip(ids, hyp) if i}


def pick_sentences(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Same number per category (the remainder goes to randomly chosen categories), random inside each."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    cats = sorted(by_cat)
    quota = {c: n // len(cats) for c in cats}
    for c in rng.sample(cats, n % len(cats)):
        quota[c] += 1
    picked = []
    for c in cats:
        if len(by_cat[c]) < quota[c]:
            raise ValueError(f"category {c} has only {len(by_cat[c])} sentences, {quota[c]} needed")
        picked += rng.sample(sorted(by_cat[c], key=lambda r: r["id"]), quota[c])
    rng.shuffle(picked)
    return picked


def build_items(picked: list[dict], outputs: dict[str, dict[str, str]], seed: int) -> tuple[list[dict], list[dict]]:
    """Sheet rows (no system names) and key rows. Identical outputs of a sentence become one row."""
    rng = random.Random(seed + 1)
    sheet, key = [], []
    for item, r in enumerate(picked, 1):
        groups: dict[str, list[str]] = {}
        for s in SYSTEMS:
            groups.setdefault(" ".join(outputs[s][r["id"]].split()), []).append(s)
        texts = list(groups)
        rng.shuffle(texts)
        for k, text in enumerate(texts, 1):
            sheet.append({"item": item, "id": r["id"], "english": r["en"] if k == 1 else "", "output": k,
                          "hindi_translation": text, **{c: "" for c in RATER_COLUMNS}})
            key.append({"item": item, "id": r["id"], "category": r["category"], "output": k,
                        "systems": ",".join(groups[text])})
    return sheet, key


def write_xlsx(path: Path, rows: list[dict]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "rate"
    ws.append(SHEET_COLUMNS)
    for r in rows:
        ws.append([r[c] for c in SHEET_COLUMNS])
    widths = {"item": 6, "id": 11, "english": 55, "output": 7, "hindi_translation": 60, "adequacy": 10,
              "fluency": 10, "errors": 16, "notes": 30}
    shade = PatternFill("solid", fgColor="EEF2F7")
    for i, col in enumerate(SHEET_COLUMNS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = widths[col]
        ws.cell(1, i).font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        item = row[0].value
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if item % 2 == 0:
                cell.fill = shade
    ws.freeze_panes = "A2"
    score = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    ws.add_data_validation(score)
    last = len(rows) + 1
    score.add(f"F2:G{last}")

    info = wb.create_sheet("instructions")
    lines = [
        "How to rate (please read once before starting)",
        "",
        "Each English sentence is followed by 1-3 Hindi translations made by different systems, in random order.",
        "Rate every translation on its own, comparing it with the English. Do not try to guess which system made it.",
        "If two systems produced exactly the same Hindi, it is shown only once.",
        "Do not use any MT tool or the test-set references while rating.",
        "",
        "adequacy (1-5): how much of the MEANING of the English is in the Hindi?",
        *[f"  {k} = {v}" for k, v in ADEQUACY.items()],
        "",
        "fluency (1-5): how good is the Hindi AS HINDI (read it without the English)?",
        *[f"  {k} = {v}" for k, v in FLUENCY.items()],
        "",
        "errors: the codes of every error type you see, separated by commas (e.g. NAME, NUM). Empty = no error.",
        *[f"  {k:<6} {v}" for k, v in ERROR_CODES.items()],
        "",
        "notes: optional - anything worth remembering (e.g. the correct name, or what OTHER means).",
        "Save the file as it is (.xlsx). Partly filled is fine; you can continue later.",
    ]
    for line in lines:
        info.append([line])
    info.column_dimensions["A"].width = 120
    info["A1"].font = Font(bold=True, size=13)
    wb.move_sheet("instructions", offset=-1)
    wb.active = 1
    wb.save(path)


def sheet_has_ratings(path: Path) -> bool:
    return path.exists() and any((r.get(c) or "").strip() for r in read_sheet(path) for c in RATER_COLUMNS)


def make(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for rater in RATERS:
        if sheet_has_ratings(OUT_DIR / f"{rater}.xlsx"):
            sys.exit(f"{rater}.xlsx already contains ratings: not overwritten.")
    outputs = {s: read_outputs(s) for s in SYSTEMS}
    picked = pick_sentences(read_test(), args.n, args.seed)
    sheet, key = build_items(picked, outputs, args.seed)
    for rater in RATERS:
        write_xlsx(OUT_DIR / f"{rater}.xlsx", sheet)
    with open(KEY, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "id", "category", "output", "systems"], delimiter="\t")
        w.writeheader()
        w.writerows(key)
    per_item = Counter(Counter(k["item"] for k in key).values())
    print(f"{len(picked)} sentences, {len(sheet)} translations to rate per rater "
          f"(sentences with 1/2/3 different outputs: {per_item.get(1, 0)}/{per_item.get(2, 0)}/{per_item.get(3, 0)})")
    print("by category:", dict(sorted(Counter(p["category"] for p in picked).items())))
    print(f"-> {OUT_DIR}/rater1.xlsx, rater2.xlsx (identical) and key.tsv (do NOT show the key to raters)")


# ---------------------------------------------------------------- score
def read_sheet(path: Path) -> list[dict]:
    from openpyxl import load_workbook

    ws = load_workbook(path, data_only=True)["rate"]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]

    def cell(v):
        if v is None:
            return ""
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v).strip()

    return [dict(zip(head, map(cell, r))) for r in rows[1:] if any(v not in (None, "") for v in r)]


def parse_errors(text: str) -> tuple[set[str], list[str]]:
    codes, bad = set(), []
    for part in text.replace(";", ",").replace("/", ",").split(","):
        p = part.strip().upper()
        if p:
            (codes.add(p) if p in ERROR_CODES else bad.append(part.strip()))
    return codes, bad


def check_sheet(rows: list[dict], key: list[dict], who: str) -> tuple[list[str], int]:
    """Problems in one filled sheet, and how many rows are fully rated."""
    problems, done = [], 0
    if [(r["item"], r["output"]) for r in rows] != [(k["item"], k["output"]) for k in key]:
        problems.append(f"{who}: rows were added, removed or re-ordered - use a fresh copy of the sheet")
        return problems, 0
    for r in rows:
        where = f"{who} item {r['item']} output {r['output']}"
        a, fl = r.get("adequacy", ""), r.get("fluency", "")
        for name, v in (("adequacy", a), ("fluency", fl)):
            if v and v not in list("12345"):
                problems.append(f"{where}: {name} {v!r} is not 1-5")
        _, bad = parse_errors(r.get("errors", ""))
        if bad:
            problems.append(f"{where}: unknown error code(s) {bad} (use {', '.join(ERROR_CODES)})")
        done += bool(a in list("12345") and fl in list("12345"))
    return problems, done


def weighted_kappa(a: list[int], b: list[int], k: int = 5) -> float | None:
    """Quadratic-weighted Cohen's kappa for ratings 1..k."""
    n = len(a)
    if n == 0:
        return None
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[x - 1][y - 1] += 1
    ra = [sum(row) for row in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = [[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]
    num = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w[i][j] * ra[i] * rb[j] / n for i in range(k) for j in range(k))
    return None if den == 0 else round(1 - num / den, 3)


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def paired_bootstrap(diffs: list[float], n_samples: int = 1000, seed: int = 12345) -> dict:
    rng = random.Random(seed)
    n = len(diffs)
    mean = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_samples))
    other = sum(b <= 0 for b in boots) if mean > 0 else sum(b >= 0 for b in boots)
    return {"delta": round(mean, 3), "ci95": [round(boots[int(0.025 * n_samples)], 3), round(boots[int(0.975 * n_samples) - 1], 3)],
            "p": round(min(1.0, 2 * other / n_samples), 3)}


def per_system(key: list[dict], ratings: dict[str, list[dict]]) -> dict[str, dict[str, dict]]:
    """{system: {item: {"adequacy", "fluency", "errors"}}}, averaged over raters who rated that row."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for i, k in enumerate(key):
        vals = []
        for rows in ratings.values():
            r = rows[i]
            if r["adequacy"] in list("12345") and r["fluency"] in list("12345"):
                vals.append((int(r["adequacy"]), int(r["fluency"]), parse_errors(r["errors"])[0]))
        if not vals:
            continue
        for s in k["systems"].split(","):
            out[s][k["item"]] = {"adequacy": sum(v[0] for v in vals) / len(vals),
                                 "fluency": sum(v[1] for v in vals) / len(vals),
                                 "errors": Counter(c for v in vals for c in v[2]), "n_raters": len(vals),
                                 "category": k["category"]}
    return out


def score(args) -> None:
    with open(KEY, encoding="utf-8", newline="") as f:
        key = list(csv.DictReader(f, delimiter="\t"))
    ratings, problems = {}, []
    for rater in RATERS:
        path = OUT_DIR / f"{rater}.xlsx"
        if not path.exists():
            continue
        rows = read_sheet(path)
        p, done = check_sheet(rows, key, rater)
        problems += p
        print(f"  {rater}: {done}/{len(key)} translations rated")
        if done:
            ratings[rater] = rows
    for p in problems[:40]:
        print("  problem:", p)
    if problems:
        sys.exit(f"{len(problems)} problem(s): fix them in the sheet(s) first.")
    complete = all(sum(r["adequacy"] != "" for r in rows) == len(key) for rows in ratings.values()) and len(ratings) == len(RATERS)
    if not complete and not args.allow_partial:
        sys.exit("Not all translations are rated by both raters (use --allow_partial for an interim report).")
    if not ratings:
        sys.exit("Nothing rated yet.")

    by_sys = per_system(key, ratings)
    items = sorted({k["item"] for k in key}, key=int)
    report: dict = {"raters": list(ratings), "complete": complete, "sentences": len(items),
                    "translations_per_rater": len(key), "systems": {}, "vs_baseline": {}, "agreement": {}}
    print(f"\n{'system':<14}{'adequacy':>9}{'fluency':>9}{'with error':>12}   errors per 100 translations")
    for s in SYSTEMS:
        d = by_sys.get(s, {})
        if not d:
            continue
        n = len(d)
        err = Counter()
        for v in d.values():
            err.update({c: x / v["n_raters"] for c, x in v["errors"].items()})
        with_err = sum(bool(v["errors"]) for v in d.values()) / n
        cats = defaultdict(list)
        for v in d.values():
            cats[v["category"]].append(v["adequacy"])
        report["systems"][s] = {
            "n": n, "adequacy": round(sum(v["adequacy"] for v in d.values()) / n, 3),
            "fluency": round(sum(v["fluency"] for v in d.values()) / n, 3), "share_with_error": round(with_err, 3),
            "errors_per_100": {c: round(100 * err[c] / n, 1) for c in ERROR_CODES if err[c]},
            "adequacy_by_category": {c: round(sum(x) / len(x), 2) for c, x in sorted(cats.items())}}
        r = report["systems"][s]
        print(f"{s:<14}{r['adequacy']:>9.2f}{r['fluency']:>9.2f}{r['share_with_error']:>11.0%}   "
              + ", ".join(f"{c} {x}" for c, x in sorted(r["errors_per_100"].items(), key=lambda t: -t[1])))
    base = by_sys.get(BASELINE, {})
    for s in SYSTEMS:
        if s == BASELINE or s not in by_sys:
            continue
        common = [i for i in items if i in base and i in by_sys[s]]
        if not common:
            continue
        res = {}
        for m in ("adequacy", "fluency"):
            diffs = [by_sys[s][i][m] - base[i][m] for i in common]
            res[m] = {**paired_bootstrap(diffs), "better": sum(x > 0 for x in diffs), "same": sum(x == 0 for x in diffs),
                      "worse": sum(x < 0 for x in diffs)}
        report["vs_baseline"][s] = res
        a = res["adequacy"]
        print(f"  {s} vs {BASELINE}: adequacy {a['delta']:+.3f} (95% CI {a['ci95']}, p {a['p']}); "
              f"better/same/worse in {a['better']}/{a['same']}/{a['worse']} sentences")
    if len(ratings) == 2:
        r1, r2 = (ratings[r] for r in RATERS)
        both = [i for i in range(len(key)) if all(r[i]["adequacy"] in list("12345") for r in (r1, r2))]
        for m in ("adequacy", "fluency"):
            a, b = [int(r1[i][m]) for i in both], [int(r2[i][m]) for i in both]
            report["agreement"][m] = {"n": len(both), "weighted_kappa": weighted_kappa(a, b),
                                      "exact": round(sum(x == y for x, y in zip(a, b)) / len(both), 3) if both else None,
                                      "within_1": round(sum(abs(x - y) <= 1 for x, y in zip(a, b)) / len(both), 3) if both else None}
        report["agreement"]["errors_kappa"] = {
            c: cohen_kappa([c in parse_errors(r1[i]["errors"])[0] for i in both], [c in parse_errors(r2[i]["errors"])[0] for i in both])
            for c in ERROR_CODES}
        ag = report["agreement"]
        print(f"  agreement (n={ag['adequacy']['n']}): adequacy weighted kappa {ag['adequacy']['weighted_kappa']}, "
              f"fluency {ag['fluency']['weighted_kappa']}")
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {RESULTS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--n", type=int, default=100, help="number of sentences")
    m.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("score")
    s.add_argument("--allow_partial", action="store_true")
    args = parser.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
