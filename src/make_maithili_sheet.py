"""Make the sheet for the Maithili speaker (plan: "100 sentences from the test set translated by a native
Maithili speaker"), so RQ4 (transfer to Maithili) can be tested on TOURISM text, not only on FLORES.

It takes sentences you KEPT in shortlist.tsv (keep = 1), spread evenly over your categories, and writes
data/tourism_test/maithili_sheet.tsv with empty columns for the speaker: maithili, minutes, notes.
Only the English is shown - no drafts and no Hindi - so the Maithili is not pulled towards Hindi wording.

Usage (laptop, after your keep/category decisions are done):
    python src/make_maithili_sheet.py --n 100
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHORTLIST = ROOT / "data" / "tourism_test" / "shortlist.tsv"
SHEET = ROOT / "data" / "tourism_test" / "maithili_sheet.tsv"
COLUMNS = ["id", "category", "english", "maithili", "minutes", "notes"]


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def pick(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Up to n kept rows, as equal as possible per category (round-robin over shuffled categories)."""
    kept = [r for r in rows if (r.get("keep") or "").strip() == "1"]
    by_cat: dict[str, list[dict]] = {}
    for r in kept:
        cat = (r.get("category") or "").strip() or (r.get("category_guess") or "").strip()
        by_cat.setdefault(cat, []).append(r)
    rng = random.Random(seed)
    for lst in by_cat.values():
        rng.shuffle(lst)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    chosen: list[dict] = []
    while len(chosen) < n and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(chosen) < n:
                chosen.append({**by_cat[c].pop(), "category": c})
    return sorted(chosen, key=lambda r: r["id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if SHEET.exists() and any((r.get("maithili") or "").strip() for r in read_tsv(SHEET)):
        sys.exit(f"{SHEET.name} already contains Maithili translations: not overwritten.")
    rows = read_tsv(SHORTLIST)
    n_kept = sum((r.get("keep") or "").strip() == "1" for r in rows)
    if n_kept < args.n:
        sys.exit(f"Only {n_kept} sentences have keep = 1. Finish the keep decisions first (need {args.n}).")
    chosen = pick(rows, args.n, args.seed)
    with open(SHEET, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "maithili": "", "minutes": "", "notes": ""} for r in chosen)
    counts: dict[str, int] = {}
    for r in chosen:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    print(f"{len(chosen)} sentences -> {SHEET}  by category: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
