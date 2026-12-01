"""The Maithili speaker's sheet (plan: "100 sentences from the test set translated by a native Maithili
speaker"), so RQ4 (transfer to Maithili) can be tested on TOURISM text, not only on FLORES.

Like your shortlist, the speaker decides keep (1) / drop (0) and translates the kept sentences into Maithili.
Rows are in a BALANCED order (one category after another), so whoever works from the top and stops after
about 120 kept sentences has a mix of all categories. Only the English is shown - no drafts and no Hindi -
so the Maithili is not pulled towards Hindi wording.

The final Maithili test set = sentences kept by BOTH you (shortlist.tsv) and the speaker (aim for 120 kept,
so that about 100 remain after your own keep decisions).

Usage (laptop):
    python src/make_maithili_sheet.py            # create data/tourism_test/maithili_sheet.tsv (once)
    python src/make_maithili_sheet.py --status   # progress: kept, translated, overlap with your keeps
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
COLUMNS = ["order", "id", "category_guess", "english", "keep", "maithili", "minutes", "notes"]
SPEAKER_COLUMNS = ["keep", "maithili", "minutes", "notes"]


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def balanced_order(rows: list[dict], seed: int) -> list[dict]:
    """All rows, ordered round-robin over categories (shuffled inside each), so any top part is balanced."""
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r.get("category_guess", ""), []).append(r)
    rng = random.Random(seed)
    for lst in by_cat.values():
        rng.shuffle(lst)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    out: list[dict] = []
    while any(by_cat.values()):
        for c in cats:
            if by_cat[c]:
                out.append(by_cat[c].pop())
    return out


def status(sheet: list[dict], shortlist: list[dict]) -> dict:
    is1 = lambda r: (r.get("keep") or "").strip() == "1"  # noqa: E731
    speaker_kept = {r["id"] for r in sheet if is1(r)}
    translated = {r["id"] for r in sheet if is1(r) and (r.get("maithili") or "").strip()}
    you_decided = {r["id"] for r in shortlist if (r.get("keep") or "").strip() in ("0", "1")}
    you_kept = {r["id"] for r in shortlist if is1(r)}
    return {"speaker_decided": sum((r.get("keep") or "").strip() in ("0", "1") for r in sheet),
            "speaker_kept": len(speaker_kept), "translated": len(translated),
            "kept_by_both": len(speaker_kept & you_kept),
            "translated_and_you_dropped": len(translated & (you_decided - you_kept)),
            "translated_waiting_for_your_decision": len(translated - you_decided)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", action="store_true", help="show progress instead of creating the sheet")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    shortlist = read_tsv(SHORTLIST)
    if args.status:
        if not SHEET.exists():
            sys.exit(f"{SHEET.name} does not exist yet: run without --status first")
        for k, v in status(read_tsv(SHEET), shortlist).items():
            print(f"  {k:<40}{v}")
        return
    if SHEET.exists() and any((r.get(c) or "").strip() for r in read_tsv(SHEET) for c in SPEAKER_COLUMNS):
        sys.exit(f"{SHEET.name} already contains the speaker's work: not overwritten.")
    rows = balanced_order(shortlist, args.seed)
    with open(SHEET, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "order": i, **{c: "" for c in SPEAKER_COLUMNS}} for i, r in enumerate(rows, 1))
    first = rows[:120]
    counts: dict[str, int] = {}
    for r in first:
        counts[r["category_guess"]] = counts.get(r["category_guess"], 0) + 1
    print(f"{len(rows)} sentences -> {SHEET}\nFirst 120 rows by category: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
