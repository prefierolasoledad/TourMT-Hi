"""Check your annotation sheets and build the final tourism test file (plan 4.2).

Reads (both written by people, never by this script):
    data/tourism_test/shortlist.tsv       your keep / category / hindi / minutes / notes
    data/tourism_test/maithili_sheet.tsv  the Maithili speaker's keep / maithili / minutes / notes
Writes:
    data/tourism_test/tourism_test.tsv    id, en, hi, mai (only where both of you kept it), category, ... ref_origin
    results/tourism_test_build.json       counts: sentences, categories, where references came from, minutes

It checks FORMAT and MECHANICS only - it never judges or changes a translation:
  errors   (build stops): kept row without Hindi or category, unknown keep value or category, Hindi with no
           Devanagari, tabs/line breaks inside a cell, duplicated ids, English text changed
  warnings (listed, you decide): a number in the English that does not appear in the Hindi/Maithili (digits
           only - "five" or Devanagari digits are fine, so check by eye), missing reference-origin tag, minutes
           not a number

Reference-origin tag (first word of `notes`): A, B (draft used unchanged), A=B (drafts identical, used
unchanged), A+B (combined), own (any change by you, or written yourself).

Usage:
    python src/build_tourism_test.py --check            # progress + problems, writes nothing (use any time)
    python src/build_tourism_test.py                    # build (needs every kept row finished)
    python src/build_tourism_test.py --allow_partial    # build from the finished rows only (pilot runs)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "tourism_test"
SHORTLIST, MAI_SHEET, OUT = TEST_DIR / "shortlist.tsv", TEST_DIR / "maithili_sheet.tsv", TEST_DIR / "tourism_test.tsv"
REPORT = ROOT / "results" / "tourism_test_build.json"
OUT_COLUMNS = ["id", "en", "hi", "mai", "category", "destination", "region", "has_number", "ref_origin",
               "minutes", "mai_minutes", "source_url", "revision_id"]
ORIGIN_RE = re.compile(r"^\s*(A\+B|A=B|own|A|B)(?![\w+=])", re.I)
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def read_tsv(path: Path) -> list[dict]:
    """Read a sheet as saved by any spreadsheet program: UTF-8 (with or without BOM) or UTF-16 (Excel's
    "Unicode Text"); empty cells at the end of a row may be left out (they read as "")."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return list(csv.DictReader(lines, delimiter="\t", restval=""))


def categories() -> set[str]:
    cfg = yaml.safe_load(open(ROOT / "configs" / "wikivoyage.yaml", encoding="utf-8"))
    return set(cfg["section_categories"].values())


def origin_tag(notes: str) -> str:
    m = ORIGIN_RE.match(notes or "")
    if not m:
        return ""
    tag = m.group(1)
    return "own" if tag.lower() == "own" else tag.upper()


def numbers(text: str) -> list[str]:
    """Digit groups, with Devanagari digits read as 0-9 and separators removed (1,200 -> 1200)."""
    text = (text or "").translate(DEVANAGARI_DIGITS)
    return [n.replace(",", "") for n in re.findall(r"\d[\d,]*", text)]


def missing_numbers(en: str, target: str) -> list[str]:
    have = Counter(numbers(target))
    need = Counter(numbers(en))
    return sorted((need - have).elements())


def devanagari_share(text: str) -> float:
    letters = [c for c in text if unicodedata.category(c)[0] in "LM"]
    return sum("ऀ" <= c <= "ॿ" for c in letters) / len(letters) if letters else 0.0


def check_rows(rows: list[dict], text_col: str, cats: set[str] | None, who: str) -> tuple[list[str], list[str]]:
    """Errors and warnings for one sheet. Only rows with keep = 1 need to be complete."""
    errors, warnings = [], []
    seen: set[str] = set()
    for r in rows:
        rid = r.get("id", "?")
        if None in r or any(v is None for v in r.values()):
            errors.append(f"{who} {rid}: wrong number of columns (a tab inside a cell, or a broken row)")
            continue
        if rid in seen:
            errors.append(f"{who} {rid}: id appears twice")
        seen.add(rid)
        keep = (r.get("keep") or "").strip()
        if keep not in ("", "0", "1"):
            errors.append(f"{who} {rid}: keep must be 1, 0 or empty, not {keep!r}")
        text = (r.get(text_col) or "").strip()
        if keep == "1":
            if cats is not None:
                cat = (r.get("category") or "").strip()
                if not cat:
                    errors.append(f"{who} {rid}: kept but no category")
                elif cat not in cats:
                    errors.append(f"{who} {rid}: unknown category {cat!r} (use one of {sorted(cats)})")
            if text:
                if devanagari_share(text) < 0.5:
                    errors.append(f"{who} {rid}: {text_col} is not in Devanagari")
                lost = missing_numbers(r.get("english", ""), text)
                if lost:
                    warnings.append(f"{who} {rid}: number(s) {lost} from the English not found in {text_col} "
                                    f"(fine if written as words - check by eye)")
                mins = (r.get("minutes") or "").strip()
                if mins:
                    try:
                        float(mins)
                    except ValueError:
                        warnings.append(f"{who} {rid}: minutes {mins!r} is not a number")
                if cats is not None and not origin_tag(r.get("notes", "")):
                    warnings.append(f"{who} {rid}: no origin tag (A, B, A=B, A+B or own) at the start of notes")
        elif text and keep == "0":
            warnings.append(f"{who} {rid}: has {text_col} text but keep = 0 (it will not be used)")
    return errors, warnings


def progress(rows: list[dict], text_col: str) -> dict:
    keep = Counter((r.get("keep") or "").strip() for r in rows)
    done = sum((r.get("keep") or "").strip() == "1" and bool((r.get(text_col) or "").strip()) for r in rows)
    return {"rows": len(rows), "decided": keep["1"] + keep["0"], "kept": keep["1"], "dropped": keep["0"],
            f"kept_with_{text_col}": done}


def build(you: list[dict], mai: list[dict], allow_partial: bool) -> tuple[list[dict], dict]:
    mai_by_id = {r["id"]: r for r in mai}
    out, skipped = [], Counter()
    for r in you:
        if (r.get("keep") or "").strip() != "1":
            continue
        if not (r.get("hindi") or "").strip():
            if not allow_partial:
                raise ValueError(f"{r['id']} is kept but has no Hindi yet (use --allow_partial for a pilot)")
            skipped["kept_without_hindi"] += 1
            continue
        m = mai_by_id.get(r["id"], {})
        if m and m.get("english") != r.get("english"):
            raise ValueError(f"{r['id']}: English differs between shortlist.tsv and maithili_sheet.tsv")
        use_mai = (m.get("keep") or "").strip() == "1" and bool((m.get("maithili") or "").strip())
        out.append({
            "id": r["id"], "en": r["english"].strip(), "hi": r["hindi"].strip(),
            "mai": m["maithili"].strip() if use_mai else "", "category": r["category"].strip(),
            "destination": r.get("destination", ""), "region": r.get("region", ""),
            "has_number": r.get("has_number", ""), "ref_origin": origin_tag(r.get("notes", "")),
            "minutes": (r.get("minutes") or "").strip(), "mai_minutes": (m.get("minutes") or "").strip() if use_mai else "",
            "source_url": r.get("source_url", ""), "revision_id": r.get("revision_id", ""),
        })
    you_kept = {r["id"] for r in you if (r.get("keep") or "").strip() == "1"}
    skipped["maithili_translated_but_you_dropped"] = sum(
        (m.get("keep") or "").strip() == "1" and bool((m.get("maithili") or "").strip()) and m["id"] not in you_kept
        for m in mai)
    mins = [float(r["minutes"]) for r in out if re.fullmatch(r"\d+(\.\d+)?", r["minutes"])]
    stats = {
        "sentences": len(out), "with_maithili": sum(bool(r["mai"]) for r in out),
        "by_category": dict(Counter(r["category"] for r in out).most_common()),
        "by_category_maithili": dict(Counter(r["category"] for r in out if r["mai"]).most_common()),
        "ref_origin": dict(Counter(r["ref_origin"] or "untagged" for r in out).most_common()),
        "with_number": sum(r["has_number"] == "1" for r in out),
        "hindi_minutes_total": round(sum(mins), 1), "hindi_minutes_median": sorted(mins)[len(mins) // 2] if mins else None,
        "skipped": dict(skipped), "partial": allow_partial,
    }
    return out, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only report progress and problems")
    parser.add_argument("--allow_partial", action="store_true", help="build from finished kept rows only")
    args = parser.parse_args()

    you = read_tsv(SHORTLIST)
    mai = read_tsv(MAI_SHEET) if MAI_SHEET.exists() else []
    errors, warnings = check_rows(you, "hindi", categories(), "shortlist")
    e2, w2 = check_rows(mai, "maithili", None, "maithili_sheet")
    errors, warnings = errors + e2, warnings + w2
    print("Progress")
    for name, rows, col in [("you (Hindi)", you, "hindi"), ("Maithili speaker", mai, "maithili")]:
        if rows:
            print(f"  {name:<18}{progress(rows, col)}")
    print(f"\n{len(errors)} error(s), {len(warnings)} warning(s)")
    for line in errors:
        print("  ERROR  ", line)
    for line in warnings[:60]:
        print("  warning", line)
    if len(warnings) > 60:
        print(f"  ... and {len(warnings) - 60} more warnings")
    if args.check:
        return
    if errors:
        sys.exit("\nNot built: fix the errors above first.")
    try:
        out, stats = build(you, mai, args.allow_partial)
    except ValueError as e:
        sys.exit(f"\nNot built: {e}")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(out)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBuilt {OUT}: {stats['sentences']} sentences, {stats['with_maithili']} with Maithili")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
