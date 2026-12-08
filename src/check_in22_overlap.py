"""Is any IN22 tourism test sentence also in our fine-tuning data? (same strict rule as plan 4.3)

Arm A and arm B were filtered against FLORES and our own tourism set, but not against IN22, which was added
later as an extra tourism test. This script checks it now: every IN22 tourism sentence (English, Hindi,
Maithili) against every arm A / arm B training and dev pair, exact match or a shared word 8-gram. Matching
IN22 ids are written to data/in22_tourism_exclude.txt (commit it); data.py then leaves them out of the
in22_tourism test set, so the training data stays untouched and the adapters need no retraining.

Usage (Colab, after the arm data is downloaded; CPU is enough):
    python src/check_in22_overlap.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_finetune_data import OverlapIndex  # noqa: E402
from data import IN22_EXCLUDE, in22_tourism  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TSV = {"delimiter": "\t", "quoting": csv.QUOTE_NONE, "escapechar": "\\"}


def find_overlaps(test: dict[str, dict[str, str]], pairs: list[tuple[str, str, str]], n: int = 8) -> dict[str, str]:
    """test: {id: {lang: text}}; pairs: (where, en, hi). Returns {test id: where it was found}."""
    index = OverlapIndex(n)
    for sid, texts in test.items():
        for text in texts.values():
            index.add(text, sid)  # the "test set" label is the sentence id, so a hit names the sentence
    found: dict[str, str] = {}
    for where, en, hi in pairs:
        hit = index.check(en, hi)
        if hit and hit[1] not in found:
            found[hit[1]] = f"{where} ({hit[0]})"
    return found


def main() -> None:
    langs = ["en", "hi", "mai"]
    by_lang = {lang: in22_tourism(lang) for lang in langs}
    test: dict[str, dict[str, str]] = {}
    for lang, sents in by_lang.items():
        for sid, text in sents.items():
            test.setdefault(sid, {})[lang] = text
    print(f"IN22 tourism: {len(test)} sentences "
          f"({Counter(s.split('-')[0] for s in test)}), checked in en/hi/mai")

    pairs, files = [], []
    csv.field_size_limit(10**7)
    for arm in ["arm_a", "arm_b"]:
        for split in ["train", "dev"]:
            path = ROOT / "data" / "finetune" / arm / f"{split}.tsv"
            if not path.exists():
                print(f"  WARNING: {path} missing - download it first (notebook 03 Cell 3 / 05 Cell 3)")
                continue
            with open(path, encoding="utf-8", newline="") as f:
                pairs += [(f"{arm}/{split}", r["en"], r["hi"]) for r in csv.DictReader(f, **TSV)]
            files.append(f"{arm}/{split}")
    if len(files) < 4:
        sys.exit("Not all training files are here: nothing written (a partial check would not be honest).")
    found = find_overlaps(test, pairs)
    IN22_EXCLUDE.write_text("".join(f"{sid}\n" for sid in sorted(found)), encoding="utf-8")
    report = {"in22_tourism_sentences": len(test), "checked_against": files, "pairs_checked": len(pairs),
              "excluded": len(found), "excluded_ids": found}
    (ROOT / "results" / "in22_overlap.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Checked {len(pairs)} training/dev pairs: {len(found)} IN22 sentence(s) overlap -> {IN22_EXCLUDE.name}")
    for sid, where in sorted(found.items()):
        print(f"  {sid}: {where}")


if __name__ == "__main__":
    main()
