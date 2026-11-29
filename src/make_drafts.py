"""Draft Hindi translations of the tourism shortlist, for POST-EDITING (plan 4.2 / risks: "post-edit drafts
from a non-evaluated model"). You correct a draft instead of translating from scratch.

Two drafts per sentence from two DIFFERENT model families that are NOT evaluated in this project:
    draft_a  IndicTrans2-1B  (ai4bharat/indictrans2-en-indic-1B)  - run in /content/venv-eval
    draft_b  NLLB-200 3.3B   (facebook/nllb-200-3.3B)             - run in Colab's own Python
Why two: a reference post-edited from ONE model leans towards that model's wording, which favours models
like it. IndicTrans2-200M (evaluated) is distilled from IndicTrans2-1B, and NLLB-600M from NLLB-200, so
seeing both drafts side by side - and writing your own wording whenever neither is natural - limits that
bias. The final reference is yours; later, analysis can measure how close it stayed to each draft.

Usage:
    # on the GPU (Colab), one model per call; results go into data/tourism_test/drafts.tsv
    python src/make_drafts.py --draft b --limit 5          # quick test
    python src/make_drafts.py --draft b                    # NLLB-3.3B (Colab Python)
    /content/venv-eval/bin/python src/make_drafts.py --draft a   # IndicTrans2-1B
    # on the laptop (no GPU): copy the drafts into shortlist.tsv next to the 'hindi' column
    python src/make_drafts.py --merge
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import restore_order, sort_by_length  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "tourism_test"
SHORTLIST = TEST_DIR / "shortlist.tsv"
DRAFTS = TEST_DIR / "drafts.tsv"

DRAFT_MODELS = {
    "a": {"column": "draft_a_it2_1b", "family": "indictrans2", "model": "ai4bharat/indictrans2-en-indic-1B",
          "revision": "89cd0007fd7b9e0693a2fd4404d187e07dac79fd", "use_cache": False},
    "b": {"column": "draft_b_nllb_3b3", "family": "nllb", "model": "facebook/nllb-200-3.3B",
          "revision": "1a07f7d195896b2114afcb79b7b57ab512e7b43e", "use_cache": True},
}
DRAFT_COLUMNS = [m["column"] for m in DRAFT_MODELS.values()]


def read_tsv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def write_tsv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def update_drafts(drafts_path: Path, ids: list[str], english: list[str], column: str, texts: list[str]) -> None:
    """Add/replace one draft column in drafts.tsv (id, english, draft columns), keeping the other column."""
    rows = {}
    if drafts_path.exists():
        _, old = read_tsv(drafts_path)
        rows = {r["id"]: r for r in old}
    for i, en, t in zip(ids, english, texts):
        rows.setdefault(i, {"id": i, "english": en})[column] = t.replace("\t", " ").replace("\n", " ")
    write_tsv(drafts_path, ["id", "english", *DRAFT_COLUMNS], list(rows.values()))


def merge_into_shortlist(shortlist_path: Path, drafts_path: Path) -> tuple[int, int]:
    """Put the draft columns right before 'hindi' in shortlist.tsv. Never touches your own columns
    (keep, category, hindi, minutes, notes). Returns (rows with drafts, rows without)."""
    columns, rows = read_tsv(shortlist_path)
    _, drafts = read_tsv(drafts_path)
    by_id = {d["id"]: d for d in drafts}
    base = [c for c in columns if c not in DRAFT_COLUMNS]
    pos = base.index("hindi") if "hindi" in base else len(base)
    new_columns = base[:pos] + DRAFT_COLUMNS + base[pos:]
    found = 0
    for r in rows:
        d = by_id.get(r["id"])
        if d and d["english"] != r["english"]:
            raise ValueError(f"{r['id']}: English text in drafts.tsv differs from shortlist.tsv")
        for c in DRAFT_COLUMNS:
            r[c] = (d or {}).get(c, "") or r.get(c, "")
        found += bool(d)
    write_tsv(shortlist_path, new_columns, rows)
    return found, len(rows) - found


def translate(draft: str, sentences: list[str], batch_size: int) -> list[str]:
    import torch

    from translate import IndicTrans2Translator, NLLBTranslator

    m = DRAFT_MODELS[draft]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU - this will be very slow")
    cls = IndicTrans2Translator if m["family"] == "indictrans2" else NLLBTranslator
    tr = cls(m["model"], "en", "hi", fp16=True, device=device, revision=m["revision"])
    sorted_src, order = sort_by_length(sentences)
    out: list[str] = []
    for i in range(0, len(sorted_src), batch_size):
        out += tr.translate_batch(sorted_src[i:i + batch_size], num_beams=4, max_length=256, use_cache=m["use_cache"])
        print(f"  {min(i + batch_size, len(sorted_src))}/{len(sorted_src)}", end="\r")
    print()
    return restore_order(out, order)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft", choices=sorted(DRAFT_MODELS), help="which draft model to run (GPU)")
    parser.add_argument("--merge", action="store_true", help="copy drafts.tsv into shortlist.tsv (laptop)")
    parser.add_argument("--limit", type=int, help="only the first N sentences (quick test; not saved)")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    if bool(args.draft) == args.merge:
        parser.error("use exactly one of --draft or --merge")

    if args.merge:
        found, missing = merge_into_shortlist(SHORTLIST, DRAFTS)
        print(f"Drafts added to {SHORTLIST.name}: {found} sentences ({missing} without drafts)")
        return

    _, rows = read_tsv(SHORTLIST)
    rows = rows[: args.limit] if args.limit else rows
    ids, english = [r["id"] for r in rows], [r["english"] for r in rows]
    m = DRAFT_MODELS[args.draft]
    print(f"Draft {args.draft}: {m['model']} for {len(english)} sentences")
    start = time.time()
    texts = translate(args.draft, english, args.batch_size)
    print(f"Done in {time.time() - start:.0f}s")
    for en, t in list(zip(english, texts))[:3]:
        print(f"\nEN: {en}\nHI: {t}")
    if args.limit:
        print("\n(--limit: quick test, nothing saved)")
        return
    update_drafts(DRAFTS, ids, english, m["column"], texts)
    meta_path = TEST_DIR / "drafts_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta[m["column"]] = {**m, "num_beams": 4, "n_sentences": len(texts), "made_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved column {m['column']} in {DRAFTS} (model details in {meta_path.name})")


if __name__ == "__main__":
    main()
