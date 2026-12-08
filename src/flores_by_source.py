"""Scores of every FLORES run, split by where the sentence came from: Wikinews, Wikijunior or Wikivoyage.

Why: about a third of FLORES is Wikivoyage TRAVEL text (FLORES-101 paper), so "FLORES = general domain" is
too simple. Comparing the Wikivoyage part with the rest shows whether travel text is already harder inside
FLORES, and whether fine-tuning changed the travel part differently.

Reuses the existing outputs (no translation): chrF++ and BLEU by sacrebleu on each part, COMET / CometKiwi /
Maithili "labelled Hindi" rate as averages of the per-sentence scores in segment_scores.tsv. Same
normalisation as evaluate.py. Needs a Hugging Face login (FLORES+ is gated) for the source labels.

Usage (Colab, venv-eval; CPU is enough):
    python src/flores_by_source.py
Writes results/flores_by_source.csv
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parse_direction  # noqa: E402
from evaluate import load_run, make_normalizer, read_lines, string_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FLORES_REPO = "openlanguagedata/flores_plus"
COLUMNS = ["run_name", "direction", "source", "n_sentences", "chrF++", "BLEU", "COMET", "CometKiwi", "hindi_rate"]


def source_of(row: dict) -> str:
    """wikinews / wikijunior / wikivoyage, from the 'domain' field or else from the URL."""
    domain = str(row.get("domain") or "").lower()
    url = str(row.get("url") or "").lower()
    for name in ("wikivoyage", "wikinews", "wikijunior"):
        if name in domain or name in url:
            return name
    if "wikibooks" in url:  # Wikijunior books live on wikibooks.org
        return "wikijunior"
    return "unknown"


def flores_sources(split: str = "devtest") -> dict[str, str]:
    from datasets import load_dataset

    ds = load_dataset(FLORES_REPO, "eng_Latn", split=split)
    return {str(r["id"]): source_of(r) for r in ds}


def scores_by_source(run_dir: Path, sources: dict[str, str]) -> list[dict]:
    run = load_run(run_dir)
    ids = read_lines(run_dir / "ids.txt")
    _, tgt = parse_direction(run["cfg"]["direction"])
    norm, _ = make_normalizer(tgt, True)
    segs: list[dict] = []
    if (run_dir / "segment_scores.tsv").exists():
        with open(run_dir / "segment_scores.tsv", encoding="utf-8", newline="") as f:
            segs = list(csv.DictReader(f, delimiter="\t"))
    rows = []
    groups = {"all": list(range(len(ids)))}
    for i, sid in enumerate(ids):
        groups.setdefault(sources.get(sid, "unknown"), []).append(i)
    for name, idx in groups.items():
        out = {"run_name": run["cfg"]["run_name"], "direction": run["cfg"]["direction"], "source": name,
               "n_sentences": len(idx)}
        m = string_metrics([norm(run["hyp"][i]) for i in idx], [norm(run["ref"][i]) for i in idx])
        out["chrF++"], out["BLEU"] = m["chrF++"], m["BLEU"]
        for col in ("COMET", "CometKiwi"):
            if segs and col in segs[0]:
                out[col] = round(sum(float(segs[i][col]) for i in idx) / len(idx), 4)
        if segs and "lid_label" in segs[0]:
            out["hindi_rate"] = round(sum("hin_" in segs[i]["lid_label"] for i in idx) / len(idx), 4)
        rows.append(out)
    return rows


def main() -> None:
    sources = flores_sources()
    print("FLORES devtest by source:", dict(Counter(sources.values())))
    if set(sources.values()) == {"unknown"}:
        sys.exit("No source labels found in FLORES+ (no 'domain' or 'url' field?) - nothing written.")
    rows = []
    for run_dir in sorted((ROOT / "outputs").glob("*_flores-devtest_*")):
        if "_limit" in run_dir.name or not (run_dir / "hyp.txt").exists():
            continue
        rows += scores_by_source(run_dir, sources)
    path = ROOT / "results" / "flores_by_source.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {path}")
    for r in rows:
        if r["source"] in ("all", "wikivoyage"):
            print(f"  {r['run_name']:<34}{r['source']:<12}chrF++ {r['chrF++']:>6}  n={r['n_sentences']}")


if __name__ == "__main__":
    main()
