"""How were the tourism references made? (plan: reference analysis; paper: "the test set")

Reads your finished shortlist (data/tourism_test/shortlist.tsv, kept rows only) and reports:
  - origin, measured automatically: your Hindi identical to draft A, to draft B, to both (A=B), or edited.
    This is exact string comparison (spaces normalised) - no judgement. Whether an edited sentence is
    "own" or "A+B" is YOUR call and is only reported where you wrote the tag in `notes`.
  - tag check: rows where your tag says A / B / A=B but the text differs from that draft, or where it says
    own / A+B but the text is identical to a draft (worth a second look; nothing is changed automatically)
  - how far your references are from each draft: word-level similarity (0-1, difflib) and, if sacrebleu is
    installed, chrF++ of each draft against your reference; overall and by category
  - effort: total hours from data/tourism_test/annotation_meta.json -> minutes per sentence

Usage:  python src/reference_analysis.py          -> results/reference_analysis.json
        python src/reference_analysis.py --write  also adds/updates the column `draft_match` (A, B, A=B or
                                                  edited; empty without Hindi) at the end of shortlist.tsv.
                                                  Your own columns are never changed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tourism_test import SHORTLIST, origin_tag, read_tsv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data" / "tourism_test" / "annotation_meta.json"
RESULTS = ROOT / "results" / "reference_analysis.json"
A, B = "draft_a_it2_1b", "draft_b_nllb_3b3"


def norm(text: str) -> str:
    return " ".join((text or "").split())


def auto_origin(hindi: str, a: str, b: str) -> str:
    h, a, b = norm(hindi), norm(a), norm(b)
    if h == a and h == b:
        return "A=B"
    if h == a:
        return "A"
    if h == b:
        return "B"
    return "edited"


def tag_problem(tag: str, auto: str) -> str:
    """'' if the manual tag fits the text, else a short reason."""
    if not tag:
        return ""
    if tag in ("A", "B") and auto not in (tag, "A=B"):
        return f"tag {tag} but the Hindi differs from draft {tag}"
    if tag == "A=B" and auto != "A=B":
        return "tag A=B but the Hindi is not identical to both drafts"
    if tag in ("own", "A+B") and auto != "edited":
        return f"tag {tag} but the Hindi is identical to draft {auto}"
    return ""


def word_similarity(x: str, y: str) -> float:
    return SequenceMatcher(None, norm(x).split(), norm(y).split()).ratio()


def chrf_or_none(hyps: list[str], refs: list[str]) -> float | None:
    try:
        from sacrebleu.metrics import CHRF
    except ImportError:
        return None
    return round(CHRF(word_order=2).corpus_score(hyps, [refs]).score, 2)


def analyse(rows: list[dict], meta: dict | None = None) -> dict:
    kept = [r for r in rows if (r.get("keep") or "").strip() == "1" and (r.get("hindi") or "").strip()]
    decided = sum((r.get("keep") or "").strip() in ("0", "1") for r in rows)
    autos = [auto_origin(r["hindi"], r[A], r[B]) for r in kept]
    tags = [origin_tag(r.get("notes", "")) for r in kept]
    sim_a = [word_similarity(r["hindi"], r[A]) for r in kept]
    sim_b = [word_similarity(r["hindi"], r[B]) for r in kept]
    closer = Counter("A" if sa > sb else "B" if sb > sa else "tie" for sa, sb in zip(sim_a, sim_b))
    by_cat = defaultdict(list)
    for r, au, sa, sb in zip(kept, autos, sim_a, sim_b):
        by_cat[r.get("category", "")].append((au, sa, sb))
    n = len(kept)
    rep = {
        "sentences_decided": decided, "sentences_kept": n,
        "auto_origin": dict(Counter(autos)),
        "share_used_unchanged": round(sum(a != "edited" for a in autos) / n, 4) if n else None,
        "drafts_identical": sum(norm(r[A]) == norm(r[B]) for r in kept),
        "manual_tags": dict(Counter(t or "untagged" for t in tags)),
        "tag_problems": {r["id"]: p for r, t, au in zip(kept, tags, autos) if (p := tag_problem(t, au))},
        "word_similarity_to_draft": {"A": round(sum(sim_a) / n, 3), "B": round(sum(sim_b) / n, 3)} if n else {},
        "closer_to": dict(closer),
        "chrf_draft_vs_reference": {"A": chrf_or_none([r[A] for r in kept], [r["hindi"] for r in kept]),
                                    "B": chrf_or_none([r[B] for r in kept], [r["hindi"] for r in kept])},
        "by_category": {c: {"n": len(v), "used_unchanged": sum(x[0] != "edited" for x in v),
                            "similarity_A": round(sum(x[1] for x in v) / len(v), 3),
                            "similarity_B": round(sum(x[2] for x in v) / len(v), 3)} for c, v in sorted(by_cat.items())},
    }
    h = (meta or {}).get("hindi_references", {}).get("total_hours_self_reported")
    if h:
        lo, hi = (h, h) if isinstance(h, (int, float)) else (min(h), max(h))
        rep["effort"] = {"total_hours_self_reported": h,
                         "minutes_per_decided_sentence": [round(lo * 60 / decided, 1), round(hi * 60 / decided, 1)] if decided else None,
                         "minutes_per_kept_sentence": [round(lo * 60 / n, 1), round(hi * 60 / n, 1)] if n else None}
    return rep


def write_draft_match(path: Path) -> Counter:
    """Add or refresh the computed `draft_match` column in shortlist.tsv; returns the value counts."""
    rows = read_tsv(path)
    columns = [c for c in rows[0] if c != "draft_match"] + ["draft_match"]
    for r in rows:
        r["draft_match"] = auto_origin(r["hindi"], r[A], r[B]) if (r.get("hindi") or "").strip() else ""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return Counter(r["draft_match"] for r in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="add/update the draft_match column in shortlist.tsv")
    args = parser.parse_args()
    if args.write:
        print("draft_match written to shortlist.tsv:", dict(write_draft_match(SHORTLIST)))
    meta = json.loads(META.read_text(encoding="utf-8")) if META.exists() else None
    rep = analyse(read_tsv(SHORTLIST), meta)
    RESULTS.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    n = rep["sentences_kept"]
    print(f"{n} kept references (of {rep['sentences_decided']} decided)")
    print(f"  origin (automatic, exact match): {rep['auto_origin']}  -> used a draft unchanged: {rep['share_used_unchanged']:.1%}")
    print(f"  drafts A and B identical in {rep['drafts_identical']} sentences")
    print(f"  your tags: {rep['manual_tags']}")
    for sid, p in rep["tag_problems"].items():
        print(f"  check {sid}: {p}")
    print(f"  word similarity to draft A {rep['word_similarity_to_draft']['A']}, to draft B {rep['word_similarity_to_draft']['B']}; "
          f"closer to: {rep['closer_to']}")
    if rep["chrf_draft_vs_reference"]["A"] is not None:
        print(f"  chrF++ of draft vs your reference: A {rep['chrf_draft_vs_reference']['A']}, B {rep['chrf_draft_vs_reference']['B']}")
    if "effort" in rep:
        e = rep["effort"]
        print(f"  effort: {e['total_hours_self_reported']} h -> {e['minutes_per_decided_sentence']} min per decided sentence, "
              f"{e['minutes_per_kept_sentence']} min per kept sentence")
    print(f"-> {RESULTS}")


if __name__ == "__main__":
    main()
