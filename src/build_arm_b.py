"""Build arm B fine-tuning data (plan section 4.3): NEW in-domain pairs that IndicTrans2 has not seen.

English: sentences from English Wikivoyage pages about India that are NOT test destinations.
Hindi:   machine translation of those sentences by a larger teacher model that is not evaluated here
         (IndicTrans2-1B). Training the 200M model on a bigger model's output is "sequence-level knowledge
         distillation" (Kim & Rush 2016), a standard way to make synthetic in-domain data.

Three stages, because they need different machines:
  collect    (CPU, ~30 min; Colab or laptop)  find India pages through the Wikivoyage categories, skip the test
             destinations, download pages (revisions pinned in data/finetune/arm_b/pages.tsv, which is committed),
             split into sentences with the SAME filters as the test set, at most per_page_max per page, remove
             anything that overlaps a test set -> english.tsv
  translate  (GPU, /content/venv-eval)  teacher translation -> synthetic.tsv. Resumable: already translated
             sentences are skipped, so it can run in chunks (--max_new) and survive a Colab disconnect.
  filter     (GPU for LaBSE)  pair filters, test-overlap check on BOTH sides, LaBSE alignment, then a
             size-matched sample (train_size + dev_size, as arm A). dev is split BY PAGE (no page in both).
             -> train.tsv, dev.tsv (same format as arm A) + results/finetune_data_arm_b.json

Usage:
    python src/build_arm_b.py --config configs/finetune_arm_b.yaml --stage collect
    /content/venv-eval/bin/python src/build_arm_b.py --config configs/finetune_arm_b.yaml --stage translate --limit 8
    /content/venv-eval/bin/python src/build_arm_b.py --config configs/finetune_arm_b.yaml --stage translate --max_new 3000
    python src/build_arm_b.py --config configs/finetune_arm_b.yaml --stage filter
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_finetune_data import (build_overlap_index, clean_reason, labse_scores, norm, quantiles,  # noqa: E402
                                 script_share)
from collect_wikivoyage import (API, USER_AGENT, extract_blocks, fetch_page, reject_reason,  # noqa: E402
                                revision_url, split_sentences)

ROOT = Path(__file__).resolve().parent.parent
TSV = {"delimiter": "\t", "quoting": csv.QUOTE_NONE, "escapechar": "\\"}  # same format as arm A's files
ENGLISH_COLUMNS = ["id", "title", "section", "source_type", "english", "revision_id"]


def read_rows(path: Path) -> list[dict]:
    csv.field_size_limit(10**7)
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, **TSV))


def write_rows(path: Path, rows: list[dict], columns: list[str], mode: str = "w") -> None:
    new_file = mode == "w" or not path.exists() or path.stat().st_size == 0
    with open(path, mode, encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", **TSV)
        if new_file:
            w.writeheader()
        w.writerows(rows)


def one_line(text: str) -> str:
    return " ".join(text.replace("\t", " ").split())


# ---------- collect ----------

def api_get(params: dict) -> dict:
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    req = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def crawl_category(root: str, max_depth: int, get: Callable[[dict], dict] = api_get,
                   pause: float = 0.3) -> list[str]:
    """All article titles (namespace 0) in `root` and its subcategories, down to max_depth levels."""
    pages: set[str] = set()
    seen_cats, queue = {root}, [(root, 0)]
    while queue:
        cat, depth = queue.pop(0)
        params = {"action": "query", "list": "categorymembers", "cmtitle": cat,
                  "cmtype": "page|subcat", "cmlimit": "500"}
        while True:
            data = get(params)
            for m in data.get("query", {}).get("categorymembers", []):
                if m["ns"] == 0:
                    pages.add(m["title"])
                elif m["ns"] == 14 and depth < max_depth and m["title"] not in seen_cats:
                    seen_cats.add(m["title"])
                    queue.append((m["title"], depth + 1))
            if "continue" not in data:
                break
            params = {**params, **data["continue"]}
            time.sleep(pause)
        time.sleep(pause)
    print(f"  {len(seen_cats)} categories, {len(pages)} pages")
    return sorted(pages)


def get_test_destinations(wikivoyage_config: Path) -> set[str]:
    cfg = yaml.safe_load(open(wikivoyage_config, encoding="utf-8"))
    return {t for titles in cfg["destinations"].values() for t in titles}


def allowed_title(title: str, excluded: set[str], bad_words: list[str]) -> bool:
    """False for a test destination, its district sub-pages ('Jaipur/Old City') and e.g. disambiguation pages."""
    if title in excluded or any(title.startswith(f"{t}/") for t in excluded):
        return False
    return not any(w.lower() in title.lower() for w in bad_words)


COORDINATES_RE = re.compile(r"-?\d{1,3}\.\d{4,}")  # map markers in region pages: "24.777272 94.063219"


def extra_reject_reason(sent: str) -> str | None:
    """Filters the test pages did not need: region and topic pages have map coordinates and local scripts."""
    if COORDINATES_RE.search(sent):
        return "coordinates"
    if script_share(sent, "latin") < 0.9:  # a few accented letters (nirvāṇa) are fine; Meetei, Tamil... are not
        return "non_latin"
    return None


def page_sentences(page: dict, cfg: dict) -> list[dict]:
    out = []
    for block in extract_blocks(page["text"], cfg.get("include_listings", True)):
        for sent in split_sentences(block["text"]):
            reason = reject_reason(sent, cfg["min_words"], cfg["max_words"]) or extra_reject_reason(sent)
            out.append({"section": block["section"], "source_type": block["source_type"], "english": sent,
                        "reason": reason})
    return out


def collect(cfg: dict, data_dir: Path, refresh: bool, no_flores: bool) -> None:
    raw_dir, pages_tsv = data_dir / "raw", data_dir / "pages.tsv"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wv = cfg["wikivoyage"]
    excluded = get_test_destinations(ROOT / wv["exclude_from"])
    pinned = {} if refresh or not pages_tsv.exists() else {r["title"]: int(r["revision_id"])
                                                         for r in read_rows(pages_tsv)}
    if pinned:
        titles = list(pinned)  # same pages, same order, same revisions as the first run
        print(f"Using the {len(titles)} pinned pages in {pages_tsv.name}")
    else:
        print(f"Finding pages under {wv['root_category']} (max depth {wv['max_depth']})...")
        titles = [t for t in crawl_category(wv["root_category"], wv["max_depth"])
                  if allowed_title(t, excluded, wv.get("exclude_title_words", []))]
        random.Random(cfg["seed"]).shuffle(titles)
    leaked = [t for t in titles if not allowed_title(t, excluded, [])]
    if leaked:
        raise RuntimeError(f"test destinations in the page list: {leaked}")

    print("Building test-overlap index...")
    index = build_overlap_index(cfg["near_dup_ngram"], include_flores=not no_flores)
    rng = random.Random(cfg["seed"])
    seen: set[str] = set()
    stats: Counter = Counter()
    rows: list[dict] = []
    used: list[dict] = []
    for title in titles:
        if not pinned and len(rows) >= cfg["target_sentences"]:
            break
        rev = pinned.get(title)
        cache = raw_dir / f"{title.replace('/', '__').replace(' ', '_')}_{rev}.json" if rev else None
        if cache and cache.exists():
            page = json.loads(cache.read_text(encoding="utf-8"))
        else:
            try:
                page = fetch_page(title, rev)
            except Exception as e:  # a page deleted or renamed since: skip it, but say so
                print(f"  skipped {title}: {e}")
                stats["pages_failed"] += 1
                continue
            (raw_dir / f"{title.replace('/', '__').replace(' ', '_')}_{page['revid']}.json").write_text(
                json.dumps(page, ensure_ascii=False), encoding="utf-8")
            time.sleep(1)  # be polite to the Wikimedia servers
        if not allowed_title(page.get("title", title), excluded, []):  # e.g. a redirect to a test page
            stats["pages_redirect_to_test"] += 1
            continue
        good = []
        for s in page_sentences(page, cfg):
            stats["sentences_read"] += 1
            if s["reason"]:
                stats[f"removed_{s['reason']}"] += 1
                continue
            key = norm(s["english"])
            if key in seen:
                stats["removed_duplicate"] += 1
                continue
            seen.add(key)
            ov = index.check(s["english"])
            if ov:
                stats[f"removed_overlap_{ov[0]}"] += 1
                stats[f"overlap_with_{ov[1]}"] += 1
                continue
            good.append(s)
        if len(good) > cfg["per_page_max"]:
            stats["removed_page_cap"] += len(good) - cfg["per_page_max"]
            good = sorted(rng.sample(good, cfg["per_page_max"]), key=good.index)
        for s in good:
            rows.append({"id": f"armb{len(rows) + 1:06d}", "title": title, "section": s["section"],
                         "source_type": s["source_type"], "english": s["english"], "revision_id": page["revid"]})
        used.append({"title": title, "revision_id": page["revid"], "url": revision_url(page["revid"]),
                     "n_sentences": len(good)})
        stats["pages_used"] += 1
        if stats["pages_used"] % 50 == 0:
            print(f"  {stats['pages_used']} pages, {len(rows)} sentences")

    write_rows(data_dir / "english.tsv", rows, ENGLISH_COLUMNS)
    write_rows(pages_tsv, used, ["title", "revision_id", "url", "n_sentences"])
    report = {"stage": "collect", "pages": len(used), "sentences": len(rows), "counts": dict(stats),
              "excluded_test_destinations": sorted(excluded), "flores_overlap_checked": not no_flores,
              "test_sentences_indexed": dict(index.sizes)}
    (data_dir / "collect_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{len(rows)} English sentences from {len(used)} pages -> {data_dir / 'english.tsv'}")
    print(f"Counts: {dict(stats)}")
    print(f"Pinned page list: {pages_tsv} (commit this file)")


# ---------- translate ----------

def translate(cfg: dict, data_dir: Path, limit: int | None, max_new: int | None, save_every: int = 400) -> None:
    import torch

    from common import restore_order, sort_by_length
    from translate import IndicTrans2Translator, package_versions

    english = read_rows(data_dir / "english.tsv")
    out_path = data_dir / "synthetic.tsv"
    done = {r["id"] for r in read_rows(out_path)} if out_path.exists() and not limit else set()
    todo = [r for r in english if r["id"] not in done]
    if limit:
        todo = todo[:limit]
    elif max_new:
        todo = todo[:max_new]
    print(f"{len(english)} sentences, {len(done)} already translated, translating {len(todo)} now")
    if not todo:
        return
    t = cfg["teacher"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU - this will be very slow")
    tr = IndicTrans2Translator(t["model"], "en", "hi", fp16=True, device=device, revision=t["revision"])
    start = time.time()
    for c in range(0, len(todo), save_every):
        chunk = todo[c:c + save_every]
        sorted_src, order = sort_by_length([r["english"] for r in chunk])
        hyps: list[str] = []
        for i in range(0, len(sorted_src), t["batch_size"]):
            hyps += tr.translate_batch(sorted_src[i:i + t["batch_size"]], t["num_beams"], t["max_length"],
                                       t["use_cache"])
        hyps = restore_order(hyps, order)
        n = c + len(chunk)
        rate = n / (time.time() - start)
        print(f"  {n}/{len(todo)}  ({rate:.1f} sentences/s, about {(len(todo) - n) / rate / 60:.0f} min left)")
        if limit:
            for r, h in list(zip(chunk, hyps))[:limit]:
                print(f"\nEN: {r['english']}\nHI: {h}")
            print("\n(--limit: quick test, nothing saved)")
            return
        write_rows(out_path, [{"id": r["id"], "hi": one_line(h)} for r, h in zip(chunk, hyps)], ["id", "hi"],
                   mode="a")
    meta = {**t, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "versions": package_versions(), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (data_dir / "teacher_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    total = len(read_rows(out_path))
    print(f"Saved. {total}/{len(english)} translated" + ("" if total >= len(english) else
          " - run this stage again to continue"))


# ---------- filter ----------

def split_by_page(pairs: list[dict], dev_size: int, train_size: int, seed: int) -> tuple[list[dict], list[dict]]:
    """dev = whole pages (so no page has sentences in both), then a random train sample from the other pages."""
    rng = random.Random(seed)
    titles = sorted({p["title"] for p in pairs})
    rng.shuffle(titles)
    dev_titles: set[str] = set()
    n = 0
    for t in titles:
        if n >= dev_size:
            break
        dev_titles.add(t)
        n += sum(p["title"] == t for p in pairs)
    dev = [p for p in pairs if p["title"] in dev_titles]
    rng.shuffle(dev)
    train = [p for p in pairs if p["title"] not in dev_titles]
    rng.shuffle(train)
    return train[:train_size], dev[:dev_size]


def filter_pairs(cfg: dict, data_dir: Path, no_flores: bool, no_labse: bool, allow_partial: bool) -> None:
    english = {r["id"]: r for r in read_rows(data_dir / "english.tsv")}
    synthetic = {r["id"]: r["hi"] for r in read_rows(data_dir / "synthetic.tsv")}
    missing = len(english) - len(synthetic)
    if missing > 0 and not allow_partial:
        sys.exit(f"{missing} sentences are not translated yet: finish --stage translate first")
    pair_cfg = {"min_words": cfg["pair_min_words"], "max_words": cfg["pair_max_words"],
                "max_length_ratio": cfg["max_length_ratio"], "min_script_share": cfg["min_script_share"]}
    print("Building test-overlap index...")
    index = build_overlap_index(cfg["near_dup_ngram"], include_flores=not no_flores)
    stats: Counter = Counter()
    pairs = []
    for i, hi in synthetic.items():
        r = english[i]
        stats["translated"] += 1
        reason = clean_reason(r["english"], hi, pair_cfg)
        if reason:
            stats[f"removed_{reason}"] += 1
            continue
        if index.check(r["english"], hi):
            stats["removed_overlap"] += 1
            continue
        pairs.append({"id": i, "source": "wikivoyage", "title": r["title"], "en": r["english"], "hi": hi})

    report: dict = {"name": cfg["name"], "config": cfg}
    al = cfg["alignment"]
    if pairs and not no_labse:
        score_cache = data_dir / "labse_scores.json"
        cached = {}
        if score_cache.exists():
            saved = json.loads(score_cache.read_text(encoding="utf-8"))
            if saved.get("model") == al["model"] and saved.get("revision") == al["revision"]:
                cached = {(e, h): s for e, h, s in saved["scores"]}
        todo = [p for p in pairs if (p["en"], p["hi"]) not in cached]
        if todo:
            new = labse_scores([p["en"] for p in todo], [p["hi"] for p in todo], al["model"], al["revision"],
                               al["batch_size"])
            cached.update({(p["en"], p["hi"]): s for p, s in zip(todo, new)})
            score_cache.write_text(json.dumps({"model": al["model"], "revision": al["revision"],
                                               "scores": [[e, h, s] for (e, h), s in cached.items()]},
                                              ensure_ascii=False), encoding="utf-8")
        for p in pairs:
            p["labse"] = cached[(p["en"], p["hi"])]
        low = sorted((p for p in pairs if p["labse"] < al["min_score"]), key=lambda p: -p["labse"])
        stats["removed_low_alignment"] = len(low)
        report["labse_quantiles"] = quantiles([p["labse"] for p in pairs])
        report["low_alignment_examples"] = [{k: p[k] for k in ("labse", "en", "hi")} for p in low[:10]]
        pairs = [p for p in pairs if p["labse"] >= al["min_score"]]
        print(f"LaBSE: removed {len(low)} below {al['min_score']} (quantiles {report['labse_quantiles']})")
    stats["kept"] = len(pairs)

    train, dev = split_by_page(pairs, cfg["dev_size"], cfg["train_size"], cfg["seed"])
    if len(train) < cfg["train_size"]:
        print(f"WARNING: only {len(train)} training pairs (wanted {cfg['train_size']} to match arm A). "
              f"Raise target_sentences and re-run collect + translate (translated sentences are kept).")
    for split, rows in [("train", train), ("dev", dev)]:
        write_rows(data_dir / f"{split}.tsv", rows, ["source", "en", "hi", "title", "labse"])

    collect_rep = json.loads((data_dir / "collect_report.json").read_text(encoding="utf-8"))
    teacher_path = data_dir / "teacher_meta.json"
    report.update({
        "collect": collect_rep,
        "teacher": json.loads(teacher_path.read_text(encoding="utf-8")) if teacher_path.exists() else None,
        "filter_counts": dict(stats),
        "final": {"train": len(train), "dev": len(dev), "train_pages": len({p["title"] for p in train}),
                  "dev_pages": len({p["title"] for p in dev})},
        "examples": [{k: p[k] for k in ("title", "en", "hi")} for p in train[:10]],
        "alignment_checked": not no_labse,
        # both the English (collect) and the pairs (here) were checked against FLORES
        "flores_overlap_checked": (not no_flores) and collect_rep.get("flores_overlap_checked", False),
    })
    rep_path = ROOT / "results" / f"finetune_data_{cfg['name']}.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Counts: {dict(stats)}")
    print(f"Final: train {len(train)} ({report['final']['train_pages']} pages), "
          f"dev {len(dev)} ({report['final']['dev_pages']} pages)")
    print(f"Written: {data_dir}/train.tsv, dev.tsv and {rep_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "finetune_arm_b.yaml"))
    parser.add_argument("--stage", required=True, choices=["collect", "translate", "filter"])
    parser.add_argument("--refresh", action="store_true", help="collect: ignore pages.tsv and find pages again")
    parser.add_argument("--limit", type=int, help="translate: quick test on N sentences (nothing saved)")
    parser.add_argument("--max_new", type=int, help="translate: at most N new sentences in this call")
    parser.add_argument("--allow_partial", action="store_true", help="filter: use what is translated so far")
    parser.add_argument("--no-flores", dest="no_flores", action="store_true", help="ONLY for offline tests")
    parser.add_argument("--no-labse", dest="no_labse", action="store_true", help="ONLY for offline tests")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    data_dir = ROOT / "data" / "finetune" / cfg["name"]
    data_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "collect":
        collect(cfg, data_dir, args.refresh, args.no_flores)
    elif args.stage == "translate":
        translate(cfg, data_dir, args.limit, args.max_new)
    else:
        filter_pairs(cfg, data_dir, args.no_flores, args.no_labse, args.allow_partial)


if __name__ == "__main__":
    main()
