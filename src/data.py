"""Load test sets as aligned (source, reference) sentence lists.

Supported test sets:
  - "flores":  FLORES-200 via Hugging Face (openlanguagedata/flores_plus), splits "dev" / "devtest"
  - "tourism": our own TourMT-Hi test set, read from data/tourism_test/tourism_test.tsv (built later)
  - "in22_tourism": the TOURISM sentences of AI4Bharat's IN22-Gen (Wikipedia/web, ~80) and IN22-Conv
                    (conversations, ~91) - an independent, professionally translated tourism test with Hindi
                    AND Maithili. Ids are "gen-<id>" / "conv-<id>". Ids listed in data/in22_tourism_exclude.txt
                    (sentences that overlap our training data; see src/check_in22_overlap.py) are left out.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from common import LANG_CODES

FLORES_REPO = "openlanguagedata/flores_plus"
TOURISM_TSV = Path(__file__).resolve().parent.parent / "data" / "tourism_test" / "tourism_test.tsv"
IN22_EXCLUDE = Path(__file__).resolve().parent.parent / "data" / "in22_tourism_exclude.txt"
# Both are gated (accept the terms on their Hugging Face pages once). Pinned to exact commits.
IN22_SOURCES = {
    "gen": ("ai4bharat/IN22-Gen", "e042ab3d3063110b1a85efa0a59bdbf8553bb928"),
    "conv": ("ai4bharat/IN22-Conv", "18cd45870ff0a9e65df9b80dbbcc615eec0e4899"),
}
IN22_FILE = "data/train-00000-of-00001.parquet"


def load_flores(lang: str, split: str) -> dict[str, str]:
    """Return {sentence_id: text} for one language. Needs Hugging Face login (gated dataset)."""
    from datasets import load_dataset  # imported here so the rest of the file works without it

    ds = load_dataset(FLORES_REPO, LANG_CODES[lang], split=split)
    return {str(row["id"]): row["text"] for row in ds}


def load_tourism(lang: str, split: str = "test") -> dict[str, str]:
    """Return {sentence_id: text} from the tourism TSV (columns: id, en, hi, mai, ...)."""
    if not TOURISM_TSV.exists():
        raise FileNotFoundError(
            f"{TOURISM_TSV} does not exist yet. The tourism test set is built in a later step."
        )
    with open(TOURISM_TSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if rows and lang not in rows[0]:
        raise ValueError(f"tourism TSV has no column {lang!r}")
    # Skip rows where this language is empty (e.g. Maithili exists only for 100 sentences).
    return {r["id"]: r[lang] for r in rows if r.get(lang, "").strip()}


@lru_cache(maxsize=None)
def in22_table(name: str) -> tuple[tuple[str, ...], tuple[dict, ...]]:
    """(column names, rows) of one IN22 subset, downloaded once from its pinned commit."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, revision = IN22_SOURCES[name]
    table = pq.read_table(hf_hub_download(repo, IN22_FILE, repo_type="dataset", revision=revision))
    return tuple(table.column_names), tuple(table.to_pylist())


def tourism_rows(columns: tuple[str, ...], rows: tuple[dict, ...], name: str) -> list[dict]:
    """Rows whose domain is tourism. Fails loudly (listing the columns) if the layout is not what we expect."""
    domain_col = next((c for c in columns if c.lower() == "domain"), None)
    if domain_col is None:
        raise ValueError(f"IN22-{name}: no 'domain' column; columns are {list(columns)}")
    return [r for r in rows if str(r.get(domain_col, "")).strip().lower().startswith("touris")]


def in22_tourism(lang: str) -> dict[str, str]:
    code = LANG_CODES[lang]
    exclude = set(IN22_EXCLUDE.read_text(encoding="utf-8").split()) if IN22_EXCLUDE.exists() else set()
    out: dict[str, str] = {}
    for name in IN22_SOURCES:
        columns, rows = in22_table(name)
        if code not in columns:
            raise ValueError(f"IN22-{name}: no column {code!r}; columns are {list(columns)}")
        for i, r in enumerate(tourism_rows(columns, rows, name)):
            sid = f"{name}-{r.get('id', i)}"
            if sid not in exclude and (r.get(code) or "").strip():
                out[sid] = r[code].strip()
    return out


def load_in22_tourism(lang: str, split: str = "test") -> dict[str, str]:
    return in22_tourism(lang)


def load_pair(test_set: str, split: str, src: str, tgt: str) -> tuple[list[str], list[str], list[str]]:
    """Return (ids, source sentences, reference sentences), aligned by sentence id."""
    loader = {"flores": load_flores, "tourism": load_tourism, "in22_tourism": load_in22_tourism}.get(test_set)
    if loader is None:
        raise ValueError(f"unknown test_set {test_set!r}; use 'flores', 'tourism' or 'in22_tourism'")
    src_map, tgt_map = loader(src, split), loader(tgt, split)
    ids = [i for i in src_map if i in tgt_map]  # keep source order, only ids present in both
    if not ids:
        raise ValueError(f"no aligned sentences for {test_set}/{split} {src}-{tgt}")
    return ids, [src_map[i] for i in ids], [tgt_map[i] for i in ids]
