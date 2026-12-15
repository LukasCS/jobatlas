"""Precision at 10 for the vector search, the keyword search and both fused, on evals/queries.json."""
import json

from . import keyword
from .data import ROOT

QUERIES = ROOT / "evals" / "queries.json"


def load_queries(path=QUERIES):
    return json.loads(path.read_text(encoding="utf-8"))["queries"]


def relevant(posting, tags):
    wanted = {t.lower() for t in tags}
    return any(t.lower() in wanted for t in posting["tags"])


def precision(ids, postings, tags, k=10):
    """Relevant results among the first k, divided by k (a short list counts its gaps as misses)."""
    return sum(relevant(postings[i], tags) for i in ids[:k]) / k


def run(postings, vector_search, k=10):
    """vector_search(query) -> ranked list of posting ids. Returns one row per query and the means."""
    bm25 = keyword.BM25([p["text"] for p in postings])
    rows = []
    for item in load_queries():
        vec = vector_search(item["q"])[:k]
        kw = bm25.top(item["q"], k)
        hybrid = keyword.rrf(vector_search(item["q"])[:50], bm25.top(item["q"], 50), limit=k)
        base = sum(relevant(p, item["tags"]) for p in postings) / len(postings)
        rows.append({"q": item["q"], "vector": precision(vec, postings, item["tags"], k),
                     "keyword": precision(kw, postings, item["tags"], k),
                     "hybrid": precision(hybrid, postings, item["tags"], k),
                     "share_relevant": base, "keyword_hits": len(kw)})
    means = {m: sum(r[m] for r in rows) / len(rows) for m in ("vector", "keyword", "hybrid", "share_relevant")}
    return rows, means
