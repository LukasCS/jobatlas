"""Writes the static page's data: the postings with their map places, their vectors, and the token table and
tokenizer that let the browser embed a question the same way Python does."""
import json
import pathlib

import numpy as np

from . import atlas, embed
from .data import load

FILES = ("postings.json", "vectors.f32", "tokens.i8", "token_scales.f32", "tokenizer.json")


def quantize_rows(table):
    """int8 per row with one float32 scale per row: value = int8 * scale."""
    scale = np.abs(table).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(table / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def tokenizer_tables(path):
    cfg = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    vocab = cfg["model"]["vocab"]
    by_id = [None] * len(vocab)
    for token, i in vocab.items():
        by_id[i] = token
    merges = [m if isinstance(m, str) else " ".join(m) for m in cfg["model"]["merges"]]
    return {"vocab": by_id, "merges": merges, "unk": 0}


def build(out="docs/data", k=12):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    postings = load()
    model = embed.WordLlamaEmbedder()
    vectors = model.embed([p["text"] for p in postings])
    xy = atlas.layout(vectors)
    labels, names = atlas.regions(vectors, postings, k=k)
    centres = atlas.centres(xy, labels, k)
    for region, (cx, cy) in zip(names, centres):
        region["x"], region["y"] = round(cx, 4), round(cy, 4)
    rows = [{
        "i": p["id"], "title": p["title"], "company": p["company"], "country": p["country"],
        "remote": p["remote"], "seniority": p["seniority"], "salary": p["salary_usd"], "tags": p["tags"],
        "url": p["url"], "x": round(float(x), 4), "y": round(float(y), 4), "region": int(label),
    } for p, (x, y), label in zip(postings, xy, labels)]
    meta = {"model": model.name, "dim": model.dim, "count": len(rows),
            "source": "Get on Board public API, open jobs on 2026-12-11", "regions": names, "postings": rows}
    (out / "postings.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    vectors.astype("<f4").tofile(out / "vectors.f32")
    q, scale = quantize_rows(model.table)
    q.tofile(out / "tokens.i8")
    scale.astype("<f4").tofile(out / "token_scales.f32")
    _, tok_path = embed.wordllama_files()
    (out / "tokenizer.json").write_text(json.dumps(tokenizer_tables(tok_path), ensure_ascii=False,
                                                   separators=(",", ":")), encoding="utf-8")
    return {name: (out / name).stat().st_size for name in FILES}
