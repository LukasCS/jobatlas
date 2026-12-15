"""Writes tests/fixtures/reference.json: token ids and vectors from the Python embedder, which the JavaScript
embedder in docs/embed.js must reproduce (tests/js/embed.test.mjs).

    python tools/make_reference.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobatlas import data, embed, evaluate  # noqa: E402

EXTRA = ["", "  two  spaces ", "Ingeniería de Datos en la nube ☁️", "C#/.NET Core + SQL Server", "Señor 日本語 テスト",
         "DevSecOps & IAM (AWS/GCP)", "tab\there", "über naïve café", "100% remoto 🙂", "Rust, Go, Elixir?"]


def main():
    model = embed.WordLlamaEmbedder()
    postings = data.load()
    texts = [p["text"] for p in postings] + [q["q"] for q in evaluate.load_queries()] + EXTRA
    with_vectors = [q["q"] for q in evaluate.load_queries()] + EXTRA[1:] + [p["text"] for p in postings[:20]]
    out = {
        "tokens": [{"text": t, "ids": model.token_ids(t)} for t in texts],
        "vectors": [{"text": t, "v": [round(float(x), 6) for x in model.embed([t])[0]]} for t in with_vectors],
    }
    path = ROOT / "tests" / "fixtures" / "reference.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out['tokens'])} tokenized texts, {len(out['vectors'])} vectors -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
