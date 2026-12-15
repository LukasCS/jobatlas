"""Measures again every number in the README's "Measured" section and prints it as a table.

    python tools/prove.py                 # starts Qdrant in Docker (qdrant/qdrant:v1.16.3), removes it at the end
    python tools/prove.py --qdrant URL    # uses a running Qdrant server

Embedding time, Qdrant upload time, search latency over 600 searches (each posting's title used as a
question, plus the 12 evaluation questions; with and without a filter), and precision at 10 per question.
"""
import argparse
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["NO_PROXY"] = "localhost,127.0.0.1"

from jobatlas import data, embed, evaluate, store  # noqa: E402

IMAGE = "qdrant/qdrant:v1.16.3"


def wait(url):
    for _ in range(120):
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit(f"Qdrant at {url} did not answer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qdrant")
    args = ap.parse_args()
    url, container = args.qdrant, None
    if not url:
        container = "jobatlas-prove"
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        subprocess.run(["docker", "run", "-d", "--name", container, "-p", "16334:6333", IMAGE], check=True,
                       capture_output=True)
        url = "http://localhost:16334"
    try:
        wait(url + "/")
        measure(url)
    finally:
        if container:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)


def measure(url):
    postings = data.load()
    texts = [p["text"] for p in postings]
    t0 = time.perf_counter()
    model = embed.WordLlamaEmbedder()
    t1 = time.perf_counter()
    embed_times = []
    for _ in range(5):
        a = time.perf_counter()
        vectors = model.embed(texts)
        embed_times.append(time.perf_counter() - a)
    client = store.connect(url)
    store.create(client, model.dim)
    a = time.perf_counter()
    store.upsert(client, postings, vectors)
    upload = time.perf_counter() - a

    questions = [p["title"] for p in postings] + [q["q"] for q in evaluate.load_queries()]
    for q in questions[:20]:  # warm up
        store.search(client, model.embed([q])[0])
    plain, filtered, embed_one = [], [], []
    for q in questions:
        a = time.perf_counter()
        v = model.embed([q])[0]
        b = time.perf_counter()
        store.search(client, v, limit=10)
        c = time.perf_counter()
        store.search(client, v, limit=10, country="CL", remote="remote")
        d = time.perf_counter()
        embed_one.append((b - a) * 1000)
        plain.append((c - b) * 1000)
        filtered.append((d - c) * 1000)

    def p(xs, q):
        return statistics.quantiles(xs, n=100)[q - 1]

    def search(q):
        return [h["id"] for h in store.search(client, model.embed([q])[0], limit=50)]

    rows, means = evaluate.run(postings, search)
    print(f"Machine: {platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()}, "
          f"Qdrant {client.info().version}, model {model.name}")
    print()
    print("| | |\n|---|---:|")
    print(f"| Postings | {len(postings)} |")
    print(f"| Load the model (token table and tokenizer) | {(t1 - t0) * 1000:.0f} ms |")
    print(f"| Embed all postings, median of 5 runs | {statistics.median(embed_times) * 1000:.0f} ms |")
    print(f"| Upload to Qdrant | {upload * 1000:.0f} ms |")
    print(f"| Embed one question, median / 95th percentile | {statistics.median(embed_one):.2f} / {p(embed_one, 95):.2f} ms |")
    print(f"| Qdrant search, top 10, median / 95th percentile | {statistics.median(plain):.2f} / {p(plain, 95):.2f} ms |")
    print(f"| Same with country and remote filters | {statistics.median(filtered):.2f} / {p(filtered, 95):.2f} ms |")
    print(f"| Searches timed | {len(questions)} |")
    print()
    print("| Question | vector | keyword (BM25) | hybrid (RRF) |\n|---|---:|---:|---:|")
    for r in rows:
        print(f"| {r['q']} | {r['vector']:.1f} | {r['keyword']:.1f} | {r['hybrid']:.1f} |")
    print(f"| **Mean precision at 10** | **{means['vector']:.2f}** | **{means['keyword']:.2f}** | **{means['hybrid']:.2f}** |")
    print(f"\nA random posting is relevant {means['share_relevant'] * 100:.0f} % of the time (mean over the questions).")


if __name__ == "__main__":
    main()
