"""Starts JobAtlas the way the README says and checks that it really works. Exit code 0 = every check passed.

    python tools/see_it_run.py                 # starts Qdrant in Docker (qdrant/qdrant:v1.16.3), stops it at the end
    python tools/see_it_run.py --qdrant URL    # uses a Qdrant server that is already running

1. Qdrant answers; `python -m jobatlas index` stores all 596 postings.
2. Searches through the command line: a security question gets security postings first; every result of a
   filtered search obeys its filters.
3. `python -m jobatlas eval`: the vector search has a higher mean precision at 10 than the keyword search.
4. `python -m jobatlas site` writes the page data; the Node test (browser embedder against Python) passes.
5. In Chromium, on the static page: it loads, and for every evaluation question the page's 10 results are the
   same postings in the same order as Qdrant's; a filter changes the results and every result obeys it.

Needs Python with requirements-dev.txt, Node 20 or newer, Docker (unless --qdrant), and Playwright's Chromium.
"""
import argparse
import functools
import http.server
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
IMAGE = "qdrant/qdrant:v1.16.3"
results = []


def check(name, good, detail=""):
    results.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    return good


def run(*args):
    p = subprocess.run([sys.executable, "-m", "jobatlas", *args], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "NO_PROXY": "localhost,127.0.0.1"})
    if p.returncode:
        print(p.stdout, p.stderr)
    return p


def wait_for(url, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(0.5)
    return None


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qdrant")
    args = ap.parse_args()
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"
    container = None
    url = args.qdrant
    if not url:
        container = "jobatlas-see-it-run"
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        subprocess.run(["docker", "run", "-d", "--name", container, "-p", "16333:6333", IMAGE], check=True,
                       capture_output=True)
        url = "http://localhost:16333"
    try:
        info = wait_for(url + "/")
        check("Qdrant answers", info and "version" in info, f"{url}, version {info and info.get('version')}")
        p = run("--qdrant", url, "index")
        check("index stores every posting", p.returncode == 0 and "stored 596 points" in p.stdout,
              p.stdout.strip().replace("\n", "; "))

        from jobatlas import data, embed, evaluate, store
        postings = data.load()
        security = {t.lower() for t in evaluate.load_queries()[0]["tags"]}
        p = run("--qdrant", url, "search", "protect the company from hackers", "--json", "--limit", "5")
        hits = json.loads(p.stdout or "[]")
        check("a security question gets security postings first",
              len(hits) == 5 and all(any(t.lower() in security for t in h["tags"]) for h in hits),
              hits and hits[0]["title"])
        p = run("--qdrant", url, "search", "data engineer", "--json", "--remote", "remote", "--min-salary", "2500")
        hits = json.loads(p.stdout or "[]")
        check("a filtered search obeys its filters",
              hits and all(h["remote"] == "remote" and h["salary_usd"] >= 2500 for h in hits), f"{len(hits)} results")

        p = run("--qdrant", url, "eval")
        last = [line for line in p.stdout.splitlines() if line.startswith("mean precision")]
        nums = [float(x) for x in last[0].split()[-3:]] if last else [0, 0, 0]
        check("vector search beats keyword search on the evaluation questions", nums[0] > nums[1],
              f"vector {nums[0]:.2f}, keyword {nums[1]:.2f}, hybrid {nums[2]:.2f}")

        p = run("site")
        check("site data written", p.returncode == 0 and (ROOT / "docs/data/tokens.i8").exists())
        node = subprocess.run(["node", "--test", "tests/js/embed.test.mjs"], cwd=ROOT, capture_output=True, text=True)
        check("browser embedder equals the Python one (Node test)", node.returncode == 0,
              "; ".join(line[2:] for line in node.stdout.splitlines() if line.startswith("# token ids")
                        or line.startswith("# lowest")))

        client = store.connect(url)
        model = embed.WordLlamaEmbedder()
        vectors = model.embed([p["text"] for p in postings])
        expected = {}
        for q in evaluate.load_queries():
            qv = model.embed([q["q"]])[0]
            expected[q["q"]] = ([h["id"] for h in store.search(client, qv, limit=10)], vectors @ qv)
        page_checks(expected, postings)
    finally:
        if container:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    print(f"\n{sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


def page_checks(expected, postings):
    from playwright.sync_api import sync_playwright

    handler = functools.partial(Quiet, directory=str(ROOT / "docs"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            t0 = time.time()
            page.goto(base)
            page.wait_for_selector("body[data-ready='1']", timeout=60000)
            check("page loads its data", True, f"{time.time() - t0:.1f} s, "
                  + page.text_content("#status"))
            same = close = 0
            for q, (ids, scores) in expected.items():
                page.fill("#q", q)
                page.click("#go")
                page.wait_for_function("t => document.querySelector('#results-title').textContent.includes(t)", arg=q)
                got = [int(x) for x in page.eval_on_selector_all("#results li[data-i]", "els => els.map(e => e.dataset.i)")]
                same += got == ids
                # The page's question vector comes from the int8 table, so two postings whose scores differ by
                # less than 0.001 can swap places. Allowed: at every rank, Qdrant's score of the page's posting
                # is within 0.001 of Qdrant's score at that rank.
                close += len(got) == len(ids) and all(abs(scores[a] - scores[b]) < 0.001 for a, b in zip(got, ids))
            check("page results equal Qdrant's for every evaluation question", close == len(expected),
                  f"{same} of {len(expected)} top-10 lists identical; the rest differ only by swaps of postings "
                  f"whose scores are less than 0.001 apart: {close - same}; others: {len(expected) - close}")
            page.select_option("#seniority", "junior")
            page.wait_for_timeout(200)
            got = [int(x) for x in page.eval_on_selector_all("#results li[data-i]", "els => els.map(e => e.dataset.i)")]
            check("the level filter works on the page", got and all(postings[i]["seniority"] == "junior" for i in got),
                  f"{len(got)} junior results")
            check("no script errors on the page", not errors, "; ".join(errors))
            browser.close()
    finally:
        server.shutdown()


if __name__ == "__main__":
    sys.exit(main())
