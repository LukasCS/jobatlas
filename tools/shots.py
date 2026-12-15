"""Takes the screenshots in shots/ (1280x800) from the real page and the real Qdrant dashboard.

    python tools/shots.py --qdrant http://localhost:6333     # after `python -m jobatlas index` and `site`
"""
import argparse
import functools
import http.server
import pathlib
import threading

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "shots"


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qdrant", default="http://localhost:6333")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / "docs")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})

        def ready(url):
            page.goto("about:blank")
            page.goto(url)
            page.wait_for_selector("body[data-ready='1']")
            page.wait_for_timeout(300)

        ready(base)
        page.screenshot(path=OUT / "jobatlas-1.png")
        ready(base + "#q=games%20plus%20security")
        page.screenshot(path=OUT / "jobatlas-2.png")
        ready(base)
        page.fill("#q", "build iPhone and Android apps")
        page.click("#go")
        page.select_option("#remote", "remote")
        page.wait_for_timeout(300)
        page.screenshot(path=OUT / "jobatlas-3.png")
        page.goto(args.qdrant + "/dashboard#/collections/postings")
        page.wait_for_timeout(2500)
        page.screenshot(path=OUT / "jobatlas-4.png")
        browser.close()
    server.shutdown()
    for f in sorted(OUT.glob("*.png")):
        print(f.relative_to(ROOT))


if __name__ == "__main__":
    main()
