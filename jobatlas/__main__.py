"""python -m jobatlas index | search "question" | eval | site"""
import argparse
import json
import sys
import time

from . import data, embed, evaluate, site, store


def cmd_index(args):
    postings = data.load()
    model = embed.get(args.model)
    t0 = time.perf_counter()
    vectors = model.embed([p["text"] for p in postings])
    t1 = time.perf_counter()
    client = store.connect(args.qdrant)
    store.create(client, model.dim)
    store.upsert(client, postings, vectors)
    t2 = time.perf_counter()
    print(f"embedded {len(postings)} postings with {model.name} in {t1 - t0:.2f} s")
    print(f"stored {store.count(client)} points in Qdrant ({args.qdrant}) in {t2 - t1:.2f} s")


def cmd_search(args):
    model = embed.get(args.model)
    client = store.connect(args.qdrant)
    hits = store.search(client, model.embed([args.question])[0], limit=args.limit, country=args.country,
                        remote=args.remote, seniority=args.seniority, min_salary=args.min_salary)
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=1))
        return
    for n, h in enumerate(hits, 1):
        pay = f"  {h['salary_usd']} USD" if h.get("salary_usd") else ""
        print(f"{n:2}. {h['score']:.3f}  {h['title']} - {h['company']} ({h['country']}, {h['remote']}){pay}")
        print(f"      {', '.join(h['tags'][:6])}")


def cmd_eval(args):
    postings = data.load()
    model = embed.get(args.model)
    client = store.connect(args.qdrant)

    def vector_search(q):
        return [h["id"] for h in store.search(client, model.embed([q])[0], limit=50)]

    rows, means = evaluate.run(postings, vector_search)
    print(f"{'question':48} vector keyword hybrid")
    for r in rows:
        print(f"{r['q'][:48]:48} {r['vector']:6.1f} {r['keyword']:7.1f} {r['hybrid']:6.1f}")
    print(f"{'mean precision at 10':48} {means['vector']:6.2f} {means['keyword']:7.2f} {means['hybrid']:6.2f}")
    print(f"share of all postings that are relevant, mean over the questions: {means['share_relevant']:.2f}")


def cmd_site(args):
    sizes = site.build(args.out)
    for name, size in sizes.items():
        print(f"{name:18} {size:>10,} bytes")


def main(argv=None):
    p = argparse.ArgumentParser(prog="jobatlas")
    p.add_argument("--qdrant", default="http://localhost:6333", help="server URL, a folder, or :memory:")
    p.add_argument("--model", default="wordllama", choices=["wordllama", "minilm"])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    s = sub.add_parser("search")
    s.add_argument("question")
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--country")
    s.add_argument("--remote", choices=["remote", "hybrid", "onsite"])
    s.add_argument("--seniority", choices=["junior", "mid", "senior", "lead"])
    s.add_argument("--min-salary", type=int)
    s.add_argument("--json", action="store_true")
    sub.add_parser("eval")
    w = sub.add_parser("site")
    w.add_argument("--out", default="docs/data")
    args = p.parse_args(argv)
    {"index": cmd_index, "search": cmd_search, "eval": cmd_eval, "site": cmd_site}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
