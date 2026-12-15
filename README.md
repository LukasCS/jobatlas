# JobAtlas

Tech job postings as a map you search by meaning. Ask "games plus security" or "find bugs before customers
do": the question becomes a vector, and the postings whose vectors point the same way come first, even when
they share no word with the question. The command line tool searches the vectors in **Qdrant**; the static
page does the same search in the browser with precomputed vectors.

**See it:** https://lukascs.github.io/jobatlas/ (the static page; not published yet, it goes live with the
first push to `main`)

![The map of 596 postings in 12 regions, the example questions and the filters](shots/jobatlas-1.png)

## Why this proves vector databases

- **Embeddings, made locally.** Every posting (its title and the board's skill tags) is turned into a
  256-dimension vector on the CPU. No API key, no paid service, no download at run time.
- **A real vector database.** `python -m jobatlas index` creates a Qdrant collection with cosine distance and
  payload indexes, and stores each posting as a point with its fields as payload. `search` combines the
  nearest-neighbour search with payload filters (country, remote type, level, minimum salary).
- **Measured against keyword search.** 12 questions in plain words, scored by precision at 10, for the
  vector search, BM25 keyword search, and both fused (reciprocal rank fusion).
- **The same search in a static page.** The page embeds the question in the browser with the same tokenizer
  and the same token table. A test checks that its token ids and vectors equal the Python ones, and
  `see_it_run.py` checks that the page ranks the postings the way Qdrant does.

## The data

596 open tech jobs from [Get on Board](https://www.getonbrd.com), a job board for Latin America, read
through its documented public API on 2026-12-11 (`data/getonbrd-2026-12-11.jsonl`). It is the snapshot of
[latam-job-report](https://github.com/LukasCS/latam-job-report), copied unchanged. It holds titles,
companies, countries, remote type, level, salaries (216 postings have one, in US dollars a month) and the
board's skill tags, but not the posting texts. Most postings are from Chilean companies. There are no game
jobs in it, so "games plus security" finds security jobs.

## The model

WordLlama `l2_supercat_256` (MIT licence), from the `wordllama` package on PyPI, which ships the token table
(32,000 tokens x 256 numbers) and the tokenizer inside the package. A text's vector is the mean of its
tokens' rows, scaled to length 1 (`jobatlas/embed.py`, a few lines; a test checks it against the package's own
code). It is a static model: it ignores word order and context, which is why it is small enough for a
browser and also why some questions go wrong (see "chatbots that talk with customers" below).

A transformer model is one flag away: `--model minilm` uses multilingual MiniLM
(`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions) through `fastembed`
(`pip install fastembed`; it downloads the model from Hugging Face once). On the same 12 questions it scores
**0.76** precision at 10 against WordLlama's 0.66 (table under "Measured"), but it needs an ONNX runtime, so
the static page keeps WordLlama.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
docker compose up -d                                   # Qdrant 1.16.3 on http://localhost:6333
python -m jobatlas index                               # embed the 596 postings and store them in Qdrant
python -m jobatlas search "games plus security"
python -m jobatlas search "data engineer" --remote remote --min-salary 2500
python -m jobatlas eval                                # precision at 10: vector, keyword, hybrid
python -m jobatlas site && python -m http.server -d docs   # the page on http://localhost:8000
```

One command that starts everything and checks it (exit code 0 = it works):

```bash
pip install -r requirements-dev.txt && python -m playwright install chromium
python tools/see_it_run.py
```

It starts Qdrant in Docker, indexes, runs filtered and unfiltered searches, the evaluation, the Node test of
the browser embedder, and then opens the page in Chromium and compares its results with Qdrant's for all 12
questions. Output of the last run (2026-12-15):

```
ok   Qdrant answers  (http://localhost:16333, version 1.16.3)
ok   index stores every posting  (embedded 596 postings with wordllama-l2-supercat-256 in 0.03 s; stored 596 points in Qdrant (http://localhost:16333) in 0.32 s)
ok   a security question gets security postings first  (Arquitecto de Ciberseguridad)
ok   a filtered search obeys its filters  (10 results)
ok   vector search beats keyword search on the evaluation questions  (vector 0.66, keyword 0.34, hybrid 0.64)
ok   site data written
ok   browser embedder equals the Python one (Node test)  (token ids identical for 618 of 618 texts; lowest cosine between browser and Python vectors: 0.99997 over 41 texts)
ok   page loads its data  (0.2 s, Ready: 596 postings, 12 regions, model wordllama-l2-supercat-256.)
ok   page results equal Qdrant's for every evaluation question  (8 of 12 top-10 lists identical; the rest differ only by swaps of postings whose scores are less than 0.001 apart: 4; others: 0)
ok   the level filter works on the page  (10 junior results)
ok   no script errors on the page

11 of 11 checks passed
```

The page's token table is stored as int8 (one scale per row), so its question vector differs a little from
the Python one (cosine 0.99997 at the lowest). That is enough to swap two postings whose scores differ in
the fourth decimal; it never moved a posting further than that.

## Measured

`python tools/prove.py --qdrant http://localhost:6333`, 2026-12-15, on two machines, Qdrant 1.16.3 in Docker on
the same machine each time. Search times include the HTTP round trip to Qdrant. 608 searches: each posting's
title used as a question, plus the 12 evaluation questions.

| | Linux build machine (x86_64, 4 CPUs, Python 3.13.18, Docker 29.10.1) | Windows 11 laptop (Intel Core Ultra 9 275HX, 24 cores, Python 3.13.15, Docker Desktop 29.9.2) |
|---|---:|---:|
| Postings | 596 | 596 |
| Load the model (token table and tokenizer) | 94 ms | 83 ms |
| Embed all postings, median of 5 runs | 26 ms | 19 ms |
| Upload to Qdrant | 151 ms | 315 ms |
| Embed one question, median / 95th percentile | 0.15 / 0.22 ms | 0.26 / 0.39 ms |
| Qdrant search, top 10, median / 95th percentile | 2.60 / 3.29 ms | 14.71 / 26.87 ms |
| Same with country and remote filters | 2.62 / 3.41 ms | 15.03 / 26.57 ms |

On the laptop the client runs on Windows and Qdrant inside Docker Desktop's Linux VM; the round trips there were
slower (the cause was not measured). The search results and the precision numbers are identical on both machines.

Precision at 10: of the first 10 postings, how many carry one of the tags listed for the question in
`evals/queries.json`. I wrote the questions for this project in plain words that avoid the tag names on
purpose, to test search by meaning; they are not a public benchmark. The keyword search runs BM25 over the
same text as the vectors.

| Question | vector | keyword (BM25) | hybrid (RRF) |
|---|---:|---:|---:|
| protect the company from hackers | 1.0 | 0.0 | 1.0 |
| games plus security | 1.0 | 0.9 | 1.0 |
| build iPhone and Android apps | 1.0 | 0.8 | 0.8 |
| find bugs before customers do | 0.7 | 0.0 | 0.7 |
| chatbots that talk with customers | 0.1 | 0.0 | 0.1 |
| charts and reports for managers | 0.7 | 0.0 | 0.7 |
| move data from many systems into one warehouse | 0.9 | 0.8 | 0.9 |
| web pages that people click on | 0.6 | 0.3 | 0.6 |
| teach computers to predict outcomes | 0.6 | 0.0 | 0.6 |
| write servers as code in the cloud | 0.4 | 0.8 | 0.7 |
| Microsoft stack for business backends | 0.2 | 0.1 | 0.2 |
| keep systems running and fix outages | 0.7 | 0.4 | 0.4 |
| **Mean precision at 10** | **0.66** | **0.34** | **0.64** |

The same evaluation with the transformer model, on the laptop (fastembed 0.10.0, onnxruntime 1.32.0, CPU; 596
postings embedded in 5.91 s): `python -m jobatlas --qdrant <folder> --model minilm index`, then `... eval`.

| Model | vector | keyword (BM25) | hybrid (RRF) |
|---|---:|---:|---:|
| WordLlama `l2_supercat_256` (default, the page uses it) | 0.66 | 0.34 | 0.64 |
| multilingual MiniLM-L12-v2 (`--model minilm`) | **0.76** | 0.34 | 0.70 |

MiniLM wins most on "Microsoft stack for business backends" (0.7 against 0.2) and "find bugs before customers
do" (1.0 against 0.7), questions where word order and context matter.

A random posting is relevant 12 % of the time (mean over the questions). The vector search wins where the
question and the posting use different words ("hackers" against "Cybersecurity, SIEM"). It loses where the
question shares exact words with the right postings ("cloud", "code"). On "chatbots that talk with
customers" the static model fails: no posting scores above 0.20, and the first 10 are a mix of architects,
an AI sales job and developers, and only one of them carries an AI tag.

## The page

`docs/` is a plain static site, no framework and no CDN. It loads 9.7 MB once: the postings with their map
places, their vectors (float32) and the token table (int8) with the tokenizer. The map is a t-SNE of the
vectors; the 12 regions are k-means clusters of the map places, each named after the tags most typical of
it. A search embeds the question, ranks the postings that pass the filters, numbers the top 10 on the map
and lists them with a link to the posting on Get on Board. `docs/data/` is written by `python -m jobatlas site`
and is not committed; the workflow builds it before publishing.

| | |
|---|---|
| ![Results for games plus security](shots/jobatlas-2.png) | ![Mobile developer search, remote only](shots/jobatlas-3.png) |
| ![A posting stored in Qdrant, seen in the Qdrant dashboard](shots/jobatlas-4.png) | |

## Tested with

- Python 3.13.18 (the build machine) and Python 3.12.3 (the `mcr.microsoft.com/playwright/python:v1.66.0-noble`
  image, where the page checks ran); both wrote byte-identical page data.
- numpy 2.5.5, tokenizers 0.23.3, safetensors 0.8.0, wordllama 0.4.0.post1, qdrant-client 1.16.2,
  scikit-learn 1.10.0, pytest, Playwright 1.66.0 with Chromium 160.0.8195.19.
- Qdrant server 1.16.3 (`qdrant/qdrant:v1.16.3`) in Docker 29.10.1. The client's major and minor version
  should match the server's; qdrant-client warns otherwise.
- Node 22.23.5 for `tests/js/embed.test.mjs`.
- Windows 11 (the laptop): Python 3.13.15, Docker Desktop 29.9.2, Playwright's Chromium; `tools/see_it_run.py`
  11 of 11, `pytest` 14 passed, and the MiniLM evaluation.

## Not run yet

- macOS.

## Files

```
jobatlas/data.py       reads the snapshot; country names and codes made one
jobatlas/embed.py      WordLlama embedder (default) and the fastembed one
jobatlas/store.py      Qdrant: collection, payload indexes, upload, filtered search
jobatlas/keyword.py    BM25 and reciprocal rank fusion, for the comparison
jobatlas/evaluate.py   precision at 10 on evals/queries.json
jobatlas/atlas.py      t-SNE map, k-means regions and their names
jobatlas/site.py       writes docs/data for the page
docs/embed.js          tokenizer and embedder in the browser
docs/app.js            the map, the search and the filters
tests/                 14 Python tests (Qdrant in local mode) and the Node test
tools/see_it_run.py    starts it and checks it; tools/prove.py measures; tools/shots.py screenshots
```

## Licence

MIT for the code. The postings belong to the companies that published them on Get on Board; only titles,
companies, tags and salary ranges are kept, as published by the board's public API.
