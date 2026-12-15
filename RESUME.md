JobAtlas - tech job postings as a map searched by meaning | Python, Qdrant, vector embeddings, JavaScript, Docker

- Built semantic search over 596 real job postings with local CPU embeddings and Qdrant, reaching a mean precision at 10 of 0.66 against 0.34 for BM25 keyword search on 12 plain-language questions.
- Measured Qdrant search at 2.60 ms median (3.29 ms at the 95th percentile) over 608 searches, with country and remote-type payload filters adding no measurable time.
- Ported the tokenizer and embedder to the browser so a static page searches without a server; token ids matched the Python tokenizer on 618 of 618 test texts.

Skills it proves: vector databases (Qdrant collections, payload indexes, filtered nearest-neighbour search), text embeddings, search evaluation (precision at 10, BM25, reciprocal rank fusion), Python, JavaScript, Docker, Playwright end-to-end checks, GitHub Actions and Pages.
