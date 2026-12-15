"""A plain keyword search (BM25 over the same text) to compare the vector search with."""
import math
import re
from collections import Counter

WORD = re.compile(r"[a-z0-9áéíóúñü+#.]+")
STOP = {"a", "an", "and", "the", "of", "for", "to", "in", "on", "with", "y", "de", "la", "el", "en", "para",
        "plus", "that", "who", "do", "before", "from", "into", "as", "at", "is"}


def words(text):
    return [w.strip(".") for w in WORD.findall(text.lower()) if w.strip(".") and w.strip(".") not in STOP]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(words(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.docs)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        q = words(query)
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            for w in q:
                f = d.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out

    def top(self, query, k=10):
        s = self.scores(query)
        ranked = sorted(range(len(s)), key=lambda i: (-s[i], i))
        return [i for i in ranked[:k] if s[i] > 0]


def rrf(*rankings, k=60, limit=10):
    """Reciprocal rank fusion of several ranked lists of ids."""
    score = Counter()
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            score[i] += 1 / (k + rank + 1)
    return [i for i, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]
