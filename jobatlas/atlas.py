"""The map: every posting gets a place in 2D (t-SNE of its vector) and a region (k-means on those places, so
that a region is one area of the map).

Each region is named after the tags that are most typical of it: frequent inside the region and rare outside.
"""
import math
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

SEED = 7


def layout(vectors, seed=SEED):
    xy = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca", random_state=seed).fit_transform(vectors)
    xy = xy - xy.min(axis=0)
    return xy / xy.max(axis=0)  # both axes from 0 to 1


def regions(xy, postings, k=12, seed=SEED):
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(xy)
    total = Counter(t for p in postings for t in p["tags"])
    n = len(postings)
    names = []
    for c in range(k):
        members = [p for p, label in zip(postings, labels) if label == c]
        inside = Counter(t for p in members for t in p["tags"])
        score = {t: cnt * math.log(n / total[t]) for t, cnt in inside.items() if cnt >= 2}
        top = sorted(score, key=lambda t: (-score[t], t))[:3]
        names.append({"id": c, "size": len(members), "name": " · ".join(top) if top else f"region {c}"})
    return labels, names


def centres(xy, labels, k):
    return [xy[labels == c].mean(axis=0).tolist() if np.any(labels == c) else [0.5, 0.5] for c in range(k)]
