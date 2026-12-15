"""The postings in Qdrant: one point per posting, its vector and its fields as payload.

`connect("http://localhost:6333")` talks to a Qdrant server (Docker). `connect(":memory:")` or a folder path runs
qdrant-client's local mode in the same process, which the unit tests use. The calls are the same in both.
"""
from qdrant_client import QdrantClient, models

COLLECTION = "postings"
KEYWORD_FIELDS = ("country", "remote", "seniority", "tags")


def connect(where="http://localhost:6333"):
    if where.startswith("http"):
        return QdrantClient(url=where, timeout=30)
    return QdrantClient(location=where) if where == ":memory:" else QdrantClient(path=where)


def is_server(client):
    return not client._client.__class__.__name__.startswith("QdrantLocal")


def create(client, dim):
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
    )
    if is_server(client):
        for field in KEYWORD_FIELDS:
            client.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD)
        client.create_payload_index(COLLECTION, "salary_usd", models.PayloadSchemaType.INTEGER)


def upsert(client, postings, vectors, batch=256):
    for start in range(0, len(postings), batch):
        points = []
        for p, v in zip(postings[start:start + batch], vectors[start:start + batch]):
            payload = {k: p[k] for k in ("source_id", "title", "company", "country", "remote", "seniority",
                                         "salary_usd", "tags", "published", "url")}
            points.append(models.PointStruct(id=p["id"], vector=v.tolist(), payload=payload))
        client.upsert(COLLECTION, points=points, wait=True)


def make_filter(country=None, remote=None, seniority=None, min_salary=None):
    must = []
    for key, value in (("country", country), ("remote", remote), ("seniority", seniority)):
        if value:
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    if min_salary:
        must.append(models.FieldCondition(key="salary_usd", range=models.Range(gte=min_salary)))
    return models.Filter(must=must) if must else None


def search(client, vector, limit=10, **filters):
    result = client.query_points(
        COLLECTION, query=vector.tolist(), limit=limit, query_filter=make_filter(**filters), with_payload=True,
    )
    return [{"id": p.id, "score": p.score, **p.payload} for p in result.points]


def count(client):
    return client.count(COLLECTION, exact=True).count
