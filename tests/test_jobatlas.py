import numpy as np
import pytest

from jobatlas import data, embed, evaluate, keyword, site, store


@pytest.fixture(scope="module")
def postings():
    return data.load()


@pytest.fixture(scope="module")
def model():
    return embed.WordLlamaEmbedder()


@pytest.fixture(scope="module")
def client(postings, model):
    c = store.connect(":memory:")
    store.create(c, model.dim)
    store.upsert(c, postings, model.embed([p["text"] for p in postings]))
    return c


def test_snapshot_is_read_whole(postings):
    assert len(postings) == 596
    assert len({p["source_id"] for p in postings}) == 596
    assert {p["country"] for p in postings} >= {"CL", "US", "CO", "PE"}
    assert "??" not in {p["country"] for p in postings}


def test_country_names_and_codes_meet():
    assert data.country_code("Chile") == data.country_code("CL") == "CL"
    assert data.country_code("United States") == "US"
    assert data.country_code(None) == "??"


def test_salary_is_the_middle_of_the_range(postings):
    with_pay = [p for p in postings if p["salary_usd"]]
    assert len(with_pay) == 216 and all(0 < p["salary_usd"] <= 40000 for p in with_pay)


def test_own_embedder_equals_wordllama_inference(model):
    from tokenizers import Tokenizer
    from wordllama.inference import WordLlamaInference

    _, tok = embed.wordllama_files()
    ref = WordLlamaInference(model.table, Tokenizer.from_file(tok))
    texts = ["Backend developer", "Analista de Ciberseguridad, SIEM, ISO 27001", "games plus security"]
    assert np.allclose(model.embed(texts), ref.embed(texts, norm=True), atol=1e-6)


def test_vectors_have_length_one_and_empty_text_is_zero(model):
    v = model.embed(["data engineer", ""])
    assert abs(np.linalg.norm(v[0]) - 1) < 1e-5
    assert not v[1].any()


def test_similar_jobs_are_closer_than_unrelated_ones(model):
    a, b, c = model.embed(["Unity C# gameplay programmer", "game developer", "accountant"])
    assert a @ b > a @ c


def test_qdrant_holds_every_posting(client):
    assert store.count(client) == 596


def test_search_returns_the_posting_itself_first(client, postings, model):
    p = postings[123]
    hits = store.search(client, model.embed([p["text"]])[0], limit=3)
    assert hits[0]["id"] == 123 and hits[0]["score"] > 0.999


def test_filters_are_obeyed(client, model):
    q = model.embed(["software engineer"])[0]
    for hit in store.search(client, q, limit=20, country="CL", remote="hybrid", seniority="senior"):
        assert (hit["country"], hit["remote"], hit["seniority"]) == ("CL", "hybrid", "senior")
    rich = store.search(client, q, limit=20, min_salary=4000)
    assert rich and all(h["salary_usd"] >= 4000 for h in rich)


def test_qdrant_ranking_equals_brute_force(client, postings, model):
    vectors = model.embed([p["text"] for p in postings])
    q = model.embed(["move data from many systems into one warehouse"])[0]
    brute = list(np.argsort(-(vectors @ q), kind="stable")[:10])
    assert [h["id"] for h in store.search(client, q, limit=10)] == brute


def test_bm25_finds_exact_words(postings):
    bm = keyword.BM25([p["text"] for p in postings])
    top = bm.top("Kubernetes Terraform", 5)
    assert all("kubernetes" in postings[i]["text"].lower() or "terraform" in postings[i]["text"].lower() for i in top)
    assert bm.top("zzzzqqq") == []


def test_rrf_prefers_items_both_lists_agree_on():
    assert keyword.rrf([1, 2, 3], [3, 4, 1], limit=2) == [1, 3]


def test_precision_counts_a_short_list_as_misses(postings):
    sec = evaluate.load_queries()[0]["tags"]
    hit = next(i for i, p in enumerate(postings) if evaluate.relevant(p, sec))
    assert evaluate.precision([hit], postings, sec, k=10) == 0.1


def test_int8_table_keeps_the_direction_of_every_row(model):
    q, scale = site.quantize_rows(model.table[:2000])
    back = q.astype(np.float32) * scale[:, None]
    a = model.table[:2000]
    cos = (a * back).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(back, axis=1) + 1e-12)
    assert cos[np.linalg.norm(a, axis=1) > 0].min() > 0.999
