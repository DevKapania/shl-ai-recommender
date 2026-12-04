"""Offline tests: no API key or network needed."""
from fastapi.testclient import TestClient

from app.catalog import get_catalog, parse_duration
from app.catalog import test_type_code as type_code
from app.main import app
from app.models import ChatRequest
from app.recommender import Recommender
from app.retriever import Filters, HybridRetriever, tokenize


def test_catalog_loads_and_is_unique():
    items = get_catalog()
    assert len(items) > 300
    assert len({i.id for i in items}) == len(items)
    assert all(i.url.startswith("https://www.shl.com/") for i in items)


def test_parse_helpers():
    assert parse_duration("30 minutes") == 30
    assert parse_duration("Approximate Completion Time in minutes = 16") == 16
    assert parse_duration("") is None
    assert type_code(["Personality & Behavior", "Knowledge & Skills"]) == "K, P"
    assert ".net" in tokenize("The .NET Framework 4.5 test")


def test_bm25_finds_exact_skill():
    r = HybridRetriever(use_embeddings=False)
    names = [i.name.lower() for i in r.search("SQL", k=5)]
    assert any("sql" in n for n in names)


def test_filters_respect_duration():
    r = HybridRetriever(use_embeddings=False)
    hits = r.search("java programming", k=20, filters=Filters(max_duration=10))
    assert hits and all(h.duration_min is None or h.duration_min <= 10 for h in hits)


def test_retrieval_only_mode_returns_grounded_items():
    rec = Recommender(retriever=HybridRetriever(use_embeddings=False), client=None)
    rec.client = None
    resp = rec.chat(ChatRequest(message="Hiring a junior Python developer"))
    urls = {i.url for i in get_catalog()}
    assert resp.recommendations and all(a.url in urls for a in resp.recommendations)


def test_api_health_and_search():
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "healthy"
    assert c.get("/search", params={"q": "personality"}).status_code == 200
