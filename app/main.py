"""FastAPI entrypoint."""
from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.catalog import get_catalog
from app.models import Assessment, ChatRequest, ChatResponse
from app.recommender import Recommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="SHL Assessment Recommender",
    version="2.0",
    description="Conversational RAG agent that builds SHL assessment batteries from a hiring brief.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def get_recommender() -> Recommender:
    return Recommender()


@app.get("/")
def root() -> dict:
    return {"message": "SHL Assessment Recommender API", "docs": "/docs"}


@app.get("/health")
def health() -> dict:
    return {"status": "healthy", "catalog_size": len(get_catalog()), "llm_enabled": config.LLM_ENABLED}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return get_recommender().chat(request)


@app.get("/search", response_model=list[Assessment])
def search(q: str = Query(..., min_length=2), k: int = Query(10, ge=1, le=30)) -> list[Assessment]:
    """Stateless retrieval endpoint (no LLM) — handy for debugging retrieval quality."""
    return [it.to_assessment() for it in get_recommender().retriever.search(q, k=k)]
