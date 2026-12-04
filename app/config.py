"""Runtime configuration, read once from the environment (and .env if present)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
MODEL: str = os.getenv("MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

DATA_FILE: Path = ROOT / os.getenv("DATA_FILE", "data/shl_product_catalog.json")
CACHE_DIR: Path = ROOT / os.getenv("CACHE_DIR", ".cache")

# Retrieval knobs
CANDIDATES_PER_QUERY: int = int(os.getenv("CANDIDATES_PER_QUERY", "15"))
MAX_CANDIDATES: int = int(os.getenv("MAX_CANDIDATES", "30"))
MAX_RECOMMENDATIONS: int = int(os.getenv("MAX_RECOMMENDATIONS", "10"))
RRF_K: int = int(os.getenv("RRF_K", "60"))

LLM_ENABLED: bool = bool(OPENAI_API_KEY)
