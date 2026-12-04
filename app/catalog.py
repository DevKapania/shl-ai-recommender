"""Load and normalise the scraped SHL product catalog."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from app import config
from app.models import CatalogItem

# SHL's single-letter test-type codes, keyed by catalog category.
KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

_DURATION_RE = re.compile(r"(\d+)")


def parse_duration(raw: str) -> int | None:
    """'30 minutes' / 'Approximate Completion Time in minutes = 30' -> 30. Empty -> None."""
    if not raw:
        return None
    m = _DURATION_RE.search(raw)
    return int(m.group(1)) if m else None


def test_type_code(keys: list[str]) -> str:
    codes = sorted({KEY_TO_CODE[k] for k in keys if k in KEY_TO_CODE})
    return ", ".join(codes) if codes else "-"


def normalise(row: dict) -> CatalogItem:
    keys = row.get("keys") or []
    return CatalogItem(
        id=str(row["entity_id"]),
        name=row["name"].strip(),
        url=row["link"],
        description=" ".join((row.get("description") or "").split()),
        keys=keys,
        test_type=test_type_code(keys),
        job_levels=row.get("job_levels") or [],
        languages=row.get("languages") or [],
        duration_min=parse_duration(row.get("duration") or row.get("duration_raw") or ""),
        remote=row.get("remote") == "yes",
        adaptive=row.get("adaptive") == "yes",
    )


def load_catalog(path: Path = config.DATA_FILE) -> list[CatalogItem]:
    # The scrape contains raw control characters inside descriptions, so strict=False.
    rows = json.loads(path.read_text(encoding="utf-8"), strict=False)
    items, seen = [], set()
    for row in rows:
        if row.get("status") != "ok" or row["entity_id"] in seen:
            continue
        seen.add(row["entity_id"])
        items.append(normalise(row))
    return items


@lru_cache(maxsize=1)
def get_catalog() -> list[CatalogItem]:
    return load_catalog()
