"""API schemas and the internal catalog item model."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Assessment(BaseModel):
    name: str
    url: str
    test_type: str | None = None
    keys: list[str] = Field(default_factory=list)
    duration: str | None = None
    languages: list[str] = Field(default_factory=list)
    remote: bool | None = None
    adaptive: bool | None = None
    description: str | None = None


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    # Assistant turns may echo back the shortlist they returned, so the agent can
    # refine it ("drop X", "add Docker") instead of starting over. The API is stateless.
    recommendations: list[Assessment] | None = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[Message] = Field(default_factory=list, max_length=50)


class ChatResponse(BaseModel):
    answer: str
    recommendations: list[Assessment] | None = None
    end_of_conversation: bool = False


class CatalogItem(BaseModel):
    """Normalised record built from one row of the scraped catalog."""

    id: str
    name: str
    url: str
    description: str
    keys: list[str]
    test_type: str
    job_levels: list[str]
    languages: list[str]
    duration_min: int | None
    remote: bool
    adaptive: bool

    def to_assessment(self) -> Assessment:
        return Assessment(
            name=self.name,
            url=self.url,
            test_type=self.test_type,
            keys=self.keys,
            duration=f"{self.duration_min} minutes" if self.duration_min else None,
            languages=self.languages,
            remote=self.remote,
            adaptive=self.adaptive,
            description=self.description,
        )

    def search_text(self) -> str:
        """Text indexed by both BM25 and the embedding model."""
        return " | ".join(
            [
                self.name,
                self.description,
                "Categories: " + ", ".join(self.keys),
                "Job levels: " + ", ".join(self.job_levels),
            ]
        )

    def card(self) -> str:
        """Compact one-line description shown to the LLM as a candidate."""
        dur = f"{self.duration_min} min" if self.duration_min else "n/a"
        return (
            f"[{self.id}] {self.name} | type {self.test_type} | {', '.join(self.keys)} | "
            f"{dur} | levels: {', '.join(self.job_levels[:5])} | {self.description[:220]}"
        )
