"""Conversational recommender: plan (LLM) -> retrieve (hybrid) -> select (LLM, grounded).

Every recommended item is validated against the catalog by id, so the model can rank and
explain but cannot hallucinate an assessment. Without an API key the service still works
in a retrieval-only mode (BM25 over the user's turns).
"""
from __future__ import annotations

import json
import logging
from typing import Any

from app import config
from app.models import CatalogItem, ChatRequest, ChatResponse, Message
from app.prompts import PLAN_SYSTEM, REFUSAL, SELECT_SYSTEM
from app.retriever import Filters, HybridRetriever

log = logging.getLogger(__name__)


def _transcript(history: list[Message], message: str) -> str:
    lines = [f"{m.role.upper()}: {m.content}" for m in history[-12:]]
    lines.append(f"USER: {message}")
    return "\n".join(lines)


class Recommender:
    def __init__(self, retriever: HybridRetriever | None = None, client: Any | None = None):
        self.retriever = retriever or HybridRetriever()
        self.client = client
        if self.client is None and config.LLM_ENABLED:
            from openai import OpenAI

            self.client = OpenAI(api_key=config.OPENAI_API_KEY)

    # ---------- helpers ----------
    def _current_shortlist(self, history: list[Message]) -> list[CatalogItem]:
        for m in reversed(history):
            if m.role == "assistant" and m.recommendations:
                found = (self.retriever.find_by_name(a.name) for a in m.recommendations)
                return [it for it in found if it is not None]
        return []

    def _llm_json(self, system: str, user: str) -> dict:
        resp = self.client.chat.completions.create(
            model=config.MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return json.loads(resp.choices[0].message.content or "{}")

    @staticmethod
    def _filters(raw: dict | None, exclude: set[str]) -> Filters:
        raw = raw or {}
        md = raw.get("max_duration")
        return Filters(
            max_duration=int(md) if isinstance(md, (int, float)) and md > 0 else None,
            job_level=raw.get("job_level") or None,
            language=raw.get("language") or None,
            remote_only=bool(raw.get("remote_only")),
            exclude_ids=exclude,
        )

    # ---------- main entry ----------
    def chat(self, req: ChatRequest) -> ChatResponse:
        if self.client is None:
            return self._retrieval_only(req)
        try:
            return self._chat_llm(req)
        except Exception as exc:  # LLM outage should not take the API down
            log.exception("LLM pipeline failed, using retrieval-only fallback: %s", exc)
            return self._retrieval_only(req)

    def _chat_llm(self, req: ChatRequest) -> ChatResponse:
        transcript = _transcript(req.history, req.message)
        shortlist = self._current_shortlist(req.history)
        shortlist_txt = "\n".join(f"- {it.name}" for it in shortlist) or "(none yet)"

        plan = self._llm_json(PLAN_SYSTEM, f"Current shortlist:\n{shortlist_txt}\n\nConversation:\n{transcript}")
        action = plan.get("action", "recommend")
        log.info("plan=%s", plan)

        if action == "refuse":
            return ChatResponse(answer=REFUSAL, recommendations=None)

        dropped = {d.lower() for d in plan.get("drop", [])}
        shortlist = [it for it in shortlist if it.name.lower() not in dropped]
        dropped_ids = {it.id for it in self.retriever.items if it.name.lower() in dropped}

        candidates: list[CatalogItem] = list(shortlist)
        if action in {"recommend", "clarify"}:
            queries = plan.get("queries") or [req.message]
            hits = self.retriever.search_many(queries, filters=self._filters(plan.get("filters"), dropped_ids))
            candidates += [h for h in hits if h.id not in {c.id for c in candidates}]

        if action == "clarify":
            # Ask the question but don't commit to a shortlist yet.
            sel = self._llm_json(
                SELECT_SYSTEM.replace("{max_recs}", str(config.MAX_RECOMMENDATIONS))
                + "\nThe plan is to ask ONE clarifying question; return selected_ids as [].",
                f"Conversation:\n{transcript}\n\nCandidates:\n" + "\n".join(c.card() for c in candidates[:10]),
            )
            return ChatResponse(answer=sel.get("answer", "Could you tell me more about the role?"), recommendations=None)

        sel = self._llm_json(
            SELECT_SYSTEM.replace("{max_recs}", str(config.MAX_RECOMMENDATIONS)),
            f"Action: {action}\nCurrent shortlist ids: {[c.id for c in shortlist]}\n\n"
            f"Conversation:\n{transcript}\n\nCandidates:\n" + "\n".join(c.card() for c in candidates),
        )
        valid = {c.id: c for c in candidates}
        picked: list[CatalogItem] = []
        for i in sel.get("selected_ids", []):
            if str(i) in valid and valid[str(i)] not in picked:
                picked.append(valid[str(i)])
        picked = picked[: config.MAX_RECOMMENDATIONS]

        return ChatResponse(
            answer=sel.get("answer", ""),
            recommendations=[p.to_assessment() for p in picked] or None,
            end_of_conversation=bool(sel.get("end_of_conversation")) and bool(picked),
        )

    def _retrieval_only(self, req: ChatRequest) -> ChatResponse:
        query = " ".join([m.content for m in req.history if m.role == "user"] + [req.message])
        hits = self.retriever.search(query, k=config.MAX_RECOMMENDATIONS)
        if not hits:
            return ChatResponse(answer="I couldn't match that to the catalog. What role are you hiring for?")
        return ChatResponse(
            answer="Here are the closest catalog matches for what you've described (retrieval-only mode).",
            recommendations=[h.to_assessment() for h in hits],
        )
