"""Replay the reference conversations in conversations/*.md and score the agent.

For each conversation the user turns are fed to the agent one by one (the agent's own
replies form the history). The agent's final shortlist is compared with the reference
agent's final shortlist.

Metrics (macro-averaged over conversations):
  recall@10     share of reference assessments that appear in our final shortlist
  precision@10  share of our final shortlist that is in the reference
  eoc_match     whether end_of_conversation on the last turn matches the reference

Usage:  python -m eval.evaluate [--limit N]      (needs OPENAI_API_KEY for full mode)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from app.models import ChatRequest, Message
from app.recommender import Recommender

ROOT = Path(__file__).resolve().parent.parent
TURN_RE = re.compile(r"### Turn \d+\s*\n(.*?)(?=### Turn \d+|\Z)", re.S)
USER_RE = re.compile(r"\*\*User\*\*\s*\n\s*>\s*(.+?)\n\s*\n\*\*Agent\*\*", re.S)
URL_RE = re.compile(r"<(https://www\.shl\.com/[^>]+)>")


def parse_conversation(path: Path) -> list[dict]:
    turns = []
    for block in TURN_RE.findall(path.read_text(encoding="utf-8")):
        user = USER_RE.search(block)
        if not user:
            continue
        turns.append(
            {
                "user": " ".join(line.lstrip("> ").strip() for line in user.group(1).splitlines()),
                "urls": URL_RE.findall(block),
                "eoc": "**true**" in block.split("end_of_conversation")[-1],
            }
        )
    return turns


def norm(url: str) -> str:
    return url.rstrip("/").lower()


def run(limit: int | None = None) -> dict:
    agent = Recommender()
    results = []
    for path in sorted(ROOT.glob("conversations/C*.md"), key=lambda p: int(p.stem[1:]))[:limit]:
        turns = parse_conversation(path)
        history: list[Message] = []
        resp = None
        for t in turns:
            resp = agent.chat(ChatRequest(message=t["user"], history=history))
            history += [
                Message(role="user", content=t["user"]),
                Message(role="assistant", content=resp.answer, recommendations=resp.recommendations),
            ]
        last_ref = next((t["urls"] for t in reversed(turns) if t["urls"]), [])
        expected = {norm(u) for u in last_ref}
        got = [norm(a.url) for a in (resp.recommendations or [])] if resp else []
        hit = len(expected & set(got))
        results.append(
            {
                "conversation": path.stem,
                "recall@10": hit / len(expected) if expected else 1.0,
                "precision@10": hit / len(got) if got else (1.0 if not expected else 0.0),
                "eoc_match": bool(resp and resp.end_of_conversation == turns[-1]["eoc"]),
                "expected": len(expected),
                "returned": len(got),
            }
        )
        print(json.dumps(results[-1]))
    n = len(results) or 1
    summary = {m: round(sum(r[m] for r in results) / n, 3) for m in ("recall@10", "precision@10", "eoc_match")}
    print("SUMMARY", json.dumps(summary))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    run(ap.parse_args().limit)
