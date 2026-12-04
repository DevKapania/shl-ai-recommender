# SHL Assessment Recommender

Chat API that recommends SHL assessments for a hiring need. You describe the role ("senior Java backend dev, max 60 min of testing") and it returns a shortlist from the SHL catalog, which you can then refine over a few turns ("drop REST, add Docker").

Built with FastAPI, OpenAI (gpt-4.1-mini + text-embedding-3-small), BM25 and numpy.

## How it works

```mermaid
flowchart LR
    U[message + history] --> P[plan step - LLM]
    P --> R[retrieval: BM25 + embeddings, merged with RRF]
    R --> F[filters: duration, level, language]
    F --> S[select step - LLM picks from candidates]
    S --> O[answer + recommendations]
```

1. **Plan:** the LLM reads the conversation and decides whether to ask a question, recommend, answer, or refuse (off-topic). It also writes a few search queries and pulls out constraints like a time limit.
2. **Retrieve:** each query runs through BM25 and embedding search. The two rankings are merged with reciprocal rank fusion. BM25 handles exact names like "SQL" or "OPQ32r"; embeddings handle vaguer queries like "reskilling a sales team".
3. **Select:** the LLM picks up to 10 items from the retrieved candidates and explains the choice. Every returned id is checked against the catalog, so it can only recommend real assessments.

Notes:
- The catalog is only 377 items, so I didn't use a vector DB. Embeddings are a numpy matrix cached in `.cache/`.
- The API is stateless. The client sends the history, and assistant turns can include their previous recommendations so the next turn can edit that list.
- If there's no API key, or the LLM call fails, `/chat` falls back to plain BM25 results.

## Endpoints

| Method | Path | |
|---|---|---|
| POST | `/chat` | main endpoint |
| GET | `/search?q=...&k=10` | retrieval only, useful for debugging |
| GET | `/health` | status + catalog size |

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{
  "message": "Hiring a senior Java backend engineer, Spring + SQL, max 60 minutes of testing",
  "history": []
}'
```

Response shape:

```json
{
  "answer": "...",
  "recommendations": [
    {"name": "Core Java (Advanced Level) (New)", "url": "https://www.shl.com/...", "test_type": "K", "duration": "13 minutes"}
  ],
  "end_of_conversation": false
}
```

## Running it

```bash
cp .env.example .env    # add OPENAI_API_KEY
pip install -r requirements.txt
uvicorn app.main:app --reload
```

or with Docker:

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 --env-file .env shl-recommender
```

## Evaluation

`conversations/` has 10 sample multi-turn conversations with expected final shortlists. `eval/evaluate.py` replays the user turns and compares the final shortlist with the expected one (recall@10, precision@10, and whether `end_of_conversation` matches).

```bash
python -m eval.evaluate
```

| Recall@10 | Precision@10 | EoC match |
|---|---|---|
| TBD | TBD | TBD |

## Tests

```bash
pytest -q
```

They run offline (no API key needed).

## Layout

```
app/
  main.py         routes
  recommender.py  plan -> retrieve -> select
  retriever.py    BM25 + embeddings + RRF, filters
  catalog.py      loads and cleans the catalog
  prompts.py      prompt templates
  models.py       pydantic models
eval/             evaluation script
tests/
data/             scraped SHL catalog
conversations/    sample conversations
```
