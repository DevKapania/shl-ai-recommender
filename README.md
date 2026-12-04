# SHL Assessment Recommender

A conversational **RAG agent** that turns a hiring brief ("senior Java backend engineer, 45 minutes max") into a grounded shortlist of SHL assessments, and refines it over multiple turns ("drop REST, add Docker").

**Stack:** FastAPI · OpenAI (`gpt-4.1-mini`, `text-embedding-3-small`) · BM25 · numpy · Pydantic v2 · Docker · GitHub Actions

---

## How it works

```mermaid
flowchart LR
    U[User turn + history] --> P[Plan LLM<br/>action, search queries,<br/>filters, items to drop]
    P -->|refuse| R[Refusal]
    P --> H[Hybrid retriever]
    subgraph H[Hybrid retriever]
      B[BM25] --> F[RRF fusion]
      D[Dense cosine] --> F
      F --> X[Hard filters<br/>duration, level, language]
    end
    X --> S[Select LLM<br/>ranks + explains<br/>using candidate ids only]
    S --> V[Id validation<br/>against catalog]
    V --> O[answer, recommendations,<br/>end_of_conversation]
```

1. **Plan.** An LLM call reads the conversation and current shortlist and returns JSON: whether to *clarify*, *recommend*, *answer* a question, or *refuse* an off-topic request, plus 1–5 catalog search queries and any hard constraints.
2. **Retrieve.** Every query runs through **BM25** (exact tokens such as `SQL`, `.NET`, `OPQ32r`) and **dense embeddings** (intent such as "re-skill a sales team"). Rankings are merged with **Reciprocal Rank Fusion** and then filtered by duration, job level, language and remote availability.
3. **Select.** A second LLM call picks and orders up to 10 items **from the candidate list only**, and writes the explanation.
4. **Ground.** Returned ids are checked against the catalog, so the model can't recommend an assessment that doesn't exist.

Design choices:
- **No vector DB.** The catalog has 377 items, so brute-force cosine over a cached numpy matrix takes well under a millisecond. FAISS or Chroma would only add a dependency.
- **The API is stateless.** Clients send `history`. Assistant turns can carry their `recommendations`, which lets the agent edit the current shortlist instead of rebuilding it.
- **Graceful degradation.** With no API key, or during an LLM outage, `/chat` falls back to BM25 retrieval only, so the service never returns a 500 because of the model.
- **Embedding cache.** Catalog embeddings are computed once and cached in `.cache/`, keyed by a hash of the catalog text and the model name.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/chat` | Conversational recommendation |
| `GET` | `/search?q=...&k=10` | Retrieval only, no LLM (for debugging retrieval) |
| `GET` | `/health` | Status, catalog size, whether the LLM is enabled |

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{
  "message": "Hiring a senior Java backend engineer, Spring + SQL, max 60 minutes of testing",
  "history": []
}'
```

```json
{
  "answer": "For a senior backend IC: advanced Java, Spring and SQL knowledge tests, plus Verify G+ for reasoning...",
  "recommendations": [
    {"name": "Core Java (Advanced Level) (New)", "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
     "test_type": "K", "keys": ["Knowledge & Skills"], "duration": "13 minutes", "languages": ["English (USA)"]}
  ],
  "end_of_conversation": false
}
```

## Run

```bash
cp .env.example .env          # add OPENAI_API_KEY (optional; without it: retrieval-only mode)
pip install -r requirements.txt
uvicorn app.main:app --reload # http://localhost:8000/docs
# or
docker build -t shl-recommender . && docker run -p 8000:8000 --env-file .env shl-recommender
```

## Evaluation

`conversations/C1–C10` are reference multi-turn dialogues with expert shortlists. `eval/evaluate.py` replays each user turn through the agent and compares the final shortlist with the reference one:

```bash
python -m eval.evaluate
```

| Metric | Meaning | Score |
|---|---|---|
| Recall@10 | Share of the reference assessments that the agent returned | _run and fill in_ |
| Precision@10 | Share of the agent's returned assessments that are in the reference | _run and fill in_ |
| EoC match | `end_of_conversation` on the last turn matches the reference | _run and fill in_ |

## Tests

```bash
pytest -q     # offline: catalog parsing, BM25, filters, fallback mode, API
```

## Project layout

```
app/
  main.py         FastAPI routes
  recommender.py  plan -> retrieve -> select pipeline, fallback mode
  retriever.py    BM25 + dense + RRF, filters, embedding cache
  catalog.py      catalog loading/normalisation, SHL test-type codes
  prompts.py      LLM prompt templates
  models.py       Pydantic schemas
eval/evaluate.py  replay-based evaluation on reference conversations
tests/            offline unit + API tests
data/             scraped SHL product catalog (377 items)
conversations/    reference dialogues
```
