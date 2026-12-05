# Self-Correcting RAG & Hallucination Detection

Hybrid BM25 + dense vector RAG pipeline with Reciprocal Rank Fusion, pair reranking, and NLI claim-level hallucination detection.

## Core Features
1. SQLite chunk & vector store
2. BM25 + Cosine dense hybrid retrieval
3. Reciprocal Rank Fusion (RRF)
4. Cross-encoder-style overlap reranking
5. NLI claim verification + interactive UI

## Standout Features (Interviewer Differentiators)
1. **Self-Correction Retry Loop**: Automatically rewrites queries and re-retrieves when faithfulness drops below threshold.
2. **Sentence-Level Entailment & Contradiction Labels**: Classifies claims as `ENTAILED`, `CONTRADICTED`, or `UNSUPPORTED`.
3. **Faithfulness Audit Log**: Tracks hallucination rates and retry counts in SQLite.

## Quickstart
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
pytest -q
```
