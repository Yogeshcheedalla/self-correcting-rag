# Self-Correcting RAG & Hallucination Detection

> **Hybrid BM25 + dense vector RAG pipeline with Reciprocal Rank Fusion, overlap reranking, sentence-level NLI hallucination detection, and an automatic self-correction retry loop.**

---

## Problem Statement
Standard RAG pipelines blindly pass top-K chunks to an LLM and return whatever the model generates—even when the answer contradicts the retrieved evidence or fabricates unsupported claims.

---

## System Architecture
- **Hybrid Retrieval & NLI Engine (`app/engine.py`)**: 64-dim hashed dense embeddings + BM25 lexical scoring fused with RRF, reranked by query-term coverage, and checked by `verify_claim_nli`.
- **API & Audit Store (`app/main.py`)**: FastAPI `/api/ingest` and `/api/ask` backed by SQLite `scrag.db` (`chunks` and `rag_audits`).
- **Frontend (`frontend/index.html`)**: Interactive Q&A + candidate-claim hallucination tester.

---

## Core Engineering Features
1. **SQLite Chunk & Vector Store**: Ingests source text alongside normalized dense vector representations.
2. **BM25 + Dense Cosine Hybrid Retrieval**: Combines exact keyword recall with semantic similarity.
3. **Reciprocal Rank Fusion (RRF)**: Merges sparse and dense rankings without brittle score normalization.
4. **Pairwise Overlap Reranking**: Rescores fused candidates for query-term coverage.
5. **Interactive UI & `pytest` Verification**: Tests both grounded answers and contradicted claims.

---

## Standout Features (Why This Outperforms Standard RAG)
1. **Self-Correction Retry Loop (`self_correcting_answer`)**
   - Automatically triggers query expansion and re-retrieval whenever `faithfulness < 0.7`, logging `retries` in `rag_audits`.
2. **Sentence-Level Entailment & Contradiction Verifier (`verify_claim_nli`)**
   - Splits answers into individual claims and classifies each as `ENTAILED`, `CONTRADICTED` (e.g., polarity flip against high-overlap evidence), or `UNSUPPORTED`.
3. **Faithfulness Audit Ledger**
   - Persists per-query faithfulness scores and retry counts in SQLite for regression monitoring.

---

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/ingest` | Store a document chunk and compute its dense embedding |
| `POST` | `/api/ask` | Run hybrid RRF retrieval, NLI verification, and self-correction |

---

## Quickstart & Testing
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# Open http://127.0.0.1:8000

pytest -q
```

---

## Interview Talking Points
- *"Instead of trusting RAG outputs blindly, my pipeline verifies every sentence against retrieved evidence (`ENTAILED` / `CONTRADICTED` / `UNSUPPORTED`) and triggers an automatic query-rewrite retry if faithfulness drops below 0.7."*
