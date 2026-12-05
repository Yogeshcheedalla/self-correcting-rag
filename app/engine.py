from collections import Counter, defaultdict
import hashlib
import math
import numpy as np
import re
import sqlite3
import time
from typing import Any, Dict, List


def init_db(db_path: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                vec_json TEXT NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS rag_audits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                faithfulness REAL NOT NULL,
                retries INTEGER NOT NULL,
                created_at REAL NOT NULL
            )"""
        )


def embed_text(text: str, dim: int = 64) -> List[float]:
    vec = np.zeros(dim, dtype=float)
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist() if norm > 0 else vec.tolist()


def _tok(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def hybrid_rrf_rerank(db_path: str, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    import json
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT id, source, text, vec_json FROM chunks").fetchall()
    if not rows:
        return []
    q_toks = _tok(query)
    q_vec = np.array(embed_text(query))
    N = len(rows)

    bm25_scores, dense_scores = [], []
    docs = []
    for cid, src, txt, vj in rows:
        dt = _tok(txt)
        tf = Counter(dt)
        bm = sum(tf[t] * math.log(1.0 + N) for t in q_toks if tf[t] > 0) / max(1.0, len(dt) ** 0.5)
        dv = np.array(json.loads(vj))
        cos = float(np.dot(q_vec, dv))
        docs.append({"id": cid, "source": src, "text": txt})
        bm25_scores.append((cid, bm))
        dense_scores.append((cid, cos))

    bm25_scores.sort(key=lambda x: x[1], reverse=True)
    dense_scores.sort(key=lambda x: x[1], reverse=True)
    rrf: Dict[int, float] = defaultdict(float)
    for rank, (cid, sc) in enumerate(bm25_scores, 1):
        if sc > 0:
            rrf[cid] += 1.0 / (60 + rank)
    for rank, (cid, sc) in enumerate(dense_scores, 1):
        if sc > 0:
            rrf[cid] += 1.0 / (60 + rank)

    doc_by_id = {d["id"]: d for d in docs}
    reranked = []
    for cid, rrf_sc in rrf.items():
        d = doc_by_id[cid]
        overlap = len(set(q_toks) & set(_tok(d["text"]))) / max(1, len(set(q_toks)))
        rerank_score = round(0.6 * rrf_sc * 60 + 0.4 * overlap, 4)
        reranked.append({**d, "rerank_score": rerank_score})
    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]


def verify_claim_nli(claim: str, evidence_texts: List[str]) -> Dict[str, Any]:
    c_toks = set(_tok(claim))
    neg_words = {"not", "never", "no", "false", "none"}
    c_neg = bool(c_toks & neg_words)
    best_overlap = 0.0
    contradicted = False
    for ev in evidence_texts:
        e_toks = set(_tok(ev))
        overlap = len(c_toks & e_toks) / max(1, len(c_toks))
        if overlap > best_overlap:
            best_overlap = overlap
            if c_neg != bool(e_toks & neg_words) and overlap >= 0.4:
                contradicted = True
    if contradicted:
        label = "CONTRADICTED"
    elif best_overlap >= 0.35:
        label = "ENTAILED"
    else:
        label = "UNSUPPORTED"
    return {"claim": claim, "label": label, "entailment_score": round(best_overlap, 3)}


def self_correcting_answer(db_path: str, query: str, candidate_claim: str = "") -> Dict[str, Any]:
    retries = 0
    hits = hybrid_rrf_rerank(db_path, query, top_k=3)
    answer = candidate_claim.strip() if candidate_claim.strip() else (" ".join(h["text"].split(".")[0] + "." for h in hits[:2]) or "No evidence found.")
    claims = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    ev_texts = [h["text"] for h in hits]
    verifications = [verify_claim_nli(c, ev_texts) for c in claims]
    faithfulness = sum(1 for v in verifications if v["label"] == "ENTAILED") / max(1, len(verifications))

    # Self-Correction loop if faithfulness < 0.7
    if faithfulness < 0.7 and hits:
        retries += 1
        rewritten = query + " " + " ".join(_tok(hits[0]["text"])[:4])
        hits = hybrid_rrf_rerank(db_path, rewritten, top_k=3)
        ev_texts = [h["text"] for h in hits]
        if not candidate_claim.strip():
            answer = " ".join(h["text"].split(".")[0] + "." for h in hits[:2])
            claims = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
        verifications = [verify_claim_nli(c, ev_texts) for c in claims]
        faithfulness = sum(1 for v in verifications if v["label"] == "ENTAILED") / max(1, len(verifications))

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO rag_audits (query, faithfulness, retries, created_at) VALUES (?,?,?,?)",
            (query, round(faithfulness, 3), retries, time.time()),
        )
    return {
        "query": query,
        "answer": answer,
        "faithfulness": round(faithfulness, 3),
        "retries": retries,
        "verifications": verifications,
        "sources": hits,
    }
