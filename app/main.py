import json
import os
import sqlite3
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .engine import embed_text, init_db, self_correcting_answer

DB_PATH = os.environ.get("SCRAG_DB", os.path.join(os.path.dirname(os.path.dirname(__file__)), "scrag.db"))
FRONTEND_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "index.html")

app = FastAPI(title="Self-Correcting RAG & Hallucination Detector", version="1.0.0")
init_db(DB_PATH)


class ChunkIn(BaseModel):
    source: str
    text: str


class QueryIn(BaseModel):
    query: str
    candidate_claim: str = ""


@app.get("/")
def home():
    return FileResponse(FRONTEND_PATH)


@app.post("/api/ingest")
def ingest(c: ChunkIn):
    vec = embed_text(c.text)
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("INSERT INTO chunks (source, text, vec_json) VALUES (?,?,?)", (c.source, c.text, json.dumps(vec)))
    return {"id": cur.lastrowid, "source": c.source}


@app.post("/api/ask")
def ask(q: QueryIn):
    return self_correcting_answer(DB_PATH, q.query, q.candidate_claim)
