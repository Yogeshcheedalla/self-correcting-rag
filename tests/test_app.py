import os
import tempfile
from fastapi.testclient import TestClient

os.environ["SCRAG_DB"] = os.path.join(tempfile.gettempdir(), "test_scrag.db")
from app.main import app  # noqa: E402

client = TestClient(app)


def test_hybrid_rag_and_hallucination_detection():
    client.post("/api/ingest", json={"source": "policy.md", "text": "Refunds are processed within 5 business days for verified orders."})
    ok = client.post("/api/ask", json={"query": "How fast are refunds processed?"}).json()
    assert ok["faithfulness"] == 1.0
    assert ok["verifications"][0]["label"] == "ENTAILED"

    hall = client.post("/api/ask", json={"query": "refunds", "candidate_claim": "Refunds are never processed for verified orders."}).json()
    assert hall["verifications"][0]["label"] == "CONTRADICTED"
    assert hall["retries"] >= 1
