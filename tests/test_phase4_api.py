from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["version"] == "2.0.0"


def test_documents_and_evaluation_endpoints():
    docs_resp = client.get("/api/documents")
    assert docs_resp.status_code == 200
    assert isinstance(docs_resp.json(), list)

    eval_resp = client.get("/api/evaluation/metrics")
    assert eval_resp.status_code == 200
    assert isinstance(eval_resp.json(), list)


def test_chat_history_lifecycle():
    resp = client.get("/api/chat/history/nonexistent_sess")
    assert resp.status_code == 200
    assert resp.json()["messages"] == []

    del_resp = client.delete("/api/chat/history/nonexistent_sess")
    assert del_resp.status_code == 200
    assert del_resp.json()["cleared"] is False
