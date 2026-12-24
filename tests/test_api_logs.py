"""API endpoints and the SQLite log, with the pipeline faked (no models)."""

import json

import pytest
from fastapi.testclient import TestClient

from app import api, ask, logs
from app.retrieve import Passage
from app.verify import Verification


# region Fakes
def fake_result(question="q", label="Safe", risk=0.1):
    return {
        "question": question, "answer": "An answer [1].", "mode": "self-checking",
        "passages": [Passage("text", "doc.txt", 1, 0.9, relevance=0.8)],
        "verification": Verification(label=label, risk=risk, method_risks={"nli": risk}),
        "seconds": {"retrieve": 0.1, "generate": 1.0, "verify": 2.0},
        "steps": [], "retries": 0, "gave_up": False,
    }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(ask, "answer_question",
                        lambda question, check=True, deep=False, log=True, history=None:
                        fake_result(question))
    return TestClient(api.app)
# endregion


# region API
def test_ask_returns_answer_label_and_risk(client):
    body = client.post("/ask", json={"question": "How many days?"}).json()
    assert body["answer"] == "An answer [1]." and body["label"] == "Safe" and body["risk"] == 0.1
    assert body["passages"][0]["source"] == "doc.txt"


def test_ask_rejects_an_empty_question(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_upload_rejects_other_file_types(client):
    response = client.post("/upload", files={"file": ("virus.exe", b"MZ", "application/octet-stream")})
    assert response.status_code == 400
# endregion


# region Logs
def test_log_round_trip(tmp_path):
    db = tmp_path / "logs.db"
    logs.log_interaction(fake_result("first"), "self-checking", db)
    logs.log_interaction(fake_result("second", label="Risky", risk=0.9), "deep", db)
    detail = json.loads(logs.read_logs(path=db)[0]["detail_json"])
    assert detail["models"]["provider"] in ("ollama", "groq") and "revision" in detail["models"]["lettuce"]
    rows = logs.read_logs(path=db)
    assert [r["question"] for r in rows] == ["second", "first"]      # newest first
    assert rows[0]["label"] == "Risky" and rows[0]["risk"] == 0.9 and rows[0]["seconds"] == 3.1
# endregion
