from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_ask_returns_required_fields():
    response = client.post("/ask", json={"question": "How much does standard delivery cost?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "answerable", "sources"}
    assert isinstance(body["answer"], str)
    assert isinstance(body["answerable"], bool)
    assert isinstance(body["sources"], list)

    assert len(body["sources"]) <= 5

    for source in body["sources"]:
        assert set(source) == {"document", "passage"}
        assert isinstance(source["document"], str)
        assert isinstance(source["passage"], str)


def test_blank_question_is_rejected():
    response = client.post("/ask", json={"question": "   "})

    assert response.status_code == 422
