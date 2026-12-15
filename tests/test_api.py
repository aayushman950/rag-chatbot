import pytest
from fastapi.testclient import TestClient

from app import main
from app.chunking import Chunk
from app.llm import FALLBACK, NOT_FOUND, UNAVAILABLE, LLMReply

# Without "with TestClient(...)" the startup step doesn't run, so no model loads and no key is needed
client = TestClient(main.app)

CHUNKS = [
    Chunk("en_04_warranty.md", "Warranty > What it does not cover", "Zippers damaged by misuse."),
    Chunk("he_03_repair_lab.md", "מעבדת התיקונים > מחירון", "| החלפת רוכסן | 90 ₪ |"),
    Chunk("en_02_shipping_policy.md", "Shipping Policy > Standard delivery", "Costs 25 NIS."),
]


class FakeRetriever:
    def __init__(self):
        self.questions = None

    def search_any(self, questions, k):
        self.questions = questions  # remembered, so a test can check the translation was searched
        return [(chunk, 0.8) for chunk in CHUNKS[:k]]


@pytest.fixture
def reply_with(monkeypatch):
    """Replace search, translation and Gemini with fakes; Gemini returns the given reply."""
    def install(reply, translation=None):
        retriever = FakeRetriever()
        monkeypatch.setattr(main, "retriever", retriever)
        monkeypatch.setattr(main, "translate", lambda question: translation)
        monkeypatch.setattr(main, "generate", lambda question, chunks: reply)
        return retriever
    return install


def ask(question="How much does a zipper repair cost?"):
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 200
    return response.json()


def test_ask_returns_required_fields(reply_with):
    reply_with(LLMReply(answerable=True, answer="90 NIS.", cited=[2]))
    body = ask()

    assert set(body) == {"answer", "answerable", "sources"}
    assert isinstance(body["answer"], str)
    assert isinstance(body["answerable"], bool)
    assert isinstance(body["sources"], list)

    assert len(body["sources"]) <= 5

    for source in body["sources"]:
        assert set(source) == {"document", "passage"}
        assert isinstance(source["document"], str)
        assert isinstance(source["passage"], str)


def test_cited_passages_become_the_sources_in_cited_order(reply_with):
    reply_with(LLMReply(answerable=True, answer="90 NIS.", cited=[2, 1]))
    body = ask()

    assert body["answer"] == "90 NIS."
    assert body["sources"] == [
        {"document": "he_03_repair_lab.md", "passage": "| החלפת רוכסן | 90 ₪ |"},
        {"document": "en_04_warranty.md", "passage": "Zippers damaged by misuse."},
    ]


def test_unanswerable_has_no_sources(reply_with):
    reply_with(LLMReply(answerable=False, answer="I don't have that information.", cited=[]))
    body = ask("What does the Ridgeline Aravah 2 cost?")

    assert body["answerable"] is False
    assert body["answer"] == NOT_FOUND["English"]  # fixed wording, not Gemini's
    assert body["sources"] == []


def test_unanswerable_hebrew_question_gets_the_hebrew_message(reply_with):
    reply_with(LLMReply(answerable=False, answer="I don't have that information.", cited=[]))
    body = ask("כמה עולה האוהל Aravah 2?")

    assert body["answer"] == NOT_FOUND["Hebrew"]


def test_answer_without_citations_falls_back_to_search_results(reply_with):
    reply_with(LLMReply(answerable=True, answer="90 NIS.", cited=[]))
    body = ask()

    assert [s["document"] for s in body["sources"]] == [c.document for c in CHUNKS]


def test_searches_with_the_translation_too(reply_with):
    retriever = reply_with(LLMReply(answerable=True, answer="90 NIS.", cited=[2]), translation="כמה עולה תיקון רוכסן?")
    ask("How much does a zipper repair cost?")

    assert retriever.questions == ["How much does a zipper repair cost?", "כמה עולה תיקון רוכסן?"]


def test_failed_translation_searches_the_original_only(reply_with):
    retriever = reply_with(LLMReply(answerable=True, answer="90 NIS.", cited=[2]), translation=None)
    ask("How much does a zipper repair cost?")

    assert retriever.questions == ["How much does a zipper repair cost?"]


def test_gemini_failure_returns_503(reply_with):
    reply_with(FALLBACK)
    response = client.post("/ask", json={"question": "How much does a zipper repair cost?"})

    assert response.status_code == 503
    assert response.json() == {"detail": UNAVAILABLE["English"]}


def test_gemini_failure_on_hebrew_question_returns_hebrew_detail(reply_with):
    reply_with(FALLBACK)
    response = client.post("/ask", json={"question": "כמה עולה תיקון רוכסן?"})

    assert response.status_code == 503
    assert response.json() == {"detail": UNAVAILABLE["Hebrew"]}


def test_blank_question_is_rejected():
    response = client.post("/ask", json={"question": "   "})

    assert response.status_code == 422
