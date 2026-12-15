from types import SimpleNamespace

import pytest

from app import llm
from app.chunking import Chunk
from app.llm import FALLBACK, LLMReply, generate, is_hebrew, translate

CHUNKS = [
    Chunk("a.md", "Shipping > Standard delivery", "Costs 25 NIS."),
    Chunk("b.md", "Returns > Return window", "14 days, or 30 for Summit Club members."),
]


class FakeClient:
    """Stands in for the Gemini client: returns a set reply (or raises), and records the prompt."""

    def __init__(self, reply=None, error=None, text=""):
        self.reply, self.error, self.text, self.prompt = reply, error, text, None
        self.models = self

    def generate_content(self, model, contents, config):
        self.prompt = contents
        if self.error:
            raise self.error
        return SimpleNamespace(parsed=self.reply, text=self.text)


@pytest.fixture
def use_client(monkeypatch):
    def install(client):
        monkeypatch.setattr(llm, "_client", client)
        return client
    return install


def test_api_error_returns_fallback(use_client):
    use_client(FakeClient(error=RuntimeError("429 RESOURCE_EXHAUSTED")))

    assert generate("How much is delivery?", CHUNKS) is FALLBACK


def test_unreadable_reply_returns_fallback(use_client):
    use_client(FakeClient(reply=None, text='{"answerable": tr'))  # cut off mid-JSON

    assert generate("How much is delivery?", CHUNKS) is FALLBACK


def test_cited_drops_repeats_and_unknown_numbers(use_client):
    use_client(FakeClient(reply=LLMReply(answerable=True, answer="25 NIS.", cited=[2, 2, 9, 0, 1])))

    assert generate("How much is delivery?", CHUNKS).cited == [2, 1]


def test_prompt_numbers_passages_and_names_the_language(use_client):
    reply = LLMReply(answerable=True, answer="25 NIS.", cited=[1])
    client = use_client(FakeClient(reply=reply))

    generate("How much is delivery?", CHUNKS)
    assert "[1] a.md > Shipping > Standard delivery\nCosts 25 NIS." in client.prompt
    assert "[2] b.md > Returns > Return window" in client.prompt
    assert client.prompt.endswith("Write the answer in English.")

    generate("כמה עולה משלוח?", CHUNKS)
    assert client.prompt.endswith("Write the answer in Hebrew.")


def test_unanswerable_reply_cites_nothing(use_client):
    use_client(FakeClient(reply=LLMReply(answerable=False, answer="I don't know.", cited=[1, 2])))

    assert generate("What does the tent cost?", CHUNKS).cited == []


@pytest.mark.parametrize("question, hebrew", [
    ("How much is delivery?", False),
    ("What does the word מחירון mean?", False),
    ("כמה עולה משלוח?", True),
    ("כמה עולה אוהל Ridgeline Aravah 2?", True),
    ("מה ה-return window לחברי Summit Club?", True),  # Hebrew sentence, mostly English terms
    ("2 אוהלים?", True),  # a number has no letters, so it doesn't decide
])
def test_language_follows_the_first_word(question, hebrew):
    assert is_hebrew(question) is hebrew


def test_translate_asks_for_the_other_language(use_client):
    client = use_client(FakeClient(text="  כמה עולה משלוח?\n"))

    assert translate("How much is delivery?") == "כמה עולה משלוח?"
    assert "into Hebrew" in client.prompt

    translate("כמה עולה משלוח?")
    assert "into English" in client.prompt


def test_failed_translation_returns_none(use_client):
    use_client(FakeClient(error=RuntimeError("429 RESOURCE_EXHAUSTED")))

    assert translate("How much is delivery?") is None
