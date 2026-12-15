import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.chunking import Chunk

MODEL = "gemini-3.5-flash-lite"
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
log = logging.getLogger(__name__)

INSTRUCTIONS = """You answer shoppers' questions for an outdoor gear store, using only the numbered passages given.

Rules:
- Use only facts stated in the passages. Never add facts from general knowledge.
- Keep any conditions the passages attach to the answer, such as who it applies to or when.
- If the passages do not contain the answer, set answerable to false and say briefly that you don't have that information.
- In cited, list the numbers of the passages your answer uses, most useful first. Leave it empty if answerable is false."""


class LLMReply(BaseModel):
    """The JSON shape Gemini must reply in."""
    answerable: bool
    answer: str
    cited: list[int]


# Fixed wording in the question's language, so these replies never vary or guess
NOT_FOUND = {
    "English": "Sorry, I don't have that information in our store documents.",
    "Hebrew": "מצטערים, המידע הזה לא מופיע במסמכי החנות.",
}
UNAVAILABLE = {
    "English": "Sorry, I can't answer that right now. Please try again.",
    "Hebrew": "מצטערים, לא ניתן לענות על זה כרגע. נסו שוב.",
}

FALLBACK = LLMReply(answerable=False, answer=UNAVAILABLE["English"], cited=[])

# 2 tries, each with a time limit in milliseconds (10 s is the shortest Gemini accepts).
LIMIT = types.HttpOptions(timeout=10_000, retry_options=types.HttpRetryOptions(attempts=2))

_client = None


def get_client() -> genai.Client:
    """Created on first use, so importing this file needs no API key."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def translate(question: str) -> str | None:
    """Translate the question into the other language (Hebrew <-> English), or None if Gemini fails.

    Searching with both versions finds passages written in the other language,
    which e5 alone ranks too low (e.g. an English question about a Hebrew-only price list).
    """
    target = "English" if is_hebrew(question) else "Hebrew"
    try:
        response = get_client().models.generate_content(
            model=MODEL,
            contents=f"Translate this shopper's question into {target}. Reply with the translation only.\n\n{question}",
            config=types.GenerateContentConfig(
                temperature=0,
                thinking_config=types.ThinkingConfig(thinking_level="low"),
                http_options=LIMIT,
            ),
        )
        return (response.text or "").strip() or None
    except Exception:
        log.exception("Translation failed; searching with the original question only")
        return None


def generate(question: str, chunks: list[Chunk]) -> LLMReply:
    """Answer the question from the chunks, or return FALLBACK if Gemini fails."""
    language = "Hebrew" if is_hebrew(question) else "English"
    passages = "\n\n".join(f"[{n}] {c.document} > {c.heading_path}\n{c.text}" for n, c in enumerate(chunks, 1))
    try:
        response = get_client().models.generate_content(
            model=MODEL,
            # Naming the language outright: "the question's language" alone let Hebrew passages pull English answers into Hebrew
            contents=f"Passages:\n\n{passages}\n\nQuestion: {question}\n\nWrite the answer in {language}.",
            config=types.GenerateContentConfig(
                system_instruction=INSTRUCTIONS,
                temperature=0,
                response_mime_type="application/json",
                response_schema=LLMReply,  # constrains the reply to this JSON shape
                thinking_config=types.ThinkingConfig(thinking_level="low"),
                http_options=LIMIT,
            ),
        )
        reply = response.parsed
    except Exception:
        # Rate limits, timeouts and blocked replies all land here: answer safely instead of failing the request
        log.exception("Gemini call failed")
        return FALLBACK
    if not isinstance(reply, LLMReply):  # empty or cut-off reply that couldn't be parsed
        log.error("Gemini reply could not be parsed: %r", response.text)
        return FALLBACK

    if reply.answerable:
        reply.cited = [n for n in dict.fromkeys(reply.cited) if 1 <= n <= len(chunks)]  # drop repeats and unknown numbers
    else:
        reply.cited = []  # nothing answered, so nothing to cite
    return reply


def is_hebrew(text: str) -> bool:
    """True if the first word with letters is Hebrew: a sentence's grammar is in the language it starts in.

    So "מה ה-return window לחברי Summit Club?" is Hebrew despite its English terms,
    and "What does the word מחירון mean?" is English.
    """
    for word in text.split():
        if any("\u05d0" <= ch <= "\u05ea" for ch in word):
            return True
        if any(ch.isascii() and ch.isalpha() for ch in word):
            return False
    return False
