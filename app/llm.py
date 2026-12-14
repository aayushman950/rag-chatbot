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


FALLBACK = LLMReply(answerable=False, answer="Sorry, I can't answer that right now. Please try again.", cited=[])

_client = None


def generate(question: str, chunks: list[Chunk]) -> LLMReply:
    """Answer the question from the chunks, or return FALLBACK if Gemini fails."""
    global _client
    if _client is None:  # created on first use, so importing this file needs no API key
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    language = "Hebrew" if is_mostly_hebrew(question) else "English"
    passages = "\n\n".join(f"[{n}] {c.document} > {c.heading_path}\n{c.text}" for n, c in enumerate(chunks, 1))
    try:
        response = _client.models.generate_content(
            model=MODEL,
            # Naming the language outright: "the question's language" alone let Hebrew passages pull English answers into Hebrew
            contents=f"Passages:\n\n{passages}\n\nQuestion: {question}\n\nWrite the answer in {language}.",
            config=types.GenerateContentConfig(
                system_instruction=INSTRUCTIONS,
                temperature=0,
                response_mime_type="application/json",
                response_schema=LLMReply,  # constrains the reply to this JSON shape
                thinking_config=types.ThinkingConfig(thinking_level="low"),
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


def is_mostly_hebrew(text: str) -> bool:
    """True if more words contain Hebrew letters than English ones.

    Counting words, not checking for any Hebrew, keeps "What does מחירון mean?" English
    and "כמה עולה אוהל Ridgeline Aravah 2?" Hebrew.
    """
    words = text.split()
    hebrew = sum(any("\u05d0" <= ch <= "\u05ea" for ch in w) for w in words)
    english = sum(any(ch.isascii() and ch.isalpha() for ch in w) for w in words)
    return hebrew > english
