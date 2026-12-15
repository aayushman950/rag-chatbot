import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.chunking import load_chunks
from app.llm import FALLBACK, NOT_FOUND, UNAVAILABLE, generate, is_hebrew, translate
from app.retriever import Retriever
from app.schemas import AskRequest, AskResponse, Source

DOCUMENTS = Path(__file__).resolve().parent.parent / "documents"
K = 5  # chunks searched and sent to Gemini; also the most sources a reply can have

retriever: Retriever | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Check the key and load the model once at startup, not on every question."""
    global retriever
    if not os.environ.get("GEMINI_API_KEY"):  # app.llm has already read .env
        raise RuntimeError("GEMINI_API_KEY is not set: copy .env.example to .env and add your key")
    retriever = Retriever(load_chunks(DOCUMENTS))
    yield


app = FastAPI(title="Tavor Trail Gear Help Assistant", lifespan=lifespan)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a shopper's question from the store documents.

    A plain def, not async: search and the Gemini calls block, so FastAPI runs this in a thread pool.
    """
    # Search with the question and its translation: e5 alone ranks passages in the other language too low
    questions = [request.question]
    translated = translate(request.question)
    if translated:  # if translation fails, the original search still works
        questions.append(translated)
    # No similarity floor: q6 (unanswerable) scores 0.89 but q5 (answerable) only 0.82, so Gemini judges instead
    chunks = [chunk for chunk, _ in retriever.search_any(questions, k=K)]
    reply = generate(request.question, chunks)  # read only: may be the shared fallback
    language = "Hebrew" if is_hebrew(request.question) else "English"
    if reply is FALLBACK:
        # Gemini failed (rate limit, overload, bad reply): say so, rather than claim the documents don't know
        raise HTTPException(status_code=503, detail=UNAVAILABLE[language])

    answer = reply.answer
    if not reply.answerable:
        answer = NOT_FOUND[language]
        used = []
    elif reply.cited:
        used = [chunks[n - 1] for n in reply.cited]  # the passages Gemini used, most useful first
    else:
        used = chunks  # answered but cited nothing valid: show what search found rather than no sources

    return AskResponse(
        answer=answer,
        answerable=reply.answerable,
        sources=[Source(document=c.document, passage=c.text) for c in used],
    )
