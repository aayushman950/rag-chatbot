from fastapi import FastAPI

from app.schemas import AskRequest, AskResponse

app = FastAPI(title="Tavor Trail Gear Help Assistant")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a shopper's question from the store documents."""
    # Stub until retrieval and the LLM are wired in.
    return AskResponse(answer="Not implemented yet.", answerable=False, sources=[])
