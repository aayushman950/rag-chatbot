from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """Request body for asking the chatbot a question."""
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    """A source passage retrieved from a document."""
    document: str
    passage: str


class AskResponse(BaseModel):
    """Response returned by the chatbot."""
    answer: str
    answerable: bool
    sources: list[Source]
