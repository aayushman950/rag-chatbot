# Ask the Documents

A FastAPI service that answers shopper questions in English or Hebrew from the Tavor Trail Gear help-centre documents, and shows where each answer came from.

## Setup and run

Needs Python 3.12+ and a free Gemini API key from https://aistudio.google.com/apikey. Runs on CPU; no GPU needed.

```bash
git clone https://github.com/aayushman950/rag-chatbot.git && cd rag-chatbot
python3 -m venv .venv && source .venv/bin/activate      # Windows: python -m venv .venv, then .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # then put your key after GEMINI_API_KEY=
uvicorn app.main:app
```

The first start downloads the embedding model (about 1.1 GB) and embeds the documents, so it takes a minute or two; later starts take about 10 seconds. Wait for `Application startup complete`, then ask:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How much does standard delivery cost?"}'
```

You can also try questions in the browser at http://localhost:8000/docs.

Tests (no API key or model download needed): `pytest`.

Eval (uses your API key; pauses between questions for the free tier): `python scripts/eval.py` asks the six sample questions through `/ask` and prints, for each, whether `answerable` and the source document match, the time taken and the answer. `python scripts/eval.py questions_extra.json` runs eleven extra questions I wrote: cross-language ones, plus one answerable with a "no" and two that are close to the documents but unanswerable.

## Design

## Results

## Decision log

## Limitations

- Hebrew written in Latin letters ("kama ole mishloach?") is found by search but answered in English.

## Time spent