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

- **Chunks:** one per `##` or `###` section (100 in total, none over about 500 characters), so tables and lists are never cut. The section's heading path ("Shipping Policy > Standard delivery") is embedded with the text, so a bare line like "Costs 25 NIS" still matches a question about delivery.
- **Embeddings:** `intfloat/multilingual-e5-base`, run locally on CPU. It is free, handles Hebrew and English in one vector space, and is small enough for a laptop.
- **Vector store:** none. With 100 chunks, a NumPy matrix and one dot product give exact search instantly. The vectors are cached to `.cache/`, so later starts skip embedding.
- **Cross-language search:** e5 ranks passages in the other language too low (an English question about a Hebrew-only price). So Gemini first translates the question, both versions are searched, and each passage keeps its better score. On my 8 cross-language questions, the expected document reached the top 5 in 3 of 8 without this and 8 of 8 with it. The cost is a second Gemini call, usually 1.5–4 seconds.
- **LLM:** `gemini-3.5-flash-lite` on the free tier, temperature 0, with a JSON schema: `answerable`, `answer` and the numbers of the passages it `cited`. Only cited passages become `sources`, best first, at most 5.
- **Not answerable:** Gemini decides, and the reply is a fixed message in the question's language. There is no similarity cut-off: the unanswerable q6 scores 0.89, higher than the answerable q5 at 0.82, so no threshold separates them.
- **Failures:** each Gemini call gets 2 tries of at most 10 seconds. If translation fails, search uses the original question only; if the answer call fails, `/ask` returns 503 with a "try again" message.

## Results

From `python scripts/eval.py` on 15 December:

| | Question | Answer | Source | Correct |
|---|---|---|---|---|
| q1 | Standard delivery cost, and free from? | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | en_02_shipping_policy.md | Yes |
| q2 | Summit Club member: days to return? | As a member of the Summit Club, you have a return window of 30 days. | en_03_returns_and_refunds.md | Yes |
| q3 | Be'er Sheva hours on Tuesday (Hebrew) | סניף באר שבע פתוח בימים ראשון עד חמישי בין השעות 9:30 עד 19:00. ("Sunday to Thursday, 9:30 to 19:00") | he_01_branches_and_pickup.md | Yes |
| q4 | Two-person tent rental per day, minimum period (Hebrew) | השכרת אוהל זוגי עולה 60 ₪ ליום, ותקופת ההשכרה המינימלית היא 2 ימים. ("60 NIS a day, minimum 2 days") | he_04_gear_rental.md | Yes |
| q5 | Zipper replacement cost (English, Hebrew source) | It costs 90 NIS to replace a zipper. | he_03_repair_lab.md | Yes |
| q6 | Purchase price of the Aravah 2 tent | Sorry, I don't have that information in our store documents. (`answerable: false`, no sources) | none | Yes |

The expected document was the first source every time. Most questions took 2–8 seconds; a few took up to 30 when Gemini was busy and a call had to be retried.

## Decision log

**No need to use a vector database.** The 12 documents make 100 chunks, so all the embeddings fit in a 100 × 768 NumPy matrix of about 300 KB.

**Structured JSON output with a schema.** A Pydantic schema enforces exactly three fields: answerable, answer, and cited. This ensures consistent JSON output without manually parsing text.

**Retries and error handling.** When Gemini fails, `/ask` returns 503 with "please try again" instead of `answerable: false`. Each Gemini call gets 2 tries of at most 10 seconds.

**What didn't work: asking for "the question's language" in the prompt.** My first prompt told Gemini to answer in the language of the question. On q5, an English question whose answer is in a Hebrew passage, it answered in Hebrew on one of two runs, even at temperature 0.

## Limitations

- When Gemini is overloaded, answers slow down, and a failed translation means cross-language questions can be answered "I don't have that information". Translating the documents once, instead of every question, would remove both the extra call and this failure.
- Search is by meaning only. Adding keyword search (hybrid search) would help with exact codes and rare names.
- The chunker expects markdown with `#` headings, like these documents.

## Time spent

About 8 hours in total
