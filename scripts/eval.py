"""Check that search finds the expected document for each sample question.

Shows each question's rank with plain search and with the translated second search that /ask uses.
Translation calls Gemini, so this needs GEMINI_API_KEY and pauses between questions for the free tier.

Run from anywhere: python scripts/eval.py [questions file, default questions.json]
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so "app" imports when run as a script

from app.chunking import load_chunks
from app.llm import translate
from app.retriever import Retriever

K = 5  # the number of sources /ask returns

retriever = Retriever(load_chunks(ROOT / "documents"))
questions_file = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "questions.json"
questions = json.loads(questions_file.read_text(encoding="utf-8"))


def rank(results, document):
    return next((str(i) for i, (chunk, _) in enumerate(results, 1) if chunk.document == document), "miss")


print(f"{'id':<4}{'lang':<6}{'plain':<7}{'+translated':<13}{'expected document':<31}{'#1 result (any document)':<31}{'#1 score':<10}question")
plain_hits, hits, answerable, unanswerable_scores = 0, 0, 0, []
for q in questions:
    translated = translate(q["question"])
    plain = retriever.search(q["question"], k=K)
    both = retriever.search_any([q["question"], translated] if translated else [q["question"]], k=K)
    top_document, top_score = both[0][0].document, both[0][1]
    if q["answerable"]:
        answerable += 1
        expected = q["source_document"]
        plain_rank, both_rank = rank(plain, expected), rank(both, expected)
        plain_hits += plain_rank != "miss"
        hits += both_rank != "miss"
    else:
        plain_rank = both_rank = "-"
        expected = "(unanswerable)"
        unanswerable_scores.append(f"{q['id']} {top_score:.3f}")
    question = q["question"] if len(q["question"]) <= 50 else q["question"][:49] + "…"
    print(f"{q['id']:<4}{q['language']:<6}{plain_rank:<7}{both_rank:<13}{expected:<31}{top_document:<31}{top_score:<10.3f}{question}", flush=True)
    time.sleep(4)  # about 15 Gemini calls a minute at most, under the free tier's limit

print(f"\nFound in top {K}: {plain_hits}/{answerable} with plain search, {hits}/{answerable} with the translated search")
if unanswerable_scores:
    print(f"Top score for unanswerable questions: {', '.join(unanswerable_scores)}")
