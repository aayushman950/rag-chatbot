"""Check that search finds the expected document for each sample question.

Run from anywhere: python scripts/eval.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so "app" imports when run as a script

from app.chunking import load_chunks
from app.retriever import Retriever

K = 5  # the number of sources /ask returns

retriever = Retriever(load_chunks(ROOT / "documents"))
questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))

print(f"{'id':<4}{'lang':<6}{'rank':<6}{'expected document':<31}{'#1 result (any document)':<31}{'#1 score':<10}question")
hits, answerable, unanswerable_scores = 0, 0, []
for q in questions:
    results = retriever.search(q["question"], k=K)
    top_document, top_score = results[0][0].document, results[0][1]
    if q["answerable"]:
        answerable += 1
        ranks = [i for i, (chunk, _) in enumerate(results, 1) if chunk.document == q["source_document"]]
        rank = str(ranks[0]) if ranks else "miss"
        hits += bool(ranks)
        expected = q["source_document"]
    else:
        rank, expected = "-", "(unanswerable)"
        unanswerable_scores.append(f"{q['id']} {top_score:.3f}")
    question = q["question"] if len(q["question"]) <= 50 else q["question"][:49] + "…"
    print(f"{q['id']:<4}{q['language']:<6}{rank:<6}{expected:<31}{top_document:<31}{top_score:<10.3f}{question}")

print(f"\nFound in top {K}: {hits}/{answerable} answerable questions")
if unanswerable_scores:
    print(f"Top score for unanswerable questions: {', '.join(unanswerable_scores)}")
