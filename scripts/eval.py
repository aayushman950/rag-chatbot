"""Ask each question through the real /ask endpoint and check the reply.

A question passes when answerable matches the expected value and, if it is answerable,
the expected document is among the sources. The answer text is printed to check by eye.
Calls Gemini, so this needs GEMINI_API_KEY and pauses between questions for the free tier.

Run from anywhere: python scripts/eval.py [questions file, default questions.json]
"""
import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so "app" imports when run as a script

from app.main import app

PAUSE = 8  # seconds between questions: two Gemini calls each, so at most 15 calls a minute, the free tier's limit

questions_file = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "questions.json"
questions = json.loads(questions_file.read_text(encoding="utf-8"))


def ask(client, question):
    """POST /ask, retrying once if Gemini is busy (503); returns the response and the seconds it took.

    The time includes any retry and its wait: it is what the shopper would have waited.
    """
    start = time.perf_counter()
    for attempt in range(2):
        response = client.post("/ask", json={"question": question})
        if response.status_code != 503 or attempt == 1:
            return response, time.perf_counter() - start
        time.sleep(20)


passed, errors, times = 0, 0, []
with TestClient(app) as client:  # "with" runs startup: loads the model and checks the key
    print(f"{'id':<5}{'result':<8}{'answerable':<12}{'source':<8}{'seconds':<9}answer")
    for q in questions:
        response, seconds = ask(client, q["question"])
        if response.status_code != 200:
            print(f"{q['id']:<5}{'ERROR':<8}{'-':<12}{'-':<8}{seconds:<9.1f}HTTP {response.status_code}: {response.json()}", flush=True)
            errors += 1
            time.sleep(PAUSE)
            continue
        body = response.json()
        times.append(seconds)
        documents = [s["document"] for s in body["sources"]]
        if q["answerable"]:
            # Position of the expected document among the sources, or "miss"
            source = str(documents.index(q["source_document"]) + 1) if q["source_document"] in documents else "miss"
        else:
            source = "-" if not documents else "extra"  # unanswerable replies should cite nothing
        ok = body["answerable"] == q["answerable"] and source not in ("miss", "extra")
        passed += ok
        print(f"{q['id']:<5}{'PASS' if ok else 'FAIL':<8}{str(body['answerable']):<12}{source:<8}{seconds:<9.1f}{body['answer']}", flush=True)
        time.sleep(PAUSE)

print(f"\nPassed {passed}/{len(questions)}" + (f", {errors} Gemini error(s)" if errors else "") + " (check the answer text by eye)")
if times:
    print(f"Seconds per question: average {sum(times) / len(times):.1f}, slowest {max(times):.1f}")
