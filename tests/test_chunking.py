from pathlib import Path

from app.chunking import chunk_document

DOCS = Path(__file__).parent.parent / "documents"
ENGLISH = DOCS / "en_02_shipping_policy.md"
HEBREW = DOCS / "he_03_repair_lab.md"


def test_english_doc_splits_at_headings():
    chunks = chunk_document(ENGLISH)

    assert len(chunks) == 10
    standard = chunks[1]
    assert standard.document == "en_02_shipping_policy.md"
    assert standard.heading_path == "Shipping Policy > Delivery inside Israel > Standard delivery"
    assert standard.text == (
        "- Arrives within 3 to 5 business days.\n"
        "- Costs 25 NIS.\n"
        "- Free for orders above 349 NIS."
    )
    assert standard.embedding_text.startswith("Shipping Policy > Delivery inside Israel > Standard delivery\n")
    # the last section has no heading after it, so it is only saved by the final close
    assert chunks[-1].heading_path == "Shipping Policy > Store pickup"


def test_hebrew_doc_keeps_intro_and_table_whole():
    chunks = chunk_document(HEBREW)
    source = HEBREW.read_text(encoding="utf-8")

    assert len(chunks) == 9
    # text before the first ## becomes its own chunk under the title
    assert chunks[0].heading_path == "מעבדת התיקונים"
    assert chunks[0].text.startswith("מעבדת התיקונים של תבור נמצאת בסניף חיפה.")
    # every row of the price table lands in the same chunk
    table_rows = [line for line in source.splitlines() if line.startswith("|")]
    price_list = next(c for c in chunks if c.heading_path == "מעבדת התיקונים > מחירון")
    assert all(row in price_list.text.splitlines() for row in table_rows)


def test_text_comes_through_unchanged():
    for path in (ENGLISH, HEBREW):
        source = path.read_text(encoding="utf-8")
        for chunk in chunk_document(path):
            assert chunk.text in source


def test_disclaimer_is_removed():
    for path in (ENGLISH, HEBREW):
        for chunk in chunk_document(path):
            assert "fictional" not in chunk.text
            assert "בדיונית" not in chunk.text
