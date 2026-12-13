from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    """One section of a document, split at its ## or ### heading."""
    document: str      # file name, e.g. "en_02_shipping_policy.md"
    heading_path: str  # e.g. "Shipping Policy > Delivery inside Israel > Standard delivery"
    text: str          # the section's text as written, returned as the passage

    @property
    def embedding_text(self) -> str:
        """Text to embed: the heading path gives bare lines like "Costs 25 NIS" their context."""
        return f"{self.heading_path}\n{self.text}"


def chunk_document(path: Path) -> list[Chunk]:
    """Split one markdown document into one chunk per section.

    Tables and lists are never cut, because a split only happens at a heading.
    """
    chunks: list[Chunk] = []
    title = h2 = h3 = ""
    lines: list[str] = []

    def close_section() -> None:
        text = "\n".join(lines).strip()
        if text:  # a heading with only subheadings under it has no text of its own
            heading_path = " > ".join(h for h in (title, h2, h3) if h)
            chunks.append(Chunk(path.name, heading_path, text))
        lines.clear()

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            close_section()
            h2, h3 = line[3:].strip(), ""
        elif line.startswith("### "):
            close_section()
            h3 = line[4:].strip()
        elif not h2 and not h3 and line.startswith("*") and line.endswith("*") and not line.startswith("**"):
            continue  # the italic "this is a fictional company" line under the title
        else:
            lines.append(line)
    close_section()
    return chunks


def load_chunks(folder: Path) -> list[Chunk]:
    """Chunk every markdown document in the folder, in file-name order."""
    return [chunk for path in sorted(folder.glob("*.md")) for chunk in chunk_document(path)]
