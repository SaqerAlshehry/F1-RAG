import json

from pypdf import PdfReader

from rag_project.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_FILE, DATA


def clean(text):
    lines = text.split("\n")

    for i, line in enumerate(lines[:15]):  # remove the page header
        if "Issue " in line:
            lines = lines[i + 1:]
            break

    lines = [line.strip() for line in lines]
    lines = [line for line in lines if line not in ("", "0", "B", "C")]

    return "\n".join(lines)


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if len(text) <= size:
        return [text]
    step = size - overlap
    return [text[i: i + size] for i in range(0, len(text) - overlap, step)]


def build_chunks():
    chunks = []

    for pdf in sorted(DATA.glob("*.pdf")):
        reader = PdfReader(pdf)
        for i, page in enumerate(reader.pages):
            text = clean(page.extract_text())
            for piece in chunk_text(text):
                if not piece.strip():
                    continue
                chunks.append({
                    "id": len(chunks),
                    "source": pdf.name,
                    "page": i + 1,
                    "text": piece,
                })

    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(len(chunks), "chunks saved to", CHUNKS_FILE.name)
    return chunks
