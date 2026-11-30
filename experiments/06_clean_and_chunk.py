

import json
from pathlib import Path
from pypdf import PdfReader


ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"


def clean(text):
    lines = text.split("\n")

    for i,line in enumerate(lines[:15]): # to remove the header
        if "Issue " in line:
            lines = lines[i + 1:]
            break

    lines = [line.strip() for line in lines]
    lines = [line for line in lines if line not in ("","0","B","C")]

    return "\n".join(lines)

def chunk_text(text, size = 1000, overlap = 200):
    if len(text) <= size :
        return [text]
    step = size - overlap
    return [text [i: i + size] for i in range(0, len(text) - overlap, step)]


chunks = []

for pdf in sorted(DATA.glob("*.pdf")):
    reader = PdfReader(pdf)
    for i,page in enumerate(reader.pages) :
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

with open(DATA / "chunks.json", "w", encoding = "utf-8") as f:
    json.dump(chunks,f, indent=2, ensure_ascii= False)

print(len(chunks), "chunks saved!")
print(chunks[300])