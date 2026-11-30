

from pathlib import Path
from pypdf import PdfReader

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"

pages = []

for pdf in DATA.glob("*.pdf"):
    reader = PdfReader(pdf)
    for i, page in enumerate(reader.pages):
        pages.append({
            "source": pdf.name,
            "page" : i + 1,
            "text" : page.extract_text()
        })

print(len(pages), "pages loaded")
print(pages[10]["source"], "page", pages[10]["page"])
print(pages[10]["text"][:500])