import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-5.4-mini-2026-03-17"

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"

with open(DATA / "chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

matrix = np.load(DATA / "embeddings.npy")


def search(question, k=3):
    response = client.embeddings.create(model=EMBED_MODEL, input=question)
    q = np.array(response.data[0].embedding)
    scores = matrix @ q
    top = np.argsort(scores)[::-1][:k]
    return [(scores[i], chunks[i]) for i in top]

INSTRUCTIONS = """You answer questions about the FIA 2026 Formula 1 regulations.
Use ONLY the numbered passages you are given. Do not use outside knowledge.
After each fact, cite the passage number in brackets, like [1] or [2].
If the passages do not contain the answer, say exactly: "I couldn't find this in the regulations."
Keep the answer short and clear."""


def build_context(results):
    context = ""

    for n, (score, chunk) in enumerate(results, start = 1):
        context += f"[{n}] ({chunk['source']}, p.{chunk['page']})\n{chunk['text']}\n\n"
    return context

def answer(question, k = 3):
    results = search(question, k)
    context = build_context(results)

    response = client.responses.create(
        model = CHAT_MODEL,
        instructions= INSTRUCTIONS,
        input= f"Passages:\n{context}\nQuestion: {question}"
    )

    sources = []
    for n, (score, chunk) in enumerate(results, start=1):
        sources.append(f"[{n}] {chunk['source']} p.{chunk['page']} (score {score:.3f})")
    return response.output_text, sources

questions = [
    "What is Driver Adjustable Bodywork?",
    "What is DRS?",
]

for question in questions:
    text, sources = answer(question)
    print("Q:", question)
    print(text)
    print("Sources:")
    for s in sources:
        print("  ", s)
    print("-" * 60)