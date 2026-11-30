

import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"

with open(DATA / "chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

matrix = np.load(DATA / "embeddings.npy")


def search(question, k = 3):
    response = client.embeddings.create(model = EMBED_MODEL, input = question)
    q = np.array(response.data[0].embedding)
    scores = matrix @ q

    top = np.argsort(scores)[::-1][:k]

    return [(scores[i], chunks[i]) for i in top]

question = "How can drivers adjust the front and rear wings during a race?"
print("Q:", question)
for score, chunk in search(question):
    print(f"\n[{score:.3f}] {chunk['source']}  p.{chunk['page']}")
    print(chunk["text"][:300])