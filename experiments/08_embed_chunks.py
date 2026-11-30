import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"


with open(DATA / "chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [c["text"] for c in chunks]
print(len(texts), "chunks to embed")

vectors = []
total_tokens = 0

for start in range(0, len(texts), BATCH_SIZE):
    batch = texts[start: start + BATCH_SIZE]
    response = client.embeddings.create(model = EMBED_MODEL, input = batch)
    vectors.extend([item.embedding for item in response.data])
    total_tokens += response.usage.total_tokens
    print(f"embedded {len(vectors)} / {len(texts)}")

matrix = np.array(vectors)
print("Shape: ", matrix.shape)

lengths = np.linalg.norm(matrix, axis = 1)
print("lengths: min", lengths.min(), "max", lengths.max())

np.save(DATA / "embeddings.npy", matrix)
print("Saved data/embeddings.npy")
print("tokens used: ", total_tokens)