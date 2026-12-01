import json

import numpy as np

from rag_project.config import BATCH_SIZE, CHUNKS_FILE, EMBED_MODEL, EMBEDDINGS_FILE, client


def build_embeddings():
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)

    texts = [c["text"] for c in chunks]
    print(len(texts), "chunks to embed")

    vectors = []
    total_tokens = 0

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start: start + BATCH_SIZE]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend([item.embedding for item in response.data])
        total_tokens += response.usage.total_tokens
        print(f"embedded {len(vectors)} / {len(texts)}")

    matrix = np.array(vectors)
    np.save(EMBEDDINGS_FILE, matrix)

    print("Saved", EMBEDDINGS_FILE.name, "with shape", matrix.shape)
    print("Tokens used:", total_tokens)
    return matrix
