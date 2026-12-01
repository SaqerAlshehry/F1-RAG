import json

import numpy as np

from rag_project.config import CHUNKS_FILE, EMBED_MODEL, EMBEDDINGS_FILE, TOP_K, client

# Loaded once, when this file is first imported.
with open(CHUNKS_FILE, encoding="utf-8") as f:
    chunks = json.load(f)

matrix = np.load(EMBEDDINGS_FILE)


def search(question, k=TOP_K):
    response = client.embeddings.create(model=EMBED_MODEL, input=question)
    q = np.array(response.data[0].embedding)
    scores = matrix @ q
    top = np.argsort(scores)[::-1][:k]
    return [(scores[i], chunks[i]) for i in top]
