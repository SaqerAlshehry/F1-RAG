# Builds the search index: PDFs -> data/chunks.json -> data/embeddings.npy
# Run once (and again whenever the PDFs or chunking settings change):
#     uv run scripts/build_index.py

from rag_project.index import build_embeddings
from rag_project.ingest import build_chunks

build_chunks()
build_embeddings()
