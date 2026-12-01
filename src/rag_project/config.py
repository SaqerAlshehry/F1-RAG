from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

# This file is src/rag_project/config.py, so the project root is 3 levels up.
ROOT = Path(__file__).parent.parent.parent
DATA = ROOT / "data"

CHUNKS_FILE = DATA / "chunks.json"
EMBEDDINGS_FILE = DATA / "embeddings.npy"

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-5.4-mini-2026-03-17"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 100
TOP_K = 3
