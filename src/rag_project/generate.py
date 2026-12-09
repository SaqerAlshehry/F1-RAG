from rag_project.config import CHAT_MODEL, TOP_K, client
from rag_project.retrieve import search
from rag_project.rewrite import rewrite

INSTRUCTIONS = """You answer questions about the FIA 2026 Formula 1 regulations.
Use ONLY the numbered passages you are given. Do not use outside knowledge.
After each fact, cite the passage number in brackets, like [1] or [2].
If the passages do not contain the answer, say exactly: "I couldn't find this in the regulations."
Keep the answer short and clear."""


def build_context(results):
    context = ""
    for n, (score, chunk) in enumerate(results, start=1):
        context += f"[{n}] ({chunk['source']}, p.{chunk['page']})\n{chunk['text']}\n\n"
    return context


def generate(question, results):
    """Call the chat model with the retrieved passages and return the full response."""
    context = build_context(results)
    return client.responses.create(
        model=CHAT_MODEL,
        instructions=INSTRUCTIONS,
        input=f"Passages:\n{context}\nQuestion: {question}",
    )


def answer(question, k=TOP_K):
    query = rewrite(question)
    results = search(query, k)
    response = generate(query, results)

    # Sources come from retrieval, never from the model.
    sources = []
    for n, (score, chunk) in enumerate(results, start=1):
        sources.append(f"[{n}] {chunk['source']} p.{chunk['page']} (score {score:.3f})")

    return response.output_text, sources
