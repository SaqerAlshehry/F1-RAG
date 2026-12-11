from rag_project.config import CHAT_MODEL, TOP_K, client
from rag_project.retrieve import search
from rag_project.rewrite import rewrite

_BASE_RULES = """You answer questions about the FIA 2026 Formula 1 regulations.
Use ONLY the numbered passages you are given. Do not use outside knowledge.
After each fact, cite the passage number in brackets, like [1] or [2].
If the passages do not contain the answer, say exactly: "I couldn't find this in the regulations."
"""

# Generator prompt versions. GENERATOR_PROMPT_VERSION selects the one in use
# and is logged with every evaluation run.
PROMPTS = {
    "gen-v1": _BASE_RULES + "Keep the answer short and clear.",
    "gen-v2": _BASE_RULES
    + "Answer every part of the question, and include any conditions, exceptions or limits "
    "stated in the passages. Keep the answer concise and clear.",
}
GENERATOR_PROMPT_VERSION = "gen-v2"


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
        instructions=PROMPTS[GENERATOR_PROMPT_VERSION],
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
