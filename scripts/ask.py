# Ask questions about the regulations. Press Enter on an empty line to quit.
#     uv run scripts/ask.py

from rag_project.generate import answer

while True:
    question = input("\nQuestion: ").strip()
    if not question:
        break

    text, sources = answer(question)
    print("\n" + text)
    print("\nSources:")
    for s in sources:
        print("  ", s)
