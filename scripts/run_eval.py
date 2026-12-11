"""Evaluate the RAG pipeline on data/test_questions.json.

Usage:
    uv run scripts/run_eval.py

Writes one JSON file per run to results/ with the run settings,
a row per question, and the totals.
"""

import json
import re
import subprocess
import time
from datetime import datetime

from rag_project.config import CHAT_MODEL, CHUNK_OVERLAP, CHUNK_SIZE, DATA, EMBED_MODEL, ROOT, TOP_K
from rag_project.generate import GENERATOR_PROMPT_VERSION, generate
from rag_project.judge import JUDGE_MODEL, JUDGE_PROMPT_VERSION, JUDGE_SAMPLING, judge_answer
from rag_project.retrieve import search
from rag_project.rewrite import REWRITER_VERSION, rewrite

RUN_LABEL = "v1.2-gen-v2"
TEST_SET_VERSION = "v2.1 (10 questions + core_facts, 2026-12-08)"
QUESTIONS_FILE = DATA / "test_questions.json"
RESULTS_DIR = ROOT / "results"
REFUSAL = "I couldn't find this in the regulations."


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        return json.load(f)


def is_hit(results, q):
    """Return True if a retrieved chunk is from the expected source and page.

    Returns None for questions with no expected source (the model must refuse).
    """
    if q["source"] is None:
        return None
    for score, chunk in results:
        # Chunk pages are stored as strings, test pages as ints.
        if chunk["source"] == q["source"] and int(chunk["page"]) in q["pages"]:
            return True
    return False


def check_citations(text, k):
    """Return True if every [n] citation refers to one of the k passages."""
    numbers = re.findall(r"\[(\d+)\]", text)
    return all(1 <= int(n) <= k for n in numbers)


def is_refusal(text):
    return text.strip() == REFUSAL


def judge(q, results, text, refused, must_refuse):
    """Score content with the AI judge, skipping cases code already decides."""
    if must_refuse:
        return {"correct": None, "supported": None, "judge_reason": "Must refuse: checked by code.", "judge_tokens": 0}
    if refused:
        return {"correct": 0, "supported": None, "judge_reason": "Refused an answerable question.", "judge_tokens": 0}
    return judge_answer(q, results, text)


def score_question(q):
    start = time.perf_counter()
    query = rewrite(q["question"])
    results = search(query, TOP_K)
    response = generate(query, results)
    seconds = time.perf_counter() - start

    text = response.output_text
    refused = is_refusal(text)
    must_refuse = q["source"] is None

    # Judged after the timer stops: latency measures the system, not the eval.
    verdict = judge(q, results, text, refused, must_refuse)

    return {
        "id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "rewritten_query": query,
        "hit": is_hit(results, q),
        "retrieved": [f"{c['source']} p.{c['page']} ({s:.3f})" for s, c in results],
        "citations_ok": check_citations(text, TOP_K),
        "refused": refused,
        "refusal_ok": refused == must_refuse,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "seconds": round(seconds, 2),
        "correct": verdict["correct"],
        "supported": verdict["supported"],
        "judge_reason": verdict["judge_reason"],
        "judge_tokens": verdict["judge_tokens"],
        "answer": text,
    }


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT)
        return out.stdout.strip() or "unknown"
    except FileNotFoundError:
        return "unknown"


def p90(values):
    """Nearest-rank 90th percentile."""
    ordered = sorted(values)
    return ordered[round(0.9 * (len(ordered) - 1))]


def fraction(rows, key):
    """'passed/scored' for a column, ignoring rows where it doesn't apply (None)."""
    values = [r[key] for r in rows if r[key] is not None]
    return f"{sum(values)}/{len(values)}"


def summarize(rows):
    return {
        "hit_at_3": fraction(rows, "hit"),
        "correct": fraction(rows, "correct"),
        "supported": fraction(rows, "supported"),
        "citations_ok": f"{sum(r['citations_ok'] for r in rows)}/{len(rows)}",
        "refusal_ok": f"{sum(r['refusal_ok'] for r in rows)}/{len(rows)}",
        "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / len(rows)),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / len(rows)),
        "p90_seconds": p90([r["seconds"] for r in rows]),
    }


def settings():
    return {
        "label": RUN_LABEL,
        "date": datetime.now().isoformat(timespec="seconds"),
        "commit": git_commit(),
        "test_set": TEST_SET_VERSION,
        "chat_model": CHAT_MODEL,
        "embed_model": EMBED_MODEL,
        "top_k": TOP_K,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "rewriter": REWRITER_VERSION,
        "generator_prompt": GENERATOR_PROMPT_VERSION,
        "judge_model": JUDGE_MODEL,
        "judge_prompt": JUDGE_PROMPT_VERSION,
        "judge_sampling": JUDGE_SAMPLING,
    }


def print_table(rows, totals):
    def mark(value):
        return "-" if value is None else ("✅" if value else "❌")

    print(f"\n{'Q':>3} {'hit':>5} {'correct':>8} {'supp':>5} {'cite':>5} {'refuse':>7} {'tokens':>7} {'sec':>5}")
    for r in rows:
        tokens = r["input_tokens"] + r["output_tokens"]
        print(f"{r['id']:>3} {mark(r['hit']):>5} {mark(r['correct']):>8} {mark(r['supported']):>5} "
              f"{mark(r['citations_ok']):>5} {mark(r['refusal_ok']):>7} {tokens:>7} {r['seconds']:>5}")
    print("\nTotals:", totals)


def run_eval():
    rows = []
    for q in load_questions():
        print(f"Q{q['id']}: {q['question']}")
        rows.append(score_question(q))

    totals = summarize(rows)
    run = {"settings": settings(), "totals": totals, "rows": rows}

    RESULTS_DIR.mkdir(exist_ok=True)
    out_file = RESULTS_DIR / f"eval_{RUN_LABEL}_{datetime.now():%Y-%m-%d_%H%M}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2, ensure_ascii=False)

    print_table(rows, totals)
    print("Saved:", out_file.relative_to(ROOT))


if __name__ == "__main__":
    run_eval()
