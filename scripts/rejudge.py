"""Re-score saved answers with the current judge to check its consistency.

Usage:
    uv run scripts/rejudge.py                      # latest eval_*.json in results/
    uv run scripts/rejudge.py results/<file>.json

The generator is not called: the same answers are judged again, so any
change in a verdict comes from the judge (or from a changed rubric).
Writes results/rejudge_<original name>_<time>.json.
"""

import json
import sys
from datetime import datetime

from rag_project.config import ROOT, TOP_K
from rag_project.judge import JUDGE_MODEL, JUDGE_PROMPT_VERSION
from rag_project.retrieve import search
from run_eval import RESULTS_DIR, TEST_SET_VERSION, judge, load_questions


def latest_eval_file():
    files = sorted(RESULTS_DIR.glob("eval_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit("No eval_*.json files in results/.")
    return files[-1]


def retrieved_pages(results):
    return [f"{c['source']} p.{c['page']}" for s, c in results]


def saved_pages(row):
    # Saved labels look like "file.pdf p.63 (0.678)"; scores vary slightly between
    # embedding calls, so only the document and page are compared.
    return [label.rsplit(" (", 1)[0] for label in row["retrieved"]]


def rejudge(path):
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    questions = {q["id"]: q for q in load_questions()}

    print(f"Re-judging {path.name}")
    print(f"Original: test set {run['settings']['test_set']}, judge {run['settings'].get('judge_prompt', 'none')}")
    print(f"Now:      test set {TEST_SET_VERSION}, judge {JUDGE_PROMPT_VERSION}\n")

    rows = []
    for old in run["rows"]:
        q = questions[old["id"]]
        # Retrieval is deterministic, so this rebuilds the passages the generator saw.
        # Search with the query the run used (rewritten in v1.1+, original before).
        results = search(old.get("rewritten_query", q["question"]), TOP_K)
        same_passages = retrieved_pages(results) == saved_pages(old)
        verdict = judge(q, results, old["answer"], old["refused"], q["source"] is None)
        flipped = (verdict["correct"], verdict["supported"]) != (old.get("correct"), old.get("supported"))
        rows.append({
            "id": old["id"],
            "old_correct": old.get("correct"),
            "new_correct": verdict["correct"],
            "old_supported": old.get("supported"),
            "new_supported": verdict["supported"],
            "flipped": flipped,
            "same_passages": same_passages,
            "old_reason": old.get("judge_reason"),
            "new_reason": verdict["judge_reason"],
        })
    return run, rows


def print_table(rows):
    def mark(value):
        return "-" if value is None else ("✅" if value else "❌")

    print(f"{'Q':>3} {'correct':>12} {'supported':>12} {'flipped':>8}")
    for r in rows:
        correct = f"{mark(r['old_correct'])}→{mark(r['new_correct'])}"
        supported = f"{mark(r['old_supported'])}→{mark(r['new_supported'])}"
        note = "" if r["same_passages"] else "  (passages differ from the original run)"
        print(f"{r['id']:>3} {correct:>12} {supported:>12} {'⚠️' if r['flipped'] else '':>8}{note}")

    flips = [r for r in rows if r["flipped"]]
    print(f"\nSame verdict on {len(rows) - len(flips)}/{len(rows)} questions.")
    for r in flips:
        print(f"\nQ{r['id']} before: {r['old_reason']}\nQ{r['id']} now:    {r['new_reason']}")


def main():
    path = ROOT / sys.argv[1] if len(sys.argv) > 1 else latest_eval_file()
    run, rows = rejudge(path)
    print_table(rows)

    out = {
        "settings": {
            "source_file": path.name,
            "date": datetime.now().isoformat(timespec="seconds"),
            "test_set": TEST_SET_VERSION,
            "judge_model": JUDGE_MODEL,
            "judge_prompt": JUDGE_PROMPT_VERSION,
        },
        "same_verdict": f"{sum(not r['flipped'] for r in rows)}/{len(rows)}",
        "rows": rows,
    }
    out_file = RESULTS_DIR / f"rejudge_{path.stem}_{datetime.now():%Y-%m-%d_%H%M}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved:", out_file.relative_to(ROOT))


if __name__ == "__main__":
    main()
