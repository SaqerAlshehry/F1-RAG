"""AI judge: scores an answer for correctness (against the reference) and support (against the passages).

Uses a model from a different family than the generator to avoid self-preference bias.
"""

from typing import Literal

from anthropic import Anthropic
from pydantic import BaseModel

import rag_project.config  # noqa: F401  (loads .env)
from rag_project.generate import build_context

JUDGE_MODEL = "claude-haiku-5-5"
JUDGE_PROMPT_VERSION = "judge-v1"
# Current Claude models do not accept sampling parameters (temperature, top_p, top_k),
# so consistency comes from the rubric, core facts and examples, and is checked by re-running.
JUDGE_SAMPLING = "API default (sampling parameters not supported)"
JUDGE_MAX_TOKENS = 2000

judge_client = Anthropic()

JUDGE_INSTRUCTIONS = """You grade answers produced by a question-answering system over the FIA 2026 Formula 1 regulations.

You receive:
- QUESTION: what the user asked.
- REFERENCE ANSWER: the verified answer, written by a human.
- CORE FACTS: the facts an answer must contain to count as correct.
- PASSAGES: the numbered text the system retrieved and was allowed to use.
- SYSTEM ANSWER: the answer to grade.

Give two scores, each 0 or 1.

correct
- 1 if the system answer states every core fact. Wording may differ; numbers and units must match.
- Extra detail does not lower the score, unless it contradicts the reference answer.
- 0 if any core fact is missing or contradicted.

supported
- Split the system answer into individual claims.
- 1 only if every claim is stated in, or directly follows from, the passages.
- 0 if any claim is not in the passages, even if it is true in reality.
- Judge only against the passages. Do not use your own knowledge.
- Citation numbers like [1] are checked elsewhere; ignore them.

Examples
- Core fact "724 kg plus the Nominal Tyre Mass". Answer: "The minimum mass is 724 kg plus the Nominal Tyre Mass [1]." -> correct 1 (the 726 kg qualifying value is extra detail, not required).
- Core facts "Two hours normally" and "Maximum three hours in total if the race is suspended". Answer: "A race lasts at most two hours [2]." -> correct 0 (the three-hour limit is missing).
- Core fact "8 sets". Answer: "Each driver gets 8 sets of soft tyres at a standard weekend [1]." -> correct 1.
- The passages give the minimum mass but say nothing about who set it. Answer: "The minimum mass is 724 kg, set by the FIA World Council in 2024." -> supported 0 (the World Council claim is not in the passages).
- Every claim in the answer can be found in the passages. -> supported 1.

Write the reason first (1-3 sentences: name any missing core fact or unsupported claim), then the scores."""


class Verdict(BaseModel):
    reason: str
    correct: Literal[0, 1]
    supported: Literal[0, 1]


def judge_answer(q, results, answer_text):
    """Score one answer. Returns correct, supported, the judge's reason and its token use."""
    core_facts = "\n".join(f"- {fact}" for fact in q["core_facts"])
    content = (
        f"QUESTION:\n{q['question']}\n\n"
        f"REFERENCE ANSWER:\n{q['expected_answer']}\n\n"
        f"CORE FACTS:\n{core_facts}\n\n"
        f"PASSAGES:\n{build_context(results)}"
        f"SYSTEM ANSWER:\n{answer_text}"
    )
    response = judge_client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=JUDGE_MAX_TOKENS,
        system=JUDGE_INSTRUCTIONS,
        messages=[{"role": "user", "content": content}],
        output_format=Verdict,
    )
    # A verdict cut off at max_tokens can't be parsed: fail loudly instead of guessing a score.
    if response.stop_reason == "max_tokens" or response.parsed_output is None:
        raise RuntimeError(f"Judge returned no valid verdict for Q{q['id']} (stop_reason={response.stop_reason})")

    verdict = response.parsed_output
    return {
        "correct": verdict.correct,
        "supported": verdict.supported,
        "judge_reason": verdict.reason,
        "judge_tokens": response.usage.input_tokens + response.usage.output_tokens,
    }
