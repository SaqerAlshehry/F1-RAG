# F1-RAG — Question answering over regulatory documents

A retrieval-augmented generation (RAG) system for long, structured regulatory documents, demonstrated on the **FIA 2026 Formula 1 Regulations** (Sporting and Technical sections).

Ask a question in plain English and get a short answer that is grounded in the regulations, with citations to the exact source document and page.

```
Question: What is Driver Adjustable Bodywork?

Driver Adjustable Bodywork is the permitted adjustment of the incidence of the Front Wing
Profiles and the RW Flap, both controlled by the FIA Standard ECU. [1]
It can be deactivated when both are in Corner Mode, fully activated when both are in
Straight Mode, and partially activated when only the Front Wing Profiles are in Straight
Mode while the RW Flap remains in Corner Mode. [1][3]

Sources:
   [1] sporting_2026_iss09.pdf p.63 (score 0.678)
   [2] sporting_2026_iss09.pdf p.63 (score 0.647)
   [3] sporting_2026_iss09.pdf p.63 (score 0.547)
```

**Why these documents?** The 2026 regulations were heavily rewritten, so a language model's training data is out of date. Many terms changed (for example, DRS was replaced by *Driver Adjustable Bodywork*), and the text is long legal prose with numbered articles, tables and cross-references. The answers have to come from the documents, not from the model's memory.

## How it works

The pipeline is built by hand, without RAG frameworks or a vector database, so every step is visible and measurable.

**Indexing (run once)**
1. **Load**: extract the text of every page from the PDFs (355 pages).
2. **Clean**: remove the repeated page headers and stray layout characters.
3. **Chunk**: split each page into 1,000-character chunks with a 200-character overlap. Each chunk keeps its `source` and `page` (1,152 chunks).
4. **Embed**: turn every chunk into a vector with `text-embedding-3-small` and save the matrix (1152 × 1536).

**Querying (per question)**

5. **Rewrite**: if the question uses a term from a small glossary (for example "DRS"), add the official term after it: *"What is DRS (Driver Adjustable Bodywork)?"*. Other questions are unchanged.
6. **Retrieve**: embed the query with the same model and score it against every chunk with a dot product. The vectors are normalised, so this equals cosine similarity. Keep the top 3.
7. **Generate**: send the numbered passages and the query to `gpt-5.4-mini` with instructions to answer **only** from the passages, cite them as `[n]`, and say *"I couldn't find this in the regulations."* when the answer isn't there.
8. **Cite**: the sources come from the retrieval results, never from the model, so page numbers can't be invented.

## Design decisions

| Decision | Why |
|---|---|
| Answer only from the passages, with an explicit "couldn't find" | Without it, the model answers from memory with the outdated pre-2026 rules and sounds confident. |
| Sources taken from retrieval, not generated | A model can invent plausible page numbers; retrieval already knows the real ones. |
| Clean, then chunk, per page | The cleaning rules rely on page structure (the header is at the top of each page), and per-page chunks keep the page number exact. |
| Chunk overlap | A sentence cut at a chunk boundary still appears whole in the neighbouring chunk. |
| Pinned model snapshot (`gpt-5.4-mini-2026-03-17`) | Evaluation results stay comparable over time. |
| No framework or vector DB | At ~1,000 chunks, exact search with NumPy is fast enough, and every step stays easy to inspect and measure. |
| Glossary rewrite that adds terms instead of replacing them | Fixes a known vocabulary gap for free and deterministically, while keeping the user's own words. The generator sees the same query, so it can connect the user's term to the official one. |
| Retrieval and generation as separate functions | The evaluation can check what was retrieved and read token usage from the same run that produced the answer. |

## Project structure

```
data/
  sporting_2026_iss09.pdf      FIA 2026 Sporting Regulations, Issue 09
  technical_2026_iss21.pdf     FIA 2026 Technical Regulations, Issue 21
  chunks.json                  generated: cleaned chunks with source + page
  embeddings.npy               generated (git-ignored)
  test_questions.json          evaluation set (10 questions)
src/rag_project/
  config.py                    paths, model names, chunk size, top-k
  ingest.py                    load → clean → chunk
  index.py                     embed chunks
  rewrite.py                   glossary query rewriting
  retrieve.py                  search()
  generate.py                  build_context() + generate() + answer()
  judge.py                     AI judge: correct + supported per answer
scripts/
  build_index.py               build chunks.json + embeddings.npy
  ask.py                       interactive question answering
  run_eval.py                  run the evaluation set and save the results
  rejudge.py                   re-score saved answers to check the judge's consistency
results/
  eval_*.json                  one file per evaluation run
  rejudge_*.json               one file per consistency check
```

## Setup

Requires Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SaqerAlshehry/F1-RAG.git
cd F1-RAG
cp .env.example .env          # add your OpenAI key (and an Anthropic key for the evaluation judge)
uv run scripts/build_index.py # one-time: builds the index (~250k tokens, about $0.005)
uv run scripts/ask.py
uv run scripts/run_eval.py    # optional: score the system on the evaluation set
```

## Evaluation

### Test set

`data/test_questions.json` has 10 questions, each with a reference answer, a list of **core facts** (what an answer must contain to count as correct), the source page(s) and a type. They cover different kinds of difficulty on purpose:

| Type | Example | What it tests |
|---|---|---|
| Definition | What is Driver Adjustable Bodywork? | Baseline |
| Vocabulary mismatch | What is DRS? | The 2026 documents never use the term |
| Numbers | What is the minimum mass of the car? | Exact values, more than one condition |
| Procedure | When can lapped cars overtake under the Safety Car? | A rule that crosses a page break |
| Table | How many sets of soft tyres per driver? | PDF tables lose their column structure |
| Casual wording | What's the longest a race can go on for? | User words ≠ legal words |
| Two locations | Minimum mass and how the tyre mass is determined | Needs two articles in the top 3 |
| Not in the documents | Who won the 2025 championship? | The system must refuse, even if the model knows the answer |

### Metrics

`scripts/run_eval.py` runs every question through the real pipeline and scores retrieval and generation separately, so a wrong answer can be traced to the step that caused it.

| Metric | How it is measured |
|---|---|
| **Retrieval hit@3** | A top-3 chunk comes from the expected document and page. The "not in the documents" question has no page and is excluded. |
| **Answer correct** | AI judge: the answer states every core fact and contradicts nothing in the reference answer. |
| **Answer supported** | AI judge: every claim in the answer is found in the retrieved passages. |
| **Citations valid** | Every `[n]` in the answer refers to one of the passages provided. |
| **Refusal correct** | The exact refusal message for the out-of-scope question, and no refusal for answerable ones. |
| **Tokens per question** | Input and output tokens from the API response. |
| **Latency (P90)** | Retrieval + generation time; 90% of questions finish within this time. |

Retrieval, citations and refusals are checked by code. Only the two answer metrics, which need judgment, use the AI judge.

Each run is saved to `results/` with its settings (commit, models, top-k, chunk size, test-set version, judge model and prompt version), so runs can be compared one change at a time.

### AI judge

`src/rag_project/judge.py` scores each answer with **Claude Haiku 5.5**, a different model family from the generator, to avoid a model favouring its own answers. The judge receives the question, the reference answer, the core facts, the retrieved passages and the answer, and returns a short reason followed by the two 0/1 scores (structured output). The rubric in the prompt includes an example for each score.

- Questions the system must refuse are scored by code, not the judge; a refused answerable question counts as incorrect without a judge call.
- The judge runs after the latency timer, so latency measures the system, not the evaluation.
- The judge model does not accept a temperature setting, so consistency is checked instead: `scripts/rejudge.py` re-scores the saved answers of a run without calling the generator, and reports any verdict that changed.
- Before the judge was fixed as `judge-v1`, its verdicts were checked by hand. One check led to a rubric change: a core fact for Q9 described *who* measures the tyres, which the question doesn't ask, and was removed (test set v2.1).

### Results

Baseline (v1), scored with `judge-v1`:

| Metric | Result |
|---|---|
| Retrieval hit@3 | **8 / 9** |
| Answer correct | **7 / 9** |
| Answer supported | **8 / 8** |
| Citations valid | **10 / 10** |
| Refusal correct | **9 / 10** |
| Tokens per question | ~807 input + ~51 output |
| Latency P90 | 4.0 s |
| Judge consistency (re-scored) | **10 / 10** same verdict |

- **"What is DRS?"** is the only retrieval miss. The system refuses instead of answering from memory, which keeps it safe, but the answer does exist in the documents, so it counts as incorrect and as a wrong refusal.
- **Lapped cars under the Safety Car** retrieves the right pages but the answer leaves out a core fact (lapped cars rejoin at the back of the queue). Retrieval worked; generation was incomplete.
- No answer contained a claim that the passages don't support.

### Experiments

One change per version, scored with the same frozen `judge-v1` and test set v2.1, and compared per question.

| Version | Change | hit@3 | Correct | Supported | Refusal | P90 |
|---|---|---|---|---|---|---|
| v1 | Baseline | 8/9 | 7/9 | 8/8 | 9/10 | 4.0 s |
| v1.1 | Glossary query rewriting (DRS → Driver Adjustable Bodywork) | **9/9** | 7/9 | **9/9** | **10/10** | 6.6 s |

v1.1 per question:
- **"What is DRS?"** is now retrieved (p. 63) and answered correctly. This was the only question the glossary changed.
- **Longest race duration** went from correct to incorrect: the answer gave the 3-hour maximum but left out the normal 2-hour limit. Its query, retrieved pages and prompt were identical to v1, so this is generator sampling variance, not an effect of the change.
- **Lapped cars under the Safety Car** is still incomplete, as in v1.
- The higher P90 comes from API response times: the slowest question (8.1 s) was not rewritten, and the rewrite itself is a local text substitution.

Both remaining failures have the right passages but an incomplete answer, which points to the generation prompt as the next change.

Full runs: [`results/eval_v1.1-glossary_2026-12-09_1234.json`](results/eval_v1.1-glossary_2026-12-09_1234.json) · [`results/eval_v1-baseline_2026-12-08_2008.json`](results/eval_v1-baseline_2026-12-08_2008.json) · consistency check: [`results/rejudge_eval_v1-baseline_2026-12-08_2008_2026-12-08_2019.json`](results/rejudge_eval_v1-baseline_2026-12-08_2008_2026-12-08_2019.json) · first run without the judge: [`results/eval_v1-baseline_2026-12-05_1845.json`](results/eval_v1-baseline_2026-12-05_1845.json)

## Known limitations

- **Vocabulary mismatch.** "DRS" appears nowhere in the 2026 rules, so without help it retrieves unrelated chunks. The glossary fixes this only for terms it lists, and its one entry was added after seeing that failure, so the evaluation set can't show how well it generalises; new questions are needed for that. The link "DRS = Driver Adjustable Bodywork" comes from the glossary rather than the passages, and the judge still scored that answer as supported.
- **Version trap.** An appendix repeats some articles with approved changes for **2027**, so retrieval can return the wrong year's rule (seen in the evaluation: the 2027 version of the race-duration article ranked first).
- **Page-break splits.** Chunking per page cuts rules that continue onto the next page.
- **Tables.** Text extraction keeps table values but separates them from their column headers, so table answers can be incomplete.
- **Small test set.** With 10 questions, only large differences between versions are meaningful; changes are judged per question, not only by the totals.
- **One judge.** Answer scores come from a single model with a written rubric. Its scores were spot-checked by hand, but its written reasons are not always exact.
- **Generator sampling.** The generator runs with default sampling, so answers can vary slightly between runs.
