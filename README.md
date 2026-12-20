# F1-RAG — Question answering over regulatory documents

A retrieval-augmented generation (RAG) system for long regulatory documents, demonstrated on the **FIA 2026 Formula 1 Regulations** (Sporting and Technical). Ask a question in plain English and get a short answer grounded in the regulations, with citations to the exact page.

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

The 2026 rules were heavily rewritten (for example, DRS became *Driver Adjustable Bodywork*), so a model's own knowledge is out of date. Answers have to come from the documents.

## How it works

Built by hand, without RAG frameworks or a vector database, so every step can be inspected and measured.

1. **Index (once):** extract and clean the 355 PDF pages, split each page into 1,000-character chunks with a 200-character overlap (1,152 chunks), and embed them with `text-embedding-3-small`.
2. **Rewrite:** a small glossary adds the official term to an old one: *"What is DRS (Driver Adjustable Bodywork)?"*
3. **Retrieve:** cosine-similarity search over all chunks; keep the top 3.
4. **Generate:** `gpt-5.4-mini` answers only from the numbered passages, cites them as `[n]`, and replies *"I couldn't find this in the regulations."* when the answer isn't there.
5. **Cite:** sources come from retrieval, never from the model, so page numbers can't be invented.

## Design decisions

| Decision | Why |
|---|---|
| Answer only from the passages, with an explicit refusal | Otherwise the model answers confidently from the outdated pre-2026 rules. |
| Sources from retrieval, not the model | A model can invent plausible page numbers. |
| Chunks per page, with overlap | Page numbers stay exact; the overlap keeps sentences whole at chunk edges. |
| Pinned model snapshot (`gpt-5.4-mini-2026-03-17`) | Evaluation results stay comparable over time. |
| No framework or vector database | At ~1,000 chunks, exact search with NumPy is fast enough and every step stays visible. |
| Glossary adds terms instead of replacing them | Free and deterministic, and the user's own words are kept. |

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

`scripts/run_eval.py` runs the 10 questions in [`data/test_questions.json`](data/test_questions.json) through the full pipeline and scores retrieval and answers separately, so a failure can be traced to the step that caused it. The questions cover different difficulties: definitions, an old term (DRS), numbers, a rule split across pages, a table, casual wording, an answer in two places, and a question the system must refuse.

| Metric | How it is measured |
|---|---|
| Retrieval hit@3 | A top-3 chunk comes from the expected page (code) |
| Answer correct | States every core fact and contradicts nothing (AI judge) |
| Answer supported | Every claim is found in the retrieved passages (AI judge) |
| Citations and refusal | Every `[n]` is valid; the exact refusal appears only when the answer isn't in the documents (code) |
| Cost and speed | Tokens per question; P90 latency |

**AI judge.** [`judge.py`](src/rag_project/judge.py) uses Claude Haiku 5.5, a different model family from the generator, and scores each answer against a reference answer and its core facts. Its verdicts were spot-checked by hand, and [`rejudge.py`](scripts/rejudge.py) re-scores saved answers to check consistency (10/10 same verdict).

Every run is saved in [`results/`](results/) with its settings: commit, models, test-set version and prompt versions.

## Results

One change per version, scored with the same test set and the same frozen judge.

| Version | Change | hit@3 | Correct | Supported | Refusal | P90 |
|---|---|---|---|---|---|---|
| v1 | Baseline | 8/9 | 7/9 | 8/8 | 9/10 | 4.0 s |
| v1.1 | Glossary query rewriting | **9/9** | 7/9 | **9/9** | **10/10** | 6.6 s |
| v1.2 | Prompt: answer every part, including conditions and limits | 9/9 | **8/9** | 9/9 | 10/10 | 4.4 s |

- **v1.1** fixed "What is DRS?". The term appears nowhere in the 2026 rules, so the baseline retrieved the wrong chunks and refused. (Correct stayed at 7/9 because another answer dropped a detail through sampling variance.)
- **v1.2** fixed incomplete answers. The prompt's "keep the answer short" became "answer every part of the question… concise and clear" (versions `gen-v1` and `gen-v2` in [`generate.py`](src/rag_project/generate.py)). Answers grew from ~47 to ~77 output tokens.
- **Still failing:** the lapped-cars answer misses its second condition. The rule continues onto the next page, so that part starts a chunk with no heading (likely cause; chunk ids aren't logged to confirm it).
- No answer made a claim the passages don't support, and the out-of-scope question was refused in every version.

## Known limitations

- **Glossary coverage.** It only fixes the terms it lists, and its one entry came from a failure seen in the test set, so new questions are needed to show it generalises.
- **2027 appendix.** Some articles are repeated with the approved 2027 changes, so retrieval can return the wrong year's rule.
- **Page breaks and tables.** Per-page chunks cut rules that cross pages, and tables lose their column headers.
- **Chunk ids not logged.** Results record page and score only, so two chunks from the same page can't be told apart.
- **Small test set.** With 10 questions, only large differences between versions are meaningful.
- **One judge, default sampling.** Scores come from one model with a written rubric, and generator answers vary slightly between runs.
