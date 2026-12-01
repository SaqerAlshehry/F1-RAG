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

Version 1 is built by hand, without RAG frameworks or a vector database, so every step is visible.

**Indexing (run once)**
1. **Load**: extract the text of every page from the PDFs (355 pages).
2. **Clean**: remove the repeated page headers and stray layout characters.
3. **Chunk**: split each page into 1,000-character chunks with a 200-character overlap. Each chunk keeps its `source` and `page` (1,152 chunks).
4. **Embed**: turn every chunk into a vector with `text-embedding-3-small` and save the matrix (1152 × 1536).

**Querying (per question)**

5. **Retrieve**: embed the question with the same model and score it against every chunk with a dot product. The vectors are normalised, so this equals cosine similarity. Keep the top 3.
6. **Generate**: send the numbered passages and the question to `gpt-5.4-mini` with instructions to answer **only** from the passages, cite them as `[n]`, and say *"I couldn't find this in the regulations."* when the answer isn't there.
7. **Cite**: the sources come from the retrieval results, never from the model, so page numbers can't be invented.

## Design decisions

| Decision | Why |
|---|---|
| Answer only from the passages, with an explicit "couldn't find" | Without it, the model answers from memory with the outdated pre-2026 rules and sounds confident. |
| Sources taken from retrieval, not generated | A model can invent plausible page numbers; retrieval already knows the real ones. |
| Clean, then chunk, per page | The cleaning rules rely on page structure (the header is at the top of each page), and per-page chunks keep the page number exact. |
| Chunk overlap | A sentence cut at a chunk boundary still appears whole in the neighbouring chunk. |
| Pinned model snapshot (`gpt-5.4-mini-2026-03-17`) | Evaluation results stay comparable over time. |
| No framework or vector DB in v1 | Built step by step first, so each part can be explained and measured. |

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
  retrieve.py                  search()
  generate.py                  build_context() + answer()
scripts/
  build_index.py               build chunks.json + embeddings.npy
  ask.py                       interactive question answering
```

## Setup

Requires Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SaqerAlshehry/F1-RAG.git
cd F1-RAG
cp .env.example .env          # then add your OpenAI API key
uv run scripts/build_index.py # one-time: builds the index (~250k tokens, about $0.005)
uv run scripts/ask.py
```

## Evaluation set

`data/test_questions.json` has 10 questions, each with an expected answer, the source page(s) and a type. They cover different kinds of difficulty on purpose:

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

Each question will be scored on two separate things: **retrieval** (was the right page in the top 3?) and **answer** (correct, or a correct refusal?). This separates retrieval failures from generation failures.

## Known limitations (v1)

- **Vocabulary mismatch.** "What is DRS?" retrieves unrelated chunks (flat similarity scores, about 0.4) because "DRS" appears nowhere in the 2026 rules. The system correctly refuses instead of answering from memory, but it doesn't find the answer that does exist (Sporting B7.1, p. 63).
- **Version trap.** An appendix repeats some articles with approved changes for **2027**, so retrieval can return the wrong year's rule.
- **Page-break splits.** Chunking per page cuts rules that continue onto the next page.
- **Tables.** Text extraction keeps table values but separates them from their column headers.

## Roadmap

- [x] **v1**: by-hand RAG pipeline with grounded answers and citations
- [ ] **v1.1**: baseline evaluation on the test set, then measured improvements one change at a time (query rewriting, chunking, top-k, metadata)
- [ ] **v2**: PostgreSQL + pgvector, metadata filters, FastAPI `POST /ask`, Docker
- [ ] **v3**: larger evaluation set, recall@k, AI judge for correctness and groundedness
- [ ] **v4**: Arabic questions over English documents (cross-lingual retrieval)

## Source documents

Official FIA 2026 Formula 1 Regulations, Section B (Sporting, Issue 09, 01 Oct 2026) and Section C (Technical, Issue 21, 19 Oct 2026), published on fia.com.
