# Textbook RAG: Grounded Q&A over a Statistics Textbook

A Retrieval-Augmented Generation system that answers questions about Introductory Statistics 2e (OpenStax, CC BY 4.0) only from the book, cites the exact page for every statement, and refuses when the answer is not in the document. The corpus is Chapters 2-3 (Descriptive Statistics, Probability Topics), 162 pages.

Built end-to-end on **Databricks**: PDF ingestion, token-aware chunking, hybrid retrieval
(dense + BM25 fused with RRF), a similarity-based refusal threshold, an LLM answer chain,
and a full quantitative evaluation of both retrieval and answers.


---

## Key results

| | Plain LLM | **This RAG system** |
|---|---|---|
| Answer correctness | ![0.79](https://img.shields.io/badge/0.79-cf222e?style=flat-square) | ![0.96](https://img.shields.io/badge/0.96-1a7f37?style=flat-square) |
| Hallucination rate | ![0.20](https://img.shields.io/badge/0.20-cf222e?style=flat-square) | ![0.00](https://img.shields.io/badge/0.00-1a7f37?style=flat-square) |
| Correct refusals (question not in the book) | ![0 / 3](https://img.shields.io/badge/0%20%2F%203-cf222e?style=flat-square) | ![3 / 3](https://img.shields.io/badge/3%20%2F%203-1a7f37?style=flat-square) |
| Answers with a verifiable page citation | - | ![100 %](https://img.shields.io/badge/100%20%25-1a7f37?style=flat-square) |
| Mean generation time | ![4.5 s](https://img.shields.io/badge/4.5%20s-cf222e?style=flat-square) | ![1.5 s](https://img.shields.io/badge/1.5%20s-1a7f37?style=flat-square) |

- **Hybrid retrieval wins:** dense + BM25 with Reciprocal Rank Fusion reaches **Hit@5 = 0.92** and
  **MRR = 0.63**, better than either method alone.
- **Refusal without calling the LLM:** a cosine-similarity threshold of **0.55** separates
  answerable from unanswerable questions with zero false refusals.
- **Less is more for chunk overlap:** 25 % overlap *lowered* MRR from **0.63** to **0.54** on this document.

---

## How it works

![RAG pipeline](reports/figures/rag_flow.png)

**Indexing (once)**

1. `ingest.py` extracts text page by page from the PDF and keeps the page number.
2. `chunking.py` splits each page into 128-token chunks, measured with the embedding model's
   own tokenizer, so no chunk is ever truncated (model limit: 256 tokens).
3. `index.py` embeds chunks with `all-MiniLM-L6-v2` (384-dim, normalized) into a vector store.

**Answering (per question)**

1. **Dense search:** top-10 chunks by cosine similarity; the top-1 score is kept for the threshold.
2. **BM25:** top-10 chunks by keyword match, strong on exact terms and numbers.
3. **RRF fusion:** both ranked lists merge into the final top-6 context, best chunk first.
4. **Refusal gate:** if top-1 similarity < 0.55, return `NOT IN THE DOCUMENT` without calling the LLM.
5. **Generation:** Llama 3.3 70B (temperature 0) answers **only** from the context and cites `[p. N]`.

<details>
<summary>Component and sequence diagrams (PlantUML)</summary>

![Component diagram](reports/figures/uml_components.png)

![Sequence diagram](reports/figures/uml_sequence.png)

</details>

---

## Tech stack

| Layer | Tools |
|---|---|
| Platform | Databricks (serverless, Git folders) |
| PDF and text | `pypdf`, regex normalization |
| Chunking | LangChain `RecursiveCharacterTextSplitter` with a Hugging Face tokenizer |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | LangChain `InMemoryVectorStore` (exact search, ~700 chunks) |
| Lexical search | `rank_bm25` (BM25Okapi) |
| Fusion | Reciprocal Rank Fusion, k = 60 |
| LLM | Llama 3.3 70B Instruct via Databricks Foundation Model API (`ChatDatabricks`) |
| Orchestration | LangChain Expression Language: `prompt \| llm \| parser` |
| Evaluation | `pandas`, `numpy`, `matplotlib` |

---

## Evaluation

The system is evaluated on a hand-built set of **15 questions** with gold page numbers:
factual questions with numbers, definitions, multi-page answers, paraphrases, and
3 on-topic questions whose answers are **not** in the book.

### Retrieval

Six systems were compared: two chunk configurations (overlap 0 and 25 %) × three methods.

| System | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25, no overlap | 0.33 | 0.50 | 0.67 | 0.47 |
| Dense, no overlap | 0.25 | 0.92 | 0.92 | 0.52 |
| **Hybrid, no overlap** | ![0.42](https://img.shields.io/badge/0.42-1a7f37?style=flat-square) | 0.75 | ![0.92](https://img.shields.io/badge/0.92-1a7f37?style=flat-square) | ![0.63](https://img.shields.io/badge/0.63-1a7f37?style=flat-square) |
| BM25, 25 % overlap | 0.33 | 0.50 | 0.75 | 0.47 |
| Dense, 25 % overlap | 0.17 | 0.67 | 0.83 | 0.42 |
| Hybrid, 25 % overlap | 0.33 | 0.75 | 0.83 | 0.54 |

<p>
  <img src="reports/figures/03_hit_at_k.png" width="49%">
  <img src="reports/figures/04_top1_scores.png" width="49%">
</p>

- The hybrid curve reaches **Hit@k = 1.0 at k = 6**, which sets the context size.
- BM25 is better on number-heavy questions; dense retrieval is better on definitions and
  paraphrases. Fusion gets the best of both.
- Top-1 similarity is 0.57-0.83 for answerable and 0.30-0.52 for unanswerable questions,
  so a threshold of **0.55** sits cleanly in the gap.

### Answers

Every answer was labeled by hand against the PDF.

<p>
  <img src="reports/figures/05_answer_labels.png" width="60%">
  <img src="reports/figures/06_latency.png" width="38%">
</p>

- The plain LLM answered all 3 out-of-scope questions from memory (hallucinations);
  RAG refused all 3.
- Retrieval takes **~0.05 s** and generation **~1.5 s**, so speed-ups should target the LLM, not search.

### Experiment: does chunk overlap help?

![Overlap experiment](reports/figures/e5_overlap_hit_at_k.png)

| Chunks | Overlap | Chunks count | Hybrid MRR | Hybrid Hit@5 |
|---|---|---|---|---|
| 128 tokens | 0 % | 723 | ![0.63](https://img.shields.io/badge/0.63-1a7f37?style=flat-square) | 0.92 |
| 128 tokens | 25 % | 836 | 0.54 | 0.83 |
| 192 tokens | 0 % | 494 | 0.62 | ![1.00](https://img.shields.io/badge/1.00-1a7f37?style=flat-square) |
| 192 tokens | 25 % | 558 | 0.49 | 0.92 |

Overlap added 13-16 % more chunks, and the near-duplicate neighbours crowded the top
results. Answer quality stayed the same (0.96), because the relevant chunk still made
it into the top-6 context.

---

## What went wrong and what I'd do next

| Failure | Root cause | Next step |
|---|---|---|
| A definition answered without its formula | Pages are chunked separately, so a list split across two pages lost its last line | Chunk across page boundaries and keep the start page in metadata |
| The right example ranked only 6th | Exercise and answer sections share more keywords with the question than the explanation | Cross-encoder re-ranking of the top-20, or down-weight exercise sections |
| A "miss" that was actually correct | The answer appears on two pages, but the gold set listed one | Allow multiple gold pages and re-run the evaluation |
