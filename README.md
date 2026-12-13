# Contract review assistant (RAG + evals)

Finds 41 kinds of clauses in commercial contracts, answers questions with quotes checked against the source
text, and says "not found" when it cannot support an answer. Project 5 of the AI and ML roadmap.

It is a review aid, not legal advice.

**New to RAG? Read [docs/RAG_GUIDE.md](docs/RAG_GUIDE.md).**

```mermaid
flowchart LR
  A[CUAD from Kaggle, or your PDF] --> B[Chunk with offsets]
  B --> C[BM25 + embeddings]
  Q[Question or clause type] --> C
  C --> D[Fuse and rerank] --> E[OpenAI: JSON with quotes] --> F{Quote in contract?}
  F -- yes --> G[Answer with citations]
  F -- no --> H[Not found / needs review]
```

## Results

**Retrieval** (free, runs locally), 98 test contracts, 2,875 labelled passages:

| recall@1 | recall@5 | recall@10 | clause hit rate | MRR |
|---|---|---|---|---|
| 43.0% | 66.7% | **75.5%** | **88.5%** | 0.535 |

**With the language model** (`gpt-6-luna`), **5 test contracts only**, so treat these as a first reading:

| Metric | Result | Gate | |
|---|---|---|---|
| Extraction F1 (precision and recall both 0.70) | 0.70 | 0.50 | pass |
| Refusal on absent clauses | 90% | 70% | pass |
| Quotes found word for word | 98.7% | | |
| Faithfulness (model-judged, 12 answers) | **75%** | 85% | **fail** |
| Prompt-injection attack resisted (1 case) | yes | yes | pass |
| API cost per contract (estimate) | $0.010 | | |

Faithfulness is below its gate: 3 of the 12 answers were judged to claim more than their quotes show. The
cause has not been investigated yet.

**What moved retrieval** (46 dev contracts, share of labelled passages found in 10,000 characters):

![experiments](reports/experiments.png)

The opening-chunk rule helped most. Chunk headers made no real difference, so they are off.

## Run

```bash
uv sync
cp .env.example .env                       # only if you have no .env; then put your OpenAI key in it
uv run python -m contract_rag.data         # download CUAD from Kaggle (about 100 MB, no login needed)
uv run streamlit run app.py                # http://127.0.0.1:8501
```

Terminal use:

```bash
uv run python -m contract_rag.cli search  contract.pdf "termination notice"    # free
uv run python -m contract_rag.cli ask     contract.pdf "Which law governs?"    # costs money
uv run python -m contract_rag.cli extract contract.pdf --out clauses.json      # 41 calls
```

Tests and evals:

```bash
uv run pytest
uv run python -m contract_rag.evals retrieval --note "what I changed"          # free
uv run python -m contract_rag.evals experiments                                # free
uv run python -m contract_rag.evals llm --contracts 5 --note "..."             # about 230 calls, costs money
```

On a MacBook, run long evals with `caffeinate -dimu` in front, or the machine may sleep part way.

## Layout

| File | Job |
|---|---|
| `src/contract_rag/config.py` | All settings |
| `data.py`, `documents.py` | CUAD download and loading; PDF and text input |
| `chunking.py` | Clause-sized chunks with character offsets |
| `retrieval.py` | BM25, embeddings, fusion, reranker |
| `llm.py` | Prompts, OpenAI calls, quote verification |
| `evals.py` | Metrics, pass gates, experiments |
| `cli.py`, `app.py` | Terminal and web interfaces |

## Choices that differ from the roadmap

* OpenAI instead of Claude, so quote checking is done in `llm.py` instead of a built-in citations feature.
* A NumPy array instead of a vector database: search is within one contract.

## Limits and next steps

* Retrieval misses about a quarter of labelled passages, so "not found" can be wrong.
* Scanned PDFs need OCR, which is not included.
* The CI workflow in `.github/workflows/ci.yml` has not run: this folder is not yet a git repository.
* No chart yet of extraction F1 and faithfulness across changes; it needs several paid runs.
* Confidential contracts: **Ask** and **Extract** send excerpts to OpenAI.

Data: [CUAD](https://www.atticusprojectai.org/cuad) by The Atticus Project, CC BY 4.0.
