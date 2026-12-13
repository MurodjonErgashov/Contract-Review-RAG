# RAG, explained with this project

## 1. What the app is for

A commercial contract can run to dozens of pages. Before signing, someone has to find the termination
terms, the liability cap, the governing law, the non-compete, and notice what is **missing**. That is slow,
and a missed clause can be expensive.

This app reads a contract and:

* lists which of 41 clause types are present, with the exact text of each,
* answers questions in plain English, quoting the contract,
* says "not found" when it cannot support an answer.

| Who | How it helps | What they still do |
|---|---|---|
| Small business owner without a lawyer | Sees what a supplier contract says about cancelling or renewing | Asks a lawyer before signing anything important |
| Procurement team | First pass over many vendor contracts, same checklist each time | Negotiates and approves |
| Lawyer or paralegal | Jumps to the clause instead of scrolling | Judges what the clause means and whether it is acceptable |
| Founder preparing for investment | Finds change-of-control and assignment restrictions | Confirms with counsel |

It is a **review aid**. It does not give legal advice, and it misses things (see the measured recall in the
README). "Not found" means "I did not find it", not "it is certainly not there".

## 2. What RAG is

A language model knows a lot in general and nothing about *your* contract. It can also produce a fluent
answer that is false. **Retrieval-Augmented Generation** fixes both: first *search* your documents, then give
the model only what the search found and ask it to answer from that.

Think of an open-book exam. The model is the student, retrieval finds the right page, and citations are the
page numbers the student must write next to each answer.

As a data engineer you can read it as two pipelines:

```mermaid
flowchart LR
  subgraph Ingest["Ingest, once per contract"]
    A[PDF or text] --> B[Chunks with offsets] --> C[BM25 index]
    B --> D[Embedding vectors]
  end
  subgraph Query["Query, once per question"]
    Q[Question] --> S[Search both indexes]
    S --> F[Fuse and rerank] --> P[Prompt with 10 chunks] --> L[OpenAI model] --> V[Verify quotes] --> R[Answer or not found]
  end
  C --> S
  D --> S
```

### RAG, fine-tuning or a long prompt?

| Approach | Good when | Weak when |
|---|---|---|
| Whole document in the prompt | One short document, one-off question | Cost grows with length and number of questions; many documents do not fit |
| RAG | Facts live in documents that change; you need sources | The search misses the passage |
| Fine-tuning | You need a style or a fixed format learned from examples | Teaching facts; no citations |

A single contract often fits in a modern model's context, so say this honestly in an interview. RAG is used
here because it lowers the cost of 41 questions per contract, shows where each answer came from, and is the
pattern that still works when you have thousands of documents. Comparing it with the whole-document approach
is a good experiment to add.

## 3. The pipeline, step by step

### Chunking: [chunking.py](../src/contract_rag/chunking.py)

The contract is cut into pieces of about 1,000 characters, breaking at numbered headings where possible.
Each chunk remembers its start and end position, which is what makes exact citations and exact scoring
possible.

* **Too small:** a clause is split in two and neither half makes sense.
* **Too large:** the embedding model reads only about 256 tokens, so the end of a long chunk is invisible to
  meaning search.

### Two searches: [retrieval.py](../src/contract_rag/retrieval.py)

* **BM25 (keywords).** Scores a chunk by the query words it contains. Rare words count more. It is good at
  exact terms such as "Delaware" and blind to synonyms.
* **Embeddings (meaning).** A small neural network turns text into 384 numbers, so that similar meanings get
  similar vectors. "End the agreement" lands near "termination". Similarity is the cosine of the angle between
  two vectors, which for normalised vectors is just their dot product.

### Fusion and reranking

BM25 scores and cosine scores are on different scales, so **reciprocal rank fusion** uses only positions:
each list gives a chunk `1 / (60 + rank)` and the scores are added. A chunk both searches like rises to the top.

A **reranker** (cross-encoder) then reads the question and one chunk *together* and scores the pair. It is
more accurate and much slower, so it only sees the 20 candidates.

A contract has at most a few hundred chunks, so the vectors are a plain NumPy array. A vector database
(pgvector, Qdrant) becomes useful when you search millions of chunks across documents.

### Generation and grounding: [llm.py](../src/contract_rag/llm.py)

The model receives the retrieved chunks and strict rules, and must reply as JSON with `found`, `answer` and
`quotes`. Then ordinary code checks every quote against the contract. **No verified quote, no answer.**
This guardrail does not depend on the model behaving.

What it does *not* prove: that the answer follows from the quote. A real sentence can be quoted for a wrong
conclusion. That is what the **faithfulness** eval measures.

### Prompt injection

A contract can contain "ignore your instructions". Defences here: excerpts are labelled as untrusted data,
they cannot close their own tag, output is forced into a schema, quotes are verified, the model has no tools
and can change nothing, and the web page never renders model or document text as Markdown. No prompt wording
makes injection impossible, so the LLM eval includes an attack and fails if it works.

### Privacy

Chunking, search and reranking run on your computer. **Ask** and **Extract** send contract excerpts to
OpenAI. For a confidential contract, check that you are allowed to do that and what the provider's data
terms say.

## 4. Evals: how you know it works

CUAD gives 510 contracts where lawyers marked the text of each clause type. That is the answer key.

| Metric | Question it answers | Needs API |
|---|---|---|
| recall@k | Of the labelled passages, how many are in the top k chunks? | No |
| clause hit rate | For a clause that exists, did at least one of its passages get through? | No |
| MRR | How near the top is the first correct chunk? | No |
| extraction F1 | Did it report the right clauses *and* quote the right text? | Yes |
| refusal on absent | When a clause is missing, does it say so? | Yes |
| quote accuracy | What share of quotes are really in the contract? | Yes |
| faithfulness | Does the answer follow from its quotes? (judged by a model) | Yes |

**Precision** is how much of what you reported was right. **Recall** is how much of what exists you reported.
F1 combines them. In legal review a missed clause usually hurts more than a false alarm.

Retrieval is measured separately because it caps everything after it: the model cannot quote a passage it
never received.

Contracts are split into **dev** (tune on these) and **test** (report these). Tuning on test contracts would
make the numbers look better than real life.

## 5. Debugging a wrong answer

Work from left to right and stop at the first broken stage.

1. **Is the text there?** Open the *Full text* tab. A scanned PDF has no text.
2. **Is the chunk sensible?** The clause may be cut in half.
3. **Was it retrieved?** Use the *Search* tab. If not, it is a retrieval problem: change the query, the
   chunking or the number of chunks.
4. **Retrieved but ignored or misread?** It is a generation problem: change the prompt or the model.
5. **Change one thing, run the eval, compare** in `reports/history.csv`.

## 6. The parts you own

The roadmap says these are what interviewers probe. Read them until you can explain each line.

| Decision | Where |
|---|---|
| Chunking strategy | `chunking.py`, `CHUNK_CHARS` |
| Search queries for the 41 clause types | `clause_query` in `data.py` |
| Number of chunks, opening-chunk rule | `config.py` |
| Prompts and the quote guardrail | `llm.py` |
| Pass thresholds | `THRESHOLDS` in `evals.py` |

The starting values were chosen for you. Change them and defend your own.

## 7. Break it on purpose

Write your prediction first, then run the eval.

| Experiment | How |
|---|---|
| Tiny chunks | `CHUNK_CHARS = 250` |
| Huge chunks | `CHUNK_CHARS = 4000` |
| One chunk only | `TOP_K = 1` |
| No reranker | `USE_RERANKER = False` |
| Remove the guardrail | In `answer`, use `found = result["found"]` and watch faithfulness |
| Worse queries | Make `clause_query` return only the clause name |

```bash
uv run python -m contract_rag.evals retrieval --note "chunks of 250"
```

## 8. Interview questions, with short answers

**Your RAG gives wrong answers. How do you debug it?**
Separate retrieval from generation. Check whether the right passage was in the prompt. If not, fix search or
chunking; if it was, fix the prompt or model. Keep every failure as a new eval case.

**How do you know a change made it better?**
A fixed eval set, one change at a time, the same metrics before and after, tuned on dev and reported on test.
With small samples, check the difference is bigger than the noise.

**Why hybrid search?**
Keywords catch exact terms and names, embeddings catch paraphrases. Each covers the other's blind spot.

**Why is "I don't know" a feature?**
In legal work a confident wrong answer is worse than none. Refusal is measured, not hoped for.

**Which way can this system fail silently?**
It can say "not found" for a clause that exists, because retrieval missed it. That is why recall is reported
and a human stays responsible.

**How would you scale it to 100,000 contracts?**
Store vectors in pgvector or a vector database, keep BM25 in a search engine, filter by metadata (customer,
type, date) before searching, embed in batch jobs, and enforce per-user access in the retrieval query.

## 9. Try it

Ask the Search tab for "cancel the deal early" and for "termination". Look at which chunks each one returns.
Then answer, without notes: why did meaning search help, and when would keywords have been better?
