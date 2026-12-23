# Kubernetes docs Q&A

Scrapes a fixed list of Kubernetes documentation pages, indexes them and answers questions
using only that content, with page and section references. Questions the pages don't cover are refused.

```
urls.txt -> scraper -> cleaner -> chunker -> embeddings -> ChromaDB
                                                              |
                  Streamlit -> FastAPI -> retriever -> refusal checks -> LLM
```

## Setup

Needs Python 3.11-3.13 (tested on Windows with 3.12), internet access and a free
[Groq API key](https://console.groq.com/keys).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env   -> then set LLM_API_KEY

python -m app.scraper              # fetch and clean (data/pages/*.json)
python -m app.indexer              # embed and store (downloads the embedding model once)
uvicorn app.api:app --port 8000    # terminal 1
streamlit run ui/streamlit_app.py  # terminal 2
```

A `Dockerfile` and `docker-compose.yml` are included (`docker compose up --build`),
but I have not tested them.

## API

`POST /ask` with `{"question": "What is the default Service type?"}`.
Interactive docs: http://localhost:8000/docs. Health check: `GET /health`.

Response fields: `refused`, `refusal_reason`, `answer`, `sources[] {page, section, url}`.
For a refusal, `sources` lists the closest sections that were searched.

| refusal_reason | meaning |
|---|---|
| `no_relevant_content` | best similarity below `MIN_SCORE`, LLM not called |
| `not_covered` | LLM judged that the excerpts don't answer the question |
| `ungrounded_answer` | LLM answered without a valid citation, answer discarded |

| status | when |
|---|---|
| 422 | missing, blank, too short or over 500 character question |
| 502 / 504 | LLM failed or returned bad output / timed out |
| 503 | index missing or database down, no API key, LLM rate limit |
| 500 | anything unexpected (details are logged, not returned) |

## Design choices

- **Python + FastAPI**: input validation with Pydantic and built-in API docs.
- **Scraping (httpx + BeautifulSoup + html5lib)**: the pages are static HTML, so no browser is needed.
  html5lib parses like a browser, which matters for whitespace inside `<pre>`.
  robots.txt is checked, requests are at least 1 s apart, raw HTML is cached,
  and `--refresh` revalidates with ETag / Last-Modified.
- **Duplicates and broken links**: URLs are normalized (fragment and query dropped, trailing slash added).
  A 404 is recorded in `data/manifest.json` and doesn't stop the run.
- **Chunking**: by heading, then packed to about 1400 characters. A code block is never split.
  The heading path is added to the text that gets embedded.
- **No duplicates on re-index**: chunk IDs are content hashes and each page has its own hash.
  Unchanged pages are skipped. Changed pages get new chunks first, then the old ones are deleted.
- **Embeddings (`BAAI/bge-small-en-v1.5` via fastembed)**: small, free, runs on CPU without PyTorch.
- **ChromaDB**: embedded and persistent, so no server is needed for a few hundred chunks.
- **Retrieval**: cosine similarity fused with BM25 (reciprocal rank fusion), so exact terms such as
  `periodSeconds` or `NodePort` count. `RETRIEVAL_MODE=dense` turns BM25 off.
- **LLM (`openai/gpt-oss-120b` on Groq)**: free tier and fast. Any OpenAI-compatible API works by
  changing `LLM_BASE_URL` and `LLM_MODEL`.
- **Refusal**: a similarity threshold rejects clearly unrelated questions cheaply. The LLM then judges
  whether the excerpts really answer the question, and must cite the ones it used.
- **No RAG framework**: the logic is small, so it is written directly and every step is visible.

## Evaluation

```bash
python -m eval.run_eval --delay 20                 # retrieval and refusal
python -m eval.run_eval --retrieval-only           # no LLM needed
python -m eval.run_eval --questions other.json
```

`eval/questions.json` holds 16 in-scope and 8 out-of-scope questions.
Format: `{"question", "in_scope", "expected_urls"}`.

### Results

First run: 11 pages scraped, 1 broken link reported, 1 duplicate skipped, 263 chunks.
A second indexing run indexed 0 pages and left 11 unchanged.

| Mode | hit@1 | hit@5 | MRR | Out-of-scope refused | In-scope wrongly refused |
|---|---|---|---|---|---|
| hybrid | 16/16 | 16/16 | 1.0 | 8/8 | 0/16 |
| dense | 16/16 | 16/16 | 1.0 | not run | not run |

No failures and no LLM errors in the hybrid run.

| Best similarity (hybrid) | min | median | max |
|---|---|---|---|
| in scope | 0.616 | 0.790 | 0.882 |
| out of scope | 0.375 | 0.579 | 0.745 |

**How to read this**

- The ranges overlap, so a threshold alone cannot separate covered from uncovered questions.
  `MIN_SCORE=0.55` sits below the lowest in-scope score, and the LLM check handles the rest.
- Hybrid and dense scored the same, so this set does not show a benefit from BM25.
- The set is small, was written together with the code, and scores retrieval by page only.
  It does not check that each answer is fully correct. Unseen questions will likely score lower.

### Sample outputs

| Question | Result |
|---|---|
| What is the default Service type? | `ClusterIP`, with a source on the Service page |
| What is a Pod? | Answered, source "Pods: What is a Pod?" |
| What is the capital of France? | Refused, `no_relevant_content` |
| How do I write a Helm chart? | Refused, `not_covered` |

## Tests

`python -m pytest` runs 17 tests offline (fake site, fake embedder, fake LLM). They cover cleaning,
exact code preservation, unsplit code blocks, duplicate and broken URLs, caching, robots.txt,
idempotent re-indexing, refusals and error responses.

## Known limitations

- Text beyond the embedding model's 512 tokens is stored but does not influence the embedding.
- Code in stored chunks is taken as is from the page. Code in an LLM answer is not verified.
- Citations are checked to exist, not checked to support each sentence.
- The cleaner relies on the structure of this documentation theme (`div.td-content`).
- Retrieval scores every chunk on each question. Fine here, not for a large corpus.
- Only the listed pages are indexed. Links on them are not followed.

## What I would improve

- A larger, harder question set with section-level labels.
- A cross-encoder reranker.
- Verify that code in answers appears word for word in the cited chunks.
- A groundedness check on answers (for example RAGAS faithfulness).
- Caching, request logging and CI. Test the Docker setup.

## What broke

- The code was first written without access to kubernetes.io or the model host, so it was built
  against sample HTML. The first real run was on my machine: scraping and indexing completed.
- My machine had only Python 3.14. To avoid library compatibility problems I created a
  Python 3.12 environment with conda.

## AI tools used

I used Claude (Anthropic) to write the initial code, tests, evaluation questions and README.
I set up the project on my machine, ran scraping, indexing, the tests and the evaluation,
and checked answers and refusals through the API and UI.