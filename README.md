# RAG Document Q&A System

Ask questions about your PDF documents and get answers grounded in their content, with the source file and page cited for every answer.

**Stack:** Python · FastAPI · LangGraph · LangChain · Pinecone · Sentence Transformers · BM25 · Groq API (GPT-OSS 120B) · SQLite · Docker · pytest · GitHub Actions

**Results (25 hand-written questions, 2 PDFs):** hybrid LangGraph mode 20/20 retrieval hits · 5/5 correct refusals · 0 answerable questions declined · 1.1 s median response time (original vector-only mode: 15/20 hits, 3 declined)

![Screenshot](docs/screenshot.png)

---

## How it works

```
                 INGESTION                                      QUESTION ANSWERING
PDF upload                                       User question
   │                                                 │
   ▼                                                 ▼
Text extraction (pypdf, page by page)            Embed question (all-MiniLM-L6-v2)
   │                                                 │
   ▼                                                 ▼
Recursive chunking (500 chars, 50 overlap)       Pinecone similarity search (cosine, top-4)
   │                                                 │
   ▼                                                 ▼
Embeddings (all-MiniLM-L6-v2, 384-dim)           Prompt = retrieved chunks + question
   │                                                 │
   ▼                                                 ▼
Pinecone serverless index  ◄──────────────────   GPT-OSS 120B via Groq API
(text + file + page as metadata)                     │
                                                     ▼
                                         Grounded answer + [Source N] citations
                                         (declines if the answer is not in the documents)
                                                     │
                                                     ▼
                                         Logged to SQLite (question, answer, timing, sources)
```

## Version 2: LangGraph flow and hybrid search

The question-answering path is now a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine (`graph.py`). Each step is a small function, and the decisions are explicit edges:

```mermaid
graph TD;
    start([question]) --> check_question(check_question)
    check_question -- "has content words" --> retrieve(retrieve)
    check_question -- "too vague" --> clarify(clarify)
    retrieve --> grade(grade)
    grade -- "relevant" --> generate(generate)
    grade -- "not relevant" --> refuse(refuse)
    clarify --> done([response])
    generate --> done
    refuse --> done
```

| Step | What it does |
|---|---|
| `check_question` | A question with no content words ("what is it?") is sent back for clarification, with no search and no LLM call. |
| `retrieve` | **Hybrid search:** vector search (Pinecone) and keyword search (BM25, `retrieval/bm25.py`) are merged with Reciprocal Rank Fusion (`retrieval/hybrid.py`). Keyword search catches exact terms such as names, numbers and codes that vector search can miss. |
| `grade` | If even the best vector match is below `MIN_DENSE_SCORE` (cosine similarity), the documents are judged not relevant and the system refuses without calling the LLM. |
| `generate` | The LLM answers only from the retrieved chunks, using a LangChain `ChatPromptTemplate` (`prompts.py`), with `[Source N]` citations. |

The decisions are rule-based on purpose: they cost no tokens, add no latency, behave the same every time and can be unit-tested.

Both pipelines stay available, so they can be compared on the same questions:

```bash
# one-time: re-ingest so the local keyword index is filled (safe to repeat, IDs are deterministic)
python ingest.py ./data

python eval/evaluate.py --mode classic    # original: vector search only
python eval/evaluate.py --mode graph      # LangGraph + hybrid search
python eval/compare.py                    # side-by-side table
```

`PIPELINE_MODE=graph|classic` sets the default, and `POST /api/ask` accepts an optional `"mode"` per request. The response also reports `route` (`answer`, `refuse`, `clarify` or `classic`).

### Version 2 results

Measured with `eval/evaluate.py` on 25 hand-written questions over two PDFs (`iso27001.pdf` and `grasim-grievance-handling-policy-fy21.pdf`): 20 questions the documents answer and 5 they do not. A retrieval hit means the expected PDF page was among the sources returned.

| measure | classic (vector only) | graph (hybrid + LangGraph) |
|---|---|---|
| retrieval hit rate | 15/20 | 20/20 |
| correct refusals | 5/5 | 5/5 |
| answerable but declined | 3 | 0 |
| median response time | 1266 ms | 1141 ms |
| avg retrieval time | 305 ms | 361 ms |

Limits of this test: it is small, the questions were written by the author, one run per mode, and response times include the Groq API call so they vary between runs. A retrieval hit does not prove the answer text is correct. `MIN_DENSE_SCORE` (default 0.15) is a starting value; `evaluate.py` prints each question's top score so the threshold can be tuned.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use small fakes for the embedder, vector store and LLM, so they need no API keys, no model download and no network. They cover BM25 ranking, rank fusion, the keyword-rescue case (a query vector search misses), every route of the graph, ingestion without duplicates, the API (validation, upload limits, path safety) and the evaluation scripts. GitHub Actions runs them on every push.

## Features

- Upload one or more PDFs through the web page or the API
- Custom recursive character text splitter (paragraph → line → sentence → word)
- Semantic search over a Pinecone serverless index, plus BM25 keyword search merged by rank fusion
- LangGraph flow that answers, asks for clarification, or refuses
- Answers restricted to the retrieved context, with file and page citations
- Re-uploading the same PDF overwrites its vectors instead of duplicating them (deterministic vector IDs)
- Every question is logged to SQLite with response times; `/api/stats` and `sql/analysis.sql` summarise usage
- Evaluation script that measures retrieval hit rate, correct refusals and response time
- Docker image ready for any container host; demo mode that disables public uploads

## Project structure

```
├── main.py                              FastAPI app: web page + REST API
├── pipeline.py                          Orchestrates ingestion and question answering (classic or graph mode)
├── graph.py                             LangGraph flow: check, retrieve, grade, answer / refuse / clarify
├── prompts.py                           LangChain prompt template
├── retrieval/bm25.py                    BM25 keyword search
├── retrieval/hybrid.py                  Hybrid retrieval with Reciprocal Rank Fusion
├── config.py                            Settings loaded from environment variables
├── ingest.py                            Command-line ingestion of a folder of PDFs
├── loaders/pdf_loader.py                PDF text extraction (pypdf)
├── splitters/text_splitter.py           Recursive character text splitter
├── embeddings/sentence_transformer.py   Embedding model wrapper
├── vectorstores/pinecone_store.py       Pinecone index: upsert + query
├── generators/groq_generator.py         Prompt building + Groq LLM call
├── storage/query_log.py                 SQLite query log
├── storage/chunk_store.py               Local copy of chunks for keyword search
├── sql/analysis.sql                     Example SQL queries on the log
├── eval/evaluate.py                     Evaluation script (--mode classic|graph)
├── eval/compare.py                      Side-by-side comparison of the two modes
├── tests/                               pytest suite (no API keys needed)
├── .github/workflows/ci.yml             Runs the tests on every push
├── templates/index.html                 Web interface
├── Dockerfile
└── requirements.txt
```

## Setup

You need free API keys from [Pinecone](https://www.pinecone.io/) and [Groq](https://console.groq.com/keys).

```bash
git clone https://github.com/ruttvajrk/rag-document-qa.git
cd rag-document-qa
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# open .env and add PINECONE_API_KEY and GROQ_API_KEY
```

## Run

```bash
uvicorn main:app --reload
```

Open http://localhost:8000, upload a PDF, then ask a question.

Or ingest a whole folder from the command line:

```bash
python ingest.py ./data
```

## Run with Docker

```bash
docker build -t rag-document-qa .
docker run -p 8000:8000 --env-file .env rag-document-qa
```

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/` | – | Web interface |
| POST | `/api/ingest` | multipart form, field `files` (PDFs) | files ingested, chunks indexed |
| POST | `/api/ask` | `{"question": "...", "top_k": 4, "mode": "graph"}` (`top_k` and `mode` optional) | answer, sources, route, timing |
| GET | `/api/stats` | – | question count, average response times, most-retrieved documents |
| GET | `/api/health` | – | `{"status": "ok"}` |

Example:

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the procedure for escalating a grievance?"}'
```

## Example questions and answers

### Q1: What is the procedure for escalating a grievance that is not resolved in time?

**Answer:**
If a grievance is not resolved to the employee's satisfaction, the employee may appeal the decision to the appellate authority (the BU CEO or Station Head) within 30 days of the GRC's decision [Source 1].

The appellate authority must then consult with the BU HR-Head and the BU-GRC Secretary before making a final determination. This appeal process must be completed within 14 working days from the date the employee raises the case before the appellate authority [Source 1].

The decision of the appellate authority is binding and final on all parties [Source 3].

**Sources:** `grievance_policy.pdf`, page 13 · answered in 1.99 s

### Q2: How do I file an RTI application, and what is the fee?

**Answer:**
1. **Write the application**, addressed to the Public Information Officer (PIO) of the concerned public authority. It can be in English, Hindi or the official language of the area. The request should be precise and specific, and the fee must be paid at the time of submitting the application, as prescribed in the fee rules [Source 1].
2. **Pay the prescribed fee** to the Accounts Officer (or the Assistant Public Information Officer) of the public authority. Payment can be made in cash or by other modes allowed under the rules, and you should get a receipt. The exact amount and mode of payment depend on the rules issued under Sections 27 and 28 of the RTI Act, 2005 [Source 4].

**Sources:** `rti_faq_2012.pdf`, pages 2–4 · answered in 2.15 s

## Evaluation

Test set (original version; produced before the overlap fix described in `CHANGES.md`): 25 hand-written questions on 2 public PDFs (an HR grievance policy and an RTI FAQ; 19 pages, 88 chunks). 20 are answerable from the documents and 5 are not.

| Metric | Result |
|---|---|
| Retrieval hit rate (expected page in top-4) | 19/20 (95%) |
| Answers fully correct (manually checked) | 17/20 (85%) |
| Correct refusals on out-of-document questions | 5/5 |
| Median / average response time | 1.16 s / 1.81 s (retrieval 0.57 s + generation 1.25 s) |

Response times measured on an Intel Core i5-10300H CPU (2.50 GHz) with 8 GB RAM.

**Errors found:** the model once misread an exclusion list (answered that promotions are covered when the policy excludes them), and once retrieval returned a general rule instead of a specific exception on another page. One answer was incomplete.

**Model change:** Groq retired `llama-3.3-70b-versatile` in August 2026; the app now uses `openai/gpt-oss-120b`, set via `GROQ_MODEL` in `.env`.

### Run the evaluation yourself

1. Copy `eval/questions_template.csv` to `eval/questions.csv`.
2. Add questions with known answers (`in_doc`, with the expected file and page) and questions the documents do not cover (`out_of_doc`).
3. Start the app, then run:

```bash
python eval/evaluate.py --url http://localhost:8000 --questions eval/questions.csv --mode graph
```

## Query log (SQL)

```bash
sqlite3 logs/query_log.db < sql/analysis.sql
```

## Deployment

The Docker image runs on any container host. Set `PINECONE_API_KEY` and `GROQ_API_KEY` as secrets on the host, never inside the image. For a public demo, set `ALLOW_UPLOADS=false` and ingest the sample PDFs with `python ingest.py` before starting.

## Known limitations

- Scanned PDFs (images without a text layer) are skipped; no OCR.
- Keyword search reads a local file (`logs/chunks.jsonl`). On a host with a temporary disk it is empty after a restart, and retrieval quietly falls back to vector-only search until you re-ingest.
- The relevance threshold is one global number; it should be re-tuned when the document set changes.
- If a PDF is edited and re-uploaded with fewer chunks, old extra chunks stay in the index.
- The SQLite log lives inside the container and is lost when it restarts, unless a volume is mounted.