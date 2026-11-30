# Version 2: LangGraph flow, hybrid search, tests and CI

| Change | File | Why |
|---|---|---|
| Question answering as a LangGraph state machine: check question, retrieve, grade, then answer / refuse / ask for clarification | `graph.py` | Decisions are explicit edges instead of hidden `if` statements; each step is testable on its own. Vague questions and off-topic questions no longer cost an LLM call. |
| Hybrid retrieval: BM25 keyword search + vector search, merged with Reciprocal Rank Fusion | `retrieval/bm25.py`, `retrieval/hybrid.py` | Vector search can miss exact terms (names, numbers, codes). RRF merges rankings without tuning score scales. |
| Local chunk store (JSON lines) filled at ingestion | `storage/chunk_store.py` | BM25 needs the chunk text, and Pinecone cannot be searched by keyword. |
| Shared deterministic chunk ID | `vectorstores/ids.py` | Vector store, chunk store and retriever must agree on one ID, so merged results do not duplicate. |
| LangChain `ChatPromptTemplate` for the answer prompt | `prompts.py` | Retrieved text is only ever a template variable, so braces or odd characters in documents cannot break the prompt. |
| Pipeline takes its parts as arguments; heavy libraries import lazily | `pipeline.py` | Tests run with fakes: no keys, no model download, no network. |
| `mode` option (`classic` or `graph`) on the pipeline and on `/api/ask`; response reports `route` | `pipeline.py`, `main.py` | Lets the old and new pipelines be compared on identical questions. |
| FastAPI `lifespan` instead of deprecated `on_event` | `main.py` | Removes a deprecation warning. |
| SQLite connections are closed explicitly | `storage/query_log.py` | `with sqlite3.connect()` commits but does not close; this matters on Windows. |
| Evaluation script runs either mode and records each question's top score; `compare.py` prints both side by side | `eval/` | A measured before/after, and data for choosing `MIN_DENSE_SCORE`. |
| pytest suite and GitHub Actions workflow | `tests/`, `.github/workflows/ci.yml` | Behaviour is checked on every push. |

Not measured yet: the accuracy of the graph pipeline on the 25-question set. Run `eval/evaluate.py` for both modes and `eval/compare.py`.

---

# What changed in this version (and why)

Read this before interviews: you should be able to explain every change.

| Change | File | Why |
|---|---|---|
| Removed `.env` from the project, added `.env.example` and `.gitignore` | root | API keys must never be pushed to GitHub. |
| Deterministic vector IDs (SHA-1 of file name + page + chunk number) instead of random UUIDs | `vectorstores/pinecone_store.py` | Uploading the same PDF twice used to create duplicate vectors, so the same text could fill several of the top-4 results. Now a re-upload overwrites the old vectors. |
| Response-time measurement (retrieval and generation separately) | `pipeline.py` | Needed to report honest response times. |
| SQLite query log: `queries` and `sources` tables | `storage/query_log.py` | Every question, answer, timing and retrieved source is stored, so usage can be analysed with SQL. |
| `/api/stats` endpoint | `main.py` | Quick summary: number of questions, average times, declined answers, most-retrieved documents. |
| Example SQL queries (JOIN, GROUP BY, subquery, window function) | `sql/analysis.sql` | Analysis of the query log. |
| Evaluation script | `eval/evaluate.py` | Measures retrieval hit rate, correct refusals and response time on your own test questions. |
| `ingest.py` command-line ingestion | root | Load a folder of PDFs into Pinecone without the web page (used to prepare the public demo). |
| Upload limits: PDF only, max size (`MAX_UPLOAD_MB`), `ALLOW_UPLOADS=false` demo mode | `main.py`, `config.py`, `index.html` | A public demo should not let strangers upload files and use up your Pinecone/Groq quota. |
| File name cleaned with `Path(...).name` before saving | `main.py` | Stops a crafted file name from writing outside the `data` folder. |
| Web page shows response time; hides upload box in demo mode | `templates/index.html` | Visible performance, cleaner demo. |
| Dockerfile: CPU-only PyTorch, embedding model downloaded at build time, runs as non-root user | `Dockerfile` | Smaller image, faster start, and required by Hugging Face Spaces. |
| README rewritten | `README.md` | Architecture, setup, API, evaluation and deployment for recruiters. |
