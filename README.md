# Evidence-Grounded Document Assistant

**Turn long documents into clear, source-backed answers.** This project combines hybrid search, reranking, and language models to help people find the evidence behind an answer instead of relying on an opaque response.

## What it does

- **Ingests PDF documents** and keeps extracted text connected to its document and page.
- **Finds relevant passages** with dense vector search and BM25 keyword search, then fuses and reranks the results.
- **Answers with citations** to the retrieved document passages and page numbers.
- **Shows the source beside a plain-language summary**, so readers can inspect the evidence and get the main idea quickly.
- **Tracks retrieval and generation latency** to make the request path easier to understand and tune.
- **Supports multiple model providers**, including Groq and Gemini, with optional OpenAI configuration.

## How a question is answered

```text
PDF upload → page-aware extraction → chunking and indexing
                                      ↓
Question → vector search + BM25 → reciprocal-rank fusion → reranking
                                      ↓
                            model answer + source passages
```

The current retrieval settings collect up to 10 candidates and rerank the final set to 5 chunks. The app races configured answer providers and uses the first successful response; actual latency depends on provider availability and network conditions.

## Run locally

### Requirements

- Python 3.11 or newer
- API key for at least one configured language-model provider

### Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your provider key. Keep `.env` private; it is for local settings and must not be committed. The committed `.env.example` contains placeholders only.

Start the API and web app:

```powershell
python main.py
```

Open [http://localhost:8000](http://localhost:8000), upload a PDF, and ask a question about it.

## Provider settings

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Enables Groq answer generation |
| `GROQ_MODEL` | Groq model name; defaults to `openai/gpt-oss-20b` |
| `GEMINI_API_KEY` | Enables Gemini answer generation |
| `GEMINI_MODEL` | Gemini model name |
| `OPENAI_API_KEY` | Optional OpenAI provider |
| `EMBEDDING_MODEL` | Embedding model used for vector retrieval |
| `RERANKER_MODEL` | Cross-encoder used to rerank candidate passages |
| `DATABASE_URL` | Local SQLite or a PostgreSQL connection string |

Use the provider account’s current model list if a configured model ID is no longer available.

## Docker Compose

The Compose stack starts the API, frontend, and PostgreSQL database:

```bash
docker compose up --build
```

The frontend is served on [http://localhost:3000](http://localhost:3000), and the API is available on port `8000`. Persistent Docker volumes hold database, upload, vector-index, and BM25 data.

## API surface

| Endpoint | Description |
| --- | --- |
| `GET /api/health` | Service health |
| `POST /api/documents/upload` | Upload and index a document |
| `GET /api/documents` | List indexed documents |
| `POST /api/chat` | Ask a question against indexed content |
| `GET /api/retrieval/trace/{request_id}` | Inspect retrieval timing and trace details |
| `GET /api/evaluation/metrics` | Read recorded evaluation metrics |

Interactive API documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs) while the API is running.

## Project layout

```text
agent/          question-answering workflow
app/            FastAPI routes and application setup
core/           shared settings
database/       relational models and session management
frontend/       React client for the Docker Compose stack
ingestion/      document loading, extraction, and chunking
retrieval/      vector search, BM25, fusion, reranking, and providers
static/         lightweight local web interface
evaluation/     benchmark data and evaluation utilities
```

## Security

Store provider credentials in `.env` or a deployment secret manager. Do not put keys in source files, screenshots, issue reports, or Git commits. If a key has appeared in Git history, rotate it with the provider and update the local configuration.
