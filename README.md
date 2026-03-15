# LawyerAI — Legal AI Assistant

> **A FastAPI-powered AI assistant for GDPR and NIS2 compliance**, combining LightRAG knowledge-graph retrieval, agentic multi-step reasoning, and an automated NIS2 gap-analysis workflow.

---

## Table of Contents

1. [What the Application Does](#1-what-the-application-does)
2. [Prerequisites](#2-prerequisites)
3. [Quick Start — Local Development](#3-quick-start--local-development)
4. [Quick Start — Docker](#4-quick-start--docker)
5. [Architecture Overview](#5-architecture-overview)
6. [Feature Guide](#6-feature-guide)
   - [Law Chat — Simple Mode](#a-law-chat--simple-mode)
   - [Law Chat — Agentic Mode](#b-law-chat--agentic-mode)
   - [Deterministic Article Lookup](#c-deterministic-article-lookup)
   - [NIS2 Gap Analysis](#d-nis2-gap-analysis)
   - [Data Ingestion Pipelines](#e-data-ingestion-pipelines)
   - [Custom Graph Ingestion](#f-custom-graph-ingestion)
7. [API Endpoint Reference](#7-api-endpoint-reference)
8. [Environment Variables](#8-environment-variables)
9. [Data & Storage Layout](#9-data--storage-layout)
10. [Retrieval Tuning Guide](#10-retrieval-tuning-guide)
11. [Maintenance Scripts](#11-maintenance-scripts)
12. [Security Guidelines](#12-security-guidelines)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. What the Application Does

lawAI2 is a **legal AI Q&A and compliance platform** built for two core use-cases:

| Use-case | What you get |
|---|---|
| **Law Chat** | Ask anything about GDPR or NIS2 in natural language (Greek or English), get a cited, structured answer backed by a knowledge graph |
| **NIS2 Gap Analysis** | Upload your organisation's policy document and get a requirement-by-requirement compliance report with a status, notes, and an exportable table |

Key technical differentiators:
- **Knowledge-graph RAG** via [LightRAG](https://github.com/HKUDS/LightRAG) — entities and their relationships are stored as a graph, so the system can traverse connections, not just find similar passages.
- **Agentic multi-step retrieval** — if the first answer is insufficient, the system automatically generates follow-up queries and re-retrieves until the answer is complete.
- **Deterministic article lookup** — when the user asks for a specific article (e.g., "Article 25 of GDPR"), the system always retrieves the verbatim text chunk, bypassing probabilistic search.
- **Streaming responses** via Server-Sent Events (SSE) — tokens appear as they are generated; no waiting for the full response.
- **Two front-end UIs** at `http://localhost:8000` (chat) and `http://localhost:8000/nis2-gap` (gap analysis).

---

## 2. Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.10+** | Tested with 3.11 |
| **OpenAI API key** | Required for LLM inference and embeddings |
| **Neo4j** *(optional)* | Enables graph visualisation of ingested chunks |
| **Docker Desktop** *(optional)* | For containerised deployment |

You **do not** need a local GPU — all inference is done via the OpenAI API.

---

## 3. Quick Start — Local Development

### Step 1 — Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **requirements.txt** installs: `fastapi`, `uvicorn[standard]`, `chromadb`, `openai`, `neo4j`, `lightrag-hku`, `python-multipart`, `openpyxl`, `pypdf`, `python-docx`, `numpy`, `networkx`.

### Step 3 — Create a `.env` file

Create a file named `.env` in the project root:

```env
OPENAI_API_KEY=sk-...your-key...

# Optional — override defaults
LLM_MODEL=gpt-4.1
EMBED_MODEL=text-embedding-3-small
EMBED_DIM=1536

# Optional — point to a custom OpenAI-compatible endpoint
# OPENAI_BASE_URL=https://your-proxy/v1
```

> **Never commit `.env` to git.** It contains your API key.

### Step 4 — Start the server

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

### Step 5 — Open the UIs

| UI | URL |
|---|---|
| **Law Chat** | http://localhost:8000 |
| **NIS2 Gap Analysis** | http://localhost:8000/nis2-gap |
| **Health check** | http://localhost:8000/health |

A healthy `/health` response looks like:
```json
{"status": "healthy"}
```

---

## 4. Quick Start — Docker

```bash
# 1. Make sure .env exists with at least OPENAI_API_KEY
# 2. Build and start
docker compose up --build -d

# 3. Follow logs
docker compose logs -f lawai2

# 4. Stop
docker compose down
```

- App is at `http://localhost:8000`
- If Neo4j runs on your host machine, set `NEO4J_URI=neo4j://host.docker.internal:7687` in `.env`
- All data directories (`chroma_data`, `lightrag_data`, `chunks_output`, `nis2_gap_data`) are bind-mounted so data **survives** container rebuilds

See [DOCKER_HACKATHON.md](DOCKER_HACKATHON.md) for more details.

---

## 5. Architecture Overview

```
Browser
  │
  ├── GET  /              → static/index.html       (Chat UI)
  ├── GET  /nis2-gap      → static/nis2_gap.html    (Gap Analysis UI)
  │
  └── POST endpoints ──→ server.py (FastAPI)
                              │
                    ┌─────────┴──────────┐
                    │                    │
              LightRAGManager      ChromaDB client
              (knowledge graph)    (./chroma_data)
                    │
           ┌────────┴────────┐
           │                 │
      ./lightrag_data/   ./chunks_output/
        gdpr/              GDPR/
        nis2/              NIS2/
        merged/
```

**Runtime flow for a chat query:**

1. Request arrives at `POST /lightrag/chat/stream`
2. Query is optionally rephrased for better retrieval (`ENABLE_QUERY_REPHRASING=True`)
3. Law scope is determined (GDPR / NIS2 / MERGED)
4. **Initial LightRAG retrieval** fetches entities, relationships, and chunk passages
5. *(Agentic mode)* The LLM assesses whether the answer is sufficient; if not, it generates follow-up queries that are re-retrieved
6. **Deterministic article lookup** injects verbatim chunk excerpts when specific article numbers are detected
7. Final synthesis is streamed token-by-token to the browser

---

## 6. Feature Guide

### A. LawyerAI — Simple Mode

**LawyerAI** (`agent_mode=false`) is a **single-pass retrieval** that maximises context breadth.

- Retrieval knobs: `LIGHTRAG_SIMPLE_TOP_K=20`, `LIGHTRAG_SIMPLE_CHUNK_TOP_K=16`, `LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS=18000`
- Best for: exploratory questions, overviews, quick lookups
- Example prompt: *"What are the main obligations of a data controller under GDPR?"*

### B. LawyerAI Agentic Pro

**LawyerAI Agentic Pro** (`agent_mode=true`) runs a **multi-step reasoning loop**:

1. **Initial retrieval** with `LIGHTRAG_TOP_K=12` / `LIGHTRAG_CHUNK_TOP_K=10`
2. **Sufficiency assessment** — the LLM decides if the answer is complete or if gaps exist
3. **Follow-up plan** — up to `AGENTIC_MAX_FOLLOW_UP_QUERIES=3` targeted sub-queries are generated
4. **Follow-up retrieval** for each sub-query with narrower knobs (`LIGHTRAG_FOLLOWUP_TOP_K=8`)
5. **Final synthesis** that merges all retrieved evidence

> **When to use LawyerAI Agentic Pro:** complex legal questions requiring cross-article reasoning, "compare X with Y" queries, or any prompt where a single-pass answer feels incomplete.

**Exact article detection** is always active in agentic mode. Phrases like *"τι λέει το άρθρο 25"* or *"Article 30 of GDPR"* trigger deterministic lookup regardless of mode.

### C. Deterministic Article Lookup

When the system detects an article number in the query (accent-insensitive, works with Greek text), it **always** retrieves the exact chunk files for that article instead of relying purely on vector similarity.

- Endpoint: `POST /lightrag/articles/lookup`
- Request body: `{"law_name": "GDPR", "articles": [25, 30], "max_chunks_per_article": 3}`
- The retrieved excerpts are injected into the synthesis prompt with a mandatory verbatim-inclusion rule, preventing the LLM from paraphrasing away the exact legal text.

### D. NIS2 Gap Analysis

The gap analysis workflow evaluates your organisation's compliance against NIS2 requirements:

**How it works:**

1. Navigate to `http://localhost:8000/nis2-gap`
2. Upload a policy document (PDF, DOCX, or TXT)
3. Select the number of requirements to evaluate (default: 60, max: 220)
4. Click **Analyse** — the backend:
   - Extracts text from the uploaded document
   - Loads NIS2 requirements from the Excel template (`EAK-Gap-Analysis-Tool-FINAL (1).xlsx`)
   - Sends requirements in batches of `NIS2_BATCH_SIZE=15` to the LLM
   - For each requirement, assesses: *Compliant / Partially Compliant / Non-Compliant / Not Applicable*
5. Results stream back row-by-row via SSE (streaming endpoint) with a progress bar
6. The final report is saved under `./nis2_gap_data/reports/` and can be retrieved later

**Endpoints:**

| Endpoint | Description |
|---|---|
| `POST /nis2-gap/analyze` | Batch — waits for the full report, returns JSON |
| `POST /nis2-gap/analyze/stream` | Streaming — SSE events per batch, shows progress |
| `GET /nis2-gap/reports` | List all saved reports |
| `GET /nis2-gap/report/{report_id}` | Fetch a specific report |
| `POST /nis2-gap/report/{report_id}/items/{requirement_id}` | Update status/owner/notes for one item |

### E. Data Ingestion Pipelines

Before you can chat, the legal texts must be ingested into LightRAG's knowledge graph.

**Ingest pre-chunked law files** (GDPR and/or NIS2 chunks from `./chunks_output`):

```
POST /lightrag/ingest/stream
Body: {"laws": ["GDPR", "NIS2"], "reset": false}
```

- Streams SSE progress events as each chunk is processed
- Set `"reset": true` to wipe and re-ingest from scratch
- Neo4j visualisation (if enabled) marks each chunk with `status=done/error`

### F. Custom Graph Ingestion

Upload your own `.txt` or `.md` documents to create a private knowledge graph:

```
POST /lightrag/custom/ingest/stream
Form fields:
  - graph_name: string   (e.g. "my_company_policy")
  - files: file[]        (.txt or .md)
```

- Markdown files are **smart-chunked**: headers, article blocks, and paragraphs are split intelligently using `MARKDOWN_TARGET_CHARS=2200`
- Plain text is split by paragraphs with `TEXT_TARGET_CHARS=1800`
- Creates an isolated LightRAG store prefixed `USER_<GRAPH_NAME>`
- Query it by setting `law_name=USER_MY_COMPANY_POLICY` in the chat endpoint

---

## 7. API Endpoint Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/` | Chat UI (HTML) |
| `GET` | `/nis2-gap` | Gap Analysis UI (HTML) |
| `POST` | `/lightrag/chat/stream` | Main chat endpoint (SSE) |
| `POST` | `/lightrag/articles/lookup` | Deterministic article chunk retrieval |
| `POST` | `/lightrag/ingest/stream` | Ingest GDPR/NIS2 chunks (SSE) |
| `POST` | `/lightrag/custom/ingest/stream` | Ingest custom documents (SSE) |
| `GET` | `/lightrag/collections` | List available law collections |
| `POST` | `/nis2-gap/analyze` | NIS2 gap analysis (batch) |
| `POST` | `/nis2-gap/analyze/stream` | NIS2 gap analysis (streaming SSE) |
| `GET` | `/nis2-gap/reports` | List saved reports |
| `GET` | `/nis2-gap/report/{report_id}` | Get a report |
| `POST` | `/nis2-gap/report/{id}/items/{req_id}` | Update a report item |

**Chat request example:**
```json
POST /lightrag/chat/stream
{
  "message": "What does Article 25 of GDPR say?",
  "session_id": "abc-123",
  "law_name": "GDPR",
  "mode": "mix",
  "agent_mode": true
}
```

---

## 8. Environment Variables

### Required

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key |

### LLM & Embedding

| Variable | Default | Description |
|---|---|---|
| `LLM_MODEL` | `gpt-4.1` | Main LLM for synthesis |
| `LLM_MEMORY_MODEL` | *(same as LLM_MODEL)* | Model used for memory/context operations |
| `OCR_MODEL` | *(same as LLM_MODEL)* | Model used for OCR/vision tasks |
| `EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `EMBED_DIM` | `1536` | Embedding dimension (must match model) |
| `OPENAI_BASE_URL` | *(empty)* | Custom OpenAI-compatible base URL |

### Storage Paths

| Variable | Default | Description |
|---|---|---|
| `LIGHTRAG_WORK_DIR` | `./lightrag_data` | LightRAG vector/KV/graph stores |
| `CHUNKS_BASE_DIR` | `./chunks_output` | Pre-chunked source text files |
| `CHROMA_PATH` | `./chroma_data` | ChromaDB persistent store |

### Retrieval Tuning

| Variable | Default | Purpose |
|---|---|---|
| `LIGHTRAG_TOP_K` | `12` | Entity/relationship top-k (agentic initial) |
| `LIGHTRAG_CHUNK_TOP_K` | `10` | Chunk top-k (agentic initial) |
| `LIGHTRAG_MAX_TOTAL_TOKENS` | `12000` | Max context tokens (agentic initial) |
| `LIGHTRAG_SIMPLE_TOP_K` | `20` | Entity/relationship top-k (simple mode) |
| `LIGHTRAG_SIMPLE_CHUNK_TOP_K` | `16` | Chunk top-k (simple mode) |
| `LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS` | `18000` | Max context tokens (simple mode) |
| `LIGHTRAG_FOLLOWUP_TOP_K` | `8` | Entity/relationship top-k (follow-up) |
| `LIGHTRAG_FOLLOWUP_CHUNK_TOP_K` | `4` | Chunk top-k (follow-up) |
| `LIGHTRAG_FOLLOWUP_MAX_TOTAL_TOKENS` | `8000` | Max context tokens (follow-up) |
| `AGENTIC_MAX_FOLLOW_UP_QUERIES` | `3` | Max follow-up sub-queries per agentic turn |

### NIS2 Gap Analysis

| Variable | Default | Description |
|---|---|---|
| `NIS2_GAP_TOOL_PATH` | `./EAK-Gap-Analysis-Tool-FINAL (1).xlsx` | Source requirements template |
| `NIS2_GAP_DATA_DIR` | `./nis2_gap_data` | Root for uploads and reports |
| `NIS2_MAX_REQUIREMENTS_DEFAULT` | `60` | Default number of requirements to evaluate |
| `NIS2_MAX_REQUIREMENTS_LIMIT` | `220` | Hard cap on requirements per request |
| `NIS2_BATCH_SIZE` | `15` | Requirements per LLM batch call |

### Neo4j *(optional)*

| Variable | Default |
|---|---|
| `NEO4J_URI` | `neo4j://localhost:7687` |
| `NEO4J_USERNAME` | `neo4j` |
| `NEO4J_PASSWORD` | `password` |
| `NEO4J_DATABASE` | `neo4j` |

---

## 9. Data & Storage Layout

```
./chroma_data/           — ChromaDB persistent files
./lightrag_data/
    gdpr/                — LightRAG store for GDPR
    nis2/                — LightRAG store for NIS2
    merged/              — LightRAG store for cross-law queries
    user_uploads/        — Stores for user-uploaded custom graphs
./chunks_output/
    GDPR/                — Pre-chunked GDPR text files (chunk_0001.txt …)
    NIS2/                — Pre-chunked NIS2 text files
./data/
    GDPR/                — Raw GDPR source documents
    NIS2/                — Raw NIS2 source documents
./nis2_gap_data/
    uploads/             — Uploaded policy documents (may contain sensitive data)
    reports/             — Generated gap analysis reports (JSON)
./static/
    index.html           — Chat UI
    nis2_gap.html        — Gap Analysis UI
```

> **Important:** Back up `./lightrag_data`, `./chroma_data`, and `./nis2_gap_data/reports` before re-ingesting or switching embedding models. These directories are the sole persistent state of the application.

---

## 10. Retrieval Tuning Guide

### Latency vs. Quality tradeoff

| Parameter | ↑ Higher = | ↓ Lower = |
|---|---|---|
| `TOP_K` | More entity/relationship context | Less context, faster |
| `CHUNK_TOP_K` | More verbatim text passages | Fewer passages, faster |
| `MAX_TOTAL_TOKENS` | Larger context window to LLM | Cheaper, faster |

### Practical recommendations

- **Simple mode** defaults are intentionally higher for broad exploratory queries — keep them there unless cost is a concern.
- **Agentic initial** defaults are moderate — the system compensates with follow-up queries.
- **Follow-up** defaults are conservative — they add quality in targeted bursts without blowing up token cost.
- After switching `EMBED_MODEL`, always run `reembed_lightrag_openai.py` before querying (see §11).

### Note on Reranker

> **Recommended but intentionally omitted:** LightRAG natively supports reranker models such as [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) or Jina rerankers. When enabled, a reranker re-scores the retrieved passages just before LLM synthesis, significantly improving result relevance — especially for `"mix"` mode queries.
>
> A reranker was **deliberately not included** in this deployment to keep the Docker image small and runnable on any machine without GPU requirements. Adding a GPU-backed reranker would increase the image size by several GB and would require hardware not available in all target environments.
>
> **To enable it locally** (if you have the resources): configure `LIGHTRAG_RERANKER_MODEL` in your `.env` with a HuggingFace model name or a Jina API endpoint, then restart the server. Using `"mix"` mode as the default query mode is recommended when a reranker is active.

### MERGED mode routing

In MERGED mode the system uses **BM25 keyword scoring** to determine whether a query is more GDPR-heavy or NIS2-heavy and routes accordingly. To get clean single-law answers in MERGED mode, include the law name explicitly:
- *"What does **GDPR** say about data portability?"* → routed to GDPR store
- *"What does **NIS2** require for incident reporting?"* → routed to NIS2 store

---

## 11. Maintenance Scripts

### `reembed_lightrag_openai.py` — Re-compute LightRAG embeddings

Use this when you switch `EMBED_MODEL` or `EMBED_DIM`. It updates `vdb_chunks.json`, `vdb_entities.json`, and `vdb_relationships.json` **in-place** without re-running full ingestion.

```bash
# Full re-embed all stores
python reembed_lightrag_openai.py --work-dir ./lightrag_data --model text-embedding-3-small

# Repair mode — convert legacy list-based vectors to compressed base64 format (no API calls)
python reembed_lightrag_openai.py --work-dir ./lightrag_data --repair-only
```

> **Repair mode** is essential after migrating from an old version where vectors were stored as raw float lists instead of `zlib(float16)` compressed base64.

### `chunking_script.py` — Re-chunk source documents

Regenerates `./chunks_output` from `./data` if the source documents change.

### `merger.py` — Build the MERGED corpus

Merges GDPR and NIS2 chunk outputs for the cross-law query store.

---

## 12. Security Guidelines

- **Never commit `.env`** — it contains your API key. Add it to `.gitignore`.
- **Rotate your API key** immediately if it appears in logs, screenshots, or terminal output.
- **CORS is open (`allow_origins=["*"]`)** — acceptable for local/hackathon use, **not for internet-exposed production**.
- **Uploaded policy documents** may contain sensitive organisational data. Define a retention and access policy for `./nis2_gap_data/uploads` and `./nis2_gap_data/reports`.
- Use a reverse proxy (nginx, Caddy) with HTTPS and authentication before any public deployment.

---

## 13. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Server starts but chat returns LLM error | Missing or invalid `OPENAI_API_KEY` | Check `.env`; confirm the key is valid |
| `TypeError: ... not 'list'` during vector similarity | Legacy list-format vectors in `vdb_*.json` | Run `reembed_lightrag_openai.py --repair-only` |
| Chat answer quality degrades after model change | Embeddings mismatch stored vectors | Run `reembed_lightrag_openai.py` to re-embed |
| NIS2 gap analysis returns no results | Template file not found | Check `NIS2_GAP_TOOL_PATH` points to the `.xlsx` file |
| Ingestion completes but chat finds nothing | Wrong `CHUNKS_BASE_DIR` or `LIGHTRAG_WORK_DIR` | Verify env vars match actual directory paths |
| First request is slow when OPENAI_API_KEY is set | LightRAG probes embedding dim on first call | Expected behaviour — subsequent requests are fast |
| Neo4j errors at startup | NEO4J_URI unreachable | Safe to ignore — Neo4j is optional; app continues |
- API layer: FastAPI app in server.py.
- Retrieval stores:
  - ChromaDB persistent client in ./chroma_data.
  - LightRAG working stores in ./lightrag_data.
- Source corpus/chunks:
  - Input corpora under ./data.
  - Pre-chunked text under ./chunks_output.
- Optional graph visualization backend:
  - Neo4j connection via NEO4J_URI.
- LLM and embeddings:
  - OpenAI-compatible API via OPENAI_API_KEY and optional OPENAI_BASE_URL.

High-level runtime flow:
1. Request arrives to FastAPI endpoint.
2. Query may be rephrased and routed by law scope.
3. Initial LightRAG retrieval runs.
4. If insufficient, agentic assessment triggers follow-up retrieval.
5. Deterministic article lookup can inject exact chunk excerpts.
6. Final synthesis streams to client.

## 3) Main Functional Domains
### A) Law Chat (LightRAG)
- Endpoint: POST /lightrag/chat/stream
- Modes:
  - Simple mode (agent_mode=false): broader one-pass retrieval.
  - Agentic mode (agent_mode=true): sufficiency check, follow-up plan, final synthesis.
- Supports laws: GDPR, NIS2, MERGED.

### B) Deterministic Article Lookup
- Endpoint: POST /lightrag/articles/lookup
- Used to force article-specific evidence retrieval from chunk files.
- Especially useful for exact legal text questions.

### C) Ingestion Pipelines
- Law ingestion (existing chunks): POST /lightrag/ingest/stream
- Custom graph ingestion (uploaded .txt/.md): POST /lightrag/custom/ingest/stream

### D) NIS2 Gap Analysis
- Batch endpoint: POST /nis2-gap/analyze
- Streaming endpoint: POST /nis2-gap/analyze/stream
- Report endpoints:
  - GET /nis2-gap/reports
  - GET /nis2-gap/report/{report_id}
  - POST /nis2-gap/report/{report_id}/items/{requirement_id}

## 4) Data and Storage Layout
Persistent directories:
- ./chroma_data: Chroma local DB files.
- ./lightrag_data: LightRAG vector/kv/graph stores.
- ./chunks_output: chunk text files by law/collection.
- ./nis2_gap_data/reports: generated NIS2 reports.
- ./nis2_gap_data/uploads: uploaded policy files used for analysis.

Static and reference assets:
- ./static: frontend HTML pages.
- ./EAK-Gap-Analysis-Tool-FINAL (1).xlsx: NIS2 template source.

Operational guideline:
- Treat these folders as stateful assets.
- Back them up before major re-ingestion or model-switch operations.

## 5) Environment Variables (Operationally Important)
Required in practice:
- OPENAI_API_KEY: API key for LLM and embedding calls.

Commonly tuned variables:
- LLM_MODEL (default in code: gpt-5.1)
- LLM_MEMORY_MODEL
- OCR_MODEL
- EMBED_MODEL (default text-embedding-3-small)
- EMBED_DIM (default 1536)
- LIGHTRAG_WORK_DIR (default ./lightrag_data)
- CHUNKS_BASE_DIR (default ./chunks_output)
- CHROMA_PATH (default ./chroma_data)

Neo4j optional:
- NEO4J_URI
- NEO4J_USERNAME
- NEO4J_PASSWORD
- NEO4J_DATABASE

Retrieval tuning knobs:
- LIGHTRAG_TOP_K
- LIGHTRAG_CHUNK_TOP_K
- LIGHTRAG_MAX_TOTAL_TOKENS
- LIGHTRAG_SIMPLE_TOP_K
- LIGHTRAG_SIMPLE_CHUNK_TOP_K
- LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS
- LIGHTRAG_FOLLOWUP_TOP_K
- LIGHTRAG_FOLLOWUP_CHUNK_TOP_K
- LIGHTRAG_FOLLOWUP_MAX_TOTAL_TOKENS

NIS2 controls:
- NIS2_GAP_TOOL_PATH
- NIS2_GAP_DATA_DIR
- NIS2_MAX_REQUIREMENTS_DEFAULT
- NIS2_MAX_REQUIREMENTS_LIMIT
- NIS2_BATCH_SIZE

## 6) Runbook - Local Development
Recommended sequence:
1. Create and activate virtual environment.
2. Install dependencies from requirements.txt.
3. Configure .env with API key and model values.
4. Start API server:
   uvicorn server:app --host 0.0.0.0 --port 8000
5. Open:
   - http://localhost:8000
   - http://localhost:8000/nis2-gap

Health check:
- GET /health should return status=healthy.

## 7) Runbook - Docker (Hackathon)
Files already added for containerization:
- Dockerfile
- docker-compose.yml
- .dockerignore
- DOCKER_HACKATHON.md

Standard start:
- docker compose up --build -d

Guidelines:
- Keep .env out of git and out of screenshots.
- If Neo4j runs on host machine, use host.docker.internal in NEO4J_URI.
- Verify readiness with:
  - docker compose logs -f lawai2
  - GET /health

## 8) Analytical Guidelines for Retrieval Quality
### Query quality
- Prefer explicit law context in user prompts where possible (GDPR vs NIS2).
- For article questions, include article numbers in prompt text.

### Agentic behavior
- Use agent_mode=true for complex legal questions where first-pass coverage may be incomplete.
- Use simple mode for low-latency exploratory queries.

### Exact article behavior
- Deterministic article lookup is most reliable when article IDs are explicitly present.
- For range/list requests, the system attempts missing-article follow-up retrieval.

### Scope isolation in MERGED mode
- Avoid mixed-law wording unless comparative answer is desired.
- If only GDPR is needed, mention GDPR explicitly to reduce cross-law bleed.

## 9) Performance and Cost Guidelines
Latency/cost tradeoff principles:
- Higher top_k and chunk_top_k increase recall but add latency and token cost.
- Follow-up retrieval adds quality but may increase response time significantly.

Suggested tuning strategy:
1. Keep simple mode defaults slightly higher for broad initial context.
2. Keep follow-up settings conservative to control cost.
3. Increase follow-up depth only for demonstrably insufficient answers.
4. Re-evaluate after changing embedding model or corpus.

## 10) Security and Compliance Guidelines
Secrets handling:
- Never commit .env or API keys.
- Rotate keys if they appear in logs, screenshots, or shared terminal output.

Data handling:
- Uploaded policy files may contain sensitive company data.
- Define retention policy for ./nis2_gap_data/uploads and reports.
- Restrict CORS and auth before production deployment.

Current risk notes:
- CORS is configured permissively (allow_origins=[*]).
- This is acceptable for hackathon/demo, not for production internet exposure.

## 11) Troubleshooting Matrix
Symptom: Server starts but chat fails with LLM errors
- Check OPENAI_API_KEY and OPENAI_BASE_URL.
- Confirm model names are valid for your provider.

Symptom: LightRAG query quality degrades after model changes
- Ensure embedding model and stored vectors are compatible.
- Re-embed or re-ingest if embedding dimensions/model changed.

Symptom: No deterministic article hits
- Verify chunk files exist for target law in ./chunks_output.
- Confirm article number exists in corpus text.

Symptom: NIS2 analysis returns no usable content
- Validate file extraction quality (pdf/docx/txt/md).
- Confirm template path is correct and workbook can be loaded.

Symptom: Docker app cannot reach Neo4j on host
- Use NEO4J_URI=neo4j://host.docker.internal:7687.

## 12) API Surface Summary (High Value Endpoints)
- GET /health
- GET /settings
- GET /collections
- POST /lightrag/chat/stream
- POST /lightrag/articles/lookup
- POST /lightrag/ingest/stream
- POST /lightrag/custom/ingest/stream
- POST /chat/stream
- POST /chat/image
- GET /nis2-gap/template
- POST /nis2-gap/analyze
- POST /nis2-gap/analyze/stream
- GET /nis2-gap/reports
- GET /nis2-gap/report/{report_id}

## 13) Hackathon Demo Guidelines
Pre-demo checklist:
1. Verify .env exists and key is valid.
2. Verify /health and /settings.
3. Run one GDPR article query and one NIS2 gap-analysis sample.
4. Confirm persisted storage folders are mounted and writable.
5. Keep one fallback demo dataset ready.

Live-demo script recommendation:
1. Start with / endpoint and ask a scoped GDPR question.
2. Show agentic follow-up behavior on a harder question.
3. Open /nis2-gap and run streaming analysis on sample policy docs.
4. Show generated report retrieval endpoint.

## 14) Handoff and Maintenance Guidelines
For teammates/judges:
- Share repository without secrets.
- Include .env.example (sanitized) if needed.
- Prefer Docker path for reproducibility.

For maintainers:
- Record any model/config changes in release notes.
- Re-test article lookup and merged scope after prompt or retrieval tuning.
- Keep dependency list in requirements.txt synchronized with imports.

## 15) Known Constraints
- Single-process Uvicorn default is suitable for demos; production may need Gunicorn/Uvicorn workers.
- No authentication/authorization layer is defined for API endpoints.
- Open CORS policy is intentionally permissive for development.

---
If you need a stricter production README variant, add a separate OPERATIONS.md with environment hardening, auth, observability, and backup/restore procedures.
