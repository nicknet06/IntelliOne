# LawyerAI — Νομικός Βοηθός AI

> **FastAPI εφαρμογή AI για συμμόρφωση με GDPR και NIS2**, που συνδυάζει ανάκτηση γνωσιακού γράφου μέσω LightRAG, agentic πολυβηματική συλλογιστική και αυτοματοποιημένη ανάλυση κενών (gap analysis) NIS2.

---

## Πίνακας Περιεχομένων

1. [Τι κάνει η εφαρμογή](#1-τι-κάνει-η-εφαρμογή)
2. [Προαπαιτούμενα](#2-προαπαιτούμενα)
3. [Γρήγορη Εκκίνηση — Τοπικά](#3-γρήγορη-εκκίνηση--τοπικά)
4. [Γρήγορη Εκκίνηση — Docker](#4-γρήγορη-εκκίνηση--docker)
5. [Επισκόπηση Αρχιτεκτονικής](#5-επισκόπηση-αρχιτεκτονικής)
6. [Οδηγός Λειτουργιών](#6-οδηγός-λειτουργιών)
   - [Νομική Συνομιλία — Απλή Λειτουργία](#α-νομική-συνομιλία--απλή-λειτουργία)
   - [Νομική Συνομιλία — Agentic Λειτουργία](#β-νομική-συνομιλία--agentic-λειτουργία)
   - [Αναζήτηση Ακριβούς Κειμένου Άρθρων](#γ-αναζήτηση-ακριβούς-κειμένου-άρθρων)
   - [Ανάλυση Κενών NIS2](#δ-ανάλυση-κενών-nis2)
   - [Pipelines Εισαγωγής Δεδομένων](#ε-pipelines-εισαγωγής-δεδομένων)
   - [Custom Graph Ingestion](#στ-custom-graph-ingestion)
7. [Αναφορά API Endpoints](#7-αναφορά-api-endpoints)
8. [Μεταβλητές Περιβάλλοντος](#8-μεταβλητές-περιβάλλοντος)
9. [Διάταξη Δεδομένων και Αποθήκευσης](#9-διάταξη-δεδομένων-και-αποθήκευσης)
10. [Οδηγός Ρύθμισης Ανάκτησης](#10-οδηγός-ρύθμισης-ανάκτησης)
11. [Scripts Συντήρησης](#11-scripts-συντήρησης)
12. [Οδηγίες Ασφάλειας](#12-οδηγίες-ασφάλειας)
13. [Αντιμετώπιση Προβλημάτων](#13-αντιμετώπιση-προβλημάτων)

---

## 1. Τι κάνει η εφαρμογή

Το lawAI2 είναι μια **πλατφόρμα AI για νομικές ερωτήσεις και συμμόρφωση**, σχεδιασμένη για δύο βασικές χρήσεις:

| Χρήση | Τι παίρνεις |
|---|---|
| **Νομική Συνομιλία** | Ρώτα οτιδήποτε για GDPR ή NIS2 σε φυσική γλώσσα (Ελληνικά ή Αγγλικά) και λάβε τεκμηριωμένη, δομημένη απάντηση από γνωσιακό γράφο |
| **Ανάλυση Κενών NIS2** | Ανέβασε το εταιρικό σου policy document και λάβε αναφορά συμμόρφωσης ανά απαίτηση (Συμμορφωμένο / Μερικώς / Μη Συμμορφωμένο) |

**Βασικά τεχνικά χαρακτηριστικά:**

- **Knowledge-graph RAG** μέσω [LightRAG](https://github.com/HKUDS/LightRAG) — οντότητες και σχέσεις αποθηκεύονται σε γράφο, οπότε το σύστημα διασχίζει συνδέσεις, όχι μόνο εντοπίζει παρόμοια αποσπάσματα.
- **Agentic πολυβηματική ανάκτηση** — αν η πρώτη απάντηση δεν επαρκεί, το σύστημα δημιουργεί αυτόματα follow-up ερωτήματα και ανακτά εκ νέου μέχρι η απάντηση να είναι πλήρης.
- **Αναζήτηση ακριβούς κειμένου άρθρων** — όταν ο χρήστης ζητά συγκεκριμένο άρθρο (π.χ. "Άρθρο 25 GDPR"), το σύστημα ανακτά πάντα το αυτούσιο κείμενο, παρακάμπτοντας την πιθανολογική αναζήτηση.
- **Streaming απαντήσεων** μέσω Server-Sent Events (SSE) — τα tokens εμφανίζονται καθώς παράγονται· δεν χρειάζεται αναμονή για ολόκληρη την απάντηση.
- **Δύο γραφικές διεπαφές** στο `http://localhost:8000` (συνομιλία) και `http://localhost:8000/nis2-gap` (ανάλυση κενών).

---

## 2. Προαπαιτούμενα

| Απαίτηση | Σημείωση |
|---|---|
| **Python 3.10+** | Δοκιμάστηκε με 3.11 |
| **OpenAI API key** | Απαραίτητο για LLM και embeddings |
| **Neo4j** *(προαιρετικό)* | Για γραφική απεικόνιση του γνωσιακού γράφου |
| **Docker Desktop** *(προαιρετικό)* | Για containerised deployment |

**Δεν** χρειάζεσαι τοπική GPU — όλη η επεξεργασία γίνεται μέσω OpenAI API.

---

## 3. Γρήγορη Εκκίνηση — Τοπικά

### Βήμα 1 — Δημιουργία και ενεργοποίηση virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### Βήμα 2 — Εγκατάσταση εξαρτήσεων

```bash
pip install -r requirements.txt
```

> Το **requirements.txt** εγκαθιστά: `fastapi`, `uvicorn[standard]`, `chromadb`, `openai`, `neo4j`, `lightrag-hku`, `python-multipart`, `openpyxl`, `pypdf`, `python-docx`, `numpy`, `networkx`.

### Βήμα 3 — Δημιουργία αρχείου `.env`

Δημιούργησε ένα αρχείο `.env` στο root του project:

```env
OPENAI_API_KEY=sk-...το κλειδί σου...

# Προαιρετικά — αλλαγή ορισμών
LLM_MODEL=gpt-4.1
EMBED_MODEL=text-embedding-3-small
EMBED_DIM=1536

# Προαιρετικό — custom OpenAI-compatible endpoint
# OPENAI_BASE_URL=https://your-proxy/v1
```

> **Μην κάνεις ποτέ commit το `.env` στο git.** Περιέχει το API key σου.

### Βήμα 4 — Εκκίνηση server

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

### Βήμα 5 — Άνοιξε τις διεπαφές

| Διεπαφή | URL |
|---|---|
| **Νομική Συνομιλία** | http://localhost:8000 |
| **Ανάλυση Κενών NIS2** | http://localhost:8000/nis2-gap |
| **Health check** | http://localhost:8000/health |

Μια υγιής απάντηση από `/health`:
```json
{"status": "healthy"}
```

---

## 4. Γρήγορη Εκκίνηση — Docker

```bash
# 1. Βεβαιώσου ότι υπάρχει αρχείο .env με τουλάχιστον OPENAI_API_KEY
# 2. Build και εκκίνηση
docker compose up --build -d

# 3. Παρακολούθηση logs
docker compose logs -f lawai2

# 4. Διακοπή
docker compose down
```

- Η εφαρμογή είναι στο `http://localhost:8000`
- Αν το Neo4j τρέχει στον host, ορίστε `NEO4J_URI=neo4j://host.docker.internal:7687` στο `.env`
- Όλοι οι φάκελοι δεδομένων (`chroma_data`, `lightrag_data`, `chunks_output`, `nis2_gap_data`) είναι bind-mounted και τα δεδομένα **επιβιώνουν** μετά από rebuild

Δες [DOCKER_HACKATHON.md](DOCKER_HACKATHON.md) για περισσότερες λεπτομέρειες.

---

## 5. Επισκόπηση Αρχιτεκτονικής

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
              (γνωσιακός γράφος)   (./chroma_data)
                    │
           ┌────────┴────────┐
           │                 │
      ./lightrag_data/   ./chunks_output/
        gdpr/              GDPR/
        nis2/              NIS2/
        merged/
```

**Ροή εκτέλεσης για chat query:**

1. Αίτημα φτάνει στο `POST /lightrag/chat/stream`
2. Το query αναδιατυπώνεται προαιρετικά για βελτίωση ανάκτησης
3. Καθορίζεται το law scope (GDPR / NIS2 / MERGED)
4. **Αρχική LightRAG ανάκτηση** — εντοπισμός οντοτήτων, σχέσεων και αποσπασμάτων
5. *(Agentic mode)* Ο LLM αξιολογεί αν η απάντηση επαρκεί· αν όχι, παράγει follow-up ερωτήματα
6. **Αναζήτηση ακριβούς κειμένου άρθρων** ενεργοποιείται αν εντοπιστούν αριθμοί άρθρων
7. Η τελική σύνθεση γίνεται stream token-by-token στο browser

---

## 6. Οδηγός Λειτουργιών

### Α. LawyerAI — Απλή Λειτουργία

**Το LawyerAI** (`agent_mode=false`) κάνει **single-pass ανάκτηση** με μεγιστοποίηση του πλάτους context.

- Knobs ανάκτησης: `LIGHTRAG_SIMPLE_TOP_K=20`, `LIGHTRAG_SIMPLE_CHUNK_TOP_K=16`, `LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS=18000`
- Ιδανική για: εξερευνητικές ερωτήσεις, επισκοπήσεις, γρήγορες αναζητήσεις
- Παράδειγμα prompt: *"Ποιες είναι οι βασικές υποχρεώσεις ενός υπεύθυνου επεξεργασίας δεδομένων στο GDPR;"*

### Β. LawyerAI Agentic Pro

**Το LawyerAI Agentic Pro** (`agent_mode=true`) τρέχει ένα **πολυβηματικό βρόχο συλλογιστικής**:

1. **Αρχική ανάκτηση** με `LIGHTRAG_TOP_K=12` / `LIGHTRAG_CHUNK_TOP_K=10`
2. **Αξιολόγηση επάρκειας** — ο LLM αποφασίζει αν η απάντηση είναι πλήρης ή αν υπάρχουν κενά
3. **Σχέδιο follow-up** — δημιουργούνται έως `AGENTIC_MAX_FOLLOW_UP_QUERIES=3` στοχευμένα υπο-ερωτήματα
4. **Follow-up ανάκτηση** για κάθε υπο-ερώτημα με πιο συντηρητικούς knobs
5. **Τελική σύνθεση** που συγχωνεύει όλα τα αποδείξεις που ανακτήθηκαν

> **Πότε να χρησιμοποιείς LawyerAI Agentic Pro:** σύνθετες νομικές ερωτήσεις που απαιτούν cross-article συλλογιστική, ερωτήματα σύγκρισης, ή όταν μια single-pass απάντηση φαίνεται ελλιπής.

**Η αποδοτικοποιημένη αναζήτηση άρθρων** είναι πάντα ενεργή στο agentic mode. Φράσεις όπως *"τι λέει το άρθρο 25"* ή *"Article 30 of GDPR"* ενεργοποιούν deterministic lookup ανεξαρτήτως του mode.

### Γ. Αναζήτηση Ακριβούς Κειμένου Άρθρων

Όταν το σύστημα εντοπίζει αριθμό άρθρου στο query (χωρίς ευαισθησία σε τόνους, λειτουργεί και με Ελληνικό κείμενο), **πάντα** ανακτά τα ακριβή chunk files για εκείνο το άρθρο αντί να βασίζεται αποκλειστικά σε vector similarity.

- Endpoint: `POST /lightrag/articles/lookup`
- Παράδειγμα request: `{"law_name": "GDPR", "articles": [25, 30], "max_chunks_per_article": 3}`
- Τα ανακτηθέντα αποσπάσματα εισάγονται στο synthesis prompt με υποχρεωτικό κανόνα word-for-word συμπερίληψης, εμποδίζοντας τον LLM να παραφράσει το ακριβές νομικό κείμενο.

### Δ. Ανάλυση Κενών NIS2

Η ροή ανάλυσης κενών αξιολογεί τη συμμόρφωση του οργανισμού σου με τις απαιτήσεις NIS2:

**Πώς λειτουργεί:**

1. Πηγαίνεις στο `http://localhost:8000/nis2-gap`
2. Ανεβάζεις το policy document του οργανισμού σου (PDF, DOCX ή TXT)
3. Επιλέγεις τον αριθμό απαιτήσεων προς αξιολόγηση (default: 60, max: 220)
4. Πατάς **Αναλύω** — το backend:
   - Εξάγει κείμενο από το ανεβασμένο αρχείο
   - Φορτώνει τις απαιτήσεις NIS2 από το Excel template (`EAK-Gap-Analysis-Tool-FINAL (1).xlsx`)
   - Στέλνει απαιτήσεις σε batches των `NIS2_BATCH_SIZE=15` στον LLM
   - Για κάθε απαίτηση αξιολογεί: *Συμμορφωμένο / Μερικώς Συμμορφωμένο / Μη Συμμορφωμένο / Μη Εφαρμόσιμο*
5. Τα αποτελέσματα στέλνονται row-by-row μέσω SSE (streaming endpoint) με progress bar
6. Η τελική αναφορά αποθηκεύεται στο `./nis2_gap_data/reports/` και μπορεί να ανακτηθεί αργότερα

**Endpoints:**

| Endpoint | Περιγραφή |
|---|---|
| `POST /nis2-gap/analyze` | Batch — περιμένει πλήρη αναφορά, επιστρέφει JSON |
| `POST /nis2-gap/analyze/stream` | Streaming — SSE events ανά batch, εμφανίζει πρόοδο |
| `GET /nis2-gap/reports` | Λίστα αποθηκευμένων αναφορών |
| `GET /nis2-gap/report/{report_id}` | Ανάκτηση συγκεκριμένης αναφοράς |
| `POST /nis2-gap/report/{report_id}/items/{requirement_id}` | Ενημέρωση status/owner/notes για ένα στοιχείο |

### Ε. Pipelines Εισαγωγής Δεδομένων

Πριν μπορέσεις να κάνεις chat, τα νομικά κείμενα πρέπει να εισαχθούν στον γνωσιακό γράφο του LightRAG.

**Εισαγωγή pre-chunked αρχείων νόμων** (chunks GDPR και/ή NIS2 από `./chunks_output`):

```
POST /lightrag/ingest/stream
Body: {"laws": ["GDPR", "NIS2"], "reset": false}
```

- Στέλνει SSE events προόδου καθώς γίνεται επεξεργασία κάθε chunk
- Ορίστε `"reset": true` για πλήρη διαγραφή και επαναεισαγωγή από την αρχή
- Η Neo4j visualisation (αν είναι ενεργοποιημένη) σηματοδοτεί κάθε chunk ως `status=done/error`

### ΣΤ. Custom Graph Ingestion

Ανέβασε τα δικά σου αρχεία `.txt` ή `.md` για να φτιάξεις ιδιωτικό γνωσιακό γράφο:

```
POST /lightrag/custom/ingest/stream
Form fields:
  - graph_name: string   (π.χ. "my_company_policy")
  - files: file[]        (.txt ή .md)
```

- Τα Markdown αρχεία τεμαχίζονται **έξυπνα**: headers, blocks άρθρων και παράγραφοι διαχωρίζονται με `MARKDOWN_TARGET_CHARS=2200`
- Τα plain text αρχεία τεμαχίζονται ανά παράγραφο με `TEXT_TARGET_CHARS=1800`
- Δημιουργείται απομονωμένο LightRAG store με prefix `USER_<GRAPH_NAME>`
- Ρώτα το ορίζοντας `law_name=USER_MY_COMPANY_POLICY` στο chat endpoint

---

## 7. Αναφορά API Endpoints

| Μέθοδος | Path | Περιγραφή |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/` | Chat UI (HTML) |
| `GET` | `/nis2-gap` | Gap Analysis UI (HTML) |
| `POST` | `/lightrag/chat/stream` | Κύριο chat endpoint (SSE) |
| `POST` | `/lightrag/articles/lookup` | Αναζήτηση ακριβούς κειμένου άρθρων |
| `POST` | `/lightrag/ingest/stream` | Εισαγωγή GDPR/NIS2 chunks (SSE) |
| `POST` | `/lightrag/custom/ingest/stream` | Εισαγωγή custom εγγράφων (SSE) |
| `GET` | `/lightrag/collections` | Λίστα διαθέσιμων law collections |
| `POST` | `/nis2-gap/analyze` | Ανάλυση κενών NIS2 (batch) |
| `POST` | `/nis2-gap/analyze/stream` | Ανάλυση κενών NIS2 (streaming SSE) |
| `GET` | `/nis2-gap/reports` | Λίστα αποθηκευμένων αναφορών |
| `GET` | `/nis2-gap/report/{report_id}` | Ανάκτηση αναφοράς |
| `POST` | `/nis2-gap/report/{id}/items/{req_id}` | Ενημέρωση στοιχείου αναφοράς |

**Παράδειγμα chat request:**
```json
POST /lightrag/chat/stream
{
  "message": "Τι λέει το άρθρο 25 του GDPR;",
  "session_id": "abc-123",
  "law_name": "GDPR",
  "mode": "mix",
  "agent_mode": true
}
```

---

## 8. Μεταβλητές Περιβάλλοντος

### Απαραίτητες

| Μεταβλητή | Περιγραφή |
|---|---|
| `OPENAI_API_KEY` | Το OpenAI API key σου |

### LLM & Embedding

| Μεταβλητή | Default | Περιγραφή |
|---|---|---|
| `LLM_MODEL` | `gpt-4.1` | Κύριο LLM για σύνθεση |
| `LLM_MEMORY_MODEL` | *(ίδιο με LLM_MODEL)* | Μοντέλο για memory/context operations |
| `OCR_MODEL` | *(ίδιο με LLM_MODEL)* | Μοντέλο για OCR/vision tasks |
| `EMBED_MODEL` | `text-embedding-3-small` | Μοντέλο embeddings |
| `EMBED_DIM` | `1536` | Διάσταση embeddings (πρέπει να ταιριάζει με το μοντέλο) |
| `OPENAI_BASE_URL` | *(κενό)* | Custom OpenAI-compatible base URL |

### Paths Αποθήκευσης

| Μεταβλητή | Default | Περιγραφή |
|---|---|---|
| `LIGHTRAG_WORK_DIR` | `./lightrag_data` | LightRAG vector/KV/graph stores |
| `CHUNKS_BASE_DIR` | `./chunks_output` | Pre-chunked αρχεία πηγαίου κειμένου |
| `CHROMA_PATH` | `./chroma_data` | ChromaDB persistent store |

### Ρύθμιση Ανάκτησης

| Μεταβλητή | Default | Σκοπός |
|---|---|---|
| `LIGHTRAG_TOP_K` | `12` | Entity/relationship top-k (agentic αρχικό) |
| `LIGHTRAG_CHUNK_TOP_K` | `10` | Chunk top-k (agentic αρχικό) |
| `LIGHTRAG_MAX_TOTAL_TOKENS` | `12000` | Max tokens context (agentic αρχικό) |
| `LIGHTRAG_SIMPLE_TOP_K` | `20` | Entity/relationship top-k (απλή λειτουργία) |
| `LIGHTRAG_SIMPLE_CHUNK_TOP_K` | `16` | Chunk top-k (απλή λειτουργία) |
| `LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS` | `18000` | Max tokens context (απλή λειτουργία) |
| `LIGHTRAG_FOLLOWUP_TOP_K` | `8` | Entity/relationship top-k (follow-up) |
| `LIGHTRAG_FOLLOWUP_CHUNK_TOP_K` | `4` | Chunk top-k (follow-up) |
| `LIGHTRAG_FOLLOWUP_MAX_TOTAL_TOKENS` | `8000` | Max tokens context (follow-up) |
| `AGENTIC_MAX_FOLLOW_UP_QUERIES` | `3` | Max follow-up υπο-ερωτήματα ανά agentic γύρο |

### Ανάλυση Κενών NIS2

| Μεταβλητή | Default | Περιγραφή |
|---|---|---|
| `NIS2_GAP_TOOL_PATH` | `./EAK-Gap-Analysis-Tool-FINAL (1).xlsx` | Template πηγαίων απαιτήσεων |
| `NIS2_GAP_DATA_DIR` | `./nis2_gap_data` | Root για uploads και αναφορές |
| `NIS2_MAX_REQUIREMENTS_DEFAULT` | `60` | Default αριθμός απαιτήσεων προς αξιολόγηση |
| `NIS2_MAX_REQUIREMENTS_LIMIT` | `220` | Σκληρό άνω όριο απαιτήσεων ανά αίτημα |
| `NIS2_BATCH_SIZE` | `15` | Απαιτήσεις ανά batch call στον LLM |

### Neo4j *(προαιρετικό)*

| Μεταβλητή | Default |
|---|---|
| `NEO4J_URI` | `neo4j://localhost:7687` |
| `NEO4J_USERNAME` | `neo4j` |
| `NEO4J_PASSWORD` | `password` |
| `NEO4J_DATABASE` | `neo4j` |

---

## 9. Διάταξη Δεδομένων και Αποθήκευσης

```
./chroma_data/           — ChromaDB persistent files
./lightrag_data/
    gdpr/                — LightRAG store για GDPR
    nis2/                — LightRAG store για NIS2
    merged/              — LightRAG store για cross-law queries
    user_uploads/        — Stores για custom graphs χρηστών
./chunks_output/
    GDPR/                — Pre-chunked αρχεία κειμένου GDPR (chunk_0001.txt …)
    NIS2/                — Pre-chunked αρχεία κειμένου NIS2
./data/
    GDPR/                — Πρωτότυπα έγγραφα πηγής GDPR
    NIS2/                — Πρωτότυπα έγγραφα πηγής NIS2
./nis2_gap_data/
    uploads/             — Ανεβασμένα policy αρχεία (μπορεί να περιέχουν ευαίσθητα δεδομένα)
    reports/             — Παραγόμενες αναφορές gap analysis (JSON)
./static/
    index.html           — Chat UI
    nis2_gap.html        — Gap Analysis UI
```

> **Σημαντικό:** Κράτα backup για `./lightrag_data`, `./chroma_data` και `./nis2_gap_data/reports` πριν κάνεις re-ingestion ή αλλαγή embedding model. Αυτοί οι φάκελοι είναι η μόνη persistent κατάσταση της εφαρμογής.

---

## 10. Οδηγός Ρύθμισης Ανάκτησης

### Tradeoff μεταξύ ταχύτητας και ποιότητας

| Παράμετρος | ↑ Υψηλότερο = | ↓ Χαμηλότερο = |
|---|---|---|
| `TOP_K` | Περισσότερο context οντοτήτων/σχέσεων | Λιγότερο context, γρηγορότερο |
| `CHUNK_TOP_K` | Περισσότερα verbatim αποσπάσματα | Λιγότερα αποσπάσματα, γρηγορότερο |
| `MAX_TOTAL_TOKENS` | Μεγαλύτερο context window στον LLM | Φθηνότερο, γρηγορότερο |

### Πρακτικές συστάσεις

- Τα **defaults της απλής λειτουργίας** είναι σκοπίμως υψηλότερα για ευρείς εξερευνητικούς χρήστες — κράτα τα εκεί εκτός αν το κόστος είναι ζήτημα.
- Τα **defaults του agentic αρχικού** είναι μέτρια — το σύστημα αντισταθμίζει με follow-up ερωτήματα.
- Τα **defaults του follow-up** είναι συντηρητικά — προσθέτουν ποιότητα σε στοχευμένες δόσεις χωρίς να εκτινάσσουν το κόστος σε tokens.
- Μετά την αλλαγή `EMBED_MODEL`, τρέξε πάντα `reembed_lightrag_openai.py` πριν κάνεις queries (βλ. §11).

### Σημείωση για Reranker

> **Συνιστάται αλλά σκόπιμα δεν συμπεριλήφθηκε:** Το LightRAG υποστηρίζει εγγενώς μοντέλα reranker όπως το [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) ή Jina rerankers. Όταν είναι ενεργοποιημένο, ένα reranker επαναβαθμολογεί τα ανακτηθέντα αποσπάσματα λίγο πριν τη σύνθεση από τον LLM, βελτιώνοντας σημαντικά τη συνάφεια των αποτελεσμάτων — ιδιαίτερα για queries σε mode `"mix"`.
>
> Ένα reranker **δεν συμπεριλήφθηκε σκόπιμα** σε αυτή την ανάπτυξη, ώστε το Docker image να παραμένει μικρό και να τρέχει σε οποιοδήποτε μηχάνημα χωρίς απαιτήσεις GPU. Η προσθήκη reranker με GPU θα αύξανε το μέγεθος της εικόνας κατά αρκετά GB και θα απαιτούσε hardware που δεν είναι διαθέσιμο σε όλα τα target περιβάλλοντα.
>
> **Για να το ενεργοποιήσεις τοπικά** (αν έχεις τους πόρους): ρύθμισε `LIGHTRAG_RERANKER_MODEL` στο `.env` με όνομα HuggingFace μοντέλου ή Jina API endpoint, και κάνε επανεκκίνηση του server. Συνιστάται να χρησιμοποιείς mode `"mix"` ως default όταν είναι ενεργός ο reranker.

### Δρομολόγηση MERGED mode

Στο MERGED mode το σύστημα χρησιμοποιεί **BM25 keyword scoring** για να καθορίσει αν το query αφορά περισσότερο GDPR ή NIS2 και δρομολογεί ανάλογα. Για καθαρές απαντήσεις ενός νόμου στο MERGED mode, ανέφερε ρητά το όνομα του νόμου:
- *"Τι λέει το **GDPR** για τη φορητότητα δεδομένων;"* → δρομολογείται στο GDPR store
- *"Τι απαιτεί το **NIS2** για αναφορά περιστατικών;"* → δρομολογείται στο NIS2 store

---

## 11. Scripts Συντήρησης

### `reembed_lightrag_openai.py` — Επαναυπολογισμός LightRAG embeddings

Χρησιμοποίησε το όταν αλλάξεις `EMBED_MODEL` ή `EMBED_DIM`. Ενημερώνει τα `vdb_chunks.json`, `vdb_entities.json` και `vdb_relationships.json` **in-place** χωρίς να ξανατρέξει πλήρη ingestion.

```bash
# Πλήρης επανεύρεση embeddings για όλα τα stores
python reembed_lightrag_openai.py --work-dir ./lightrag_data --model text-embedding-3-small

# Repair mode — μετατροπή legacy list-based vectors σε compressed base64 (χωρίς API calls)
python reembed_lightrag_openai.py --work-dir ./lightrag_data --repair-only
```

> **Repair mode** είναι απαραίτητο μετά από migration από παλαιότερη έκδοση όπου τα vectors αποθηκεύονταν ως raw float lists αντί για `zlib(float16)` compressed base64.

### `chunking_script.py` — Επαναδημιουργία chunks των πηγαίων εγγράφων

Αναδημιουργεί το `./chunks_output` από το `./data` αν αλλάξουν τα πηγαία έγγραφα.

### `merger.py` — Κατασκευή MERGED corpus

Συγχωνεύει τα chunk outputs GDPR και NIS2 για το cross-law query store.

---

## 12. Οδηγίες Ασφάλειας

- **Μην κάνεις ποτέ commit το `.env`** — περιέχει το API key σου. Πρόσθεσε το στο `.gitignore`.
- **Κάνε rotate το API key** αμέσως αν εμφανιστεί σε logs, screenshots ή terminal output.
- **Το CORS είναι ανοιχτό (`allow_origins=["*"]`)** — αποδεκτό για τοπική/hackathon χρήση, **όχι για internet-exposed παραγωγή**.
- **Τα ανεβασμένα policy αρχεία** μπορεί να περιέχουν ευαίσθητα οργανωσιακά δεδομένα. Όρισε retention policy για `./nis2_gap_data/uploads` και `./nis2_gap_data/reports`.
- Χρησιμοποίησε reverse proxy (nginx, Caddy) με HTTPS και authentication πριν από οποιαδήποτε δημόσια ανάπτυξη.

---

## 13. Αντιμετώπιση Προβλημάτων

| Σύμπτωμα | Πιθανή αιτία | Λύση |
|---|---|---|
| Ο server ξεκινά αλλά το chat επιστρέφει LLM error | Ελλείπον ή μη έγκυρο `OPENAI_API_KEY` | Έλεγξε το `.env`· επιβεβαίωσε ότι το key είναι έγκυρο |
| `TypeError: ... not 'list'` κατά vector similarity | Legacy list-format vectors στα `vdb_*.json` | Τρέξε `reembed_lightrag_openai.py --repair-only` |
| Υποβάθμιση ποιότητας chat μετά από αλλαγή μοντέλου | Τα embeddings δεν ταιριάζουν με αποθηκευμένα vectors | Τρέξε `reembed_lightrag_openai.py` για re-embed |
| Ανάλυση κενών NIS2 δεν επιστρέφει αποτελέσματα | Δεν βρέθηκε το template file | Έλεγξε ότι το `NIS2_GAP_TOOL_PATH` δείχνει στο `.xlsx` αρχείο |
| Η ingestion ολοκληρώνεται αλλά το chat δεν βρίσκει τίποτα | Λάθος `CHUNKS_BASE_DIR` ή `LIGHTRAG_WORK_DIR` | Επιβεβαίωσε ότι οι env vars αντιστοιχούν στους πραγματικούς φακέλους |
| Το πρώτο αίτημα είναι αργό όταν υπάρχει OPENAI_API_KEY | Το LightRAG ελέγχει την embedding διάσταση στο πρώτο call | Αναμενόμενη συμπεριφορά — τα επόμενα αιτήματα είναι γρήγορα |
| Neo4j errors κατά την εκκίνηση | Το NEO4J_URI δεν είναι προσβάσιμο | Ασφαλές να αγνοηθεί — το Neo4j είναι προαιρετικό· η εφαρμογή συνεχίζει |
- Retrieval stores:
  - ChromaDB persistent client στο ./chroma_data.
  - LightRAG working stores στο ./lightrag_data.
- Πηγαία corpora/chunks:
  - Input corpora στο ./data.
  - Προ-τεμαχισμένα κείμενα στο ./chunks_output.
- Προαιρετικό graph visualization backend:
  - Neo4j σύνδεση μέσω NEO4J_URI.
- LLM και embeddings:
  - OpenAI-compatible API μέσω OPENAI_API_KEY και προαιρετικά OPENAI_BASE_URL.

Υψηλού επιπέδου ροή εκτέλεσης:
1. Το αίτημα φτάνει σε endpoint του FastAPI.
2. Το query μπορεί να αναδιατυπωθεί και να δρομολογηθεί βάσει law scope.
3. Εκτελείται αρχικό LightRAG retrieval.
4. Αν δεν επαρκεί, agentic assessment ενεργοποιεί follow-up retrieval.
5. Deterministic article lookup μπορεί να εισάγει exact excerpts από chunks.
6. Το τελικό synthesis γίνεται stream προς τον client.

## 3) Κύριοι Λειτουργικοί Τομείς
### A) Law Chat (LightRAG)
- Endpoint: POST /lightrag/chat/stream
- Modes:
  - Simple mode (agent_mode=false): ευρύτερο one-pass retrieval.
  - Agentic mode (agent_mode=true): sufficiency check, follow-up plan, final synthesis.
- Υποστηριζόμενοι νόμοι: GDPR, NIS2, MERGED.

### B) Deterministic Article Lookup
- Endpoint: POST /lightrag/articles/lookup
- Χρησιμοποιείται για article-specific evidence retrieval απευθείας από chunk files.
- Ιδιαίτερα χρήσιμο για ερωτήσεις exact legal text.

### C) Ingestion Pipelines
- Law ingestion (υπάρχοντα chunks): POST /lightrag/ingest/stream
- Custom graph ingestion (uploaded .txt/.md): POST /lightrag/custom/ingest/stream

### D) NIS2 Gap Analysis
- Batch endpoint: POST /nis2-gap/analyze
- Streaming endpoint: POST /nis2-gap/analyze/stream
- Report endpoints:
  - GET /nis2-gap/reports
  - GET /nis2-gap/report/{report_id}
  - POST /nis2-gap/report/{report_id}/items/{requirement_id}

## 4) Διάταξη Δεδομένων και Αποθήκευσης
Persistent κατάλογοι:
- ./chroma_data: Chroma local DB αρχεία.
- ./lightrag_data: LightRAG vector/kv/graph stores.
- ./chunks_output: chunk text files ανά law/collection.
- ./nis2_gap_data/reports: παραγόμενα NIS2 reports.
- ./nis2_gap_data/uploads: ανεβασμένα policy αρχεία για ανάλυση.

Static και reference assets:
- ./static: frontend HTML σελίδες.
- ./EAK-Gap-Analysis-Tool-FINAL (1).xlsx: πηγή NIS2 template.

Operational guideline:
- Αντιμετωπίστε αυτούς τους φακέλους ως stateful assets.
- Κρατήστε backup πριν από μεγάλα re-ingestion ή model-switch operations.

## 5) Environment Variables (Κρίσιμα Επιχειρησιακά)
Απαραίτητα στην πράξη:
- OPENAI_API_KEY: API key για LLM και embedding calls.

Συχνά ρυθμιζόμενες μεταβλητές:
- LLM_MODEL (default στον κώδικα: gpt-5.1)
- LLM_MEMORY_MODEL
- OCR_MODEL
- EMBED_MODEL (default text-embedding-3-small)
- EMBED_DIM (default 1536)
- LIGHTRAG_WORK_DIR (default ./lightrag_data)
- CHUNKS_BASE_DIR (default ./chunks_output)
- CHROMA_PATH (default ./chroma_data)

Neo4j (προαιρετικό):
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

## 6) Runbook - Τοπικό Development
Προτεινόμενη σειρά:
1. Δημιουργία και ενεργοποίηση virtual environment.
2. Εγκατάσταση dependencies από requirements.txt.
3. Ρύθμιση .env με API key και model values.
4. Εκκίνηση API server:
   uvicorn server:app --host 0.0.0.0 --port 8000
5. Άνοιγμα:
   - http://localhost:8000
   - http://localhost:8000/nis2-gap

Health check:
- GET /health πρέπει να επιστρέφει status=healthy.

## 7) Runbook - Docker (Hackathon)
Αρχεία containerization που έχουν προστεθεί:
- Dockerfile
- docker-compose.yml
- .dockerignore
- DOCKER_HACKATHON.md

Τυπική εκκίνηση:
- docker compose up --build -d

Guidelines:
- Κρατήστε το .env εκτός git και εκτός screenshots.
- Αν το Neo4j τρέχει στο host, χρησιμοποιήστε host.docker.internal στο NEO4J_URI.
- Ελέγξτε ετοιμότητα με:
  - docker compose logs -f lawai2
  - GET /health

## 8) Αναλυτικές Οδηγίες Ποιότητας Retrieval
### Ποιότητα query
- Προτιμήστε explicit law context στα prompts (GDPR vs NIS2).
- Για ερωτήσεις άρθρων, συμπεριλάβετε αριθμούς άρθρων στο prompt.

### Agentic συμπεριφορά
- Χρησιμοποιήστε agent_mode=true για σύνθετες νομικές ερωτήσεις.
- Χρησιμοποιήστε simple mode για χαμηλότερο latency σε exploratory queries.

### Exact article behavior
- Το deterministic lookup είναι πιο αξιόπιστο όταν υπάρχουν ρητά article IDs.
- Για range/list αιτήματα, το σύστημα επιχειρεί missing-article follow-up retrieval.

### Scope isolation στο MERGED mode
- Αποφύγετε mixed-law διατύπωση αν δεν χρειάζεστε comparative απάντηση.
- Αν θέλετε μόνο GDPR, δηλώστε το ρητά για να μειωθεί cross-law bleed.

## 9) Οδηγίες Απόδοσης και Κόστους
Αρχές latency/cost tradeoff:
- Υψηλότερα top_k και chunk_top_k αυξάνουν recall, αλλά και latency/token cost.
- Follow-up retrieval βελτιώνει ποιότητα, αλλά συνήθως αυξάνει σημαντικά χρόνο απόκρισης.

Προτεινόμενη στρατηγική tuning:
1. Κρατήστε simple mode defaults ελαφρώς υψηλότερα για ευρύτερο αρχικό context.
2. Κρατήστε τα follow-up settings συντηρητικά για έλεγχο κόστους.
3. Αυξήστε follow-up depth μόνο σε αποδεδειγμένα ανεπαρκείς απαντήσεις.
4. Κάντε re-evaluation μετά από αλλαγή embedding model ή corpus.

## 10) Οδηγίες Ασφάλειας και Συμμόρφωσης
Διαχείριση μυστικών:
- Μην κάνετε commit το .env ή API keys.
- Κάντε rotate keys αν εμφανιστούν σε logs, screenshots ή shared terminal output.

Διαχείριση δεδομένων:
- Τα uploaded policy αρχεία μπορεί να περιέχουν ευαίσθητα εταιρικά δεδομένα.
- Ορίστε retention policy για ./nis2_gap_data/uploads και reports.
- Περιορίστε CORS και auth πριν από παραγωγική έκθεση.

Σημειώσεις κινδύνου:
- Το CORS είναι permissive (allow_origins=[*]).
- Είναι αποδεκτό για demo/hackathon, όχι για production internet exposure.

## 11) Troubleshooting Matrix
Σύμπτωμα: Ο server ξεκινά αλλά το chat αποτυγχάνει με LLM errors
- Ελέγξτε OPENAI_API_KEY και OPENAI_BASE_URL.
- Επιβεβαιώστε ότι τα model names είναι έγκυρα για τον provider.

Σύμπτωμα: Υποβάθμιση ποιότητας LightRAG μετά από model changes
- Βεβαιωθείτε ότι embedding model και αποθηκευμένα vectors είναι συμβατά.
- Κάντε re-embed ή re-ingest αν άλλαξε embedding model/dimension.

Σύμπτωμα: Μηδενικά deterministic article hits
- Ελέγξτε ότι υπάρχουν chunk files για τον νόμο στο ./chunks_output.
- Επιβεβαιώστε ότι ο αριθμός άρθρου υπάρχει στο corpus text.

Σύμπτωμα: NIS2 analysis χωρίς χρήσιμο περιεχόμενο
- Ελέγξτε ποιότητα extraction (pdf/docx/txt/md).
- Επιβεβαιώστε ότι το template path είναι σωστό και φορτώνεται το workbook.

Σύμπτωμα: Docker app δεν συνδέεται με Neo4j στο host
- Χρησιμοποιήστε NEO4J_URI=neo4j://host.docker.internal:7687.

## 12) Σύνοψη API Surface (Υψηλής Αξίας Endpoints)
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

## 13) Οδηγίες Hackathon Demo
Pre-demo checklist:
1. Επιβεβαιώστε ότι υπάρχει .env και έγκυρο key.
2. Επιβεβαιώστε /health και /settings.
3. Τρέξτε ένα GDPR article query και ένα NIS2 gap-analysis sample.
4. Επιβεβαιώστε ότι οι persist φάκελοι είναι mounted και writable.
5. Κρατήστε ένα fallback demo dataset έτοιμο.

Προτεινόμενο live-demo script:
1. Ξεκινήστε από το / endpoint με scoped GDPR ερώτηση.
2. Δείξτε agentic follow-up behavior σε πιο δύσκολη ερώτηση.
3. Ανοίξτε /nis2-gap και τρέξτε streaming analysis σε sample policy docs.
4. Δείξτε το report retrieval endpoint.

## 14) Οδηγίες Handoff και Συντήρησης
Για teammates/judges:
- Διανομή repository χωρίς secrets.
- Προσθήκη .env.example (sanitized) όπου χρειάζεται.
- Προτίμηση Docker path για αναπαραγωγιμότητα.

Για maintainers:
- Καταγράψτε model/config αλλαγές σε release notes.
- Re-test article lookup και merged scope μετά από prompt/retrieval tuning.
- Κρατήστε το requirements.txt συγχρονισμένο με τα imports.

## 15) Γνωστοί Περιορισμοί
- Το default single-process Uvicorn είναι κατάλληλο για demo, όχι απαραίτητα για production scale.
- Δεν υπάρχει ορισμένο authentication/authorization layer στα API endpoints.
- Η open CORS πολιτική είναι σκόπιμα permissive για development.

---
Αν χρειάζεστε πιο αυστηρή production τεκμηρίωση, προσθέστε ξεχωριστό OPERATIONS.md με hardening περιβάλλοντος, auth, observability και διαδικασίες backup/restore.
