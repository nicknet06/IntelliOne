# LightRAG στο LawyerAI — Αναλυτικός Οδηγός

> Ο παρών οδηγός εξηγεί **πώς χρησιμοποιείται το LightRAG εντός του LawyerAI**, τι κάνει κάθε λειτουργία, πότε και γιατί να επιλέγεις τη μία αντί για την άλλη, και πώς διαχειρίζεσαι τα δεδομένα βάσει γράφου στα νομικά corpus (GDPR, NIS2).

---

## Πίνακας Περιεχομένων

1. [Τι είναι το LightRAG και γιατί το χρησιμοποιούμε](#1-τι-είναι-το-lightrag-και-γιατί-το-χρησιμοποιούμε)
2. [Πώς λειτουργεί — από το κείμενο στον γράφο](#2-πώς-λειτουργεί--από-το-κείμενο-στον-γράφο)
3. [Αρχιτεκτονική αποθήκευσης στο LawyerAI](#3-αρχιτεκτονική-αποθήκευσης-στο-lawyerai)
4. [Εισαγωγή δεδομένων (Ingestion)](#4-εισαγωγή-δεδομένων-ingestion)
5. [Query modes — Πότε να χρησιμοποιείς ποιο](#5-query-modes--πότε-να-χρησιμοποιείς-ποιο)
6. [Agentic Multi-Step Retrieval](#6-agentic-multi-step-retrieval)
7. [Deterministic Article Lookup](#7-deterministic-article-lookup)
8. [Συντονισμός Παραμέτρων Ανάκτησης](#8-συντονισμός-παραμέτρων-ανάκτησης)
9. [LightRAGManager — Τεχνικές λεπτομέρειες](#9-lightragmanager--τεχνικές-λεπτομέρειες)
10. [Script επαναϋπολογισμού Embeddings](#10-script-επαναϋπολογισμού-embeddings)
11. [MERGED mode και BM25 Routing](#11-merged-mode-και-bm25-routing)
12. [Custom Graph Ingestion](#12-custom-graph-ingestion)
13. [Neo4j Visualisation](#13-neo4j-visualisation)
14. [Οδηγός αντιμετώπισης προβλημάτων](#14-οδηγός-αντιμετώπισης-προβλημάτων)

---

## 1. Τι είναι το LightRAG και γιατί το χρησιμοποιούμε

Το [LightRAG](https://github.com/HKUDS/LightRAG) είναι ένα **Retrieval-Augmented Generation (RAG) σύστημα που αποθηκεύει γνώση σε μορφή γράφου**, αντί για απλή vector database.

### Γιατί όχι ένα τυπικό vector RAG;

| Κριτήριο | Τυπικό Vector RAG | LightRAG (Knowledge Graph RAG) |
|---|---|---|
| Μονάδα ανάκτησης | Αποσπάσματα κειμένου | **Οντότητες + Σχέσεις + Αποσπάσματα** |
| Αντιμετώπιση σχέσεων | Έμμεση (μέσω cosine similarity) | **Άμεση** (γράφος οντοτήτων) |
| Cross-article reasoning | Αδύναμο | **Ισχυρό** (ακολουθεί edges μεταξύ άρθρων) |
| Ερωτήσεις τύπου "ποια άρθρα διέπουν X;" | Συχνά αποτυγχάνουν | **Αξιόπιστο** |

Για νομικά κείμενα όπως το GDPR και NIS2, οι **σχέσεις μεταξύ άρθρων είναι κρίσιμες**: το Άρθρο 25 (Privacy by Design) αναφέρεται στο Άρθρο 5 (αρχές), το οποίο συνδέεται με το Άρθρο 6 (νομική βάση), κ.ο.κ. Ένα graph-based σύστημα ακολουθεί αυτές τις συνδέσεις φυσικά.

---

## 2. Πώς λειτουργεί — από το κείμενο στον γράφο

### Φάση Indexing (Εισαγωγή δεδομένων)

```
Αρχεία chunk_*.txt
       │
       ▼
  LightRAG Ingestion
       │
  ┌────┴────────────────────────────────┐
  │  1. Chunking  (αν δεν έχει γίνει)  │
  │  2. Entity Extraction (LLM)         │
  │     → "Άρθρο 25", "GDPR", "DPO"    │
  │  3. Relationship Extraction (LLM)   │
  │     → "Άρθρο 25 -[ορίζει]→ DPO"   │
  │  4. Embedding generation            │
  │     → text-embedding-3-small        │
  └────────────────────────────────────┘
       │
  ┌────┴─────────────────────────┐
  │  Αποθηκεύεται στο ./lightrag_data/
  │    vdb_chunks.json        (vector store για αποσπάσματα)
  │    vdb_entities.json      (vector store για οντότητες)
  │    vdb_relationships.json (vector store για σχέσεις)
  │    kv_store_*.json        (KV για πλήρες κείμενο)
  │    graph_chunk_entity_relation.graphml (ο γράφος)
  └──────────────────────────────┘
```

### Φάση Query (Ανάκτηση)

```
User query: "Τι λέει το άρθρο 25 για Privacy by Design;"
       │
       ▼
  Query Embedding → cosine search στα vdb_entities/relationships
       │
  Graph Traversal → ακολουθεί edges από τις matching οντότητες
       │
  Chunk Retrieval → ανακτά τα πιο σχετικά αποσπάσματα κειμένου
       │
  Context Assembly → συγκεντρώνει entities + relationships + chunks
       │
  LLM Synthesis → παράγει απάντηση βάσει του assembled context
       │
  Streaming → SSE tokens προς browser
```

---

## 3. Αρχιτεκτονική αποθήκευσης στο LawyerAI

Κάθε νομικό corpus έχει **χωριστό working directory**:

```
./lightrag_data/
├── gdpr/                    ← LightRAG store για GDPR
│   ├── vdb_chunks.json
│   ├── vdb_entities.json
│   ├── vdb_relationships.json
│   ├── kv_store_full_docs.json
│   ├── kv_store_text_chunks.json
│   └── graph_chunk_entity_relation.graphml
├── nis2/                    ← LightRAG store για NIS2
│   └── (ίδια δομή)
├── merged/                  ← LightRAG store για cross-law queries
│   └── (ίδια δομή)
└── user_uploads/            ← Custom stores χρηστών (USER_* prefix)
    └── USER_MY_POLICY/
        └── (ίδια δομή)
```

> **Κρίσιμο:** Τα αρχεία `vdb_*.json` πρέπει να έχουν τα vectors αποθηκευμένα σε **compressed base64 format** (`zlib(float16 bytes)`). Legacy αρχεία με raw float lists προκαλούν `TypeError` κατά το runtime — χρησιμοποίησε `reembed_lightrag_openai.py --repair-only` για διόρθωση.

---

## 4. Εισαγωγή Δεδομένων (Ingestion)

### Αυτόματη Εισαγωγή μέσω API

```http
POST /lightrag/ingest/stream
Content-Type: application/json

{
  "laws": ["GDPR", "NIS2"],
  "reset": false
}
```

**Τι συμβαίνει βήμα-βήμα:**

1. Για κάθε νόμο, το σύστημα σαρώνει το `./chunks_output/<LAW>/` για όλα τα `chunk_*.txt` αρχεία
2. Κάθε chunk διαβάζεται και στέλνεται στο LightRAG για entity/relationship extraction
3. Ο LLM εξάγει οντότητες (π.χ. "Άρθρο 83", "Υπεύθυνος Επεξεργασίας") και σχέσεις (π.χ. "επιβάλλει", "ορίζει")
4. Τα embeddings παράγονται και αποθηκεύονται στα `vdb_*.json`
5. Το SSE stream στέλνει events `progress` για κάθε chunk που ολοκληρώνεται

**SSE events format:**
```
event: progress
data: {"chunk": "chunk_0025.txt", "status": "done", "law": "GDPR"}

event: done
data: {"total": 91, "success": 91, "errors": 0}
```

**Παράμετρος `reset`:**
- `false` (default): Προσθέτει νέα chunks αθροιστικά — ιδανικό για incremental updates
- `true`: Σβήνει και ξαναχτίζει τον γράφο από το μηδέν — απαραίτητο αν αλλάξεις embedding model ή chunking strategy

> ⚠️ Η εισαγωγή είναι **αργή** γιατί κάθε chunk απαιτεί LLM call για extraction. Για 91 GDPR chunks, υπολόγισε 15-30 λεπτά ανάλογα με το μοντέλο.

---

## 5. Query Modes — Πότε να χρησιμοποιείς ποιο

Το LightRAG υποστηρίζει πολλά modes ανάκτησης. Στο LawyerAI χρησιμοποιείται κυρίως το `"mix"`:

| Mode | Τι κάνει | Πότε να το χρησιμοποιείς |
|---|---|---|
| `"local"` | Ανακτά context που εξαρτάται από τοπικές οντότητες | Ερωτήσεις περί συγκεκριμένης οντότητας |
| `"global"` | Χρησιμοποιεί παγκόσμια γνώση από τον γράφο | Συνοπτικές ερωτήσεις υψηλού επιπέδου |
| `"hybrid"` | Συνδυάζει local και global | Γενικής χρήσης |
| `"naive"` | Απλή αναζήτηση χωρίς γράφο | Debug / fallback |
| `"mix"` | **Συνδυάζει γράφο + vector retrieval** | **Προτεινόμενο για νομικά κείμενα** |

### Γιατί `"mix"` mode;

Το `"mix"` mode **παράγει το πλουσιότερο context** γιατί:
1. Κάνει vector search στα entities/relationships (γράφος)
2. Κάνει vector search στα raw text chunks (passages)
3. Συγχωνεύει τα αποτελέσματα πριν τα στείλει στον LLM

Αυτό σημαίνει ότι ακόμα και αν ένα άρθρο δεν εμφανιστεί ως κορυφαία οντότητα, τα σχετικά αποσπάσματα κειμένου του μπορεί ακόμα να συμπεριληφθούν μέσω chunk retrieval.

---

## 6. LawyerAI Agentic Pro — Multi-Step Retrieval

Το **LawyerAI Agentic Pro** (`agent_mode=true`) **δεν είναι μέρος του LightRAG core** — είναι ένα custom layer που χτίστηκε πάνω από το LightRAG στο `server.py`.

### Βρόχος Agentic Reasoning

```
┌─────────────────────────────────────────────┐
│              Αρχικό Ερώτημα                 │
└────────────────────┬────────────────────────┘
                     │
                     ▼
         LightRAG Query (mix mode)
         TOP_K=12, CHUNK_TOP_K=10
                     │
                     ▼
         ┌───────────────────────┐
         │  Αξιολόγηση Επάρκειας │  ← LLM βαθμολογεί:
         │  "Είναι πλήρης η       │    - Ποια άρθρα καλύφθηκαν;
         │   απάντηση;"          │    - Τι λείπει;
         └───────────┬───────────┘    - Ποια follow-up queries χρειάζονται;
                     │
          ┌──────────┴──────────┐
          │  Επαρκής;           │
          │                     │
         Ναι                   Όχι
          │                     │
          ▼                     ▼
     Τελική Σύνθεση    Follow-up Queries (max 3)
          │                     │
          │            ┌────────┴────────┐
          │            │ LightRAG Query  │
          │            │ per sub-query   │
          │            │ TOP_K=8         │
          │            └────────┬────────┘
          │                     │
          └──────────┬──────────┘
                     │
                     ▼
              Τελική Σύνθεση
              (συγχωνεύει όλα τα αποτελέσματα)
                     │
                     ▼
              SSE Streaming → Browser
```

### Πότε να χρησιμοποιείς LawyerAI Agentic Pro

✅ **Ιδανικό για:**
- Σύνθετες ερωτήσεις: *"Ποιες είναι οι υποχρεώσεις μου ως DPO σύμφωνα με GDPR και NIS2 μαζί;"*
- Ερωτήσεις που αφορούν πολλαπλά άρθρα: *"Πώς συνδέονται τα άρθρα 13, 14 και 15;"*
- Σύνθετη νομική ανάλυση: *"Τι χρειάζεται για GDPR-compliant data breach notification;"*

❌ **Αποφύγετε:**
- Απλές ερωτήσεις fact-lookup (προτίμησε simple mode για latency)
- Ερωτήσεις με πολύ στενό scope — το agentic layer προσθέτει overhead

### Πώς λειτουργεί η αξιολόγηση επάρκειας

Ο LLM αξιολογεί την πρώτη απάντηση με βάση markers:

```python
INSUFFICIENT_ANSWER_MARKERS = (
    "δεν γνωρίζ",          # "Δεν γνωρίζω αν..."
    "δεν έχω αρκετ",       # "Δεν έχω αρκετές πληροφορίες"
    "insufficient",
    "not enough information",
    "depends on",
    "εξαρτάται από",
)
```

Αν η απάντηση περιέχει αυτά τα markers, ή το assessment JSON δείχνει `required_articles` που δεν καλύφθηκαν, ενεργοποιείται η follow-up ανάκτηση.

---

## 7. Deterministic Article Lookup

Αυτό είναι ένα **χαρακτηριστικό που δεν υπάρχει στο core LightRAG** — είναι custom λογική που παρακάμπτει την πιθανολογική αναζήτηση όταν ο χρήστης ζητά ρητά ένα άρθρο.

### Πώς εντοπίζεται το αίτημα

Το σύστημα χρησιμοποιεί **accent-insensitive regex** για να βρει αριθμούς άρθρων:

```
"τι λεει το αρθρο 25"   ✓  (χωρίς τόνους)
"τι λέει το άρθρο 25"   ✓  (με τόνους)
"Article 25 of GDPR"    ✓  (Αγγλικά)
"Άρθρου 30 παρ. 1"      ✓  (γενική πτώση)
```

### Τι συμβαίνει στη συνέχεια

1. Εντοπίζεται ο αριθμός άρθρου (π.χ. `25`)
2. Σαρώνονται τα αρχεία στο `./chunks_output/GDPR/` για chunks που αντιστοιχούν στο άρθρο 25
3. Τα chunks εισάγονται **απευθείας** στο synthesis prompt με **υποχρεωτικό κανόνα**:

```
ΥΠΟΧΡΕΩΤΙΚΟΣ ΚΑΝΟΝΑΣ: Το παρακάτω κείμενο είναι το ΑΥΘΕΝΤΙΚΟ κείμενο 
του άρθρου. Πρέπει να το αναπαράγεις αυτούσιο στην απάντησή σου.
```

Αυτό εμποδίζει τον LLM να **παραφράσει** ή να **συνοψίσει** το ακριβές νομικό κείμενο.

### API για manual lookup

```http
POST /lightrag/articles/lookup
Content-Type: application/json

{
  "law_name": "GDPR",
  "articles": [25, 30],
  "max_chunks_per_article": 3
}
```

**Απάντηση:**
```json
[
  {
    "article": 25,
    "hits": [
      {
        "chunk_file": "chunk_0208.txt",
        "excerpt": "Άρθρο 25\nΠροστασία δεδομένων ήδη από τον σχεδιασμό...",
        "score": 1.0
      }
    ]
  }
]
```

---

## 8. Συντονισμός Παραμέτρων Ανάκτησης

### Ο ρόλος κάθε παραμέτρου

```
Query
  │
  ├── TOP_K ────────────────────→ Πόσες οντότητες/σχέσεις να ανακτηθούν από τον γράφο
  │
  ├── CHUNK_TOP_K ──────────────→ Πόσα text chunks να ανακτηθούν
  │
  └── MAX_TOTAL_TOKENS ─────────→ Μέγιστο context που στέλνεται στον LLM
```

### Πλήρης πίνακας παραμέτρων

| Μεταβλητή | Default | Λειτουργία | Χρήση |
|---|---|---|---|
| `LIGHTRAG_TOP_K` | `12` | Entity/Rel top-k | Agentic αρχικό retrieval |
| `LIGHTRAG_CHUNK_TOP_K` | `10` | Chunk top-k | Agentic αρχικό retrieval |
| `LIGHTRAG_MAX_TOTAL_TOKENS` | `12000` | Max context tokens | Agentic αρχικό retrieval |
| `LIGHTRAG_SIMPLE_TOP_K` | `20` | Entity/Rel top-k | Simple mode (one-pass) |
| `LIGHTRAG_SIMPLE_CHUNK_TOP_K` | `16` | Chunk top-k | Simple mode (one-pass) |
| `LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS` | `18000` | Max context tokens | Simple mode |
| `LIGHTRAG_FOLLOWUP_TOP_K` | `8` | Entity/Rel top-k | Agentic follow-up |
| `LIGHTRAG_FOLLOWUP_CHUNK_TOP_K` | `4` | Chunk top-k | Agentic follow-up |
| `LIGHTRAG_FOLLOWUP_MAX_TOTAL_TOKENS` | `8000` | Max context tokens | Agentic follow-up |
| `AGENTIC_MAX_FOLLOW_UP_QUERIES` | `3` | Max follow-up queries | Agentic loop |

### Στρατηγική Βελτιστοποίησης

**Για καλύτερη ποιότητα (αποδέχεσαι υψηλότερο κόστος):**
```env
LIGHTRAG_TOP_K=20
LIGHTRAG_CHUNK_TOP_K=15
LIGHTRAG_MAX_TOTAL_TOKENS=16000
AGENTIC_MAX_FOLLOW_UP_QUERIES=5
```

**Για χαμηλό κόστος / γρήγορες απαντήσεις:**
```env
LIGHTRAG_SIMPLE_TOP_K=10
LIGHTRAG_SIMPLE_CHUNK_TOP_K=8
LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS=8000
# Χρησιμοποίησε simple mode για καθημερινές ερωτήσεις
```

**Κανόνας:** Αλλαγή ενός knob ανά φορά και μέτρηση ποιότητας — μην αλλάζεις όλα μαζί.

### Σημείωση: Reranker — Συνιστάται αλλά δεν υπάρχει στην παρούσα υλοποίηση

Το LightRAG **υποστηρίζει εγγενώς reranker μοντέλα**, όπως:

| Μοντέλο | Πλεονέκτημα |
|---|---|
| [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Πολύγλωσσο, ισορροπία απόδοσης/μεγέθους |
| Jina Reranker v2 | API-based, χωρίς τοπικό μοντέλο |

Ένα reranker εισάγεται **μετά** το retrieval και **πριν** τη σύνθεση: επαναβαθμολογεί τα ανακτηθέντα passages με βάση τη συνάφειά τους με το ερώτημα, αντί για μόνο cosine similarity. Αυτό βελτιώνει σημαντικά την ποιότητα — ειδικά σε `"mix"` mode όπου συγχωνεύονται αποτελέσματα από δύο διαφορετικές πηγές (γράφος + chunks).

**Γιατί δεν συμπεριλήφθηκε:**

> Η απόφαση ήταν **σκόπιμη** — στόχος ήταν το Docker container να παραμείνει μικρό και να τρέχει σε οποιοδήποτε μηχάνημα χωρίς GPU. Ένα τοπικό reranker (π.χ. bge-reranker-v2-m3) απαιτεί:
> - Λήψη μοντέλου ~1.1GB κατά το build
> - Τουλάχιστον 4GB RAM για inference
> - Προαιρετικά GPU για αποδεκτή ταχύτητα σε production load
>
> Αυτό θα καθιστούσε την εφαρμογή μη-runnable σε laptops ή cloud instances χωρίς GPU — σε αντίθεση με τον στόχο portability.

**Αν θέλεις να το ενεργοποιήσεις τοπικά:**

```env
# .env — προσθήκη reranker
LIGHTRAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3
```

Και χρησιμοποίησε `mode="mix"` ως default στα requests (ήδη το κάνει η εφαρμογή).

---

## 9. LightRAGManager — Τεχνικές λεπτομέρειες

Το `LightRAGManager` στο `server.py` διαχειρίζεται **lazy initialization** για όλες τις LightRAG instances:

```python
class LightRAGManager:
    def __init__(self):
        self._rags: Dict[str, LightRAG] = {}   # Cache των instances
        self._init_lock = asyncio.Lock()         # Αποτρέπει race conditions
        self._embedding_dim: Optional[int] = None
```

### Lazy Loading Pattern

Όταν έρχεται το πρώτο query για GDPR:

1. Ελέγχεται αν υπάρχει ήδη στο `_rags["GDPR"]` — **όχι**
2. Αποκτάται το lock (αποτρέπει duplicate initialization από concurrent requests)
3. Αν δεν υπάρχει `EMBED_DIM` προκαθορισμένο, στέλνεται ένα **probe embedding** στο OpenAI για ανακάλυψή του
4. Δημιουργείται η LightRAG instance για `./lightrag_data/gdpr/`
5. Αποθηκεύεται στο `_rags["GDPR"]`

Αυτό σημαίνει ότι:
- Ο server ξεκινά **γρήγορα** ακόμα και χωρίς OPENAI_API_KEY
- Το **πρώτο request** είναι αργότερο (probe + initialization)
- Τα επόμενα requests είναι γρήγορα (cached instance)

### Thread Pool Executor

```python
_executor = ThreadPoolExecutor(max_workers=4)
```

Χρησιμοποιείται για **sync-in-async** operations (π.χ. OpenAI probe), εμποδίζοντας το event loop να μπλοκαριστεί.

---

## 10. Script Επαναϋπολογισμού Embeddings

### Πότε τρέχεις `reembed_lightrag_openai.py`

| Σενάριο | Ενέργεια |
|---|---|
| Άλλαξες `EMBED_MODEL` | Full re-embed |
| Άλλαξες `EMBED_DIM` | Full re-embed |
| `TypeError: ... not 'list'` error | Repair-only mode |
| Μετέφερες αρχεία από παλαιότερη έκδοση | Repair-only mode |

### Πώς λειτουργεί

Το script **δεν επανεκτελεί ingestion** (entity/relationship extraction). Μόνο ενημερώνει τα vector payloads:

```bash
# Full re-embed — καλεί το OpenAI API για νέα embeddings
python reembed_lightrag_openai.py \
    --work-dir ./lightrag_data \
    --model text-embedding-3-small \
    --batch-size 64

# Repair-only — μετατρέπει raw float lists σε zlib(float16) base64
# ΧΩΡΙΣ να καλεί το OpenAI API
python reembed_lightrag_openai.py \
    --work-dir ./lightrag_data \
    --repair-only
```

### Format vectors: γιατί zlib + float16

Το LightRAG αποθηκεύει vectors στα `vdb_*.json` ως:

```
base64( zlib( float16_bytes ) )
```

Αντί για raw float list. Αυτό:
- **Μειώνει το μέγεθος** κατά ~10x (float32 → float16 + compression)
- **Απαιτείται** από το LightRAG runtime — raw lists προκαλούν `TypeError`

Το repair-only mode διορθώνει legacy αρχεία που έχουν raw lists:

```json
// Πριν (λάθος — προκαλεί TypeError)
{"id": "abc", "vector": [0.123, 0.456, ...], "content": "..."}

// Μετά (σωστό)
{"id": "abc", "vector": "H4sIAAAAAAAA...(base64)...", "content": "..."}
```

### Έξοδος

```
[EMBED] ./lightrag_data/gdpr/vdb_chunks.json: 100%  91/91 rows
[DONE]  ./lightrag_data/gdpr/vdb_entities.json: 847 rows updated
[REPAIRED] ./lightrag_data/nis2/vdb_chunks.json -> converted=45, already_ok=0
```

---

## 11. MERGED mode και BM25 Routing

Το MERGED mode επιτρέπει cross-law queries που αφορούν και GDPR και NIS2.

### Πώς γίνεται η δρομολόγηση

Όταν `law_name="MERGED"`, το σύστημα χρησιμοποιεί **BM25 keyword scoring** για να αποφασίσει ποιο store είναι κυρίαρχο:

```python
MERGED_LAW_BM25_PROFILES = {
    "GDPR": (
        "gdpr γκπδ προσωπικ δεδομένα data protection privacy consent "
        "controller processor dpo υποκειμενο αρθρο 25 αρθρο 30 ..."
    ),
    "NIS2": (
        "nis2 κυβερνοασφαλεια cybersecurity network information "
        "csirt incident reporting risk management supply chain ..."
    ),
}
```

### Παραδείγματα δρομολόγησης

| Query | BM25 Score GDPR | BM25 Score NIS2 | Αποτέλεσμα |
|---|---|---|---|
| "Πώς ορίζεται ο υπεύθυνος επεξεργασίας;" | **Υψηλό** | Χαμηλό | → GDPR store |
| "Ποιες οντότητες είναι essential για NIS2;" | Χαμηλό | **Υψηλό** | → NIS2 store |
| "Μεταξύ GDPR και NIS2 ποιο έχει αυστηρότερα πρόστιμα;" | Μέτριο | Μέτριο | → Και τα δύο |

### Πρακτική συμβουλή

Για **καθαρές απαντήσεις**, ανέφερε ρητά το νόμο:
- ✅ "Τι λέει το **GDPR** για τα δικαιώματα του υποκειμένου;"
- ❌ "Τι λέει ο νόμος για τα δικαιώματα;" (ασαφές — μπορεί να μπλέξει)

---

## 12. Custom Graph Ingestion

Μπορείς να φτιάξεις **ιδιωτικό γνωσιακό γράφο** από τα δικά σου έγγραφα.

### Endpoint

```http
POST /lightrag/custom/ingest/stream
Content-Type: multipart/form-data

graph_name: my_company_policy
files: policy.md, procedures.txt
```

### Smart Markdown Chunking

Για `.md` αρχεία, το σύστημα χρησιμοποιεί τον `_smart_markdown_chunks()` αλγόριθμο:

```
# Main heading
## Section A
### Άρθρο 1
1. Πρώτη παράγραφος...
2. Δεύτερη παράγραφος (merged αν < 900 chars)...

### Άρθρο 2
...
```

**Λογική chunking:**
- Blocks άρθρων (όπου header = "Άρθρο X") **συγχωνεύονται** μέχρι `MARKDOWN_TARGET_CHARS=2200`
- Regular sections τεμαχίζονται ανά παράγραφο, target `TEXT_TARGET_CHARS=1800`
- Κάθε chunk φέρει metadata: `Graph`, `Source`, `Hierarchy`, `Marker`

```
Graph: USER_MY_COMPANY_POLICY
Source: policy.md
Hierarchy: Main heading > Section A > Άρθρο 1
Marker: 1.

Πρώτη παράγραφος κειμένου...
```

### Query στο custom graph

```json
POST /lightrag/chat/stream
{
  "message": "Ποιες είναι οι υποχρεώσεις μας για incident response;",
  "session_id": "xyz",
  "law_name": "USER_MY_COMPANY_POLICY",
  "agent_mode": true
}
```

---

## 13. Neo4j Visualisation

Το Neo4j είναι **προαιρετικό** component για οπτικοποίηση της κατάστασης ingestion.

### Τι αποθηκεύεται στο Neo4j

Κατά την ingestion, για κάθε chunk:

```cypher
MERGE (l:Law {name: "GDPR"})
MERGE (c:Chunk {name: "chunk_0025.txt", law_name: "GDPR"})
MERGE (l)-[:HAS_CHUNK]->(c)
SET c.status = "done",
    c.updated_at = "2026-03-15T10:00:00Z"
```

### Ρύθμιση

```env
NEO4J_URI=neo4j://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=my_password
NEO4J_DATABASE=neo4j
```

### Αν το Neo4j δεν είναι διαθέσιμο

Ο server **δεν αποτυγχάνει** — απλά εκτυπώνεται:
```
Neo4j visualizer disabled: [Errno 111] Connection refused
```

Όλη η λειτουργικότητα συνεχίζει κανονικά χωρίς Neo4j.

---

## 14. Οδηγός Αντιμετώπισης Προβλημάτων

### Πρόβλημα: `TypeError: object of type 'list' is not supported`

**Αιτία:** Τα vectors στα `vdb_*.json` είναι σε raw float list format αντί για compressed base64.

**Λύση:**
```bash
python reembed_lightrag_openai.py --work-dir ./lightrag_data --repair-only
```

---

### Πρόβλημα: Chat επιστρέφει "Δεν γνωρίζω" για γνωστά άρθρα

**Αιτία:** Η ingestion δεν έχει τρέξει, ή τα chunks δεν είναι στο σωστό directory.

**Διάγνωση:**
```bash
# Έλεγξε αν υπάρχουν chunks
ls ./chunks_output/GDPR/

# Έλεγξε αν έχει τρέξει ingestion
ls ./lightrag_data/gdpr/vdb_chunks.json
```

**Λύση:**
```bash
# Τρέξε ingestion μέσω curl
curl -X POST http://localhost:8000/lightrag/ingest/stream \
     -H "Content-Type: application/json" \
     -d '{"laws": ["GDPR"], "reset": false}'
```

---

### Πρόβλημα: Αργές απαντήσεις σε αgentic mode

**Αιτία:** Πολλά follow-up queries ή μεγάλα TOP_K.

**Λύση:**
```env
AGENTIC_MAX_FOLLOW_UP_QUERIES=2
LIGHTRAG_FOLLOWUP_TOP_K=4
LIGHTRAG_FOLLOWUP_CHUNK_TOP_K=2
```

---

### Πρόβλημα: Υποβάθμιση ποιότητας μετά αλλαγή embedding model

**Αιτία:** Τα αποθηκευμένα vectors δεν ταιριάζουν με το νέο μοντέλο.

**Λύση — ΣΕΙΡΑ ΒΗΜΑΤΩΝ:**
1. Ενημέρωσε `EMBED_MODEL` και `EMBED_DIM` στο `.env`
2. Τρέξε `reembed_lightrag_openai.py` για full re-embed
3. Επαλήθευσε ότι τα `vdb_*.json` ενημερώθηκαν (timestamp αλλαγής)
4. Επανεκκίνησε τον server

---

### Πρόβλημα: MERGED mode επιστρέφει μόνο GDPR απαντήσεις

**Αιτία:** Η NIS2 ingestion δεν έχει τρέξει, ή το query έχει ισχυρά GDPR keywords.

**Λύση:**
```bash
# Ingestion NIS2
curl -X POST http://localhost:8000/lightrag/ingest/stream \
     -H "Content-Type: application/json" \
     -d '{"laws": ["NIS2"]}'

# Ή χρησιμοποίησε law_name="NIS2" αντί για "MERGED"
```
