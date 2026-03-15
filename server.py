from typing import List, Optional, AsyncGenerator, AsyncIterator, Dict, Any, Tuple
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
from datetime import datetime, timezone
from functools import partial
import os
import shutil
import chromadb
from openai import OpenAI
from neo4j import GraphDatabase
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc
import json
import asyncio
import uuid
import re as _re
import math as _math
from concurrent.futures import ThreadPoolExecutor
import unicodedata as _ud

try:
    from openpyxl import load_workbook
except Exception:
    load_workbook = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    from docx import Document
except Exception:
    Document = None

_executor = ThreadPoolExecutor(max_workers=4)


def _load_local_env_file(env_path: str = ".env") -> None:
    env_file = Path(env_path)
    if not env_file.exists() or not env_file.is_file():
        return

    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            if not key or key in os.environ:
                continue

            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]

            os.environ[key] = value
    except Exception as exc:
        print(f"Warning: failed to load {env_file}: {exc}")


_load_local_env_file()

# --- ΡΥΘΜΙΣΕΙΣ (SETTINGS) ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-5.1")
LLM_MEMORY_MODEL = os.getenv("LLM_MEMORY_MODEL", LLM_MODEL)
OCR_MODEL = os.getenv("OCR_MODEL", LLM_MODEL)
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1536"))
CHROMA_PATH = "./chroma_data"
DEFAULT_COLLECTION = "my_docs"

LIGHTRAG_WORK_DIR = os.getenv("LIGHTRAG_WORK_DIR", "./lightrag_data")
CHUNKS_BASE_DIR = os.getenv("CHUNKS_BASE_DIR", "./chunks_output")
SUPPORTED_LAWS = ["GDPR", "NIS2"]
QUERY_LAWS = ["GDPR", "NIS2", "MERGED"]
CUSTOM_LIGHTRAG_PREFIX = "USER_"
CUSTOM_LIGHTRAG_UPLOADS_DIR = Path(os.getenv("CUSTOM_LIGHTRAG_UPLOADS_DIR", "./lightrag_data/user_uploads"))

MARKDOWN_TARGET_CHARS = int(os.getenv("MARKDOWN_TARGET_CHARS", "2200"))
MARKDOWN_MIN_CHARS = int(os.getenv("MARKDOWN_MIN_CHARS", "900"))
TEXT_TARGET_CHARS = int(os.getenv("TEXT_TARGET_CHARS", "1800"))
TEXT_MIN_CHARS = int(os.getenv("TEXT_MIN_CHARS", "700"))

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Query Rephrasing
ENABLE_QUERY_REPHRASING = True

# --- OpenAI Client ---
def _openai_base_url_or_none() -> Optional[str]:
    return OPENAI_BASE_URL.strip() or None


def _require_openai_api_key() -> None:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing. Set it in environment variables.")


openai_client: Optional[OpenAI] = None


def get_openai_client() -> OpenAI:
    global openai_client
    if openai_client is not None:
        return openai_client

    _require_openai_api_key()
    kwargs: Dict[str, Any] = {"api_key": OPENAI_API_KEY}
    base_url = _openai_base_url_or_none()
    if base_url:
        kwargs["base_url"] = base_url

    openai_client = OpenAI(**kwargs)
    return openai_client

# --- FastAPI App ---
app = FastAPI(title="LawyerAI")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- ChromaDB Client ---
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

# --- Conversation History Store ---
conversation_histories = {}

# --- Models ---
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    session_id: str
    collection_name: Optional[str] = DEFAULT_COLLECTION
    n_results: Optional[int] = 10

class ImageChatRequest(BaseModel):
    message: str
    session_id: str
    image_base64: str
    collection_name: Optional[str] = DEFAULT_COLLECTION
    n_results: Optional[int] = 10

class CollectionInfo(BaseModel):
    name: str
    count: int

class IngestRequest(BaseModel):
    laws: Optional[List[str]] = None
    reset: Optional[bool] = False

class LightRAGQueryRequest(BaseModel):
    message: str
    session_id: str
    law_name: Optional[str] = "GDPR"
    mode: Optional[str] = "mix"
    agent_mode: Optional[bool] = True
    clarification_answers: Optional[Dict[str, Any]] = None
    continuation_token: Optional[str] = None


class ArticleChunkLookupRequest(BaseModel):
    law_name: Optional[str] = "GDPR"
    article: Optional[int] = None
    articles: Optional[List[int]] = None
    max_chunks_per_article: Optional[int] = 3


class NIS2GapItemUpdateRequest(BaseModel):
    status: Optional[str] = None
    owner: Optional[str] = None
    due_date: Optional[str] = None
    notes: Optional[str] = None


AGENTIC_MAX_FOLLOW_UP_QUERIES = int(os.getenv("AGENTIC_MAX_FOLLOW_UP_QUERIES", "3"))
AGENTIC_MAX_CLARIFICATION_QUESTIONS = 3
LIGHTRAG_TOP_K = int(os.getenv("LIGHTRAG_TOP_K", "12"))
LIGHTRAG_CHUNK_TOP_K = int(os.getenv("LIGHTRAG_CHUNK_TOP_K", "10"))
LIGHTRAG_MAX_TOTAL_TOKENS = int(os.getenv("LIGHTRAG_MAX_TOTAL_TOKENS", "12000"))
LIGHTRAG_SIMPLE_TOP_K = int(os.getenv("LIGHTRAG_SIMPLE_TOP_K", "20"))
LIGHTRAG_SIMPLE_CHUNK_TOP_K = int(os.getenv("LIGHTRAG_SIMPLE_CHUNK_TOP_K", "16"))
LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS = int(os.getenv("LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS", "18000"))
LIGHTRAG_FOLLOWUP_TOP_K = int(os.getenv("LIGHTRAG_FOLLOWUP_TOP_K", "8"))
LIGHTRAG_FOLLOWUP_CHUNK_TOP_K = int(os.getenv("LIGHTRAG_FOLLOWUP_CHUNK_TOP_K", "4"))
LIGHTRAG_FOLLOWUP_MAX_TOTAL_TOKENS = int(os.getenv("LIGHTRAG_FOLLOWUP_MAX_TOTAL_TOKENS", "8000"))
NIS2_GAP_TOOL_PATH = os.getenv("NIS2_GAP_TOOL_PATH", "./EAK-Gap-Analysis-Tool-FINAL (1).xlsx")
NIS2_GAP_DATA_DIR = Path(os.getenv("NIS2_GAP_DATA_DIR", "./nis2_gap_data"))
NIS2_GAP_UPLOADS_DIR = NIS2_GAP_DATA_DIR / "uploads"
NIS2_GAP_REPORTS_DIR = NIS2_GAP_DATA_DIR / "reports"
NIS2_MAX_REQUIREMENTS_DEFAULT = int(os.getenv("NIS2_MAX_REQUIREMENTS_DEFAULT", "60"))
NIS2_MAX_REQUIREMENTS_LIMIT = int(os.getenv("NIS2_MAX_REQUIREMENTS_LIMIT", "220"))
NIS2_BATCH_SIZE = int(os.getenv("NIS2_BATCH_SIZE", "15"))
INSUFFICIENT_ANSWER_MARKERS = (
    "δεν γνωρίζ",
    "δεν έχω αρκετ",
    "δεν υπάρχουν αρκετ",
    "insufficient",
    "not enough information",
    "need more information",
    "depends on",
    "εξαρτάται από",
)
COMPANY_CONTEXT_KEYWORDS = (
    "εταιρ",
    "οργανισ",
    "company",
    "organisation",
    "organization",
    "επιχείρη",
    "πάροχ",
    "operator",
)
DEVELOPMENT_KEYWORDS = (
    "ανάπτυξ",
    "αναπτυξ",
    "development",
    "developer",
    "software",
    "system",
    "supplier",
    "vendor",
    "outsourc",
    "third part",
)

MERGED_LAW_ALIASES = {
    "GDPR": ("gdpr", "γκπδ", "general data protection regulation"),
    "NIS2": ("nis2", "νισ2", "νισ 2", "nis 2", "directive (eu) 2022/2555"),
}

MERGED_LAW_BM25_PROFILES = {
    "GDPR": (
        "gdpr γκπδ προσωπικ προσωπικά δεδομένα data protection privacy consent "
        "controller processor υπευθυνος επεξεργασιας εκτελων dpo υποκειμενο "
        "δικαιωματα αρθρο 12 αρθρο 13 αρθρο 14 αρθρο 15 αρθρο 16 αρθρο 17 αρθρο 18 "
        "αρθρο 20 αρθρο 21 αρθρο 22 αρθρο 25 αρθρο 30 παραβιαση δεδομενων article 25 article 30"
    ),
    "NIS2": (
        "nis2 νισ2 κυβερνοασφαλεια cybersecurity network information systems "
        "essential important entities csirt incident reporting risk management "
        "business continuity supply chain εποπτεια αρμοδιες αρχες article 20 article 21 article 23"
    ),
}

MERGED_BM25_STOPWORDS = {
    "και", "ή", "η", "ο", "οι", "του", "της", "των", "στο", "στη", "να", "σε", "για", "με",
    "the", "and", "or", "to", "of", "for", "in", "on", "a", "an", "is", "are",
    "τι", "πως", "ποιο", "ποια", "μου", "πες", "δώσε",
}

agent_continuations: Dict[str, Dict[str, Any]] = {}

_md_header_re = _re.compile(r"^(#{1,6})\s+(.*)$")
_md_top_paragraph_re = _re.compile(r"^(\d+)\.(?:\s+|$)")


def _normalize_chunk_text(text: str) -> str:
    return _re.sub(r"\n{3,}", "\n\n", (text or "").strip())


def _strip_accents_lower(text: str) -> str:
    normalized = _ud.normalize("NFD", text or "")
    return "".join(ch for ch in normalized if _ud.category(ch) != "Mn").lower()


def _sanitize_graph_name(graph_name: str) -> str:
    cleaned = _re.sub(r"[^A-Za-z0-9_-]+", "_", (graph_name or "").strip())
    cleaned = _re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        raise HTTPException(status_code=400, detail="graph_name must contain letters or numbers.")
    if len(cleaned) > 48:
        cleaned = cleaned[:48].rstrip("_")
    return f"{CUSTOM_LIGHTRAG_PREFIX}{cleaned.upper()}"


def _is_custom_lightrag_collection(name: str) -> bool:
    return isinstance(name, str) and name.upper().startswith(CUSTOM_LIGHTRAG_PREFIX)


def _is_article_header(header_value: str) -> bool:
    compact = (header_value or "").replace("\xa0", " ").strip()
    compact_norm = _strip_accents_lower(compact)
    return compact_norm.startswith("αρθρο") or compact_norm.startswith("article")


def _build_markdown_hierarchy(headers: Dict[int, str], marker: str = "") -> str:
    parts = [value for _, value in sorted(headers.items()) if value]
    if marker:
        parts.append(marker)
    return " > ".join(parts)


def _merge_blocks_by_size(blocks: List[Tuple[str, str]], target_chars: int, min_chars: int) -> List[Tuple[List[str], str]]:
    merged: List[Tuple[List[str], str]] = []
    pending_markers: List[str] = []
    pending_lines: List[str] = []

    for marker, block_text in blocks:
        normalized = _normalize_chunk_text(block_text)
        if not normalized:
            continue

        candidate_lines = pending_lines + [normalized]
        candidate_markers = pending_markers + [marker]
        candidate_text = _normalize_chunk_text("\n\n".join(candidate_lines))
        pending_text = _normalize_chunk_text("\n\n".join(pending_lines)) if pending_lines else ""

        if not pending_lines:
            pending_lines = [normalized]
            pending_markers = [marker]
            continue

        if len(candidate_text) <= target_chars or len(pending_text) < min_chars:
            pending_lines = candidate_lines
            pending_markers = candidate_markers
            continue

        merged.append((pending_markers[:], pending_text))
        pending_lines = [normalized]
        pending_markers = [marker]

    if pending_lines:
        trailing_text = _normalize_chunk_text("\n\n".join(pending_lines))
        if merged and len(trailing_text) < min_chars:
            previous_markers, previous_text = merged[-1]
            merged[-1] = (previous_markers + pending_markers, _normalize_chunk_text(f"{previous_text}\n\n{trailing_text}"))
        else:
            merged.append((pending_markers[:], trailing_text))

    return merged


def _split_plain_text_chunks(text: str, target_chars: int = TEXT_TARGET_CHARS, min_chars: int = TEXT_MIN_CHARS) -> List[str]:
    normalized = _normalize_chunk_text(text)
    if not normalized:
        return []

    paragraphs = [p.strip() for p in _re.split(r"\n\s*\n", normalized) if p.strip()]
    blocks = [("", p) for p in paragraphs] if paragraphs else [("", normalized)]
    merged = _merge_blocks_by_size(blocks, target_chars=target_chars, min_chars=min_chars)
    return [chunk_text for _, chunk_text in merged if chunk_text]


def _smart_markdown_chunks(markdown_text: str) -> List[Tuple[str, str, str]]:
    lines = (markdown_text or "").splitlines()
    headers: Dict[int, str] = {1: "", 2: "", 3: "", 4: "", 5: "", 6: ""}
    current_marker = ""
    current_lines: List[str] = []
    article_blocks: List[Tuple[str, str]] = []
    output: List[Tuple[str, str, str]] = []
    in_article = False

    def _flush_regular() -> None:
        regular_text = _normalize_chunk_text("\n".join(current_lines))
        if not regular_text:
            current_lines.clear()
            return
        hierarchy = _build_markdown_hierarchy(headers, current_marker)
        for piece in _split_plain_text_chunks(regular_text):
            output.append((hierarchy, current_marker, piece))
        current_lines.clear()

    def _flush_article_block() -> None:
        block_text = _normalize_chunk_text("\n".join(current_lines))
        if block_text:
            article_blocks.append((current_marker, block_text))
        current_lines.clear()

    def _flush_article_chunks() -> None:
        _flush_article_block()
        merged_blocks = _merge_blocks_by_size(
            article_blocks,
            target_chars=MARKDOWN_TARGET_CHARS,
            min_chars=MARKDOWN_MIN_CHARS,
        )
        for markers, text_piece in merged_blocks:
            marker_text = ""
            non_empty = [m for m in markers if m]
            if len(non_empty) == 1:
                marker_text = non_empty[0]
            elif len(non_empty) > 1:
                marker_text = f"{non_empty[0]}-{non_empty[-1]}"
            hierarchy = _build_markdown_hierarchy(headers, marker_text)
            output.append((hierarchy, marker_text, text_piece))
        article_blocks.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            if current_lines and current_lines[-1] != "":
                current_lines.append("")
            continue

        header_match = _md_header_re.match(line)
        if header_match:
            if in_article:
                _flush_article_chunks()
            else:
                _flush_regular()

            level = len(header_match.group(1))
            value = header_match.group(2).strip()
            headers[level] = value
            for idx in range(level + 1, 7):
                headers[idx] = ""

            current_marker = ""
            in_article = any(_is_article_header(h) for h in headers.values() if h)
            continue

        if in_article:
            top_match = _md_top_paragraph_re.match(line)
            if top_match:
                _flush_article_block()
                current_marker = f"{top_match.group(1)}."
                current_lines.append(line)
                continue

        current_lines.append(line)

    if in_article:
        _flush_article_chunks()
    else:
        _flush_regular()

    return output


def _format_custom_chunk(collection_name: str, source_name: str, text: str, hierarchy: str = "", marker: str = "") -> str:
    result = f"Graph: {collection_name}\nSource: {source_name}\n"
    if hierarchy:
        result += f"Hierarchy: {hierarchy}\n"
    if marker and marker not in hierarchy:
        result += f"Marker: {marker}\n"
    result += f"\n{_normalize_chunk_text(text)}\n"
    return result


def _build_chunks_for_uploaded_file(collection_name: str, source_name: str, suffix: str, raw_text: str) -> List[str]:
    if suffix == ".md":
        chunks = []
        for hierarchy, marker, text_piece in _smart_markdown_chunks(raw_text):
            chunks.append(_format_custom_chunk(collection_name, source_name, text_piece, hierarchy=hierarchy, marker=marker))
        return chunks

    return [
        _format_custom_chunk(collection_name, source_name, piece)
        for piece in _split_plain_text_chunks(raw_text)
    ]


async def deepseek_api_complete(
    prompt,
    system_prompt=None,
    history_messages=[],
    enable_cot: bool = False,
    keyword_extraction=False,
    **kwargs,
) -> str:
    _ = enable_cot
    _ = keyword_extraction
    _require_openai_api_key()

    kwargs.pop("hashing_kv", None)
    kwargs.pop("max_tokens", None)
    kwargs.pop("response_format", None)
    stream = kwargs.pop("stream", None)

    return await openai_complete_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        api_key=OPENAI_API_KEY,
        base_url=_openai_base_url_or_none(),
        stream=stream,
        **kwargs,
    )


class Neo4jVisualizer:
    def __init__(self):
        self.driver = None
        try:
            self.driver = GraphDatabase.driver(
                NEO4J_URI,
                auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
            )
            self.driver.verify_connectivity()
            print(f"Neo4j visualizer enabled at {NEO4J_URI}")
        except Exception as e:
            self.driver = None
            print(f"Neo4j visualizer disabled: {e}")

    @property
    def enabled(self) -> bool:
        return self.driver is not None

    def close(self):
        if self.driver:
            self.driver.close()

    def mark_chunk_status(self, law_name: str, chunk_name: str, status: str, error: str = ""):
        if not self.driver:
            return

        now = datetime.now(timezone.utc).isoformat()
        query = """
        MERGE (l:Law {name: $law_name})
        MERGE (c:Chunk {name: $chunk_name, law_name: $law_name})
        MERGE (l)-[:HAS_CHUNK]->(c)
        SET c.status = $status,
            c.error = $error,
            c.updated_at = $updated_at
        """
        with self.driver.session(database=NEO4J_DATABASE) as session:
            session.run(
                query,
                law_name=law_name,
                chunk_name=chunk_name,
                status=status,
                error=error,
                updated_at=now,
            )


class LightRAGManager:
    def __init__(self):
        self._rags: Dict[str, LightRAG] = {}
        self._init_lock = asyncio.Lock()
        self._embedding_dim: Optional[int] = None
        self.visualizer = Neo4jVisualizer()

    async def _detect_embedding_dim(self) -> int:
        if self._embedding_dim is not None:
            return self._embedding_dim

        loop = asyncio.get_event_loop()

        def _probe_dim() -> int:
            client = get_openai_client()
            emb = client.embeddings.create(model=EMBED_MODEL, input="dimension probe")
            return len(emb.data[0].embedding)

        self._embedding_dim = await loop.run_in_executor(_executor, _probe_dim)
        return self._embedding_dim

    async def _get_or_create_rag(self, law_name: str) -> LightRAG:
        normalized_law = law_name.upper()
        if normalized_law in self._rags:
            return self._rags[normalized_law]

        async with self._init_lock:
            if normalized_law in self._rags:
                return self._rags[normalized_law]

            embed_dim = await self._detect_embedding_dim()
            working_dir = os.path.join(LIGHTRAG_WORK_DIR, normalized_law.lower())
            os.makedirs(working_dir, exist_ok=True)

            _embed_kwargs: Dict[str, Any] = {
                "api_key": OPENAI_API_KEY,
                "model": EMBED_MODEL,
            }
            base_url = _openai_base_url_or_none()
            if base_url:
                _embed_kwargs["base_url"] = base_url

            embedding_func = EmbeddingFunc(
                embedding_dim=embed_dim,
                max_token_size=8192,
                model_name=EMBED_MODEL,
                func=partial(
                    openai_embed.func,
                    **_embed_kwargs,
                ),
            )

            rag = LightRAG(
                working_dir=working_dir,
                llm_model_func=deepseek_api_complete,
                llm_model_name=LLM_MODEL,
                llm_model_max_async=3,
                embedding_func=embedding_func,
            )
            await rag.initialize_storages()
            self._rags[normalized_law] = rag
            return rag

    async def ingest_law(self, law_name: str) -> AsyncGenerator[Dict[str, Any], None]:
        normalized_law = law_name.upper()
        if normalized_law not in SUPPORTED_LAWS:
            raise HTTPException(status_code=400, detail=f"Unsupported law: {law_name}")

        chunk_dir = Path(CHUNKS_BASE_DIR) / normalized_law
        if not chunk_dir.exists():
            raise HTTPException(status_code=404, detail=f"Chunks not found for {normalized_law}")

        chunk_files = sorted(chunk_dir.glob("chunk_*.txt"))
        if not chunk_files:
            raise HTTPException(status_code=404, detail=f"No chunk files found in {chunk_dir}")

        rag = await self._get_or_create_rag(normalized_law)
        total_available = len(chunk_files)

        # Resume support: skip chunks already marked as processed by LightRAG.
        processed_doc_ids = set()
        doc_status_path = Path(LIGHTRAG_WORK_DIR) / normalized_law.lower() / "kv_store_doc_status.json"
        if doc_status_path.exists():
            try:
                doc_status_data = json.loads(doc_status_path.read_text(encoding="utf-8"))
                processed_doc_ids = {
                    doc_id
                    for doc_id, info in doc_status_data.items()
                    if isinstance(info, dict) and info.get("status") == "processed"
                }
            except Exception:
                # If status file cannot be parsed, continue with full ingestion.
                processed_doc_ids = set()

        chunk_files = [
            chunk_path
            for chunk_path in chunk_files
            if f"{normalized_law}:{chunk_path.name}" not in processed_doc_ids
        ]
        total = len(chunk_files)

        yield {
            "type": "law_start",
            "law": normalized_law,
            "total": total,
            "total_available": total_available,
            "already_processed": total_available - total,
        }

        if total == 0:
            yield {
                "type": "law_done",
                "law": normalized_law,
                "total": 0,
            }
            return

        # Process chunks in batches of 3 so parallel LLM slots stay busy.
        INGEST_BATCH = 3

        async def _insert_one(idx: int, chunk_path: Path):
            chunk_name = chunk_path.name
            text = chunk_path.read_text(encoding="utf-8")
            doc_id = f"{normalized_law}:{chunk_name}"
            await rag.ainsert(
                text,
                ids=doc_id,
                file_paths=str(chunk_path),
                track_id=doc_id,
            )
            return idx, chunk_path, None

        for batch_start in range(0, total, INGEST_BATCH):
            batch = list(enumerate(chunk_files[batch_start:batch_start + INGEST_BATCH],
                                   start=batch_start + 1))

            # Signal chunk_start for every item in the batch
            for idx, chunk_path in batch:
                chunk_name = chunk_path.name
                self.visualizer.mark_chunk_status(normalized_law, chunk_name, "processing")
                yield {
                    "type": "chunk_start",
                    "law": normalized_law,
                    "chunk": chunk_name,
                    "index": idx,
                    "total": total,
                }

            tasks = [asyncio.create_task(_insert_one(idx, cp)) for idx, cp in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for (idx, chunk_path), result in zip(batch, results):
                chunk_name = chunk_path.name
                if isinstance(result, Exception):
                    self.visualizer.mark_chunk_status(normalized_law, chunk_name, "failed", str(result))
                    yield {
                        "type": "chunk_error",
                        "law": normalized_law,
                        "chunk": chunk_name,
                        "index": idx,
                        "total": total,
                        "error": str(result),
                    }
                else:
                    self.visualizer.mark_chunk_status(normalized_law, chunk_name, "done")
                    yield {
                        "type": "chunk_done",
                        "law": normalized_law,
                        "chunk": chunk_name,
                        "index": idx,
                        "total": total,
                    }

        yield {
            "type": "law_done",
            "law": normalized_law,
            "total": total,
        }

    async def reset_collection(self, collection_name: str) -> None:
        normalized = collection_name.upper()
        self._rags.pop(normalized, None)
        work_dir = Path(LIGHTRAG_WORK_DIR) / normalized.lower()
        if work_dir.exists() and work_dir.is_dir():
            shutil.rmtree(work_dir, ignore_errors=True)

    async def ingest_custom_chunk_files(
        self,
        collection_name: str,
        chunk_files: List[Path],
    ) -> AsyncGenerator[Dict[str, Any], None]:
        normalized_collection = collection_name.upper()
        if not chunk_files:
            raise HTTPException(status_code=400, detail="No chunk files were generated for ingestion.")

        rag = await self._get_or_create_rag(normalized_collection)
        total = len(chunk_files)
        yield {
            "type": "law_start",
            "law": normalized_collection,
            "total": total,
            "total_available": total,
            "already_processed": 0,
        }

        ingest_batch = 3

        async def _insert_one(idx: int, chunk_path: Path):
            chunk_name = chunk_path.name
            text = chunk_path.read_text(encoding="utf-8")
            doc_id = f"{normalized_collection}:{chunk_name}"
            await rag.ainsert(
                text,
                ids=doc_id,
                file_paths=str(chunk_path),
                track_id=doc_id,
            )
            return idx, chunk_path, None

        for batch_start in range(0, total, ingest_batch):
            batch = list(enumerate(chunk_files[batch_start:batch_start + ingest_batch], start=batch_start + 1))
            for idx, chunk_path in batch:
                chunk_name = chunk_path.name
                self.visualizer.mark_chunk_status(normalized_collection, chunk_name, "processing")
                yield {
                    "type": "chunk_start",
                    "law": normalized_collection,
                    "chunk": chunk_name,
                    "index": idx,
                    "total": total,
                }

            tasks = [asyncio.create_task(_insert_one(idx, cp)) for idx, cp in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for (idx, chunk_path), result in zip(batch, results):
                chunk_name = chunk_path.name
                if isinstance(result, Exception):
                    self.visualizer.mark_chunk_status(normalized_collection, chunk_name, "failed", str(result))
                    yield {
                        "type": "chunk_error",
                        "law": normalized_collection,
                        "chunk": chunk_name,
                        "index": idx,
                        "total": total,
                        "error": str(result),
                    }
                else:
                    self.visualizer.mark_chunk_status(normalized_collection, chunk_name, "done")
                    yield {
                        "type": "chunk_done",
                        "law": normalized_collection,
                        "chunk": chunk_name,
                        "index": idx,
                        "total": total,
                    }

        yield {
            "type": "law_done",
            "law": normalized_collection,
            "total": total,
        }

    def _build_query_param(
        self,
        mode: str,
        top_k: Optional[int] = None,
        chunk_top_k: Optional[int] = None,
        max_total_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> QueryParam:
        query_top_k = max(1, int(top_k if top_k is not None else LIGHTRAG_TOP_K))
        query_chunk_top_k = max(1, int(chunk_top_k if chunk_top_k is not None else LIGHTRAG_CHUNK_TOP_K))
        query_max_total_tokens = max(1024, int(max_total_tokens if max_total_tokens is not None else LIGHTRAG_MAX_TOTAL_TOKENS))
        return QueryParam(
            mode=mode,
            stream=stream,
            top_k=query_top_k,
            chunk_top_k=query_chunk_top_k,
            max_total_tokens=query_max_total_tokens,
        )

    async def query(
        self,
        law_name: str,
        message: str,
        mode: str = "mix",
        top_k: Optional[int] = None,
        chunk_top_k: Optional[int] = None,
        max_total_tokens: Optional[int] = None,
    ) -> str:
        normalized_law = law_name.upper()
        rag = await self._get_or_create_rag(normalized_law)
        result = await rag.aquery(
            message,
            param=self._build_query_param(
                mode=mode,
                top_k=top_k,
                chunk_top_k=chunk_top_k,
                max_total_tokens=max_total_tokens,
                stream=False,
            ),
        )
        if isinstance(result, str):
            return result
        return "".join([chunk async for chunk in result])

    async def query_stream(
        self,
        law_name: str,
        message: str,
        mode: str = "mix",
        top_k: Optional[int] = None,
        chunk_top_k: Optional[int] = None,
        max_total_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        normalized_law = law_name.upper()
        rag = await self._get_or_create_rag(normalized_law)
        result = await rag.aquery(
            message,
            param=self._build_query_param(
                mode=mode,
                top_k=top_k,
                chunk_top_k=chunk_top_k,
                max_total_tokens=max_total_tokens,
                stream=True,
            ),
        )
        if isinstance(result, str):
            async def _single_chunk() -> AsyncIterator[str]:
                if result:
                    yield result

            return _single_chunk()
        return result


lightrag_manager = LightRAGManager()

# --- Helper Functions ---
def sse_event(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def chunk_text(text: str, chunk_size: int = 140) -> List[str]:
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size) if text[i:i + chunk_size]]


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    raw_text = (raw_text or "").strip()
    if not raw_text:
        return {}

    try:
        return json.loads(raw_text)
    except Exception:
        pass

    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}

    try:
        return json.loads(raw_text[start:end + 1])
    except Exception:
        return {}


def extract_json_array(raw_text: str) -> List[Any]:
    raw_text = (raw_text or "").strip()
    if not raw_text:
        return []

    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            return parsed.get("items")
    except Exception:
        pass

    start = raw_text.find("[")
    end = raw_text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []

    try:
        parsed = json.loads(raw_text[start:end + 1])
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def normalize_clarification_answers(raw_answers: Optional[Dict[str, Any]]) -> Dict[str, str]:
    normalized: Dict[str, str] = {}
    for key, value in (raw_answers or {}).items():
        if value is None:
            continue
        if isinstance(value, dict):
            parts = []
            selected = value.get("value") or value.get("label") or value.get("answer")
            custom = value.get("custom") or value.get("free_text") or value.get("notes")
            if selected:
                parts.append(str(selected).strip())
            if custom:
                parts.append(str(custom).strip())
            if parts:
                normalized[key] = " | ".join(part for part in parts if part)
            continue
        if isinstance(value, list):
            parts = [str(item).strip() for item in value if str(item).strip()]
            if parts:
                normalized[key] = ", ".join(parts)
            continue

        text = str(value).strip()
        if text:
            normalized[key] = text
    return normalized


def company_profile_text(answers: Optional[Dict[str, str]]) -> str:
    normalized = normalize_clarification_answers(answers)
    if not normalized:
        return ""
    return "\n".join(f"- {key}: {value}" for key, value in normalized.items())


def detect_requested_laws(query: str) -> List[str]:
    """Detect which law(s) the user explicitly asks for in merged mode."""
    lowered = (query or "").lower()
    requested: List[str] = []
    for law, aliases in MERGED_LAW_ALIASES.items():
        if any(alias in lowered for alias in aliases):
            requested.append(law)
    return requested


def _bm25_tokenize(text: str) -> List[str]:
    tokens = _re.findall(r"[\wά-ώΆ-Ώ]+", (text or "").lower())
    return [tok for tok in tokens if len(tok) >= 2 and tok not in MERGED_BM25_STOPWORDS]


def _bm25_score(query_tokens: List[str], doc_tokens: List[str], all_docs: List[List[str]], k1: float = 1.5, b: float = 0.75) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0

    avgdl = sum(len(doc) for doc in all_docs) / max(1, len(all_docs))
    score = 0.0
    doc_len = len(doc_tokens)

    for term in set(query_tokens):
        tf = doc_tokens.count(term)
        if tf == 0:
            continue
        df = sum(1 for doc in all_docs if term in doc)
        n_docs = len(all_docs)
        idf = _math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
        denom = tf + k1 * (1 - b + b * (doc_len / max(1.0, avgdl)))
        score += idf * ((tf * (k1 + 1)) / max(1e-9, denom))

    return score


def resolve_merged_law_scope(original_query: str, rephrased_query: str, explicit_laws: List[str]) -> Tuple[List[str], str]:
    """Resolve requested laws in MERGED mode using explicit mentions first, BM25 otherwise."""
    if explicit_laws:
        return explicit_laws, "explicit"

    query_text = f"{original_query}\n{rephrased_query}".strip()
    query_tokens = _bm25_tokenize(query_text)
    doc_tokens = {
        law: _bm25_tokenize(profile)
        for law, profile in MERGED_LAW_BM25_PROFILES.items()
    }
    all_docs = list(doc_tokens.values())
    scores = {
        law: _bm25_score(query_tokens, tokens, all_docs)
        for law, tokens in doc_tokens.items()
    }

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_law, top_score = ranked[0]
    second_law, second_score = ranked[1]

    # Confident single-law route only when margin is clearly stronger.
    if top_score > 0 and top_score >= (second_score * 1.25 + 0.15):
        return [top_law], f"bm25:{top_law}:{top_score:.3f}>{second_law}:{second_score:.3f}"

    # Low confidence -> keep both laws but enforce strict separation in prompt.
    return [law for law, _ in ranked], f"bm25:ambiguous:{top_law}:{top_score:.3f},{second_law}:{second_score:.3f}"


def merged_scope_instruction(requested_laws: List[str]) -> str:
    """Instruction injected into merged-mode retrieval prompts to prevent cross-law bleed."""
    if requested_laws == ["GDPR"]:
        return (
            "MERGED_MODE_SCOPE: Χρησιμοποίησε αποκλειστικά υλικό GDPR. "
            "Μην ενσωματώσεις υποχρεώσεις ή όρους από NIS2. "
            "Αν η πληροφορία λείπει στο GDPR context, δήλωσέ το ρητά."
        )
    if requested_laws == ["NIS2"]:
        return (
            "MERGED_MODE_SCOPE: Χρησιμοποίησε αποκλειστικά υλικό NIS2. "
            "Μην ενσωματώσεις υποχρεώσεις ή όρους από GDPR. "
            "Αν η πληροφορία λείπει στο NIS2 context, δήλωσέ το ρητά."
        )
    if set(requested_laws) == {"GDPR", "NIS2"}:
        return (
            "MERGED_MODE_SCOPE: Επιτρέπεται και GDPR και NIS2, αλλά με αυστηρό διαχωρισμό. "
            "Κάθε σημείο να αποδίδεται στον σωστό νόμο και να μην συγχωνεύονται απαιτήσεις."
        )
    return (
        "MERGED_MODE_SCOPE: Δεν προκύπτει ρητός νόμος από το ερώτημα. "
        "Αν χρησιμοποιήσεις και GDPR και NIS2, να τα διαχωρίζεις καθαρά και να μην τα μπερδεύεις."
    )


def default_clarification_questions(query: str, missing_information: List[str]) -> List[Dict[str, Any]]:
    query_lower = (query or "").lower()
    missing_text = " ".join(missing_information or []).lower()
    questions: List[Dict[str, Any]] = []

    if any(keyword in query_lower or keyword in missing_text for keyword in COMPANY_CONTEXT_KEYWORDS):
        questions.append({
            "id": "company_sector",
            "question": "Σε ποια κατηγορία ανήκει περισσότερο η εταιρεία;",
            "reason": "Οι νομικές υποχρεώσεις αλλάζουν ανάλογα με τον τύπο και τον ρόλο του οργανισμού.",
            "options": [
                {"value": "essential_or_important", "label": "Essential / Important entity ή κρίσιμη υπηρεσία"},
                {"value": "technology_provider", "label": "Πάροχος τεχνολογίας / SaaS / software vendor"},
                {"value": "regulated_but_not_critical", "label": "Ρυθμιζόμενη αλλά όχι κρίσιμη επιχείρηση"},
                {"value": "other", "label": "Άλλο / δεν είμαι σίγουρος"},
            ],
            "allow_free_text": True,
            "placeholder": "Περιγράψτε σύντομα τον κλάδο ή τον ρόλο της εταιρείας",
        })

    if "μέγε" in missing_text or "size" in missing_text or any(keyword in query_lower for keyword in COMPANY_CONTEXT_KEYWORDS):
        questions.append({
            "id": "company_size",
            "question": "Ποιο είναι περίπου το μέγεθος της εταιρείας;",
            "reason": "Ορισμένες υποχρεώσεις ή προτεραιότητες εξαρτώνται από το μέγεθος και την ωριμότητα του οργανισμού.",
            "options": [
                {"value": "small", "label": "Μικρή / startup"},
                {"value": "medium", "label": "Μεσαία"},
                {"value": "large", "label": "Μεγάλη / enterprise"},
                {"value": "unknown", "label": "Δεν είμαι σίγουρος"},
            ],
            "allow_free_text": False,
        })

    if any(keyword in query_lower or keyword in missing_text for keyword in DEVELOPMENT_KEYWORDS):
        questions.append({
            "id": "development_model",
            "question": "Η ανάπτυξη και λειτουργία των συστημάτων γίνεται κυρίως εσωτερικά ή από τρίτους;",
            "reason": "Η κατανομή ευθυνών επηρεάζεται από το αν η ανάπτυξη/λειτουργία είναι in-house ή outsourced.",
            "options": [
                {"value": "in_house", "label": "Κυρίως εσωτερικά"},
                {"value": "outsourced", "label": "Κυρίως από τρίτους / vendors"},
                {"value": "hybrid", "label": "Μικτό μοντέλο"},
                {"value": "unknown", "label": "Δεν είμαι σίγουρος"},
            ],
            "allow_free_text": True,
            "placeholder": "Προαιρετικά: πείτε ποιος αναπτύσσει ή λειτουργεί τα βασικά συστήματα",
        })

    if not questions:
        questions.append({
            "id": "company_context",
            "question": "Ποιο στοιχείο της εταιρείας είναι πιο κρίσιμο για να απαντήσουμε σωστά;",
            "reason": "Η αρχική απάντηση ήταν πολύ γενική και χρειάζεται λίγο περισσότερο εταιρικό context.",
            "options": [
                {"value": "sector", "label": "Κλάδος / ρόλος της εταιρείας"},
                {"value": "size", "label": "Μέγεθος / ωριμότητα"},
                {"value": "systems", "label": "Τύπος συστημάτων ή υπηρεσιών"},
                {"value": "other", "label": "Άλλο"},
            ],
            "allow_free_text": True,
            "placeholder": "Προσθέστε ό,τι θεωρείτε σημαντικό",
        })

    return questions[:AGENTIC_MAX_CLARIFICATION_QUESTIONS]


def normalize_clarification_questions(
    questions: Optional[List[Dict[str, Any]]],
    query: str,
    missing_information: List[str],
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for index, item in enumerate(questions or [], start=1):
        if not isinstance(item, dict):
            continue
        question_text = str(item.get("question") or item.get("label") or "").strip()
        if not question_text:
            continue

        options = []
        for option in item.get("options", []):
            if isinstance(option, dict):
                value = str(option.get("value") or option.get("label") or "").strip()
                label = str(option.get("label") or option.get("value") or "").strip()
            else:
                value = str(option).strip()
                label = value

            if value and label:
                options.append({"value": value, "label": label})

        if not options:
            continue

        normalized.append({
            "id": str(item.get("id") or f"clarification_{index}"),
            "question": question_text,
            "reason": str(item.get("reason") or "").strip(),
            "options": options[:5],
            "allow_free_text": bool(item.get("allow_free_text", False)),
            "placeholder": str(item.get("placeholder") or "").strip(),
        })

    if normalized:
        return normalized[:AGENTIC_MAX_CLARIFICATION_QUESTIONS]
    return default_clarification_questions(query, missing_information)


def heuristic_agent_assessment(query: str, answer: str) -> Dict[str, Any]:
    answer_lower = (answer or "").lower()
    query_lower = (query or "").lower()
    insufficient = any(marker in answer_lower for marker in INSUFFICIENT_ANSWER_MARKERS)
    insufficient = insufficient or len((answer or "").strip()) < 220
    needs_company_context = insufficient and any(keyword in query_lower for keyword in COMPANY_CONTEXT_KEYWORDS)
    missing_information = ["company profile and applicability details"] if needs_company_context else []
    follow_up_queries = []
    if insufficient and not needs_company_context:
        follow_up_queries.append(f"{query}\n\nΕστίασε μόνο στα συγκεκριμένα νομικά σημεία που λείπουν ή παραμένουν ασαφή στην αρχική απάντηση.")

    return {
        "sufficient_data": not insufficient,
        "needs_user_clarification": needs_company_context,
        "confidence": 0.35 if insufficient else 0.75,
        "missing_information": missing_information,
        "follow_up_queries": follow_up_queries[:AGENTIC_MAX_FOLLOW_UP_QUERIES],
        "required_articles": [],
        "clarification_questions": default_clarification_questions(query, missing_information) if needs_company_context else [],
    }


async def assess_agentic_answer(
    law_name: str,
    query: str,
    answer: str,
    company_profile: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    profile_text = company_profile_text(company_profile)
    prompt = f"""You are evaluating whether a first-pass LightRAG answer is sufficient to answer a legal/compliance question.

Return strict JSON only with this shape:
{{
  "sufficient_data": true,
  "needs_user_clarification": false,
  "confidence": 0.0,
  "missing_information": ["..."],
  "follow_up_queries": ["..."],
    "required_articles": [25, 26],
  "clarification_questions": [
    {{
      "id": "company_sector",
      "question": "...",
      "reason": "...",
      "options": [{{"value": "...", "label": "..."}}],
      "allow_free_text": true,
      "placeholder": "..."
    }}
  ]
}}

Rules:
- sufficient_data is true only if the current answer can be given to the user without additional RAG calls or company-specific clarifications.
- needs_user_clarification is true only if the missing information depends on the user's company, sector, size, role, or development/outsourcing model.
- Prefer follow_up_queries when the law text likely contains the missing details.
- If specific articles are missing, put the article numbers in required_articles.
- Prefer clarification_questions when the missing details are specific to the company.
- Provide at most {AGENTIC_MAX_FOLLOW_UP_QUERIES} follow_up_queries and at most {AGENTIC_MAX_CLARIFICATION_QUESTIONS} clarification_questions.
- Questions must be multiple-choice friendly.

LAW: {law_name}
USER QUERY:
{query}

KNOWN COMPANY PROFILE:
{profile_text or 'None'}

FIRST ANSWER:
{answer}
"""

    try:
        raw = await deepseek_api_complete(prompt)
        parsed = extract_json_object(raw)
        if not parsed:
            raise ValueError("Empty JSON assessment")
    except Exception:
        parsed = heuristic_agent_assessment(query, answer)

    sufficient_data = bool(parsed.get("sufficient_data", False))
    needs_user_clarification = bool(parsed.get("needs_user_clarification", False))
    missing_information = [str(item).strip() for item in parsed.get("missing_information", []) if str(item).strip()]
    follow_up_queries = [
        str(item).strip()
        for item in parsed.get("follow_up_queries", [])
        if str(item).strip()
    ][:AGENTIC_MAX_FOLLOW_UP_QUERIES]
    required_articles = sorted({
        int(item)
        for item in parsed.get("required_articles", [])
        if isinstance(item, (int, float, str)) and str(item).strip().isdigit()
    })
    clarification_questions = normalize_clarification_questions(
        parsed.get("clarification_questions", []),
        query,
        missing_information,
    ) if needs_user_clarification else []

    if not sufficient_data and not needs_user_clarification and not follow_up_queries and missing_information:
        follow_up_queries = [
            f"{query}\n\nΕστίασε ειδικά σε αυτό το κενό: {item}."
            for item in missing_information[:AGENTIC_MAX_FOLLOW_UP_QUERIES]
        ]

    return {
        "sufficient_data": sufficient_data,
        "needs_user_clarification": needs_user_clarification,
        "confidence": float(parsed.get("confidence", 0.0) or 0.0),
        "missing_information": missing_information,
        "follow_up_queries": follow_up_queries,
        "required_articles": required_articles,
        "clarification_questions": clarification_questions,
    }


def _build_agentic_synthesis_prompt(
    law_name: str,
    original_query: str,
    final_query: str,
    initial_answer: str,
    follow_up_results: List[Dict[str, str]],
    company_profile: Optional[Dict[str, str]] = None,
    merged_scope: Optional[List[str]] = None,
    verbatim_article_excerpts: Optional[List[Dict[str, str]]] = None,
) -> str:
    profile_text = company_profile_text(company_profile)
    follow_up_text = "\n\n".join(
        f"Follow-up query {index}: {item['query']}\nFollow-up answer {index}: {item['answer']}"
        for index, item in enumerate(follow_up_results, start=1)
    ) or "No follow-up queries were needed."

    if verbatim_article_excerpts:
        verbatim_blocks = "\n\n---\n\n".join(
            item["answer"] for item in verbatim_article_excerpts if item.get("answer")
        )
        verbatim_section = f"""ΑΥΘΕΝΤΙΚΟ ΚΕΙΜΕΝΟ ΑΡΘΡΩΝ ΑΠΟ ΤΗ ΒΑΣΗ ΝΟΜΩΝ:
{verbatim_blocks}

⚠️ ΥΠΟΧΡΕΩΤΙΚΟΣ ΚΑΝΟΝΑΣ:
- Το παραπάνω κείμενο είναι το ΕΠΙΣΗΜΟ κείμενο από τη βάση γνώσης. ΕΙΝΑΙ διαθέσιμο.
- ΠΑΡΑΘΕΣΕ ΤΟ ΑΥΤΟΥΣΙΟ στην απάντησή σου (χρησιμοποίησε blockquote ή ενσωμάτωσέ το ρητά).
- ΠΟΤΕ μην γράψεις «δεν έχω το πλήρες κείμενο» ή «δεν περιλαμβάνεται στη βάση» για αυτά τα άρθρα.
- Μετά την παράθεση μπορείς να προσθέσεις επεξήγηση.
"""
    else:
        verbatim_section = ""

    return f"""Σύνθεσε την τελική απάντηση προς τον χρήστη με βάση τα παρακάτω.

Κανόνες:
- Απάντησε στην ίδια γλώσσα με τον χρήστη.
- Να είσαι πρακτικός και σαφής.
- Αν χρησιμοποιείς στοιχεία εταιρικού context, πες το σύντομα ως υπόθεση ή δεδομένο.
- Αν κάτι παραμένει αβέβαιο, πες ακριβώς τι λείπει χωρίς να χαλάσεις την κύρια απάντηση.
- Μην αναφέρεις εσωτερικά βήματα agent, LightRAG, ή αξιολογήσεις επάρκειας.
- Αν ΝΟΜΟΣ=MERGED: μην μπερδεύεις GDPR με NIS2. Αν εμφανίζονται και οι δύο, διαχώρισε ρητά ανά νόμο.

{verbatim_section}ΝΟΜΟΣ: {law_name}
MERGED_SCOPE: {', '.join(merged_scope or []) if merged_scope else 'Not explicitly specified'}
ΑΡΧΙΚΟ ΕΡΩΤΗΜΑ ΧΡΗΣΤΗ:
{original_query}

ΑΝΑΔΙΑΤΥΠΩΜΕΝΟ ΕΡΩΤΗΜΑ:
{final_query}

ΣΤΟΙΧΕΙΑ ΕΤΑΙΡΕΙΑΣ:
{profile_text or 'Δεν δόθηκαν πρόσθετα στοιχεία εταιρείας.'}

ΑΡΧΙΚΗ ΑΠΑΝΤΗΣΗ LIGHTRAG:
{initial_answer}

ΠΡΟΣΘΕΤΑ FOLLOW-UP ΕΥΡΗΜΑΤΑ:
{follow_up_text}
"""


async def synthesize_agentic_answer(
    law_name: str,
    original_query: str,
    final_query: str,
    initial_answer: str,
    follow_up_results: List[Dict[str, str]],
    company_profile: Optional[Dict[str, str]] = None,
    merged_scope: Optional[List[str]] = None,
    verbatim_article_excerpts: Optional[List[Dict[str, str]]] = None,
) -> str:
    prompt = _build_agentic_synthesis_prompt(
        law_name=law_name,
        original_query=original_query,
        final_query=final_query,
        initial_answer=initial_answer,
        follow_up_results=follow_up_results,
        company_profile=company_profile,
        merged_scope=merged_scope,
        verbatim_article_excerpts=verbatim_article_excerpts,
    )

    try:
        synthesized = await deepseek_api_complete(prompt)
    except Exception:
        synthesized = initial_answer
        if follow_up_results:
            synthesized += "\n\n" + "\n\n".join(item["answer"] for item in follow_up_results if item.get("answer"))
    return synthesized.strip()


async def synthesize_agentic_answer_stream(
    law_name: str,
    original_query: str,
    final_query: str,
    initial_answer: str,
    follow_up_results: List[Dict[str, str]],
    company_profile: Optional[Dict[str, str]] = None,
    merged_scope: Optional[List[str]] = None,
    verbatim_article_excerpts: Optional[List[Dict[str, str]]] = None,
) -> AsyncIterator[str]:
    prompt = _build_agentic_synthesis_prompt(
        law_name=law_name,
        original_query=original_query,
        final_query=final_query,
        initial_answer=initial_answer,
        follow_up_results=follow_up_results,
        company_profile=company_profile,
        merged_scope=merged_scope,
        verbatim_article_excerpts=verbatim_article_excerpts,
    )

    try:
        streamed = await deepseek_api_complete(prompt, stream=True)
        if isinstance(streamed, str):
            if streamed:
                yield streamed
            return

        async for chunk in streamed:
            if chunk:
                yield chunk if isinstance(chunk, str) else str(chunk)
        return
    except Exception:
        pass

    fallback = await synthesize_agentic_answer(
        law_name=law_name,
        original_query=original_query,
        final_query=final_query,
        initial_answer=initial_answer,
        follow_up_results=follow_up_results,
        company_profile=company_profile,
        merged_scope=merged_scope,
        verbatim_article_excerpts=verbatim_article_excerpts,
    )
    if fallback:
        yield fallback


# --- Article-range helpers ---

def _extract_article_range(query: str) -> List[int]:
    """Return sorted article numbers when the query asks for a consecutive range, else []."""
    lowered = _strip_accents_lower(query or "")
    # Greek "με" (lit. "with") is commonly used as a range connector: "άρθρα 25 με 30"
    _range_words = r'(?:μεχρι|εως|ως|με\s+το|με|to|through)'
    article_kw = r'(?:αρθρ(?:ο|ου|α)?|article(?:s)?)'
    patterns = [
        rf'{article_kw}\s+(?:απο\s+)?(\d+)\s+{_range_words}\s+(?:το\s+)?(\d+)',
        rf'{article_kw}\s+(?:απο\s+)?(\d+)\s*[-–]\s*(\d+)',
        r'articles?\s+(\d+)\s+(?:to|through)\s+(\d+)',
        rf'απο\s+(?:αρθρ(?:ο|ου|α)?|article)\s+(\d+)\s+{_range_words}\s+(?:το\s+)?(\d+)',
        # bare "25 με 30" without article keyword preceding both numbers
        r'(\d+)\s+(?:μεχρι|εως|ως|με|to|through)\s+(?:το\s+)?(\d+)',
    ]
    for pat in patterns:
        m = _re.search(pat, lowered)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            if 1 <= start < end <= start + 20:  # sanity: max 20-article range
                return list(range(start, end + 1))
    return []


_ARTICLE_NEGATIVE_MARKERS = (
    'δεν υπάρχ',
    'not available',
    'no information',
    'δεν βρέθ',
    'δεν κατέστη',
    'δεν εντοπ',
    'δυστυχώς',
    'δεν έχω',
    'δεν υπάρχουν',
    'no data',
)
_ARTICLE_MIN_CONTENT = 200  # require at least this many chars after the heading

_ARTICLE_SUMMARY_ONLY_MARKERS = (
    'περίληψη',
    'επεξήγηση',
    'δεν έχω στη διάθεσή μου το πλήρες',
    'δεν έχω το πλήρες',
    'δεν διαθέτω το πλήρες',
    'not the full text',
    'summary only',
    'full text',
    'αυτούσιο',
)


def _query_requests_exact_article_text(query: str) -> bool:
    lowered = _strip_accents_lower(query or "")
    # Only treat as explicit exact-text intent when an article id/range/list exists.
    has_article_target = bool(
        _extract_article_range(query)
        or _extract_article_list(query)
        or _extract_article_ids_from_text(query)
    )
    if not has_article_target:
        return False

    intent_markers = (
        'τι λεει το αρθρο',
        'τι οριζει το αρθρο',
        'δωσε το αρθρο',
        'πληρες κειμενο',
        'αυτουσιο',
        'exact text',
        'verbatim',
        'full text',
        'show article',
    )
    return any(marker in lowered for marker in intent_markers)


def _articles_covered(text: str) -> set:
    """Return article numbers that appear to have substantive content in the text."""
    covered: set = set()
    for m in _re.finditer(r'[Άά]ρθρ[αο]\s+(\d+)', text):
        art_num = int(m.group(1))
        start = m.start()
        snippet = text[start:start + 700].lower()
        if not any(marker in snippet for marker in _ARTICLE_NEGATIVE_MARKERS) and not any(marker in snippet for marker in _ARTICLE_SUMMARY_ONLY_MARKERS):
            # Require a minimum amount of substantive text after the heading
            remaining = text[start:]
            # Find where the next article heading is (or end of text)
            next_heading = _re.search(r'[Άά]ρθρ[αο]\s+\d+|[Aa]rticle\s+\d+', remaining[5:])
            section_len = next_heading.start() if next_heading else len(remaining)
            if section_len >= _ARTICLE_MIN_CONTENT:
                covered.add(art_num)
    for m in _re.finditer(r'[Aa]rticle\s+(\d+)', text):
        art_num = int(m.group(1))
        start = m.start()
        snippet = text[start:start + 700].lower()
        if not any(marker in snippet for marker in _ARTICLE_NEGATIVE_MARKERS) and not any(marker in snippet for marker in _ARTICLE_SUMMARY_ONLY_MARKERS):
            remaining = text[start:]
            next_heading = _re.search(r'[Άά]ρθρ[αο]\s+\d+|[Aa]rticle\s+\d+', remaining[5:])
            section_len = next_heading.start() if next_heading else len(remaining)
            if section_len >= _ARTICLE_MIN_CONTENT:
                covered.add(art_num)
    return covered


def _extract_article_list(query: str) -> List[int]:
    """Detect explicit comma/και-separated article lists, e.g. 'άρθρα 25, 26, 27 και 30'."""
    lowered = _strip_accents_lower(query or "")
    # Match "άρθρα/articles N (, N)* (και N)"
    pattern = r'(?:αρθρ(?:ο|ου|α)?|articles?)\s+((?:\d+(?:\s*(?:[,]|και|kai|and)\s*)?)+)'
    m = _re.search(pattern, lowered)
    if m:
        nums = [int(n) for n in _re.findall(r'\d+', m.group(1))]
        # Only treat as a list when it is between 2 and 20 consecutive-ish articles
        if 2 <= len(nums) <= 20 and all(1 <= n <= 300 for n in nums):
            return sorted(set(nums))
    return []


def _batch_article_queries(law_name: str, missing_articles: List[int]) -> List[str]:
    """Pack missing articles into at most AGENTIC_MAX_FOLLOW_UP_QUERIES targeted queries.

    When the number of missing articles fits within the follow-up budget, generate one
    query per article for maximum retrieval precision.  Otherwise batch.
    """
    if not missing_articles:
        return []
    # Prefer individual queries — one article per call is far more reliable than batches.
    if len(missing_articles) <= AGENTIC_MAX_FOLLOW_UP_QUERIES:
        return [
            f"Άρθρο {a} {law_name}: ποιο είναι το πλήρες περιεχόμενο και τι ακριβώς ορίζει;"
            for a in missing_articles
        ]
    batch_size = max(1, _math.ceil(len(missing_articles) / AGENTIC_MAX_FOLLOW_UP_QUERIES))
    queries: List[str] = []
    for i in range(0, len(missing_articles), batch_size):
        batch = missing_articles[i:i + batch_size]
        arts = ' και '.join([f'Άρθρο {a}' for a in batch])
        multi = 'κάθε ένα από αυτά τα άρθρα ξεχωριστά' if len(batch) > 1 else 'αυτό το άρθρο'
        queries.append(
            f"{arts} {law_name}: ποιο είναι το πλήρες περιεχόμενο και τι ορίζει {multi};"
        )
    return queries[:AGENTIC_MAX_FOLLOW_UP_QUERIES]


def _chunk_contains_article(content: str, article_number: int) -> bool:
    if not content:
        return False
    # Prefer hierarchy/header match first, then body fallback.
    header_pat = rf'Ιεραρχία:.*?(?:[Άά]ρθρο|[Aa]rticle)\s*{article_number}\b'
    body_pat = rf'(?:[Άά]ρθρο|[Aa]rticle)\s*{article_number}\b'
    return bool(_re.search(header_pat, content, flags=_re.IGNORECASE | _re.DOTALL) or _re.search(body_pat, content, flags=_re.IGNORECASE))


def lookup_article_chunks(law_name: str, article_number: int, max_chunks: int = 3) -> List[Dict[str, str]]:
    """Deterministically find chunk files that contain a specific article."""
    normalized_law = (law_name or "GDPR").upper()
    if not (1 <= int(article_number) <= 300):
        return []

    laws_to_scan: List[str]
    if normalized_law == "MERGED":
        laws_to_scan = SUPPORTED_LAWS
    elif normalized_law in SUPPORTED_LAWS:
        laws_to_scan = [normalized_law]
    else:
        return []

    hits: List[Dict[str, str]] = []
    max_chunks = max(1, int(max_chunks or 3))

    for law in laws_to_scan:
        chunk_dir = Path(CHUNKS_BASE_DIR) / law
        if not chunk_dir.exists():
            continue

        for chunk_path in sorted(chunk_dir.glob("chunk_*.txt")):
            try:
                text = chunk_path.read_text(encoding="utf-8")
            except Exception:
                continue

            if not _chunk_contains_article(text, article_number):
                continue

            hits.append({
                "law": law,
                "chunk": chunk_path.name,
                "source": f"{law}:{chunk_path.name}",
                "preview": text[:350],
                "excerpt": text[:1800],
            })
            if len(hits) >= max_chunks:
                return hits

    return hits


def lookup_articles_in_chunks(law_name: str, articles: List[int], max_chunks_per_article: int = 3) -> List[Dict[str, Any]]:
    """Batch deterministic article->chunk lookup."""
    normalized = sorted({
        int(a)
        for a in (articles or [])
        if isinstance(a, (int, float, str)) and str(a).strip().isdigit() and 1 <= int(str(a).strip()) <= 300
    })
    max_chunks = max(1, min(10, int(max_chunks_per_article or 3)))

    return [
        {
            "article": article_number,
            "hits": lookup_article_chunks(law_name, article_number, max_chunks=max_chunks),
        }
        for article_number in normalized
    ]


def _extract_article_ids_from_text(text: str) -> List[int]:
    """Extract explicit article ids like 'άρθρο 25' / 'article 25' from free text."""
    if not text:
        return []
    normalized = _strip_accents_lower(text)
    ids = set()
    for m in _re.finditer(r'(?:αρθρ(?:ο|ου|α)?|article(?:s)?)\s+(\d+)', normalized):
        num = int(m.group(1))
        if 1 <= num <= 300:
            ids.add(num)
    return sorted(ids)


def _extract_missing_articles_from_answer(answer: str) -> List[int]:
    """Detect article numbers that are explicitly marked as missing/insufficient in an answer."""
    if not answer:
        return []
    missing = set()
    for m in _re.finditer(r'(?:[Άά]ρθρ[αο]|[Aa]rticle)\s+(\d+)', answer):
        num = int(m.group(1))
        start = max(0, m.start() - 60)
        end = min(len(answer), m.end() + 220)
        snippet = answer[start:end].lower()
        if any(marker in snippet for marker in _ARTICLE_NEGATIVE_MARKERS):
            missing.add(num)
    return sorted(a for a in missing if 1 <= a <= 300)


def _collect_target_article_needs(
    law_name: str,
    original_query: str,
    final_query: str,
    initial_answer: str,
    assessment: Dict[str, Any],
) -> List[int]:
    """Aggregate article ids that should trigger targeted retrieval."""
    candidates = set()

    # 1) User query hints (range/list and explicit article mentions)
    for query_text in (original_query, final_query):
        candidates.update(_extract_article_range(query_text))
        candidates.update(_extract_article_list(query_text))
        candidates.update(_extract_article_ids_from_text(query_text))

    # 2) LLM assessment hints (required_articles + missing information text)
    for num in assessment.get("required_articles", []) or []:
        if isinstance(num, (int, float, str)) and str(num).strip().isdigit():
            parsed = int(str(num).strip())
            if 1 <= parsed <= 300:
                candidates.add(parsed)

    for follow_up_query in assessment.get("follow_up_queries", []) or []:
        candidates.update(_extract_article_ids_from_text(str(follow_up_query)))

    missing_info_text = "\n".join(str(item) for item in assessment.get("missing_information", []) or [])
    candidates.update(_extract_article_ids_from_text(missing_info_text))

    # 3) Initial answer hints where some article is reported as unavailable
    candidates.update(_extract_missing_articles_from_answer(initial_answer))

    if not candidates:
        return []

    # Explicit exact-text requests should always trigger deterministic lookup,
    # even if the first answer mentions the article in summary form.
    if _query_requests_exact_article_text(original_query) or _query_requests_exact_article_text(final_query):
        return sorted(candidates)[: max(AGENTIC_MAX_FOLLOW_UP_QUERIES * 2, AGENTIC_MAX_FOLLOW_UP_QUERIES)]

    covered = _articles_covered(initial_answer)
    missing = sorted(a for a in candidates if a not in covered)
    return missing[: max(AGENTIC_MAX_FOLLOW_UP_QUERIES * 2, AGENTIC_MAX_FOLLOW_UP_QUERIES)]


def get_or_create_history(session_id: str) -> List[tuple]:
    """Get or create conversation history for a session."""
    if session_id not in conversation_histories:
        conversation_histories[session_id] = []
    return conversation_histories[session_id]

def add_to_history(session_id: str, query: str, answer: str):
    """Add a query-answer pair to history."""
    history = get_or_create_history(session_id)
    history.append((query, answer))

def rephrase_query(user_query: str, session_id: str) -> str:
    """Rephrase query based on conversation history."""
    if not ENABLE_QUERY_REPHRASING:
        return user_query

    history = get_or_create_history(session_id)
    if not history:
        return user_query

    history_text = ""
    for i, (q, a) in enumerate(history, 1):
        history_text += f"Ερώτηση {i}: {q}\nΑπάντηση {i}: {a}\n\n"

    rephrase_prompt = f"""Δόθηκε το παρακάτω ιστορικό συνομιλίας και μια νέα ερώτηση από τον χρήστη.
Η νέα ερώτηση μπορεί να αναφέρεται σε προηγούμενες ερωτήσεις ή απαντήσεις.

Η δουλειά σου είναι να αναδιατυπώσεις τη νέα ερώτηση ώστε να είναι πλήρης και αυτοτελής,
χωρίς να χρειάζεται το ιστορικό για να γίνει κατανοητή.

Προσπαθησε γενικα αν υπαρχει αναφορα σε προηγουμενη ερωτηση ή απαντηση να την ενσωματωσεις αναλυτικά στην ερωτηση. Αν ο χρηστης ζηταει να συνεχισεις κατι που ειπες, προσπαθησε να καταλαβεις τι ηταν αυτο και να το ενσωματωσεις στην ερωτηση.

ΙΣΤΟΡΙΚΟ ΣΥΝΟΜΙΛΙΑΣ:
{history_text}

ΝΕΑ ΕΡΩΤΗΣΗ ΧΡΗΣΤΗ:
{user_query}

ΑΝΑΔΙΑΤΥΠΩΜΕΝΗ ΕΡΩΤΗΣΗ (μόνο η ερώτηση, τίποτα άλλο):"""

    try:
        response = get_openai_client().chat.completions.create(
            model=LLM_MEMORY_MODEL,
            messages=[{"role": "user", "content": rephrase_prompt}],
            temperature=0,
        )
        rephrased = (response.choices[0].message.content or "").strip()

        # Clean up response
        for prefix in ["Αναδιατυπωμένη ερώτηση:", "ΑΝΑΔΙΑΤΥΠΩΜΕΝΗ ΕΡΩΤΗΣΗ:"]:
            if rephrased.startswith(prefix):
                rephrased = rephrased.replace(prefix, "").strip()

        return rephrased
    except Exception as e:
        print(f"Rephrasing error: {e}")
        return user_query

def query_vector_db(collection_name: str, query: str, n_results: int = 10):
    """Query the vector database."""
    try:
        collection = chroma_client.get_collection(name=collection_name)
    except Exception:
        return []

    try:
        response = get_openai_client().embeddings.create(model=EMBED_MODEL, input=query)
        query_embedding = response.data[0].embedding

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

        if not results['documents'] or not results['documents'][0]:
            return []

        # Log similarity scores
        print("\n" + "="*80)
        print(f"📊 RAG CORRELATION SCORES - Query: '{query[:100]}...'")
        print("="*80)

        # Return documents with metadata
        docs_with_meta = []
        distances = results.get('distances', [[]])[0] if results.get('distances') else []

        for i, doc in enumerate(results['documents'][0]):
            metadata = results['metadatas'][0][i] if results.get('metadatas') else {}
            source = metadata.get('source', 'Unknown')

            # Calculate similarity percentage (ChromaDB returns distances, lower is better)
            # Convert distance to similarity: similarity = 1 / (1 + distance)
            # Then convert to percentage
            similarity_percent = 0.0
            if i < len(distances):
                distance = distances[i]
                # For L2 distance, convert to similarity percentage
                # Lower distance = higher similarity
                similarity_score = 1 / (1 + distance)
                similarity_percent = similarity_score * 100

                print(f"  [{i+1}] {similarity_percent:6.2f}% | {source[:60]}")
                print(f"      Distance: {distance:.4f} | Preview: {doc[:80]}...")
            else:
                print(f"  [{i+1}] N/A    | {source[:60]}")
                print(f"      Preview: {doc[:80]}...")

            docs_with_meta.append({
                'text': doc,
                'source': source,
                'similarity': similarity_percent
            })

        print("="*80 + "\n")
        return docs_with_meta
    except Exception as e:
        print(f"Vector DB query error: {e}")
        return []

async def stream_llm_response(context_chunks: List[dict], query: str, session_id: str) -> AsyncGenerator[str, None]:
    """Stream LLM response using a background thread so tokens yield immediately."""
    # Build context with sources
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        context_parts.append(f"[Πηγή: {chunk['source']}]\n{chunk['text']}")

    context_text = "\n\n".join(context_parts)

    prompt = f"""Χρησιμοποίησε τις παρακάτω πληροφορίες για να απαντήσεις στην ερώτηση.
Αν δεν ξέρεις την απάντηση, πες απλά ότι δεν γνωρίζεις.

ΠΛΗΡΟΦΟΡΙΕΣ (CONTEXT):
{context_text}

ΕΡΩΤΗΣΗ ΧΡΗΣΤΗ:
{query}
"""

    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _sync_stream():
        """Run synchronous OpenAI streaming in a thread, pushing chunks to an asyncio queue."""
        try:
            stream = get_openai_client().chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                stream=True
            )
            full_response = ""
            for chunk in stream:
                content = chunk.choices[0].delta.content or ""
                if content:
                    full_response += content
                    loop.call_soon_threadsafe(queue.put_nowait,
                        f"data: {json.dumps({'type': 'content', 'data': content})}\n\n"
                    )
            # Signal completion with the full response for history
            loop.call_soon_threadsafe(queue.put_nowait, ("__DONE__", full_response))
        except Exception as e:
            loop.call_soon_threadsafe(queue.put_nowait,
                f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
            )
            loop.call_soon_threadsafe(queue.put_nowait, None)

    # Start streaming in background thread
    future = loop.run_in_executor(_executor, _sync_stream)

    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, tuple) and item[0] == "__DONE__":
                add_to_history(session_id, query, item[1])
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break
            yield item
    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"

    # Ensure the thread finishes
    await future

async def process_image_with_ocr(image_base64: str, user_message: str) -> str:
    """Process image with OCR model."""
    # Check if OCR_MODEL supports images directly
    uses_vision_model = (OCR_MODEL == LLM_MODEL)

    try:
        data_url = f"data:image/png;base64,{image_base64}"

        if uses_vision_model:
            # Model supports images directly
            response = get_openai_client().chat.completions.create(
                model=LLM_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_message},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
            )
            return response.choices[0].message.content or ""
        else:
            # Use separate OCR model
            response = get_openai_client().chat.completions.create(
                model=OCR_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract all text from this image."},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
            )
            extracted_text = response.choices[0].message.content or ""

            # Combine with user message
            combined_query = f"{user_message}\n\nΚείμενο από εικόνα:\n{extracted_text}"
            return combined_query

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")


# --- NIS2 Gap Analysis Helpers ---
_nis2_template_cache: List[Dict[str, Any]] = []
_nis2_template_cache_key: str = ""


def ensure_nis2_gap_dirs() -> None:
    NIS2_GAP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    NIS2_GAP_REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_header(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("\n", " ").replace("/", " ")
    return " ".join(text.split())


def _safe_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace("%", "").replace(",", ".")
        if cleaned:
            try:
                return float(cleaned)
            except Exception:
                return None
    return None


def _load_nis2_template_requirements() -> List[Dict[str, Any]]:
    global _nis2_template_cache, _nis2_template_cache_key

    template_path = Path(NIS2_GAP_TOOL_PATH)
    cache_key = f"{template_path.resolve()}::{template_path.stat().st_mtime if template_path.exists() else 'missing'}"
    if _nis2_template_cache and _nis2_template_cache_key == cache_key:
        return _nis2_template_cache

    if load_workbook is None:
        raise RuntimeError("openpyxl is not installed. Install openpyxl to parse the NIS2 gap template.")
    if not template_path.exists():
        raise RuntimeError(f"NIS2 template not found: {template_path}")

    workbook = load_workbook(template_path, data_only=True, read_only=True)
    sheet_name = "Gap Analysis Tool" if "Gap Analysis Tool" in workbook.sheetnames else workbook.sheetnames[0]
    sheet = workbook[sheet_name]

    requirements: List[Dict[str, Any]] = []
    for row_index, row in enumerate(sheet.iter_rows(min_row=5, values_only=True), start=5):
        req_id = row[1] if len(row) > 1 else None
        measure = str(row[2] or "").strip() if len(row) > 2 else ""
        weight = _safe_float(row[5] if len(row) > 5 else None)

        if req_id is None or not measure:
            continue
        if weight is None:
            continue

        req_id_text = str(req_id).strip()
        refs = [
            str(row[16] or "").strip() if len(row) > 16 else "",
            str(row[17] or "").strip() if len(row) > 17 else "",
            str(row[18] or "").strip() if len(row) > 18 else "",
        ]
        references = [x for x in refs if x]

        requirements.append({
            "requirement_id": req_id_text,
            "measure": measure,
            "weight": weight,
            "xlsx_row": row_index,
            "references": references,
        })

    workbook.close()
    _nis2_template_cache = requirements
    _nis2_template_cache_key = cache_key
    return requirements


def _extract_text_from_policy_file(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md", ".log", ".csv"}:
        return file_path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf" and PdfReader is not None:
        pages: List[str] = []
        reader = PdfReader(str(file_path))
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)

    if suffix == ".docx" and Document is not None:
        doc = Document(str(file_path))
        return "\n".join(p.text for p in doc.paragraphs)

    # Fallback: best-effort text decoding
    try:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def _status_from_percent(percent: float) -> str:
    if percent >= 90:
        return "Compliant"
    if percent >= 60:
        return "Partially Compliant"
    if percent >= 30:
        return "Needs Improvement"
    return "Not Implemented"


def _extract_evidence_snippet(policy_text: str, requirement_text: str) -> str:
    if not policy_text:
        return ""
    tokens = [t for t in _re.findall(r"[A-Za-zΑ-Ωα-ω]{5,}", requirement_text) if len(t) >= 6]
    haystack = policy_text
    lower_haystack = haystack.lower()
    for token in tokens[:10]:
        idx = lower_haystack.find(token.lower())
        if idx >= 0:
            start = max(0, idx - 140)
            end = min(len(haystack), idx + 240)
            return haystack[start:end].strip()
    return haystack[:240].strip()


async def _assess_nis2_requirement_with_agent(
    company_name: str,
    requirement: Dict[str, Any],
    policy_text: str,
) -> Dict[str, Any]:
    req_id = requirement["requirement_id"]
    measure = requirement["measure"]
    refs = requirement.get("references", [])

    prompt = f"""Αξιολόγησε την παρακάτω απαίτηση NIS2 με βάση τα policy κείμενα της εταιρείας.

Επιστροφή ΜΟΝΟ σε JSON με δομή:
{{
  "implementation_percent": 0,
  "status": "Not Implemented|Needs Improvement|Partially Compliant|Compliant",
  "confidence": 0.0,
  "gap_summary": "...",
  "evidence": "...",
  "recommended_actions": ["...", "..."]
}}

Κανόνες:
- implementation_percent: 0..100
- status συμβατό με το ποσοστό
- evidence: μικρό παράθεμα από policy αν υπάρχει
- Αν δεν υπάρχει σαφής τεκμηρίωση, βάλε χαμηλό ποσοστό και εξήγησε το κενό

ΕΤΑΙΡΕΙΑ: {company_name}
ΑΠΑΙΤΗΣΗ ID: {req_id}
ΑΠΑΙΤΗΣΗ: {measure}
ΑΝΑΦΟΡΕΣ: {', '.join(refs) if refs else 'N/A'}

POLICY ΚΕΙΜΕΝΑ:
{policy_text[:12000]}
"""

    try:
        raw = await deepseek_api_complete(prompt)
        parsed = extract_json_object(raw) or {}
    except Exception:
        parsed = {}

    if not parsed:
        tokens = [t.lower() for t in _re.findall(r"[A-Za-zΑ-Ωα-ω]{5,}", measure)]
        token_hits = sum(1 for token in set(tokens[:20]) if token in policy_text.lower())
        base_percent = min(100.0, token_hits * 8.0)
        return {
            "requirement_id": req_id,
            "measure": measure,
            "references": refs,
            "weight": float(requirement.get("weight", 1.0) or 1.0),
            "implementation_percent": base_percent,
            "status": _status_from_percent(base_percent),
            "confidence": 0.35,
            "gap_summary": "Η αξιολόγηση έγινε ευρετικά λόγω αποτυχίας λήψης δομημένου AI αποτελέσματος.",
            "evidence": _extract_evidence_snippet(policy_text, measure),
            "recommended_actions": [
                "Καταγράψτε ρητά policy/διαδικασία που καλύπτει την απαίτηση.",
                "Ορίστε ιδιοκτήτη ελέγχου και χρονοδιάγραμμα εφαρμογής.",
            ],
        }

    percent = _safe_float(parsed.get("implementation_percent"))
    if percent is None:
        percent = 0.0
    percent = max(0.0, min(100.0, percent))

    status = str(parsed.get("status") or "").strip()
    valid_statuses = {"Not Implemented", "Needs Improvement", "Partially Compliant", "Compliant"}
    if status not in valid_statuses:
        status = _status_from_percent(percent)

    actions = parsed.get("recommended_actions")
    if not isinstance(actions, list):
        actions = []
    actions = [str(x).strip() for x in actions if str(x).strip()][:5]

    return {
        "requirement_id": req_id,
        "measure": measure,
        "references": refs,
        "weight": float(requirement.get("weight", 1.0) or 1.0),
        "implementation_percent": percent,
        "status": status,
        "confidence": float(parsed.get("confidence") or 0.5),
        "gap_summary": str(parsed.get("gap_summary") or "").strip(),
        "evidence": str(parsed.get("evidence") or "").strip() or _extract_evidence_snippet(policy_text, measure),
        "recommended_actions": actions,
    }


async def _assess_nis2_requirements_with_one_request(
    company_name: str,
    requirements: List[Dict[str, Any]],
    policy_text: str,
) -> List[Dict[str, Any]]:
    if not requirements:
        return []

    compact_requirements: List[Dict[str, Any]] = []
    for req in requirements:
        compact_requirements.append({
            "requirement_id": str(req.get("requirement_id") or "").strip(),
            "measure": str(req.get("measure") or "").strip()[:700],
            "references": [str(x).strip() for x in (req.get("references") or []) if str(x).strip()][:3],
        })

    prompt_payload = {
        "company_name": company_name,
        "requirements": compact_requirements,
        "policy_text": policy_text[:70000],
    }

    prompt = f"""Αξιολόγησε ΟΛΕΣ τις παρακάτω απαιτήσεις NIS2 σε ΕΝΑ αποτέλεσμα JSON.

ΕΠΙΣΤΡΟΦΗ ΜΟΝΟ valid JSON (χωρίς markdown/code fences) με δομή:
{{
  "items": [
    {{
      "requirement_id": "...",
      "implementation_percent": 0,
      "status": "Not Implemented|Needs Improvement|Partially Compliant|Compliant",
      "confidence": 0.0,
      "gap_summary": "...",
      "evidence": "...",
      "recommended_actions": ["...", "..."]
    }}
  ]
}}

Κανόνες:
- Βάλε ένα item για κάθε requirement_id που δίνεται.
- implementation_percent: 0..100
- status συμβατό με το implementation_percent
- evidence: μικρό παράθεμα από policy όπου υπάρχει
- αν λείπει τεκμηρίωση, χαμηλό ποσοστό και σαφές gap_summary
- μην προσθέτεις requirement IDs που δεν υπάρχουν στο input

INPUT:
{json.dumps(prompt_payload, ensure_ascii=False)}
"""

    try:
        raw = await deepseek_api_complete(prompt)
    except Exception:
        raw = ""

    parsed_items = extract_json_array(raw)
    parsed_by_id: Dict[str, Dict[str, Any]] = {}
    for item in parsed_items:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("requirement_id") or "").strip()
        if rid and rid not in parsed_by_id:
            parsed_by_id[rid] = item

    analysis_items: List[Dict[str, Any]] = []
    for requirement in requirements:
        req_id = str(requirement.get("requirement_id") or "").strip()
        measure = str(requirement.get("measure") or "").strip()
        refs = requirement.get("references", [])
        parsed = parsed_by_id.get(req_id, {})

        if not parsed:
            tokens = [t.lower() for t in _re.findall(r"[A-Za-zΑ-Ωα-ω]{5,}", measure)]
            token_hits = sum(1 for token in set(tokens[:20]) if token in policy_text.lower())
            base_percent = min(100.0, token_hits * 8.0)
            analysis_items.append({
                "requirement_id": req_id,
                "measure": measure,
                "references": refs,
                "weight": float(requirement.get("weight", 1.0) or 1.0),
                "implementation_percent": base_percent,
                "status": _status_from_percent(base_percent),
                "confidence": 0.35,
                "gap_summary": "Η αξιολόγηση έγινε ευρετικά λόγω ελλιπούς batch AI αποτελέσματος.",
                "evidence": _extract_evidence_snippet(policy_text, measure),
                "recommended_actions": [
                    "Καταγράψτε ρητά policy/διαδικασία που καλύπτει την απαίτηση.",
                    "Ορίστε ιδιοκτήτη ελέγχου και χρονοδιάγραμμα εφαρμογής.",
                ],
            })
            continue

        percent = _safe_float(parsed.get("implementation_percent"))
        if percent is None:
            percent = 0.0
        percent = max(0.0, min(100.0, percent))

        status = str(parsed.get("status") or "").strip()
        valid_statuses = {"Not Implemented", "Needs Improvement", "Partially Compliant", "Compliant"}
        if status not in valid_statuses:
            status = _status_from_percent(percent)

        actions = parsed.get("recommended_actions")
        if not isinstance(actions, list):
            actions = []
        actions = [str(x).strip() for x in actions if str(x).strip()][:5]

        analysis_items.append({
            "requirement_id": req_id,
            "measure": measure,
            "references": refs,
            "weight": float(requirement.get("weight", 1.0) or 1.0),
            "implementation_percent": percent,
            "status": status,
            "confidence": float(parsed.get("confidence") or 0.5),
            "gap_summary": str(parsed.get("gap_summary") or "").strip(),
            "evidence": str(parsed.get("evidence") or "").strip() or _extract_evidence_snippet(policy_text, measure),
            "recommended_actions": actions,
        })

    return analysis_items


def _build_nis2_summary(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not items:
        return {
            "overall_percent": 0.0,
            "status_breakdown": {},
            "total_items": 0,
            "high_priority_gaps": 0,
        }

    total_weight = sum(float(item.get("weight", 1.0) or 1.0) for item in items)
    if total_weight <= 0:
        total_weight = float(len(items))

    weighted_sum = 0.0
    status_breakdown: Dict[str, int] = {}
    high_priority_gaps = 0
    for item in items:
        weight = float(item.get("weight", 1.0) or 1.0)
        percent = float(item.get("implementation_percent", 0.0) or 0.0)
        status = str(item.get("status") or _status_from_percent(percent))
        weighted_sum += weight * percent
        status_breakdown[status] = status_breakdown.get(status, 0) + 1
        if percent < 40 and weight >= 4:
            high_priority_gaps += 1

    overall_percent = round(weighted_sum / total_weight, 2)
    return {
        "overall_percent": overall_percent,
        "status_breakdown": status_breakdown,
        "total_items": len(items),
        "high_priority_gaps": high_priority_gaps,
    }


def _report_file_path(report_id: str) -> Path:
    return NIS2_GAP_REPORTS_DIR / f"{report_id}.json"


def _save_nis2_report(report: Dict[str, Any]) -> None:
    ensure_nis2_gap_dirs()
    path = _report_file_path(str(report["report_id"]))
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_nis2_report(report_id: str) -> Dict[str, Any]:
    path = _report_file_path(report_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Invalid report file: {exc}")

# --- API Endpoints ---
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the chat interface."""
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/nis2-gap", response_class=HTMLResponse)
async def nis2_gap_root():
    """Serve NIS2 gap analysis web interface."""
    with open("static/nis2_gap.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/nis2-gap/template")
async def nis2_gap_template_info():
    """Return parsed template metadata from the NIS2 XLSX tool."""
    requirements = _load_nis2_template_requirements()
    return {
        "template_path": str(Path(NIS2_GAP_TOOL_PATH).resolve()),
        "total_requirements": len(requirements),
        "preview": requirements[:20],
    }


@app.post("/nis2-gap/analyze")
async def nis2_gap_analyze(
    company_name: str = Form(...),
    analysis_mode: str = Form("quick"),
    max_requirements: Optional[int] = Form(None),
    files: List[UploadFile] = File(...),
):
    """Upload company policies and run AI-driven NIS2 gap analysis."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one policy document.")

    requirements = _load_nis2_template_requirements()
    if not requirements:
        raise HTTPException(status_code=500, detail="No requirements parsed from NIS2 template.")

    mode = (analysis_mode or "quick").strip().lower()
    if mode not in {"quick", "full"}:
        mode = "quick"

    selected_count = len(requirements) if mode == "full" else min(NIS2_MAX_REQUIREMENTS_DEFAULT, len(requirements))
    if max_requirements is not None:
        selected_count = max(1, min(int(max_requirements), NIS2_MAX_REQUIREMENTS_LIMIT, len(requirements)))

    selected_requirements = requirements[:selected_count]

    report_id = uuid.uuid4().hex[:12]
    ensure_nis2_gap_dirs()
    upload_dir = NIS2_GAP_UPLOADS_DIR / report_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    policy_parts: List[str] = []
    uploaded_files_meta: List[Dict[str, Any]] = []
    for file in files:
        filename = Path(file.filename or "upload.txt").name
        target_path = upload_dir / filename
        content = await file.read()
        target_path.write_bytes(content)

        extracted = _extract_text_from_policy_file(target_path)
        uploaded_files_meta.append({
            "filename": filename,
            "size_bytes": len(content),
            "extracted_chars": len(extracted),
        })
        if extracted.strip():
            policy_parts.append(f"### FILE: {filename}\n{extracted[:40000]}")

    policy_corpus = "\n\n".join(policy_parts).strip()
    if not policy_corpus:
        raise HTTPException(
            status_code=400,
            detail="Could not extract readable text from uploaded files. Try txt, md, pdf, or docx.",
        )

    analysis_items = await _assess_nis2_requirements_with_one_request(
        company_name=company_name,
        requirements=selected_requirements,
        policy_text=policy_corpus,
    )

    report = {
        "report_id": report_id,
        "company_name": company_name,
        "analysis_mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "template_path": str(Path(NIS2_GAP_TOOL_PATH).resolve()),
        "uploaded_files": uploaded_files_meta,
        "summary": _build_nis2_summary(analysis_items),
        "items": analysis_items,
    }
    _save_nis2_report(report)
    return report


@app.post("/nis2-gap/analyze/stream")
async def nis2_gap_analyze_stream(
    company_name: str = Form(...),
    analysis_mode: str = Form("quick"),
    max_requirements: Optional[int] = Form(None),
    files: List[UploadFile] = File(...),
):
    """Run NIS2 gap analysis in batches and stream SSE progress + partial results."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one policy document.")

    requirements = _load_nis2_template_requirements()
    if not requirements:
        raise HTTPException(status_code=500, detail="No requirements parsed from NIS2 template.")

    mode = (analysis_mode or "quick").strip().lower()
    if mode not in {"quick", "full"}:
        mode = "quick"

    selected_count = len(requirements) if mode == "full" else min(NIS2_MAX_REQUIREMENTS_DEFAULT, len(requirements))
    if max_requirements is not None:
        selected_count = max(1, min(int(max_requirements), NIS2_MAX_REQUIREMENTS_LIMIT, len(requirements)))

    selected_requirements = requirements[:selected_count]

    report_id = uuid.uuid4().hex[:12]
    ensure_nis2_gap_dirs()
    upload_dir = NIS2_GAP_UPLOADS_DIR / report_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Read all uploaded files BEFORE the streaming generator starts
    policy_parts: List[str] = []
    uploaded_files_meta: List[Dict[str, Any]] = []
    for file in files:
        filename = Path(file.filename or "upload.txt").name
        target_path = upload_dir / filename
        content = await file.read()
        target_path.write_bytes(content)
        extracted = _extract_text_from_policy_file(target_path)
        uploaded_files_meta.append({
            "filename": filename,
            "size_bytes": len(content),
            "extracted_chars": len(extracted),
        })
        if extracted.strip():
            policy_parts.append(f"### FILE: {filename}\n{extracted[:40000]}")

    policy_corpus = "\n\n".join(policy_parts).strip()
    if not policy_corpus:
        raise HTTPException(
            status_code=400,
            detail="Could not extract readable text from uploaded files. Try txt, md, pdf, or docx.",
        )

    batches = [
        selected_requirements[i:i + NIS2_BATCH_SIZE]
        for i in range(0, len(selected_requirements), NIS2_BATCH_SIZE)
    ]
    total_batches = len(batches)

    async def _generate():
        all_items: List[Dict[str, Any]] = []

        yield f"data: {json.dumps({'type': 'start', 'total_requirements': len(selected_requirements), 'total_batches': total_batches, 'report_id': report_id})}\n\n"

        for batch_index, batch in enumerate(batches):
            try:
                batch_items = await _assess_nis2_requirements_with_one_request(
                    company_name=company_name,
                    requirements=batch,
                    policy_text=policy_corpus,
                )
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc), 'batch_index': batch_index})}\n\n"
                continue

            all_items.extend(batch_items)
            partial_summary = _build_nis2_summary(all_items)

            # Persist partial report so it can be resumed from the report list
            _save_nis2_report({
                "report_id": report_id,
                "company_name": company_name,
                "analysis_mode": mode,
                "status": "partial",
                "batches_done": batch_index + 1,
                "total_batches": total_batches,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "template_path": str(Path(NIS2_GAP_TOOL_PATH).resolve()),
                "uploaded_files": uploaded_files_meta,
                "summary": partial_summary,
                "items": all_items,
            })

            yield f"data: {json.dumps({'type': 'batch', 'batch_index': batch_index, 'total_batches': total_batches, 'items': batch_items, 'summary': partial_summary})}\n\n"

        final_summary = _build_nis2_summary(all_items)
        _save_nis2_report({
            "report_id": report_id,
            "company_name": company_name,
            "analysis_mode": mode,
            "status": "complete",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "template_path": str(Path(NIS2_GAP_TOOL_PATH).resolve()),
            "uploaded_files": uploaded_files_meta,
            "summary": final_summary,
            "items": all_items,
        })

        yield f"data: {json.dumps({'type': 'done', 'report_id': report_id, 'summary': final_summary})}\n\n"

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/nis2-gap/reports")
async def nis2_gap_list_reports():
    """List available NIS2 reports."""
    ensure_nis2_gap_dirs()
    reports = []
    for report_file in sorted(NIS2_GAP_REPORTS_DIR.glob("*.json"), reverse=True):
        try:
            payload = json.loads(report_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        reports.append({
            "report_id": payload.get("report_id"),
            "company_name": payload.get("company_name"),
            "created_at": payload.get("created_at"),
            "overall_percent": payload.get("summary", {}).get("overall_percent", 0),
            "total_items": payload.get("summary", {}).get("total_items", 0),
            "high_priority_gaps": payload.get("summary", {}).get("high_priority_gaps", 0),
        })
    return {"reports": reports}


@app.get("/nis2-gap/report/{report_id}")
async def nis2_gap_get_report(report_id: str):
    """Get full report details."""
    return _load_nis2_report(report_id)


@app.post("/nis2-gap/report/{report_id}/items/{requirement_id}")
async def nis2_gap_update_item(report_id: str, requirement_id: str, request: NIS2GapItemUpdateRequest):
    """Update workflow/progress fields for a report item."""
    report = _load_nis2_report(report_id)
    items = report.get("items", [])
    found = False
    for item in items:
        if str(item.get("requirement_id")) == str(requirement_id):
            if request.status:
                item["workflow_status"] = request.status
            if request.owner is not None:
                item["owner"] = request.owner
            if request.due_date is not None:
                item["due_date"] = request.due_date
            if request.notes is not None:
                item["notes"] = request.notes
            found = True
            break

    if not found:
        raise HTTPException(status_code=404, detail="Requirement item not found")

    report["items"] = items
    report["summary"] = _build_nis2_summary(items)
    report["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_nis2_report(report)
    return {
        "ok": True,
        "report_id": report_id,
        "requirement_id": requirement_id,
        "summary": report["summary"],
    }

@app.get("/collections", response_model=List[CollectionInfo])
async def list_collections():
    """List all available collections."""
    try:
        law_collections = []
        for law_name in QUERY_LAWS:
            if law_name == "MERGED":
                status_path = Path(LIGHTRAG_WORK_DIR) / "merged" / "kv_store_doc_status.json"
                if status_path.exists():
                    try:
                        status_data = json.loads(status_path.read_text(encoding="utf-8"))
                        count = sum(
                            1
                            for doc_id, info in status_data.items()
                            if isinstance(doc_id, str)
                            and ":" in doc_id
                            and isinstance(info, dict)
                            and info.get("status") == "processed"
                            and doc_id.split(":", 1)[0] in SUPPORTED_LAWS
                        )
                    except Exception:
                        count = 0
                else:
                    count = 0
            else:
                chunk_dir = Path(CHUNKS_BASE_DIR) / law_name
                count = len(list(chunk_dir.glob("chunk_*.txt"))) if chunk_dir.exists() else 0
            law_collections.append(CollectionInfo(name=law_name, count=count))

        custom_lightrag_collections: List[CollectionInfo] = []
        chunks_root = Path(CHUNKS_BASE_DIR)
        if chunks_root.exists():
            for custom_dir in sorted(chunks_root.iterdir()):
                if not custom_dir.is_dir():
                    continue
                collection_name = custom_dir.name.upper()
                if not _is_custom_lightrag_collection(collection_name):
                    continue
                count = len(list(custom_dir.glob("chunk_*.txt")))
                custom_lightrag_collections.append(CollectionInfo(name=collection_name, count=count))

        collections = chroma_client.list_collections()
        chroma_collections = [
            CollectionInfo(name=c.name, count=c.count())
            for c in collections
            if c.name not in SUPPORTED_LAWS and not _is_custom_lightrag_collection(c.name)
        ]

        return law_collections + custom_lightrag_collections + chroma_collections
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/lightrag/ingest/stream")
async def ingest_lightrag_stream(request: IngestRequest):
    """Ingest GDPR/NIS2 chunks into LightRAG and stream live progress per chunk."""
    laws = request.laws or SUPPORTED_LAWS
    normalized_laws = [law.upper() for law in laws]

    async def event_stream():
        try:
            for law_name in normalized_laws:
                async for event in lightrag_manager.ingest_law(law_name):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/lightrag/custom/ingest/stream")
async def ingest_custom_lightrag_stream(
    graph_name: str = Form(...),
    files: List[UploadFile] = File(...),
    reset_existing: bool = Form(True),
):
    """Create/update a custom LightRAG graph from uploaded txt/md files with smart markdown chunking."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one .txt or .md file.")

    collection_name = _sanitize_graph_name(graph_name)
    chunk_dir = Path(CHUNKS_BASE_DIR) / collection_name
    chunk_dir.mkdir(parents=True, exist_ok=True)

    CUSTOM_LIGHTRAG_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    upload_dir = CUSTOM_LIGHTRAG_UPLOADS_DIR / collection_name.lower() / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    upload_dir.mkdir(parents=True, exist_ok=True)

    if reset_existing:
        for existing_chunk in chunk_dir.glob("chunk_*.txt"):
            existing_chunk.unlink(missing_ok=True)
        await lightrag_manager.reset_collection(collection_name)

    uploaded_meta: List[Dict[str, Any]] = []
    generated_chunk_files: List[Path] = []
    chunk_counter = 1

    for file in files:
        filename = Path(file.filename or "upload.txt").name
        suffix = Path(filename).suffix.lower()
        if suffix not in {".txt", ".md"}:
            raise HTTPException(status_code=400, detail=f"Unsupported file type for {filename}. Use .txt or .md")

        target_path = upload_dir / filename
        content = await file.read()
        target_path.write_bytes(content)

        extracted_text = _extract_text_from_policy_file(target_path)
        if not (extracted_text or "").strip():
            continue

        pieces = _build_chunks_for_uploaded_file(collection_name, filename, suffix, extracted_text)
        for piece in pieces:
            chunk_path = chunk_dir / f"chunk_{chunk_counter:04d}.txt"
            chunk_path.write_text(piece, encoding="utf-8")
            generated_chunk_files.append(chunk_path)
            chunk_counter += 1

        uploaded_meta.append({
            "filename": filename,
            "size": len(content),
            "chunks_generated": len(pieces),
        })

    if not generated_chunk_files:
        raise HTTPException(status_code=400, detail="No readable text content found in uploaded files.")

    async def event_stream():
        try:
            yield sse_event({
                "type": "graph_start",
                "graph": collection_name,
                "files": uploaded_meta,
                "chunks": len(generated_chunk_files),
                "reset_existing": bool(reset_existing),
            })

            async for event in lightrag_manager.ingest_custom_chunk_files(collection_name, generated_chunk_files):
                yield sse_event(event)

            yield sse_event({"type": "done", "graph": collection_name})
        except Exception as exc:
            yield sse_event({"type": "error", "error": str(exc)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/lightrag/articles/lookup")
async def lightrag_article_lookup(request: ArticleChunkLookupRequest):
    """Deterministic standard tool: find chunk files that contain specific article numbers."""
    law_name = (request.law_name or "GDPR").upper()
    if law_name not in QUERY_LAWS:
        raise HTTPException(status_code=400, detail=f"Unsupported law: {law_name}")

    requested_articles = sorted({
        int(a)
        for a in ((request.articles or []) + ([request.article] if request.article is not None else []))
        if isinstance(a, (int, float, str)) and str(a).strip().isdigit() and 1 <= int(str(a).strip()) <= 300
    })
    if not requested_articles:
        raise HTTPException(status_code=400, detail="Provide article or articles (1..300).")

    results = lookup_articles_in_chunks(
        law_name=law_name,
        articles=requested_articles,
        max_chunks_per_article=request.max_chunks_per_article or 3,
    )
    return {
        "law_name": law_name,
        "articles": requested_articles,
        "results": results,
    }


@app.post("/lightrag/chat/stream")
async def lightrag_chat_stream(request: LightRAGQueryRequest):
    """Stream LightRAG answer for GDPR/NIS2 knowledge base."""

    async def response_stream():
        try:
            law_name = (request.law_name or "GDPR").upper()
            mode = request.mode or "mix"
            requested_laws = detect_requested_laws(request.message)
            routing_reason = "explicit" if requested_laws else "none"

            if not request.agent_mode:
                final_query = rephrase_query(request.message, request.session_id)
                scoped_query = final_query
                if law_name == "MERGED":
                    requested_laws, routing_reason = resolve_merged_law_scope(
                        request.message,
                        final_query,
                        requested_laws,
                    )
                    scoped_query = f"{final_query}\n\n{merged_scope_instruction(requested_laws)}"
                answer_parts: List[str] = []
                answer_stream = await lightrag_manager.query_stream(
                    law_name,
                    scoped_query,
                    mode,
                    top_k=LIGHTRAG_SIMPLE_TOP_K,
                    chunk_top_k=LIGHTRAG_SIMPLE_CHUNK_TOP_K,
                    max_total_tokens=LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS,
                )

                if final_query != request.message and ENABLE_QUERY_REPHRASING:
                    yield sse_event({'type': 'rephrased', 'data': final_query})

                async for piece in answer_stream:
                    if not piece:
                        continue
                    piece_text = piece if isinstance(piece, str) else str(piece)
                    answer_parts.append(piece_text)
                    yield sse_event({'type': 'content', 'data': piece_text})
                add_to_history(request.session_id, request.message, "".join(answer_parts).strip())
                yield sse_event({'type': 'done'})
                return

            continuation = None
            company_profile = normalize_clarification_answers(request.clarification_answers)
            original_message = request.message
            final_query = request.message
            initial_answer = ""
            assessment: Dict[str, Any] = {}
            _verbatim_excerpts: List[Dict[str, str]] = []

            if request.continuation_token:
                continuation = agent_continuations.pop(request.continuation_token, None)
                if not continuation:
                    raise RuntimeError("The pending agent clarification expired. Please resend your question.")

                law_name = continuation.get("law_name", law_name)
                mode = continuation.get("mode", mode)
                original_message = continuation.get("original_message", original_message)
                final_query = continuation.get("final_query", final_query)
                initial_answer = continuation.get("initial_answer", "")
                assessment = continuation.get("assessment", {})
                requested_laws = continuation.get("requested_laws", requested_laws)
                routing_reason = continuation.get("routing_reason", routing_reason)

                yield sse_event({
                    'type': 'agent_start',
                    'title': 'Agentic LightRAG resumed',
                    'law': law_name,
                })
                yield sse_event({
                    'type': 'agent_step',
                    'step_id': 'clarification_resume',
                    'label': 'Company context received',
                    'status': 'completed',
                    'detail': f"Received {len(company_profile)} clarification answer(s).",
                })
            else:
                final_query = rephrase_query(request.message, request.session_id)
                scoped_query = final_query
                if law_name == "MERGED":
                    requested_laws, routing_reason = resolve_merged_law_scope(
                        request.message,
                        final_query,
                        requested_laws,
                    )
                    scoped_query = f"{final_query}\n\n{merged_scope_instruction(requested_laws)}"
                yield sse_event({
                    'type': 'agent_start',
                    'title': 'Agentic LightRAG',
                    'law': law_name,
                })
                if law_name == "MERGED":
                    yield sse_event({
                        'type': 'agent_step',
                        'step_id': 'law_scope_router',
                        'label': 'Law scope routing',
                        'status': 'completed',
                        'detail': f"Scope={', '.join(requested_laws) if requested_laws else 'unspecified'} ({routing_reason}).",
                    })

                if final_query != request.message and ENABLE_QUERY_REPHRASING:
                    yield sse_event({'type': 'rephrased', 'data': final_query})

                yield sse_event({
                    'type': 'agent_step',
                    'step_id': 'initial_rag',
                    'label': 'Initial LightRAG retrieval',
                    'status': 'running',
                    'detail': f'Querying {law_name} in {mode} mode.',
                })
                initial_answer = await lightrag_manager.query(
                    law_name,
                    scoped_query,
                    mode,
                    top_k=LIGHTRAG_TOP_K,
                    chunk_top_k=LIGHTRAG_CHUNK_TOP_K,
                    max_total_tokens=LIGHTRAG_MAX_TOTAL_TOKENS,
                )
                yield sse_event({
                    'type': 'agent_step',
                    'step_id': 'initial_rag',
                    'label': 'Initial LightRAG retrieval',
                    'status': 'completed',
                    'detail': 'First-pass answer retrieved.',
                })

                yield sse_event({
                    'type': 'agent_step',
                    'step_id': 'sufficiency_check',
                    'label': 'Sufficiency check',
                    'status': 'running',
                    'detail': 'Checking whether the first answer is enough or needs more evidence.',
                })
                assessment = await assess_agentic_answer(law_name, final_query, initial_answer)

                # Article-range override: when the query asks for a specific article range
                # and the initial answer is missing some articles, inject targeted per-article
                # follow-up queries regardless of what the LLM assessment said.
                # Check both the rephrased and original query — rephrasing can convert
                # "25 έως 30" into a comma-separated list that the range regex won't catch.
                _arange = (
                    _extract_article_range(final_query)
                    or _extract_article_list(final_query)
                    or _extract_article_range(original_message)
                    or _extract_article_list(original_message)
                )
                if _arange:
                    _covered = _articles_covered(initial_answer)
                    _missing = sorted(a for a in _arange if a not in _covered)
                    if _missing:
                        _batched = _batch_article_queries(law_name, _missing)
                        if _batched:
                            assessment['sufficient_data'] = False
                            assessment['needs_user_clarification'] = False
                            assessment['follow_up_queries'] = _batched
                            # Mark so the follow-up loop uses full retrieval settings
                            assessment['_article_range_followup'] = True

                status_detail = 'First answer is sufficient.' if assessment.get('sufficient_data') else 'More evidence or company context is required.'
                yield sse_event({
                    'type': 'agent_step',
                    'step_id': 'sufficiency_check',
                    'label': 'Sufficiency check',
                    'status': 'completed',
                    'detail': status_detail,
                })

            if assessment.get('sufficient_data'):
                yield sse_event({
                    'type': 'agent_step',
                    'step_id': 'final_answer',
                    'label': 'Final answer',
                    'status': 'running',
                    'detail': 'Streaming final answer.',
                })
                final_answer_parts: List[str] = []
                async for piece in synthesize_agentic_answer_stream(
                    law_name=law_name,
                    original_query=original_message,
                    final_query=final_query,
                    initial_answer=initial_answer,
                    follow_up_results=[],
                    company_profile=company_profile,
                    merged_scope=requested_laws if law_name == "MERGED" else None,
                ):
                    if not piece:
                        continue
                    piece_text = piece if isinstance(piece, str) else str(piece)
                    final_answer_parts.append(piece_text)
                    yield sse_event({'type': 'content', 'data': piece_text})
                final_answer = "".join(final_answer_parts).strip() or initial_answer
                yield sse_event({
                    'type': 'agent_step',
                    'step_id': 'final_answer',
                    'label': 'Final answer',
                    'status': 'completed',
                    'detail': 'Final answer streamed.',
                })
                add_to_history(request.session_id, original_message, final_answer)
                yield sse_event({'type': 'done'})
                return

            if assessment.get('needs_user_clarification') and not company_profile:
                clarification_questions = normalize_clarification_questions(
                    assessment.get('clarification_questions', []),
                    final_query,
                    assessment.get('missing_information', []),
                )
                continuation_token = uuid.uuid4().hex
                agent_continuations[continuation_token] = {
                    'law_name': law_name,
                    'mode': mode,
                    'original_message': original_message,
                    'final_query': final_query,
                    'initial_answer': initial_answer,
                    'assessment': assessment,
                    'requested_laws': requested_laws,
                    'routing_reason': routing_reason,
                }
                yield sse_event({
                    'type': 'agent_step',
                    'step_id': 'clarification_needed',
                    'label': 'Need company context',
                    'status': 'waiting',
                    'detail': 'Waiting for a few company-specific answers before continuing.',
                })
                yield sse_event({
                    'type': 'agent_questions',
                    'token': continuation_token,
                    'intro': 'The first pass was too generic. Please answer a few quick company questions so the next answer can be specific.',
                    'questions': clarification_questions,
                })
                yield sse_event({'type': 'done'})
                return

            follow_up_queries = [
                query for query in assessment.get('follow_up_queries', [])
                if isinstance(query, str) and query.strip()
            ][:AGENTIC_MAX_FOLLOW_UP_QUERIES]

            deterministic_article_results: List[Dict[str, str]] = []

            # Article fetch trigger: when specific articles are needed, prioritize
            # deterministic chunk lookup evidence and only then extra retrieval.
            target_articles = _collect_target_article_needs(
                law_name=law_name,
                original_query=original_message,
                final_query=final_query,
                initial_answer=initial_answer,
                assessment=assessment,
            )
            if target_articles:
                lookup_law_name = law_name
                if law_name == "MERGED" and len(requested_laws) == 1:
                    # In merged mode, if routing resolved to one law, keep deterministic
                    # article lookup inside that law only.
                    lookup_law_name = requested_laws[0]

                article_lookup_results = lookup_articles_in_chunks(
                    law_name=lookup_law_name,
                    articles=target_articles,
                    max_chunks_per_article=2,
                )

                not_found_articles: List[int] = []
                for item in article_lookup_results:
                    article_number = int(item.get('article'))
                    hits = item.get('hits', [])
                    if not hits:
                        not_found_articles.append(article_number)
                        continue

                    hit_laws = sorted({hit.get('law', '') for hit in hits if hit.get('law')})
                    scope_label = ", ".join(hit_laws) if hit_laws else lookup_law_name
                    evidence_sections = []
                    for hit in hits[:2]:
                        source = hit.get('source', '')
                        excerpt = (hit.get('excerpt') or hit.get('preview') or '').strip()
                        if excerpt:
                            evidence_sections.append(f"[Source: {source}]\n{excerpt}")

                    if evidence_sections:
                        deterministic_article_results.append({
                            'query': f"Άρθρο {article_number} ({scope_label}) - deterministic lookup",
                            'answer': "\n\n".join(evidence_sections),
                        })

                targeted_queries: List[str] = []
                if not_found_articles:
                    targeted_queries = _batch_article_queries(lookup_law_name, not_found_articles)

                if targeted_queries:
                    merged_queries: List[str] = []
                    for q in targeted_queries + follow_up_queries:
                        q_norm = q.strip()
                        if q_norm and q_norm not in merged_queries:
                            merged_queries.append(q_norm)
                    follow_up_queries = merged_queries[:AGENTIC_MAX_FOLLOW_UP_QUERIES]

                if deterministic_article_results:
                    assessment['_article_range_followup'] = True
                    yield sse_event({
                        'type': 'agent_step',
                        'step_id': 'article_lookup',
                        'label': 'Article chunk lookup',
                        'status': 'completed',
                        'detail': f"Found deterministic chunk evidence for {len(deterministic_article_results)} article(s).",
                    })

            if not follow_up_queries and not deterministic_article_results:
                missing_information = assessment.get('missing_information', [])
                follow_up_queries = [
                    f"{final_query}\n\nΕστίασε ειδικά σε αυτό το κενό: {item}."
                    for item in missing_information[:AGENTIC_MAX_FOLLOW_UP_QUERIES]
                ]

            if not follow_up_queries:
                follow_up_queries = [final_query]

            yield sse_event({
                'type': 'agent_step',
                'step_id': 'followup_plan',
                'label': 'Follow-up plan',
                'status': 'completed',
                'detail': f"Running {len(follow_up_queries)} focused LightRAG follow-up quer{'y' if len(follow_up_queries) == 1 else 'ies'}.",
            })

            # Keep a reference to the raw chunk excerpts so synthesis can quote them verbatim.
            _verbatim_excerpts: List[Dict[str, str]] = list(deterministic_article_results)
            follow_up_results: List[Dict[str, str]] = list(deterministic_article_results)
            profile_text = company_profile_text(company_profile)
            _article_followup = assessment.get('_article_range_followup', False)

            for index, follow_up_query in enumerate(follow_up_queries, start=1):
                augmented_query = follow_up_query
                if profile_text:
                    augmented_query += f"\n\nΠρόσθετα στοιχεία εταιρείας:\n{profile_text}"
                if law_name == "MERGED":
                    augmented_query += f"\n\n{merged_scope_instruction(requested_laws)}"

                yield sse_event({
                    'type': 'agent_step',
                    'step_id': f'followup_{index}',
                    'label': f'Follow-up retrieval {index}',
                    'status': 'running',
                    'detail': follow_up_query[:160],
                })
                # For article-range follow-ups use full retrieval settings; the reduced
                # follow-up settings (especially chunk_top_k=4) miss too many chunks.
                if _article_followup:
                    fup_top_k = LIGHTRAG_TOP_K
                    fup_chunk_top_k = LIGHTRAG_CHUNK_TOP_K
                    fup_max_tokens = LIGHTRAG_MAX_TOTAL_TOKENS
                else:
                    fup_top_k = LIGHTRAG_FOLLOWUP_TOP_K
                    fup_chunk_top_k = LIGHTRAG_FOLLOWUP_CHUNK_TOP_K
                    fup_max_tokens = LIGHTRAG_FOLLOWUP_MAX_TOTAL_TOKENS
                follow_up_answer = await lightrag_manager.query(
                    law_name,
                    augmented_query,
                    mode,
                    top_k=fup_top_k,
                    chunk_top_k=fup_chunk_top_k,
                    max_total_tokens=fup_max_tokens,
                )
                follow_up_results.append({
                    'query': follow_up_query,
                    'answer': follow_up_answer,
                })
                yield sse_event({
                    'type': 'agent_step',
                    'step_id': f'followup_{index}',
                    'label': f'Follow-up retrieval {index}',
                    'status': 'completed',
                    'detail': 'Additional evidence retrieved.',
                })

            yield sse_event({
                'type': 'agent_step',
                'step_id': 'synthesis',
                'label': 'Final synthesis',
                'status': 'running',
                'detail': 'Combining the first answer, follow-up evidence, and company context.',
            })
            final_answer_parts: List[str] = []
            async for piece in synthesize_agentic_answer_stream(
                law_name=law_name,
                original_query=original_message,
                final_query=final_query,
                initial_answer=initial_answer,
                follow_up_results=follow_up_results,
                company_profile=company_profile,
                merged_scope=requested_laws if law_name == "MERGED" else None,
                verbatim_article_excerpts=_verbatim_excerpts or None,
            ):
                if not piece:
                    continue
                piece_text = piece if isinstance(piece, str) else str(piece)
                final_answer_parts.append(piece_text)
                yield sse_event({'type': 'content', 'data': piece_text})
            final_answer = "".join(final_answer_parts).strip()
            yield sse_event({
                'type': 'agent_step',
                'step_id': 'synthesis',
                'label': 'Final synthesis',
                'status': 'completed',
                'detail': 'Final answer prepared.',
            })

            add_to_history(request.session_id, original_message, final_answer)
            yield sse_event({'type': 'done'})
        except Exception as e:
            yield sse_event({'type': 'error', 'data': str(e)})

    return StreamingResponse(response_stream(), media_type="text/event-stream")

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream chat response."""
    try:
        # Rephrase query if needed
        final_query = rephrase_query(request.message, request.session_id)

        # Query vector DB
        relevant_docs = query_vector_db(
            request.collection_name,
            final_query,
            request.n_results
        )

        if not relevant_docs:
            async def no_results_stream():
                # Send rephrased query if different
                if final_query != request.message and ENABLE_QUERY_REPHRASING:
                    yield f"data: {json.dumps({'type': 'rephrased', 'data': final_query})}\n\n"
                msg = "Δεν βρέθηκαν σχετικές πληροφορίες στη βάση γνώσης."
                yield f"data: {json.dumps({'type': 'content', 'data': msg})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

            return StreamingResponse(
                no_results_stream(),
                media_type="text/event-stream"
            )

        # Send sources first
        async def response_stream():
            # Send rephrased query if it's different from original
            if final_query != request.message and ENABLE_QUERY_REPHRASING:
                yield f"data: {json.dumps({'type': 'rephrased', 'data': final_query})}\n\n"

            # Send sources
            sources = [{'source': doc['source'], 'preview': doc['text'][:200]}
                      for doc in relevant_docs]
            yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"

            # Stream LLM response
            async for chunk in stream_llm_response(relevant_docs, final_query, request.session_id):
                yield chunk

        return StreamingResponse(
            response_stream(),
            media_type="text/event-stream"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/image")
async def chat_with_image(request: ImageChatRequest):
    """Chat with image input (streaming)."""
    try:
        # Process image
        processed_query = await process_image_with_ocr(
            request.image_base64,
            request.message
        )

        # Rephrase if needed
        final_query = rephrase_query(processed_query, request.session_id)

        # Query vector DB
        relevant_docs = query_vector_db(
            request.collection_name,
            final_query,
            request.n_results
        )

        async def image_response_stream():
            # Send rephrased query if different
            if final_query != processed_query and ENABLE_QUERY_REPHRASING:
                yield f"data: {json.dumps({'type': 'rephrased', 'data': final_query})}\n\n"

            if relevant_docs:
                # Send sources
                sources = [{'source': doc['source'], 'preview': doc['text'][:200]}
                          for doc in relevant_docs]
                yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"

                # Stream LLM response
                async for chunk in stream_llm_response(relevant_docs, final_query, request.session_id):
                    yield chunk
            else:
                # No RAG results, but we have OCR text
                uses_vision_model = (OCR_MODEL == LLM_MODEL)
                if uses_vision_model:
                    # Direct answer from vision model
                    yield f"data: {json.dumps({'type': 'content', 'data': processed_query})}\n\n"
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                else:
                    # Answer based on OCR - use thread to avoid blocking event loop
                    loop = asyncio.get_event_loop()
                    q: asyncio.Queue = asyncio.Queue()

                    def _ocr_stream():
                        try:
                            stream = get_openai_client().chat.completions.create(
                                model=LLM_MODEL,
                                messages=[{"role": "user", "content": final_query}],
                                stream=True
                            )
                            full_response = ""
                            for chunk in stream:
                                content = chunk.choices[0].delta.content or ""
                                if content:
                                    full_response += content
                                    loop.call_soon_threadsafe(q.put_nowait,
                                        f"data: {json.dumps({'type': 'content', 'data': content})}\n\n"
                                    )
                            loop.call_soon_threadsafe(q.put_nowait, ("__DONE__", full_response))
                        except Exception as e:
                            loop.call_soon_threadsafe(q.put_nowait,
                                f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
                            )
                            loop.call_soon_threadsafe(q.put_nowait, None)

                    fut = loop.run_in_executor(_executor, _ocr_stream)
                    while True:
                        item = await q.get()
                        if item is None:
                            break
                        if isinstance(item, tuple) and item[0] == "__DONE__":
                            add_to_history(request.session_id, request.message, item[1])
                            yield f"data: {json.dumps({'type': 'done'})}\n\n"
                            break
                        yield item
                    await fut

        return StreamingResponse(
            image_response_stream(),
            media_type="text/event-stream"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/history/{session_id}")
async def clear_history(session_id: str):
    """Clear conversation history for a session."""
    if session_id in conversation_histories:
        conversation_histories[session_id] = []
    return {"message": "History cleared"}

@app.post("/preprocess/image")
async def preprocess_image(request: ImageChatRequest):
    """Preprocess image with OCR for faster subsequent responses."""
    try:
        processed_text = await process_image_with_ocr(
            request.image_base64,
            request.message or "Extract all text from this image."
        )
        return {
            "processed_text": processed_text,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/settings")
async def get_settings():
    """Get current server settings."""
    return {
        "llm_model": LLM_MODEL,
        "llm_memory_model": LLM_MEMORY_MODEL,
        "ocr_model": OCR_MODEL,
        "embed_model": EMBED_MODEL,
        "enable_query_rephrasing": ENABLE_QUERY_REPHRASING,
        "default_collection": DEFAULT_COLLECTION,
        "chroma_path": CHROMA_PATH,
        "lightrag_work_dir": LIGHTRAG_WORK_DIR,
        "chunks_base_dir": CHUNKS_BASE_DIR,
        "supported_laws": SUPPORTED_LAWS,
        "neo4j_uri": NEO4J_URI,
        "neo4j_visualization_enabled": lightrag_manager.visualizer.enabled,
        "lightrag_llm_backend": "openai",
        "openai_base_url": _openai_base_url_or_none() or "https://api.openai.com/v1",
        "embedding_backend": "openai",
        "agentic_max_follow_up_queries": AGENTIC_MAX_FOLLOW_UP_QUERIES,
        "lightrag_top_k": LIGHTRAG_TOP_K,
        "lightrag_chunk_top_k": LIGHTRAG_CHUNK_TOP_K,
        "lightrag_max_total_tokens": LIGHTRAG_MAX_TOTAL_TOKENS,
        "lightrag_simple_top_k": LIGHTRAG_SIMPLE_TOP_K,
        "lightrag_simple_chunk_top_k": LIGHTRAG_SIMPLE_CHUNK_TOP_K,
        "lightrag_simple_max_total_tokens": LIGHTRAG_SIMPLE_MAX_TOTAL_TOKENS,
        "lightrag_followup_top_k": LIGHTRAG_FOLLOWUP_TOP_K,
        "lightrag_followup_chunk_top_k": LIGHTRAG_FOLLOWUP_CHUNK_TOP_K,
        "lightrag_followup_max_total_tokens": LIGHTRAG_FOLLOWUP_MAX_TOTAL_TOKENS,
    }

@app.get("/document/{collection_name}/{source_path:path}")
async def get_document(collection_name: str, source_path: str):
    """Get full document content by source path."""
    try:
        collection = chroma_client.get_collection(name=collection_name)
        results = collection.get(
            where={"source": source_path}
        )

        if not results['documents']:
            raise HTTPException(status_code=404, detail="Document not found")

        # Combine all chunks from this document
        full_text = "\n\n".join(results['documents'])
        metadata = results['metadatas'][0] if results['metadatas'] else {}

        return {
            "source": source_path,
            "content": full_text,
            "metadata": metadata,
            "chunks_count": len(results['documents'])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.on_event("shutdown")
async def on_shutdown():
    lightrag_manager.visualizer.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)






