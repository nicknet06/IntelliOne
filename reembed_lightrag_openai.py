#!/usr/bin/env python3
"""Recompute LightRAG vector-store embeddings in-place with OpenAI.

This updates only vector payloads in existing vdb_*.json files, without
re-running full LightRAG ingestion/entity extraction.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import zlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from openai import OpenAI

VDB_FILES = ("vdb_chunks.json", "vdb_entities.json", "vdb_relationships.json")
DEFAULT_BATCH_SIZE = 64


def _iter_batches(items: list[dict[str, Any]], size: int) -> Iterable[tuple[int, list[dict[str, Any]]]]:
    for start in range(0, len(items), size):
        yield start, items[start : start + size]


def _encode_matrix(matrix: np.ndarray) -> str:
    return base64.b64encode(matrix.astype(np.float32).tobytes()).decode("utf-8")


def _encode_row_vector(vector: list[float] | np.ndarray) -> str:
    arr = np.asarray(vector, dtype=np.float32)
    vector_f16 = arr.astype(np.float16)
    compressed = zlib.compress(vector_f16.tobytes())
    return base64.b64encode(compressed).decode("utf-8")


def _collect_texts(rows: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for row in rows:
        text = row.get("content")
        if text is None:
            text = ""
        texts.append(str(text))
    return texts


def recompute_vdb_file(
    client: OpenAI,
    vdb_path: Path,
    model: str,
    batch_size: int,
    repair_only: bool,
) -> None:
    with vdb_path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    rows = obj.get("data", [])
    if not isinstance(rows, list):
        raise TypeError(f"Invalid data list in {vdb_path}")

    total = len(rows)
    if total == 0:
        print(f"[SKIP] {vdb_path}: no rows")
        return

    if repair_only:
        converted = 0
        already_ok = 0
        for row in rows:
            vector_value = row.get("vector")
            if isinstance(vector_value, list):
                row["vector"] = _encode_row_vector(vector_value)
                converted += 1
            elif isinstance(vector_value, str):
                already_ok += 1

        obj["data"] = rows
        with vdb_path.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

        print(
            f"[REPAIRED] {vdb_path} -> converted={converted}, already_ok={already_ok}, rows={total}",
            flush=True,
        )
        return

    all_embeddings: list[list[float]] = []

    for start, batch in _iter_batches(rows, batch_size):
        texts = _collect_texts(batch)
        resp = client.embeddings.create(model=model, input=texts)
        batch_embeddings = [item.embedding for item in resp.data]
        all_embeddings.extend(batch_embeddings)

        done = min(start + len(batch), total)
        pct = (done / total) * 100.0
        print(f"  - {vdb_path.name}: {done}/{total} ({pct:.1f}%)", flush=True)

    if len(all_embeddings) != total:
        raise RuntimeError(f"Embedding count mismatch for {vdb_path}: {len(all_embeddings)} != {total}")

    matrix = np.asarray(all_embeddings, dtype=np.float32)
    dim = int(matrix.shape[1])

    # Keep matrix payload and per-row vectors in sync with LightRAG/NanoVectorDB expectations.
    for row, emb in zip(rows, all_embeddings):
        row["vector"] = _encode_row_vector(emb)

    obj["embedding_dim"] = dim
    obj["data"] = rows
    obj["matrix"] = _encode_matrix(matrix)

    with vdb_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)

    print(f"[DONE] {vdb_path} -> dim={dim}, rows={total}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute LightRAG embeddings in-place with OpenAI.")
    parser.add_argument("--work-dir", default="lightrag_data", help="LightRAG base directory")
    parser.add_argument("--laws", nargs="*", default=["gdpr", "nis2", "merged"], help="Law folders to process")
    parser.add_argument("--model", default="text-embedding-3-small", help="OpenAI embedding model")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Embedding batch size")
    parser.add_argument(
        "--repair-only",
        action="store_true",
        help="Convert list-based row vectors to LightRAG compressed-base64 format without calling OpenAI",
    )
    args = parser.parse_args()

    client: OpenAI | None = None
    if not args.repair_only:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing. Set it before running this script.")

        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        client = OpenAI(api_key=api_key, base_url=base_url)

    work_dir = Path(args.work_dir)
    if not work_dir.exists():
        raise FileNotFoundError(f"LightRAG work dir not found: {work_dir}")

    mode = "repair-only" if args.repair_only else "recompute"
    print(f"[START] mode={mode} model={args.model} batch_size={args.batch_size} work_dir={work_dir}", flush=True)

    for law in args.laws:
        law_dir = work_dir / law.lower()
        if not law_dir.exists():
            print(f"[SKIP] {law_dir}: folder missing", flush=True)
            continue

        print(f"\n[LAW] {law.upper()} -> {law_dir}", flush=True)
        for name in VDB_FILES:
            vdb_path = law_dir / name
            if not vdb_path.exists():
                print(f"[SKIP] {vdb_path}: file missing", flush=True)
                continue
            recompute_vdb_file(client, vdb_path, args.model, args.batch_size, args.repair_only)

    print("\n[ALL DONE] Re-embedding completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
