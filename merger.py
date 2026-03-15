#!/usr/bin/env python3
"""
Create a merged LightRAG index for GDPR + NIS2 without full re-ingestion.

Strategy:
- Inspect source index folders (default: lightrag_data/gdpr and lightrag_data/nis2).
- Select the "best" source that already contains the most processed docs
  across both laws.
- Copy that source as-is into lightrag_data/merged.

Why this approach:
- Vector stores (vdb_*.json) use internal serialized formats; naive JSON merges
  can corrupt index consistency.
- Copying the best existing index preserves progress safely and avoids redoing
  ingestion from scratch.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import networkx as nx
import numpy as np


DEFAULT_LAWS = ("GDPR", "NIS2")
CHUNK_KEY_RE = re.compile(r"^chunk_(\d+)\.txt$", re.IGNORECASE)


@dataclass
class SourceStats:
    source_name: str
    source_dir: Path
    exists: bool
    total_entries: int = 0
    status_counts: Dict[str, int] | None = None
    by_law_processed: Dict[str, int] | None = None
    by_law_total: Dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source_name,
            "source_dir": str(self.source_dir),
            "exists": self.exists,
            "total_entries": self.total_entries,
            "status_counts": self.status_counts or {},
            "by_law_processed": self.by_law_processed or {},
            "by_law_total": self.by_law_total or {},
        }


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_stats(source_name: str, source_dir: Path, laws: tuple[str, ...]) -> SourceStats:
    status_file = source_dir / "kv_store_doc_status.json"
    if not source_dir.exists() or not status_file.exists():
        return SourceStats(source_name=source_name, source_dir=source_dir, exists=False)

    data = _read_json(status_file)
    status_counts: Counter[str] = Counter()
    by_law_processed: defaultdict[str, int] = defaultdict(int)
    by_law_total: defaultdict[str, int] = defaultdict(int)

    for key, value in data.items():
        if not isinstance(key, str) or ":" not in key:
            continue
        law, _ = key.split(":", 1)
        if law not in laws:
            continue

        by_law_total[law] += 1
        status = "unknown"
        if isinstance(value, dict):
            status = str(value.get("status", "unknown"))

        status_counts[status] += 1
        if status == "processed":
            by_law_processed[law] += 1

    return SourceStats(
        source_name=source_name,
        source_dir=source_dir,
        exists=True,
        total_entries=len(data),
        status_counts=dict(status_counts),
        by_law_processed=dict(by_law_processed),
        by_law_total=dict(by_law_total),
    )


def score_source(stats: SourceStats, laws: tuple[str, ...]) -> tuple[int, int, int]:
    # Higher is better. Score priority:
    # 1) processed docs across requested laws
    # 2) coverage across requested laws
    # 3) total entries (tie-breaker)
    processed_sum = sum((stats.by_law_processed or {}).get(law, 0) for law in laws)
    coverage = sum(1 for law in laws if (stats.by_law_total or {}).get(law, 0) > 0)
    return processed_sum, coverage, stats.total_entries


def pick_best_source(candidates: list[SourceStats], laws: tuple[str, ...]) -> SourceStats:
    valid = [c for c in candidates if c.exists]
    if not valid:
        raise FileNotFoundError("No valid source folders found.")
    return max(valid, key=lambda s: score_source(s, laws))


def copy_tree(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists():
        if not overwrite:
            raise FileExistsError(
                f"Target already exists: {dst}. Use --overwrite to replace it."
            )
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _load_json_or_empty(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data
    raise TypeError(f"Expected JSON object in {path}, got {type(data).__name__}")


def _save_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def merge_json_object_files(src_a: Path, src_b: Path, out_path: Path) -> dict[str, int]:
    """Merge two JSON object files (dicts). source_b wins on key conflicts."""
    a = _load_json_or_empty(src_a)
    b = _load_json_or_empty(src_b)
    merged = dict(a)
    merged.update(b)
    _save_json(out_path, merged)
    return {
        "a_keys": len(a),
        "b_keys": len(b),
        "merged_keys": len(merged),
    }


def _decode_vdb_matrix(encoded: str, embedding_dim: int) -> np.ndarray:
    raw = base64.b64decode(encoded)
    arr = np.frombuffer(raw, dtype=np.float32)
    if embedding_dim <= 0:
        raise ValueError(f"Invalid embedding_dim: {embedding_dim}")
    if arr.size % embedding_dim != 0:
        raise ValueError(
            f"Matrix length {arr.size} not divisible by embedding_dim {embedding_dim}"
        )
    return arr.reshape(-1, embedding_dim)


def _encode_vdb_matrix(matrix: np.ndarray) -> str:
    return base64.b64encode(matrix.astype(np.float32).tobytes()).decode("utf-8")


def _load_vdb(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected object in {path}, got {type(obj).__name__}")
    return obj


def merge_vdb_file(src_a: Path, src_b: Path, out_path: Path) -> dict[str, int]:
    """Merge NanoVectorDB JSON files by __id__ while keeping matrix aligned to data rows."""
    obj_a = _load_vdb(src_a)
    obj_b = _load_vdb(src_b)

    if not obj_a and not obj_b:
        return {"a_rows": 0, "b_rows": 0, "merged_rows": 0}

    if not obj_a:
        _save_json(out_path, obj_b)
        return {
            "a_rows": 0,
            "b_rows": len(obj_b.get("data", [])),
            "merged_rows": len(obj_b.get("data", [])),
        }
    if not obj_b:
        _save_json(out_path, obj_a)
        return {
            "a_rows": len(obj_a.get("data", [])),
            "b_rows": 0,
            "merged_rows": len(obj_a.get("data", [])),
        }

    dim_a = int(obj_a.get("embedding_dim", 0))
    dim_b = int(obj_b.get("embedding_dim", 0))
    if dim_a != dim_b:
        raise ValueError(
            f"Embedding dim mismatch for {out_path.name}: {dim_a} != {dim_b}"
        )
    dim = dim_a

    data_a = obj_a.get("data", [])
    data_b = obj_b.get("data", [])
    if not isinstance(data_a, list) or not isinstance(data_b, list):
        raise TypeError(f"Invalid data list in {out_path.name}")

    mat_a = _decode_vdb_matrix(obj_a.get("matrix", ""), dim)
    mat_b = _decode_vdb_matrix(obj_b.get("matrix", ""), dim)

    if len(data_a) != len(mat_a):
        raise ValueError(f"Row mismatch in {src_a}: data={len(data_a)} matrix={len(mat_a)}")
    if len(data_b) != len(mat_b):
        raise ValueError(f"Row mismatch in {src_b}: data={len(data_b)} matrix={len(mat_b)}")

    merged_data: list[dict[str, Any]] = []
    merged_rows: list[np.ndarray] = []
    id_to_pos: dict[str, int] = {}

    def _put(item: dict[str, Any], row: np.ndarray) -> None:
        item_id = item.get("__id__")
        if not isinstance(item_id, str) or not item_id:
            return
        if item_id in id_to_pos:
            pos = id_to_pos[item_id]
            merged_data[pos] = item
            merged_rows[pos] = row
        else:
            id_to_pos[item_id] = len(merged_data)
            merged_data.append(item)
            merged_rows.append(row)

    for item, row in zip(data_a, mat_a, strict=False):
        if isinstance(item, dict):
            _put(item, row)
    for item, row in zip(data_b, mat_b, strict=False):
        if isinstance(item, dict):
            _put(item, row)

    matrix = (
        np.vstack(merged_rows).astype(np.float32)
        if merged_rows
        else np.array([], dtype=np.float32).reshape(0, dim)
    )

    merged_obj = dict(obj_a)
    merged_obj.update(obj_b)
    merged_obj["embedding_dim"] = dim
    merged_obj["data"] = merged_data
    merged_obj["matrix"] = _encode_vdb_matrix(matrix)

    _save_json(out_path, merged_obj)
    return {
        "a_rows": len(data_a),
        "b_rows": len(data_b),
        "merged_rows": len(merged_data),
    }


def merge_graphml(src_a: Path, src_b: Path, out_path: Path) -> dict[str, int]:
    if not src_a.exists() and not src_b.exists():
        return {"a_nodes": 0, "b_nodes": 0, "merged_nodes": 0}
    if not src_a.exists():
        shutil.copy2(src_b, out_path)
        g = nx.read_graphml(out_path)
        return {"a_nodes": 0, "b_nodes": g.number_of_nodes(), "merged_nodes": g.number_of_nodes()}
    if not src_b.exists():
        shutil.copy2(src_a, out_path)
        g = nx.read_graphml(out_path)
        return {"a_nodes": g.number_of_nodes(), "b_nodes": 0, "merged_nodes": g.number_of_nodes()}

    g_a = nx.read_graphml(src_a)
    g_b = nx.read_graphml(src_b)
    g_m = nx.compose(g_a, g_b)
    nx.write_graphml(g_m, out_path)
    return {
        "a_nodes": g_a.number_of_nodes(),
        "b_nodes": g_b.number_of_nodes(),
        "merged_nodes": g_m.number_of_nodes(),
    }


def perform_union_merge(
    source_a_dir: Path,
    source_b_dir: Path,
    output_dir: Path,
    overwrite: bool,
    progress_json: bool = False,
) -> dict[str, Any]:
    if not source_a_dir.exists() and not source_b_dir.exists():
        raise FileNotFoundError("Neither source folder exists.")

    # Start from source_b if available, then union-merge with source_a.
    if source_b_dir.exists():
        copy_tree(source_b_dir, output_dir, overwrite=overwrite)
    else:
        copy_tree(source_a_dir, output_dir, overwrite=overwrite)

    merge_stats: dict[str, Any] = {"json": {}, "vdb": {}, "graph": {}}

    kv_files = [
        "kv_store_doc_status.json",
        "kv_store_entity_chunks.json",
        "kv_store_full_docs.json",
        "kv_store_full_entities.json",
        "kv_store_full_relations.json",
        "kv_store_llm_response_cache.json",
        "kv_store_relation_chunks.json",
        "kv_store_text_chunks.json",
    ]
    for name in kv_files:
        a = source_a_dir / name
        b = source_b_dir / name
        out = output_dir / name
        if a.exists() or b.exists():
            merge_stats["json"][name] = merge_json_object_files(a, b, out)
            if progress_json:
                print(
                    json.dumps(
                        {
                            "phase": "merge_json",
                            "file": name,
                            **merge_stats["json"][name],
                        },
                        ensure_ascii=False,
                    )
                )

    vdb_files = ["vdb_chunks.json", "vdb_entities.json", "vdb_relationships.json"]
    for name in vdb_files:
        a = source_a_dir / name
        b = source_b_dir / name
        out = output_dir / name
        if a.exists() or b.exists():
            merge_stats["vdb"][name] = merge_vdb_file(a, b, out)
            if progress_json:
                print(
                    json.dumps(
                        {
                            "phase": "merge_vdb",
                            "file": name,
                            **merge_stats["vdb"][name],
                        },
                        ensure_ascii=False,
                    )
                )

    g_a = source_a_dir / "graph_chunk_entity_relation.graphml"
    g_b = source_b_dir / "graph_chunk_entity_relation.graphml"
    g_out = output_dir / "graph_chunk_entity_relation.graphml"
    if g_a.exists() or g_b.exists():
        merge_stats["graph"]["graph_chunk_entity_relation.graphml"] = merge_graphml(
            g_a, g_b, g_out
        )
        if progress_json:
            print(
                json.dumps(
                    {
                        "phase": "merge_graph",
                        "file": "graph_chunk_entity_relation.graphml",
                        **merge_stats["graph"]["graph_chunk_entity_relation.graphml"],
                    },
                    ensure_ascii=False,
                )
            )

    return merge_stats


def write_report(
    output_dir: Path,
    laws: tuple[str, ...],
    chosen: SourceStats,
    candidates: list[SourceStats],
    completion: dict[str, Any] | None = None,
    merge_stats: dict[str, Any] | None = None,
) -> None:
    report = {
        "created_at": datetime.now().isoformat(),
        "strategy": "copy_best_existing_index_no_reingestion",
        "requested_laws": list(laws),
        "chosen_source": chosen.to_dict(),
        "candidate_sources": [c.to_dict() for c in candidates],
        "note": (
            "Union merge from both sources. For vector DB files, rows are "
            "merged by __id__ and matrix is rebuilt to remain aligned with data."
        ),
    }
    if completion is not None:
        report["completion_check"] = completion
    if merge_stats is not None:
        report["merge_stats"] = merge_stats
    report_path = output_dir / "merge_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def _sorted_chunk_ids_from_names(names: list[str]) -> list[str]:
    def _key(name: str) -> tuple[int, str]:
        m = CHUNK_KEY_RE.match(name)
        if m:
            return (int(m.group(1)), name)
        return (10**12, name)

    return sorted(names, key=_key)


def collect_completion_details(
    index_dir: Path,
    laws: tuple[str, ...],
    chunks_root: Path,
) -> dict[str, Any]:
    status_file = index_dir / "kv_store_doc_status.json"
    if not status_file.exists():
        raise FileNotFoundError(f"Missing status file: {status_file}")

    data = _read_json(status_file)
    per_law: dict[str, Any] = {}

    for law in laws:
        entries: dict[str, str] = {}
        for key, value in data.items():
            if not isinstance(key, str) or not key.startswith(f"{law}:"):
                continue
            doc_id = key.split(":", 1)[1]
            status = "unknown"
            if isinstance(value, dict):
                status = str(value.get("status", "unknown"))
            entries[doc_id] = status

        status_counts = Counter(entries.values())
        processed_ids = {doc_id for doc_id, st in entries.items() if st == "processed"}
        not_processed_ids = [doc_id for doc_id, st in entries.items() if st != "processed"]

        chunks_dir = chunks_root / law
        expected_ids: set[str] = set()
        if chunks_dir.exists():
            for p in chunks_dir.glob("chunk_*.txt"):
                expected_ids.add(p.name)

        missing_ids = list(expected_ids - processed_ids)

        per_law[law] = {
            "status_counts": dict(status_counts),
            "processed": len(processed_ids),
            "expected": len(expected_ids),
            "remaining": len(missing_ids),
            "not_processed_doc_ids": _sorted_chunk_ids_from_names(not_processed_ids),
            "missing_doc_ids": _sorted_chunk_ids_from_names(missing_ids),
        }

    return {
        "index_dir": str(index_dir),
        "chunks_root": str(chunks_root),
        "laws": per_law,
    }


def print_completion(completion: dict[str, Any], title: str) -> None:
    print(title)
    for law, info in completion.get("laws", {}).items():
        print(
            f"  - {law}: processed={info['processed']}/{info['expected']}, "
            f"remaining={info['remaining']}"
        )
        if info["not_processed_doc_ids"]:
            joined = ", ".join(info["not_processed_doc_ids"])
            print(f"    status!=processed: {joined}")
        if info["missing_doc_ids"]:
            joined = ", ".join(info["missing_doc_ids"])
            print(f"    missing from processed set: {joined}")


def emit_completion_json(completion: dict[str, Any], label: str) -> None:
    payload = {
        "phase": "completion_check",
        "label": label,
        "data": completion,
    }
    print(json.dumps(payload, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge GDPR + NIS2 index safely without full re-ingestion."
    )
    parser.add_argument(
        "--lightrag-root",
        default="lightrag_data",
        help="Root folder containing source index folders (default: lightrag_data)",
    )
    parser.add_argument(
        "--source-a",
        default="gdpr",
        help="First source subfolder name (default: gdpr)",
    )
    parser.add_argument(
        "--source-b",
        default="nis2",
        help="Second source subfolder name (default: nis2)",
    )
    parser.add_argument(
        "--output",
        default="merged",
        help="Output subfolder name under lightrag root (default: merged)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output folder if it exists",
    )
    parser.add_argument(
        "--laws",
        nargs="+",
        default=list(DEFAULT_LAWS),
        help="Law prefixes to evaluate in doc status (default: GDPR NIS2)",
    )
    parser.add_argument(
        "--chunks-root",
        default="chunks_output",
        help="Folder containing expected chunks per law (default: chunks_output)",
    )
    parser.add_argument(
        "--check-incomplete",
        action="store_true",
        help="Print remaining/incomplete chunk IDs from doc status and chunk files",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only run completion checks on the output/source folder without copying",
    )
    parser.add_argument(
        "--progress-json",
        action="store_true",
        help="Emit machine-readable JSON progress events during merge/check",
    )

    args = parser.parse_args()

    root = Path(args.lightrag_root)
    laws = tuple(args.laws)

    source_a_dir = root / args.source_a
    source_b_dir = root / args.source_b
    output_dir = root / args.output
    chunks_root = Path(args.chunks_root)

    candidates = [
        collect_stats(args.source_a, source_a_dir, laws),
        collect_stats(args.source_b, source_b_dir, laws),
    ]

    chosen = pick_best_source(candidates, laws)

    completion_for_report: dict[str, Any] | None = None

    if args.check_only:
        target_dir = output_dir if output_dir.exists() else chosen.source_dir
        completion_for_report = collect_completion_details(target_dir, laws, chunks_root)
        if args.progress_json:
            emit_completion_json(completion_for_report, f"check_only:{target_dir}")
        else:
            print_completion(
                completion_for_report,
                f"Completion check only on: {target_dir}",
            )
        return

    merge_stats = perform_union_merge(
        source_a_dir=source_a_dir,
        source_b_dir=source_b_dir,
        output_dir=output_dir,
        overwrite=args.overwrite,
        progress_json=args.progress_json,
    )

    if args.check_incomplete:
        after = collect_completion_details(output_dir, laws, chunks_root)
        completion_for_report = {
            "output_after_merge": after,
        }
        if args.progress_json:
            emit_completion_json(after, "output_after_merge")
        else:
            print_completion(after, "Completion check (output):")

    write_report(
        output_dir,
        laws,
        chosen,
        candidates,
        completion=completion_for_report,
        merge_stats=merge_stats,
    )

    print("Merge complete.")
    print(f"Base source: {args.source_b} ({source_b_dir})")
    print(f"Merged with: {args.source_a} ({source_a_dir})")
    for law in laws:
        info = collect_completion_details(output_dir, laws, chunks_root)["laws"][law]
        print(f"  - {law}: processed={info['processed']}, expected={info['expected']}")
    print(f"Output: {output_dir}")
    print(f"Report: {output_dir / 'merge_report.json'}")


if __name__ == "__main__":
    main()
