#!/usr/bin/env python3
"""
Health-check for merged LightRAG dataset.

Checks:
- Per-law processed count matches expected chunk count from chunks_output.
- Emits concise PASS/FAIL summary.
- Returns non-zero exit code on failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def collect(index_dir: Path, chunks_root: Path, laws: list[str]) -> dict:
    status_file = index_dir / "kv_store_doc_status.json"
    if not status_file.exists():
        raise FileNotFoundError(f"Missing status file: {status_file}")

    data = json.loads(status_file.read_text(encoding="utf-8"))
    out = {"index_dir": str(index_dir), "chunks_root": str(chunks_root), "laws": {}}

    for law in laws:
        expected = len(list((chunks_root / law).glob("chunk_*.txt"))) if (chunks_root / law).exists() else 0

        status_items = {
            k.split(":", 1)[1]: (v.get("status") if isinstance(v, dict) else "unknown")
            for k, v in data.items()
            if isinstance(k, str) and k.startswith(f"{law}:")
        }

        processed = sum(1 for s in status_items.values() if s == "processed")
        remaining = max(expected - processed, 0)
        not_processed = sorted([doc_id for doc_id, s in status_items.items() if s != "processed"])

        out["laws"][law] = {
            "processed": processed,
            "expected": expected,
            "remaining": remaining,
            "not_processed_doc_ids": not_processed,
            "ok": remaining == 0,
        }

    out["ok"] = all(info["ok"] for info in out["laws"].values())
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Health-check merged LightRAG coverage.")
    parser.add_argument("--index-dir", default="lightrag_data/merged", help="Merged index directory")
    parser.add_argument("--chunks-root", default="chunks_output", help="Chunks root directory")
    parser.add_argument("--laws", nargs="+", default=["GDPR", "NIS2"], help="Law names to validate")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    args = parser.parse_args()

    result = collect(Path(args.index_dir), Path(args.chunks_root), args.laws)

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print("MERGED HEALTH CHECK")
        for law, info in result["laws"].items():
            status = "PASS" if info["ok"] else "FAIL"
            print(
                f"- {law}: {status} processed={info['processed']}/{info['expected']} remaining={info['remaining']}"
            )
            if info["not_processed_doc_ids"]:
                print(f"  not_processed_doc_ids: {', '.join(info['not_processed_doc_ids'])}")
        print("OVERALL:", "PASS" if result["ok"] else "FAIL")

    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
