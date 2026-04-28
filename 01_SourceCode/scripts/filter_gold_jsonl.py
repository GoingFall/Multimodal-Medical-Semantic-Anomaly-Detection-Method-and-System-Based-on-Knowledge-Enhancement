#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从金标 JSONL 中按 id 前缀和/或 id 列表过滤，写出分层子集（供分层知识增强导出）。

示例:
  python scripts/filter_gold_jsonl.py \\
    --input data/thesis_eval/medical_eval_gold.jsonl \\
    --output data/thesis_eval/slices/semantic_semi.jsonl \\
    --id-prefix ss_sem_

  python scripts/filter_gold_jsonl.py -i ... -o ... --id-prefix ss_log_ \\
    --intersect-ids-file data/thesis_eval/causal_logical_subset_8.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
_ROOT = _SCRIPTS.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from fine_grained_anomaly.thesis_eval.gold_filter import (  # noqa: E402
    filter_gold_rows,
    load_gold_jsonl,
    load_id_allowlist_from_jsonl,
    write_gold_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="过滤金标 JSONL（分层评测）")
    parser.add_argument("--input", "-i", type=Path, required=True, help="输入 medical_eval_gold.jsonl")
    parser.add_argument("--output", "-o", type=Path, required=True, help="输出 JSONL")
    parser.add_argument(
        "--id-prefix",
        action="append",
        default=[],
        help="id 前缀，可重复；匹配任一前缀即保留（OR）",
    )
    parser.add_argument(
        "--intersect-ids-file",
        type=Path,
        default=None,
        help="JSONL，每行含 id；与前缀条件取 AND",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"未找到输入: {args.input}", file=sys.stderr)
        return 1

    prefixes = [p for p in (args.id_prefix or []) if str(p).strip()]
    allow: set[str] | None = None
    if args.intersect_ids_file is not None:
        if not args.intersect_ids_file.exists():
            print(f"未找到 --intersect-ids-file: {args.intersect_ids_file}", file=sys.stderr)
            return 1
        allow = load_id_allowlist_from_jsonl(args.intersect_ids_file)

    rows = load_gold_jsonl(args.input)
    filtered = filter_gold_rows(rows, id_prefixes=prefixes or None, id_allowlist=allow)
    write_gold_jsonl(args.output, filtered)

    id_blob = ",".join(sorted(str(r.get("id", "")) for r in filtered))
    h = hashlib.sha256(id_blob.encode("utf-8")).hexdigest()[:16]
    meta = {
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "n_in": len(rows),
        "n_out": len(filtered),
        "id_prefixes": prefixes,
        "intersect_ids_file": str(args.intersect_ids_file.resolve()) if args.intersect_ids_file else None,
        "id_list_sha256_16": h,
    }
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
