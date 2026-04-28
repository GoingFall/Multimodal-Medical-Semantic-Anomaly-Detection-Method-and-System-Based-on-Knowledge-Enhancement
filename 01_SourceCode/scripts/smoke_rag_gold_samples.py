#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对金标 JSONL 前 N 条做 RAG 冒烟：加载 cfg + Milvus Lite + 句向量，打印每条 retrieve 的 chunk 数、最高分、insufficient。

用法（conda cma，仓库根）:
  export ANOMALY_DATA_ROOT=/root/autodl-tmp
  python scripts/build_thesis_milvus_index.py   # 先建/更新索引
  python scripts/smoke_rag_gold_samples.py --limit 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "scripts"))


def main() -> int:
    p = argparse.ArgumentParser(description="金标样本 RAG 冒烟")
    p.add_argument(
        "--gold",
        type=Path,
        default=root / "data" / "thesis_eval" / "medical_eval_gold.jsonl",
        help="金标 JSONL 路径",
    )
    p.add_argument("--limit", type=int, default=10, help="只测前 N 条")
    p.add_argument("--config", type=str, default=str(root / "config" / "anomaly_detection.yaml"))
    p.add_argument(
        "--strict",
        action="store_true",
        help="任一条 chunks=0 时以非零退出码结束（CI / 门禁用）",
    )
    args = p.parse_args()

    if not args.gold.exists():
        print(f"未找到金标: {args.gold}", file=sys.stderr)
        return 1

    from fine_grained_anomaly.config import load_config
    from thesis_rag_factory import build_rag_for_thesis

    cfg = load_config(args.config)
    lite = (getattr(cfg.rag.milvus, "lite_db_path", None) or "").strip()
    if not lite or not Path(lite).exists():
        print(f"Milvus Lite 库不存在或配置为空: {lite!r}，请先运行 scripts/build_thesis_milvus_index.py", file=sys.stderr)
        return 1

    rag, meta = build_rag_for_thesis(cfg, "real_milvus")
    print(json.dumps({"rag_meta": meta, "gold": str(args.gold), "limit": args.limit}, ensure_ascii=False))

    rows: list[dict] = []
    with open(args.gold, encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= args.limit:
                break

    ok = 0
    for r in rows:
        sid = str(r.get("id", ""))
        text = str(r.get("text", "") or "")
        q = text[:4000]
        rr = rag.retrieve_medical_knowledge(q, top_k=cfg.rag.top_k)
        n = len(rr.chunks)
        top = max((c.score for c in rr.chunks), default=0.0)
        preview = (rr.chunks[0].content[:80] + "…") if rr.chunks else ""
        status = "OK" if n > 0 and not rr.insufficient_results else ("PARTIAL" if n > 0 else "EMPTY")
        if n > 0:
            ok += 1
        print(
            f"{sid}\tchunks={n}\ttop_score={top:.4f}\tinsufficient={rr.insufficient_results}\t{status}\t{preview!r}"
        )

    print(f"--- 小结: {ok}/{len(rows)} 条至少命中 1 个 chunk ---")
    if args.strict and ok < len(rows):
        print("strict: 存在无 chunk 样本", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
