#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段 A：在双路跨模态 HTTP 服务可用时，将金标准中每条 (image_ref, text) 的
run_cross_modal_from_config 完整输出写入 JSONL，供阶段 B 关闭视觉服务后读缓存导出。

用法（conda cma，仓库根）:
  # 勿设置 CROSS_MODAL_SCORE_CACHE / CROSS_MODAL_CACHE_ONLY
  python scripts/dump_cross_modal_score_cache.py --out /path/cross_modal_cache.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser(description="离线 dump 跨模态融合块到 JSONL（需 HTTP 服务）")
    p.add_argument(
        "--gold",
        type=Path,
        default=None,
        help="金标准 JSONL（默认 data/thesis_eval/medical_eval_gold.jsonl）",
    )
    p.add_argument("--out", type=Path, required=True, help="输出 JSONL 路径")
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="anomaly_detection.yaml 路径（默认 config/anomaly_detection.yaml）",
    )
    args = p.parse_args()

    repo = _repo_root()
    gold_path = args.gold or (repo / "data" / "thesis_eval" / "medical_eval_gold.jsonl")
    if not gold_path.is_file():
        print(f"未找到金标准: {gold_path}", file=sys.stderr)
        return 1

    cfg_path = args.config or str(repo / "config" / "anomaly_detection.yaml")

    # dump 阶段必须直连 HTTP，禁止读缓存
    os.environ.pop("CROSS_MODAL_SCORE_CACHE", None)
    os.environ.pop("CROSS_MODAL_CACHE_ONLY", None)

    sys.path.insert(0, str(repo / "src"))
    from fine_grained_anomaly.config import load_config
    from fine_grained_anomaly.cross_modal.scoring import (
        clear_cross_modal_cache_index,
        cross_modal_cache_key,
        run_cross_modal_from_config,
    )

    clear_cross_modal_cache_index()
    cfg = load_config(cfg_path)

    rows_in = 0
    rows_written = 0
    rows_err = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", encoding="utf-8") as fout:
        for line in gold_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows_in += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            image_ref = str(obj.get("image_ref") or "").strip()
            text = str(obj.get("text") or "")
            if not image_ref:
                continue
            block, agg_err = run_cross_modal_from_config(cfg.cross_modal, image_ref, text)
            if block is None:
                rows_err += 1
                rec = {
                    "sample_id": str(obj.get("id", "")),
                    "image_ref": image_ref,
                    "text": text,
                    "key": cross_modal_cache_key(image_ref, text),
                    "cross_modal": None,
                    "aggregate_error": agg_err,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            rows_written += 1
            rec = {
                "sample_id": str(obj.get("id", "")),
                "image_ref": image_ref,
                "text": text,
                "key": cross_modal_cache_key(image_ref, text),
                "cross_modal": block,
                "aggregate_error": agg_err,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "wrote": str(args.out.resolve()),
                "gold_lines_read": rows_in,
                "rows_with_image_ref_written": rows_written + rows_err,
                "rows_with_cross_modal_block": rows_written,
                "rows_cross_modal_none": rows_err,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
