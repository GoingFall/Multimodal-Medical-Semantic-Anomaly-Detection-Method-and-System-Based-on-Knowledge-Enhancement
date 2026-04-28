#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对金标子集按 G1–G5 组别调用 run_anomaly_detection_envelope，每行输出一条 JSON（含 group、sample_id、envelope）。

用于 G2/G3 消融与 KG on/off 对照时拉全量 evidence_chain、reason_code、insufficient_knowledge。

用法（与 export_detection_prf 环境变量/参数口径一致）:
  export THESIS_METRICS_OUT=/path/to/out
  python scripts/export_detection_envelopes_jsonl.py --groups G1,G2,G3,G4 \\
    --gold data/thesis_eval/medical_eval_gold.jsonl --limit 8 --stub-only --rag-profile mock

  仅跑主终点/因果子集（与 export_group_engineering_metrics 口径一致，按金标顺序过滤）:
    --primary-subset-any-gold-type logical_inconsistency \\
    --primary-subset-ids-file data/thesis_eval/causal_logical_subset_8.jsonl

若金标中存在非空 image_ref 且组别含 cross_modal，须提供 --cross-modal-base-url 或 --cross-modal-score-cache。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fine_grained_anomaly.thesis_eval.gold_filter import load_gold_jsonl

import thesis_export_common as tec


def main() -> int:
    p = argparse.ArgumentParser(description="导出 DetectionEnvelope NDJSON（证据链对照）")
    p.add_argument("--gold", type=Path, default=None, help="金标准 JSONL")
    p.add_argument("--limit", type=int, default=None, help="仅处理前 N 条（子集冒烟；与主终点子集同时出现时先子集再截断前 N 条）")
    p.add_argument(
        "--primary-subset-any-gold-type",
        default="",
        help="逗号分隔：gold_types 与该集合有交集则入选（可与 --primary-subset-ids-file 求交）",
    )
    p.add_argument(
        "--primary-subset-ids-file",
        type=Path,
        default=None,
        help="JSONL 每行含 id；与金标 id 求交，顺序按金标文件",
    )
    p.add_argument("--stub-only", action="store_true")
    p.add_argument("--rag-profile", choices=("real_milvus", "mock"), default="real_milvus")
    p.add_argument(
        "--groups",
        type=str,
        default="G1,G2,G3,G4",
        help="逗号分隔组别（含 G5 且金标有 image_ref 时需跨模态 URL 或 cache）",
    )
    p.add_argument("--milvus-lite-db", default="")
    p.add_argument(
        "--experiment-mode",
        choices=("system_robustness", "knowledge_effect", ""),
        default="",
    )
    p.add_argument("--cross-modal-base-url", default="")
    p.add_argument("--cross-modal-score-cache", default="")
    p.add_argument("--rag-min-relevance", type=float, default=None)
    p.add_argument("--rag-search-candidate-limit", type=int, default=None)
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出 NDJSON 路径（默认 THESIS_METRICS_OUT/detection_envelopes.jsonl）",
    )
    p.add_argument("--max-gold-samples", type=int, default=None)
    args = p.parse_args()
    tec.sanitize_empty_cuda_visible_devices()

    repo = tec.repo_root()
    gold_path = args.gold or (repo / "data" / "thesis_eval" / "medical_eval_gold.jsonl")
    if not gold_path.exists():
        print(f"未找到金标准: {gold_path}", file=sys.stderr)
        return 1

    gold_rows = load_gold_jsonl(gold_path)
    try:
        gold_rows = tec.subset_gold_rows(
            gold_rows,
            primary_subset_any_gold_type=args.primary_subset_any_gold_type,
            primary_subset_ids_file=args.primary_subset_ids_file,
            max_gold_samples=args.max_gold_samples,
        )
    except (ValueError, FileNotFoundError) as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    if args.limit is not None and args.limit > 0:
        gold_rows = gold_rows[: args.limit]

    groups = tuple(g.strip() for g in args.groups.split(",") if g.strip())
    cm_cache = (args.cross_modal_score_cache or os.environ.get("CROSS_MODAL_SCORE_CACHE") or "").strip()
    if cm_cache:
        os.environ["CROSS_MODAL_SCORE_CACHE"] = cm_cache
        os.environ["CROSS_MODAL_CACHE_ONLY"] = "1"
        sys.path.insert(0, str(repo / "src"))
        from fine_grained_anomaly.cross_modal.scoring import clear_cross_modal_cache_index

        clear_cross_modal_cache_index()

    if tec.groups_include_cross_modal(groups) and tec.gold_has_image_ref(gold_rows):
        cm_url = (args.cross_modal_base_url or os.environ.get("THESIS_CROSS_MODAL_URL") or "").strip()
        if not cm_url and not cm_cache:
            print(
                "错误: 组别含跨模态且金标存在 image_ref 时须设置 "
                "--cross-modal-base-url 或 --cross-modal-score-cache。",
                file=sys.stderr,
            )
            return 1

    cfg, profile = tec.prepare_config(repo, args.stub_only, args.experiment_mode or "")
    cfg = tec.apply_config_overlays(
        cfg,
        milvus_lite_db=args.milvus_lite_db,
        rag_min_relevance=args.rag_min_relevance,
        rag_search_candidate_limit=args.rag_search_candidate_limit,
    )

    cm_url = (args.cross_modal_base_url or os.environ.get("THESIS_CROSS_MODAL_URL") or "").strip()
    if cm_url and tec.groups_include_cross_modal(groups) and tec.gold_has_image_ref(gold_rows):
        ensemble_non_empty = bool((getattr(cfg.cross_modal, "ensemble_backends", None) or []))
        cfg = cfg.model_copy(
            update={
                "cross_modal": cfg.cross_modal.model_copy(
                    update={
                        "http_base_url": cm_url,
                        **({"default_method_id": "http_v1"} if not ensemble_non_empty else {}),
                    }
                )
            }
        )

    trf = tec.import_thesis_rag_factory()
    base_rag, rag_meta = trf.build_rag_for_thesis(cfg, args.rag_profile)

    out_dir = tec.metrics_out()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output if args.output else out_dir / "detection_envelopes.jsonl"

    n_gold = len(gold_rows)
    total_env = n_gold * len(groups)
    print(
        f"[export_detection_envelopes] 开始：{n_gold} 条金标 × {len(groups)} 组 = {total_env} 次 "
        "envelope（无新输出时可能在加载 BioMistral 或首次推理）",
        flush=True,
    )

    n = 0
    with out_path.open("w", encoding="utf-8") as fp:
        for rec in tec.iter_envelope_records(gold_rows, groups, cfg, base_rag, profile, rag_meta):
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % max(1, n_gold) == 0:
                print(f"[export_detection_envelopes] 已写入 {n}/{total_env}", flush=True)

    print(
        json.dumps(
            {"wrote": str(out_path), "lines": n, "profile": profile, "groups": list(groups)},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
