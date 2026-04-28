#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文「参数敏感性」批跑：在固定金标上扫描 detection.confidence_threshold（τ）、
rag.top_k × RAG min_chunks_for_sufficiency、跨模态 methods[default].threshold（θ），
输出 param_sweep_metrics.json（供正文表/图复现）。

默认 --stub-only --rag-profile mock，可在无 GPU 下冒烟；正式数值请去 --stub-only 并配置 Milvus/跨模态。

示例:
  cd fine-grained-anomaly-detection
  python scripts/run_param_sweep_metrics.py --stub-only --rag-profile mock --limit 6

  python scripts/run_param_sweep_metrics.py --out-json /tmp/param_sweep.json \\
    --cross-modal-score-cache /path/to/cache.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fine_grained_anomaly.thesis_eval.gold_filter import load_gold_jsonl

import thesis_export_common as tec


def _macro_f1(per_type: Dict[str, Any]) -> float:
    f1s = [float(per_type[t]["f1"]) for t in tec.ALL_ANOMALY_TYPES]
    return sum(f1s) / len(f1s) if f1s else 0.0


def _run_g1_matrix(
    gold_rows: Sequence[Dict[str, Any]],
    cfg: Any,
    profile: str,
    rag_profile: str,
    *,
    min_chunks: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    trf = tec.import_thesis_rag_factory()
    base_rag, rag_meta = trf.build_rag_for_thesis(
        cfg,
        rag_profile,
        min_chunks_for_sufficiency=min_chunks,
    )
    recs = list(
        tec.iter_envelope_records(
            gold_rows,
            ("G1",),
            cfg,
            base_rag,
            profile,
            rag_meta,
        )
    )
    agg = tec.aggregate_prf_for_groups(gold_rows, recs)
    return recs, agg


def main() -> int:
    p = argparse.ArgumentParser(description="参数扫描并写出 param_sweep_metrics.json")
    p.add_argument("--gold", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--stub-only", action="store_true")
    p.add_argument("--rag-profile", choices=("real_milvus", "mock"), default="mock")
    p.add_argument(
        "--experiment-mode",
        choices=("system_robustness", "knowledge_effect", ""),
        default="system_robustness",
    )
    p.add_argument("--cross-modal-score-cache", default="")
    p.add_argument("--cross-modal-base-url", default="")
    p.add_argument("--milvus-lite-db", default="")
    p.add_argument("--limit", type=int, default=None, help="仅前 N 条金标（快速试验）")
    p.add_argument(
        "--sweeps",
        default="tau,rag_grid,theta",
        help="逗号分隔：tau | rag_grid | theta | all（all=tau,rag_grid,theta）",
    )
    args = p.parse_args()

    tec.sanitize_empty_cuda_visible_devices()
    repo = tec.repo_root()
    gold_path = args.gold or (repo / "data" / "thesis_eval" / "medical_eval_gold.jsonl")
    if not gold_path.exists():
        print(f"未找到金标: {gold_path}", file=sys.stderr)
        return 1

    cm_cache = (args.cross_modal_score_cache or os.environ.get("CROSS_MODAL_SCORE_CACHE") or "").strip()
    if cm_cache:
        os.environ["CROSS_MODAL_SCORE_CACHE"] = cm_cache
        os.environ["CROSS_MODAL_CACHE_ONLY"] = "1"
        from fine_grained_anomaly.cross_modal.scoring import clear_cross_modal_cache_index

        clear_cross_modal_cache_index()

    gold_rows = load_gold_jsonl(gold_path)
    if args.limit is not None and args.limit > 0:
        gold_rows = gold_rows[: int(args.limit)]

    sweep_set = {x.strip() for x in args.sweeps.split(",") if x.strip()}
    if "all" in sweep_set:
        sweep_set = {"tau", "rag_grid", "theta"}

    has_cm_images = tec.gold_has_image_ref(gold_rows)
    cm_url = (args.cross_modal_base_url or os.environ.get("THESIS_CROSS_MODAL_URL") or "").strip()
    if "theta" in sweep_set and has_cm_images and not cm_url and not cm_cache:
        print(
            "警告: theta 扫描需要跨模态分数；请提供 --cross-modal-score-cache 或 "
            "--cross-modal-base-url。将跳过 theta。",
            file=sys.stderr,
        )
        sweep_set.discard("theta")

    cfg0, profile0 = tec.prepare_config(repo, args.stub_only, args.experiment_mode or "")
    cfg0 = tec.apply_config_overlays(cfg0, milvus_lite_db=args.milvus_lite_db)
    if cm_url and has_cm_images:
        ensemble_non_empty = bool((getattr(cfg0.cross_modal, "ensemble_backends", None) or []))
        cfg0 = cfg0.model_copy(
            update={
                "cross_modal": cfg0.cross_modal.model_copy(
                    update={
                        "http_base_url": cm_url,
                        **({"default_method_id": "http_v1"} if not ensemble_non_empty else {}),
                    }
                )
            }
        )

    default_method_id = str(cfg0.cross_modal.default_method_id or "mir").strip() or "mir"

    doc: Dict[str, Any] = {
        "gold_path": str(gold_path.resolve()),
        "n_samples": len(gold_rows),
        "profile": profile0,
        "stub_only": bool(args.stub_only),
        "rag_profile": args.rag_profile,
        "experiment_mode": args.experiment_mode or "",
        "default_cross_modal_method_id": default_method_id,
        "sweeps": {},
    }

    # τ：语义矛盾阈值（config.detection.confidence_threshold）
    if "tau" in sweep_set:
        tau_vals = [0.4, 0.5, 0.55, 0.6, 0.65, 0.7]
        rows_tau: List[Dict[str, Any]] = []
        for tau in tau_vals:
            cfg = tec.apply_config_overlays(cfg0, detection_confidence_threshold=tau)
            _, agg = _run_g1_matrix(gold_rows, cfg, profile0, args.rag_profile)
            pt = agg["per_group"]["G1"]["per_type"]
            rows_tau.append(
                {
                    "confidence_threshold": tau,
                    "per_type": pt,
                    "macro_f1": _macro_f1(pt),
                    "insufficient_knowledge_count": agg["per_group"]["G1"].get(
                        "insufficient_knowledge_count", 0
                    ),
                }
            )
        doc["sweeps"]["confidence_threshold_tau"] = rows_tau

    # top_k × N_min
    if "rag_grid" in sweep_set:
        top_ks = [3, 5, 8]
        mins = [1, 2, 3, 4]
        grid: List[Dict[str, Any]] = []
        for tk in top_ks:
            for mc in mins:
                cfg = tec.apply_config_overlays(cfg0, rag_top_k=tk)
                _, agg = _run_g1_matrix(
                    gold_rows,
                    cfg,
                    profile0,
                    args.rag_profile,
                    min_chunks=mc,
                )
                pt = agg["per_group"]["G1"]["per_type"]
                g1 = agg["per_group"]["G1"]
                grid.append(
                    {
                        "top_k": tk,
                        "min_chunks_for_sufficiency": mc,
                        "per_type": pt,
                        "macro_f1": _macro_f1(pt),
                        "insufficient_knowledge_count": g1.get("insufficient_knowledge_count", 0),
                        "degraded_count": g1.get("degraded_count", 0),
                        "evidence_chain_non_empty_pct": g1.get("evidence_chain_non_empty_pct", 0.0),
                    }
                )
        doc["sweeps"]["rag_top_k_min_chunks"] = grid

    # θ：跨模态默认方法阈值
    if "theta" in sweep_set and has_cm_images and (cm_cache or cm_url):
        thetas = [round(0.35 + 0.05 * i, 2) for i in range(7)]  # 0.35..0.65
        rows_th: List[Dict[str, Any]] = []
        for th in thetas:
            cfg = tec.apply_config_overlays(
                cfg0,
                cross_modal_method_threshold=th,
                cross_modal_method_id=default_method_id,
            )
            _, agg = _run_g1_matrix(gold_rows, cfg, profile0, args.rag_profile)
            pt = agg["per_group"]["G1"]["per_type"]
            rows_th.append(
                {
                    "cross_modal_threshold": th,
                    "method_id": default_method_id,
                    "per_type": pt,
                    "macro_f1": _macro_f1(pt),
                    "cross_modal_f1": pt.get("cross_modal_conflict", {}).get("f1", 0.0),
                }
            )
        doc["sweeps"]["cross_modal_threshold_theta"] = rows_th

    out = args.out_json
    if out is None:
        out = tec.metrics_out() / "param_sweep_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(out.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
