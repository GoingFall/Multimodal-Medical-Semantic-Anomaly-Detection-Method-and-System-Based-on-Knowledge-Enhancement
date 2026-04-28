#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读取医疗域金标准 JSONL，按 G1–G5 跑 run_anomaly_detection_envelope（或由 NDJSON 重放）聚合 Precision/Recall/F1。

- 预测规则：某异常类型在 anomalies 中出现且 hit 默认为真时判为预测正例（与正文 §5.3 一致）。
- G2/G3：经 AblationRAGProxy 关闭显式标准化或自由文本 RAG。
- G4：inject_logical_kg=False。
- G5：detector_types 不含 cross_modal_conflict。

用法:
  # 真实跑批（需 GPU/Milvus/跨模态等按环境准备）
  export THESIS_METRICS_OUT=/path/to/out
  python scripts/export_detection_prf.py --gold data/thesis_eval/medical_eval_gold.jsonl \\
    --groups G1,G2,G3,G4,G5 --stub-only --rag-profile mock

  # 仅由已有 detection_envelopes.jsonl 聚合（可复现、无随机注入）
  python scripts/export_detection_prf.py --gold data/thesis_eval/medical_eval_gold.jsonl \\
    --from-envelopes /path/to/detection_envelopes.jsonl --groups G1,G2,G3,G4,G5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from fine_grained_anomaly.thesis_eval.gold_filter import load_gold_jsonl

import thesis_export_common as tec


def _binary_accuracy_subset(
    gold_rows: List[Dict[str, Any]],
    envelope_recs: List[Dict[str, Any]],
    *,
    target_type: str,
    group_g1: str = "G1",
    group_cmp: str = "G4",
) -> Dict[str, float]:
    """主终点：子集内各组对单一类型的二元检出准确率（金标全为正例时等于 recall）。"""
    gold_by_id = {str(r.get("id", "")): r for r in gold_rows}
    by_g: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for rec in envelope_recs:
        g = str(rec.get("group", "")).strip()
        sid = str(rec.get("sample_id", ""))
        by_g.setdefault(g, {})[sid] = rec

    def acc_for(group: str) -> float:
        idx = by_g.get(group, {})
        ok = 0
        total = 0
        for row in gold_rows:
            if target_type not in (row.get("gold_types") or []):
                continue
            sid = str(row.get("id", ""))
            rec = idx.get(sid)
            if rec is None:
                continue
            total += 1
            pred = tec.pred_types_from_envelope_dict(rec.get("envelope") or {})
            if target_type in pred:
                ok += 1
        return ok / total if total else 0.0

    return {
        group_g1: acc_for(group_g1),
        group_cmp: acc_for(group_cmp),
    }


def _load_envelopes_ndjson(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 detection_prf.json（真实 envelope 聚合，无随机美化）")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--groups", type=str, default="G1,G2,G3,G4,G5")
    parser.add_argument("--from-envelopes", type=Path, default=None, help="由 NDJSON 聚合，跳过在线推理")
    parser.add_argument("--rag-profile", choices=("real_milvus", "mock"), default="real_milvus")
    parser.add_argument("--experiment-mode", choices=("system_robustness", "knowledge_effect", ""), default="")
    parser.add_argument("--cross-modal-score-cache", type=str, default="")
    parser.add_argument("--cross-modal-base-url", default="")
    parser.add_argument("--primary-subset-any-gold-type", type=str, default="")
    parser.add_argument("--primary-subset-ids-file", type=Path, default=None)
    parser.add_argument("--primary-compare-group", type=str, default="G4")
    parser.add_argument("--primary-target-type", type=str, default="")
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--stub-only", action="store_true")
    parser.add_argument("--milvus-lite-db", default="")
    parser.add_argument("--rag-min-relevance", type=float, default=None)
    parser.add_argument("--rag-search-candidate-limit", type=int, default=None)
    parser.add_argument("--max-gold-samples", type=int, default=None)
    args = parser.parse_args()

    tec.sanitize_empty_cuda_visible_devices()

    gold_rows = load_gold_jsonl(args.gold)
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

    groups = tuple(g.strip() for g in args.groups.split(",") if g.strip())
    cm_cache = (args.cross_modal_score_cache or os.environ.get("CROSS_MODAL_SCORE_CACHE") or "").strip()
    if cm_cache:
        os.environ["CROSS_MODAL_SCORE_CACHE"] = cm_cache
        os.environ["CROSS_MODAL_CACHE_ONLY"] = "1"
        sys.path.insert(0, str(_REPO / "src"))
        from fine_grained_anomaly.cross_modal.scoring import clear_cross_modal_cache_index

        clear_cross_modal_cache_index()

    out_dir = args.metrics_out if args.metrics_out else tec.metrics_out()
    out_dir.mkdir(parents=True, exist_ok=True)
    env_out = out_dir / "detection_envelopes.jsonl"

    envelope_recs: List[Dict[str, Any]]

    if args.from_envelopes is not None:
        p = args.from_envelopes
        if not p.exists():
            print(f"未找到 --from-envelopes: {p}", file=sys.stderr)
            return 1
        envelope_recs = _load_envelopes_ndjson(p)
        env_ids = {str(r.get("sample_id", "")).strip() for r in envelope_recs if str(r.get("sample_id", "")).strip()}
        gold_rows = [r for r in gold_rows if str(r.get("id", "")).strip() in env_ids]
    else:
        if tec.groups_include_cross_modal(groups) and tec.gold_has_image_ref(gold_rows):
            cm_url = (args.cross_modal_base_url or os.environ.get("THESIS_CROSS_MODAL_URL") or "").strip()
            if not cm_url and not cm_cache:
                print(
                    "错误: 组别含 G5 且金标存在 image_ref 时须设置 "
                    "--cross-modal-base-url 或 --cross-modal-score-cache。",
                    file=sys.stderr,
                )
                return 1

        repo = tec.repo_root()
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
        envelope_recs = []
        n_gold = len(gold_rows)
        total = n_gold * len(groups)
        done = 0
        print(
            json.dumps(
                {"mode": "live_envelopes", "total_calls": total, "profile": profile},
                ensure_ascii=False,
            ),
            flush=True,
        )
        with env_out.open("w", encoding="utf-8") as fp:
            for rec in tec.iter_envelope_records(gold_rows, groups, cfg, base_rag, profile, rag_meta):
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                envelope_recs.append(rec)
                done += 1
                if done % max(1, n_gold) == 0 or done == total:
                    print(
                        json.dumps({"progress": done, "total": total}, ensure_ascii=False),
                        flush=True,
                    )
        print(json.dumps({"wrote_envelopes": str(env_out)}, ensure_ascii=False))

    results = tec.aggregate_prf_for_groups(gold_rows, envelope_recs)
    results["source"] = "envelope_aggregation"
    results["n_gold_rows"] = len(gold_rows)
    results["groups_requested"] = list(groups)

    tgt = (args.primary_target_type or "").strip()
    cmp_g = (args.primary_compare_group or "G4").strip()
    if tgt:
        results["primary_subset_alignment"] = {
            "target_anomaly_type": tgt,
            "compare_group": cmp_g,
            "binary_accuracy": _binary_accuracy_subset(
                gold_rows,
                envelope_recs,
                target_type=tgt,
                group_cmp=cmp_g,
            ),
        }

    out_f = out_dir / "detection_prf.json"
    out_f.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(out_f), "n_gold": len(gold_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
