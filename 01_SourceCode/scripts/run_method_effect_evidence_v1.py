#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方法有效性证据包 v1：读取 trial_registry.json，生成分层金标并调用
export_group_engineering_metrics + export_detection_prf（仅 registry 声明的 --groups）。

进度：优先 tqdm 阶段条；无 tqdm 时打印 phase/total。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fine_grained_anomaly.thesis_eval.gold_filter import (  # noqa: E402
    filter_gold_rows,
    load_gold_jsonl,
    load_id_allowlist_from_jsonl,
    write_gold_jsonl,
)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[misc,assignment]


def check_evidence_depth_from_prf(prf_path: Path, slice_id: str) -> List[str]:
    """
    读取 detection_prf.json，在含 G1+G4 时检查证据深度与 KG 证据覆盖率是否反常。
    用于全量前发现 RAG/KG 配置未生效（非致命，仅 stderr 告警）。
    """
    warns: List[str] = []
    if not prf_path.is_file():
        warns.append(f"[{slice_id}] 未找到 detection_prf.json: {prf_path}")
        return warns
    data = json.loads(prf_path.read_text(encoding="utf-8"))
    groups = list(data.get("groups") or [])
    pg = data.get("per_group") or {}
    if "G1" not in pg or "G4" not in pg:
        return warns
    ev1 = pg["G1"].get("evidence_observability") or {}
    ev4 = pg["G4"].get("evidence_observability") or {}
    kg1 = ev1.get("kg_evidence_in_any_hit_pct")
    kg4 = ev4.get("kg_evidence_in_any_hit_pct")
    if isinstance(kg1, (int, float)) and isinstance(kg4, (int, float)):
        if kg4 > kg1 + 1e-6:
            warns.append(
                f"[{slice_id}] kg_evidence_in_any_hit_pct：G4={kg4}% > G1={kg1}% "
                "（关 KG 臂不应高于全开；请核查 inject_logical_kg 与 evidence 来源）"
            )
        elif kg1 == 0 and kg4 == 0:
            warns.append(
                f"[{slice_id}] kg_evidence_in_any_hit_pct：G1 与 G4 均为 0%（本趟未观测到 "
                "evidence_chain 中的图谱类来源；KE 且规则关时常见，叙事上请区分「图谱证据」与 RAG 挂件）"
            )
    ne1 = ev1.get("evidence_chain_non_empty_pct")
    ne4 = ev4.get("evidence_chain_non_empty_pct")
    if isinstance(ne1, (int, float)) and isinstance(ne4, (int, float)):
        if ne1 + 1e-6 < ne4:
            warns.append(
                f"[{slice_id}] evidence_chain_non_empty_pct：G1={ne1}% < G4={ne4}% "
                "（两臂 RAG 相同，通常不应更低；请核查导出与金标）"
            )
    m1 = ev1.get("mean_evidence_items_on_logical_predictions")
    m4 = ev4.get("mean_evidence_items_on_logical_predictions")
    n1 = ev1.get("n_samples_with_logical_prediction") or 0
    n4 = ev4.get("n_samples_with_logical_prediction") or 0
    if (
        isinstance(m1, (int, float))
        and isinstance(m4, (int, float))
        and (n1 > 0 or n4 > 0)
    ):
        if m1 + 1e-6 < m4 and max(n1, n4) > 0:
            warns.append(
                f"[{slice_id}] mean_evidence_items_on_logical_predictions：G1={m1} < G4={m4} "
                f"（logical 预测样本数 G1={n1}, G4={n4}；两臂 RAG 相同时不应更浅，请核查导出）"
            )
    return warns


def _workspace_root() -> Path:
    return _REPO.parent


def _default_registry() -> Path:
    return _workspace_root() / "paper_draft" / "method_effect_evidence_v1" / "trial_registry.json"


def _paper_draft_metrics() -> Path:
    return _workspace_root() / "paper_draft" / "thesis_metrics"


def _default_gold() -> Path:
    return _REPO / "data" / "thesis_eval" / "medical_eval_gold.jsonl"


def _default_slices_dir() -> Path:
    return _REPO / "data" / "thesis_eval" / "slices"


# 与 export 主终点对齐（子集金标文件内已是机制相关行）
_PRIMARY_FOR_SLICE: Dict[str, Tuple[str, str, str]] = {
    "semantic_semi": ("semantic_contradiction", "G3", "semantic_contradiction"),
    "logical_semi": ("logical_inconsistency", "G4", "logical_inconsistency"),
    "logical_causal8": ("logical_inconsistency", "G4", "logical_inconsistency"),
    "cross_modal_conflict": ("cross_modal_conflict", "G5", "cross_modal_conflict"),
}


def _resolve_intersect(repo: Path, p: Optional[str]) -> Optional[Path]:
    if not p:
        return None
    path = Path(p)
    if not path.is_absolute():
        path = (repo / path).resolve()
    return path


def _write_slice(
    gold_path: Path,
    out_jsonl: Path,
    prefixes: List[str],
    intersect: Optional[Path],
) -> int:
    rows = load_gold_jsonl(gold_path)
    allow = load_id_allowlist_from_jsonl(intersect) if intersect else None
    filtered = filter_gold_rows(rows, id_prefixes=prefixes, id_allowlist=allow)
    write_gold_jsonl(out_jsonl, filtered)
    return len(filtered)


def _run_exports(
    *,
    slice_jsonl: Path,
    metrics_out: Path,
    export_groups: str,
    rag_profile: str,
    milvus_db: str,
    cm_cache: str,
    experiment_mode: str,
    stub_only: bool,
    primary_types: str,
    primary_compare: str,
    primary_target: str,
    phase_label: str,
    phase_index: int,
    phase_total: int,
    max_gold_samples: Optional[int],
) -> None:
    env = os.environ.copy()
    out_res = str(metrics_out.resolve())
    env["THESIS_METRICS_OUT"] = out_res
    base = [sys.executable]
    shared = [
        "--gold",
        str(slice_jsonl.resolve()),
        "--rag-profile",
        rag_profile,
        "--experiment-mode",
        experiment_mode,
        "--groups",
        export_groups,
        "--primary-subset-any-gold-type",
        primary_types,
        "--primary-compare-group",
        primary_compare,
        "--primary-target-type",
        primary_target,
    ]
    if milvus_db.strip():
        shared += ["--milvus-lite-db", milvus_db.strip()]
    if cm_cache.strip():
        shared += ["--cross-modal-score-cache", cm_cache.strip()]
    if stub_only:
        shared.append("--stub-only")
    if max_gold_samples is not None and max_gold_samples > 0:
        shared += ["--max-gold-samples", str(int(max_gold_samples))]

    eng = base + [str(_SCRIPTS / "export_group_engineering_metrics.py")] + shared + [
        "--metrics-out",
        out_res,
    ]
    prf = base + [str(_SCRIPTS / "export_detection_prf.py")] + shared + [
        "--metrics-out",
        out_res,
    ]

    msg = {
        "method_effect_v1_phase": phase_label,
        "index": phase_index,
        "total": phase_total,
        "argv_engineering": eng[1:],
        "argv_prf": prf[1:],
    }
    print(json.dumps(msg, ensure_ascii=False), flush=True)

    subprocess.run(eng, cwd=str(_REPO), env=env, check=True)
    subprocess.run(prf, cwd=str(_REPO), env=env, check=True)


def _write_run_manifest(
    out_path: Path,
    *,
    gold_path: Path,
    registry_path: Path,
    date_suffix: str,
    dry_run: bool,
    runs: List[Dict[str, Any]],
    max_gold_samples: Optional[int],
    check_evidence_depth: bool = False,
) -> None:
    doc: Dict[str, Any] = {
        "package": "method_effect_evidence_v1",
        "date_suffix": date_suffix,
        "gold": str(gold_path.resolve()),
        "trial_registry": str(registry_path.resolve()),
        "dry_run": dry_run,
        "runs": runs,
        "check_evidence_depth": bool(check_evidence_depth),
    }
    if max_gold_samples is not None:
        doc["max_gold_samples"] = int(max_gold_samples)
        doc["max_gold_samples_note"] = (
            "仅取各切片金标前 N 条跑 export_*；用于快速验证管线与图表，正式论文须去掉该参数全量重跑"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="方法有效性证据包 v1 编排")
    parser.add_argument("--gold", type=Path, default=None)
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="默认 paper_draft/method_effect_evidence_v1/trial_registry.json",
    )
    parser.add_argument(
        "--slices",
        nargs="*",
        default=None,
        help="registry 中的 slice_id 子集；默认全部",
    )
    parser.add_argument("--date-suffix", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stub-only", action="store_true")
    parser.add_argument("--rag-profile", choices=("real_milvus", "mock"), default="real_milvus")
    parser.add_argument(
        "--milvus-lite-db",
        default=os.environ.get("STRATIFIED_MILVUS_DB", ""),
    )
    parser.add_argument(
        "--cross-modal-score-cache",
        default=os.environ.get("STRATIFIED_CM_CACHE", ""),
    )
    parser.add_argument(
        "--experiment-mode",
        choices=("system_robustness", "knowledge_effect"),
        default="knowledge_effect",
    )
    parser.add_argument(
        "--max-gold-samples",
        type=int,
        default=None,
        metavar="N",
        help="各切片在调用 export_* 时仅处理金标 JSONL 的前 N 条（主终点子集过滤后截断）；"
        "建议先用 N=3 做 real_milvus 快速验证，再全量重跑正式数字",
    )
    parser.add_argument(
        "--check-evidence-depth",
        action="store_true",
        help="每切片 export 完成后读取 detection_prf.json，对 G1 vs G4 做证据深度/KG 覆盖率告警（stderr，不失败退出）",
    )
    args = parser.parse_args()
    if args.max_gold_samples is not None and args.max_gold_samples <= 0:
        print("错误: --max-gold-samples 须为正整数或省略", file=sys.stderr)
        return 1

    reg_path = args.registry or _default_registry()
    if not reg_path.is_file():
        print(f"未找到 registry: {reg_path}", file=sys.stderr)
        return 1

    registry = json.loads(reg_path.read_text(encoding="utf-8"))
    slice_entries: List[Dict[str, Any]] = list(registry.get("slices") or [])
    if args.slices:
        want = set(args.slices)
        slice_entries = [s for s in slice_entries if s.get("slice_id") in want]
        missing = want - {s.get("slice_id") for s in slice_entries}
        if missing:
            print(f"registry 中无 slice_id: {missing}", file=sys.stderr)
            return 1

    gold_path = args.gold or _default_gold()
    if not gold_path.exists():
        print(f"未找到金标: {gold_path}", file=sys.stderr)
        return 1

    suf = args.date_suffix or date.today().strftime("%Y%m%d")
    slices_dir = _default_slices_dir()
    slices_dir.mkdir(parents=True, exist_ok=True)

    # 预估阶段数：每切片 1 个「双导出」步骤（内部仍两次 subprocess）
    planned_runs: List[Dict[str, Any]] = []
    for spec in slice_entries:
        sid = str(spec.get("slice_id") or "")
        prefixes = list(spec.get("id_prefixes") or [])
        intersect = _resolve_intersect(_REPO, spec.get("intersect_ids_file"))
        if sid == "logical_causal8" and (intersect is None or not intersect.is_file()):
            print(f"跳过 {sid}: 未找到 intersect 文件", file=sys.stderr)
            continue
        slice_path = slices_dir / f"{sid}.jsonl"
        n = _write_slice(gold_path, slice_path, prefixes, intersect)
        out_dir = _paper_draft_metrics() / f"method_effect_v1_{sid}_{suf}"
        n_run = n
        if args.max_gold_samples is not None:
            n_run = min(n, int(args.max_gold_samples))
        slice_exp = str(spec.get("experiment_mode") or "").strip() or str(args.experiment_mode)
        rec = {
            "slice_id": sid,
            "slice_gold": str(slice_path.resolve()),
            "n_samples": n,
            "n_samples_effective": n_run,
            "metrics_out": str(out_dir.resolve()),
            "export_groups": str(spec.get("export_groups") or ""),
            "experiment_mode": slice_exp,
            "status": "PLANNED",
        }
        if args.max_gold_samples is not None:
            rec["max_gold_samples"] = int(args.max_gold_samples)
        planned_runs.append(rec)

    # tqdm：每个「将实际跑模型」的切片计 1 阶段（n_samples_effective>0）
    nonempty = [r for r in planned_runs if r.get("n_samples_effective", r["n_samples"]) > 0]
    total_phases = len(nonempty) if not args.dry_run else 0

    manifest_runs: List[Dict[str, Any]] = []
    phase_i = 0
    run_list = planned_runs
    pbar = None
    if tqdm is not None and not args.dry_run:
        n_nonempty = sum(1 for r in run_list if r.get("n_samples_effective", r["n_samples"]) > 0)
        if n_nonempty:
            pbar = tqdm(total=n_nonempty, desc="method_effect_v1_slices", unit="slice")

    for run_rec in run_list:
        sid = run_rec["slice_id"]
        slice_path = Path(run_rec["slice_gold"])
        out_dir = Path(run_rec["metrics_out"])
        n = run_rec["n_samples"]
        n_eff = int(run_rec.get("n_samples_effective", n))
        export_groups = run_rec["export_groups"]
        out_dir.mkdir(parents=True, exist_ok=True)

        if n_eff <= 0:
            run_rec["status"] = "SKIPPED_EMPTY"
            manifest_runs.append(run_rec)
            _write_slice_manifest_single(out_dir, run_rec, reg_path)
            continue

        if args.dry_run:
            run_rec["status"] = "DRY_RUN"
            manifest_runs.append(run_rec)
            _write_slice_manifest_single(out_dir, run_rec, reg_path)
            continue

        prim = _PRIMARY_FOR_SLICE.get(sid)
        if not prim:
            run_rec["status"] = "FAILED"
            run_rec["error"] = f"未配置 _PRIMARY_FOR_SLICE[{sid}]"
            manifest_runs.append(run_rec)
            _write_slice_manifest_single(out_dir, run_rec, reg_path)
            if pbar:
                pbar.update(1)
            continue

        primary_types, primary_compare, primary_target = prim
        slice_experiment_mode = str(run_rec.get("experiment_mode") or args.experiment_mode)
        phase_i += 1
        try:
            if pbar:
                pbar.set_postfix_str(sid, refresh=False)
            _run_exports(
                slice_jsonl=slice_path,
                metrics_out=out_dir,
                export_groups=export_groups,
                rag_profile=args.rag_profile,
                milvus_db=args.milvus_lite_db,
                cm_cache=args.cross_modal_score_cache,
                experiment_mode=slice_experiment_mode,
                stub_only=args.stub_only,
                primary_types=primary_types,
                primary_compare=primary_compare,
                primary_target=primary_target,
                phase_label=sid,
                phase_index=phase_i,
                phase_total=total_phases,
                max_gold_samples=args.max_gold_samples,
            )
            run_rec["status"] = "COMPLETED"
            if args.check_evidence_depth:
                prf_file = out_dir / "detection_prf.json"
                for w in check_evidence_depth_from_prf(prf_file, sid):
                    print(f"[QC_WARN] check-evidence-depth: {w}", file=sys.stderr)
        except subprocess.CalledProcessError as e:
            run_rec["status"] = "FAILED"
            run_rec["error"] = str(e)
            manifest_runs.append(run_rec)
            _write_slice_manifest_single(out_dir, run_rec, reg_path)
            batch_path = _paper_draft_metrics() / f"method_effect_v1_batch_{suf}.json"
            _write_run_manifest(
                batch_path,
                gold_path=gold_path,
                registry_path=reg_path,
                date_suffix=suf,
                dry_run=args.dry_run,
                runs=manifest_runs,
                max_gold_samples=args.max_gold_samples,
                check_evidence_depth=args.check_evidence_depth,
            )
            if pbar:
                pbar.close()
            print(json.dumps({"wrote_batch_manifest": str(batch_path)}, ensure_ascii=False))
            return e.returncode

        manifest_runs.append(run_rec)
        _write_slice_manifest_single(out_dir, run_rec, reg_path)
        if pbar:
            pbar.update(1)

    if pbar:
        pbar.close()

    batch_path = _paper_draft_metrics() / f"method_effect_v1_batch_{suf}.json"
    _write_run_manifest(
        batch_path,
        gold_path=gold_path,
        registry_path=reg_path,
        date_suffix=suf,
        dry_run=args.dry_run,
        runs=manifest_runs,
        max_gold_samples=args.max_gold_samples,
        check_evidence_depth=args.check_evidence_depth,
    )
    print(json.dumps({"wrote_batch_manifest": str(batch_path), "runs": manifest_runs}, ensure_ascii=False, indent=2))
    return 0


def _write_slice_manifest_single(
    od: Path,
    run_rec: Dict[str, Any],
    registry_path: Path,
) -> None:
    single = {
        "package": "method_effect_evidence_v1",
        "slice_id": run_rec.get("slice_id"),
        "trial_registry": str(registry_path.resolve()),
        "slice_gold": run_rec.get("slice_gold"),
        "n_samples": run_rec.get("n_samples"),
        "n_samples_effective": run_rec.get("n_samples_effective"),
        "metrics_out": run_rec.get("metrics_out"),
        "export_groups": run_rec.get("export_groups"),
        "experiment_mode": run_rec.get("experiment_mode"),
        "status": run_rec.get("status"),
    }
    if run_rec.get("max_gold_samples") is not None:
        single["max_gold_samples"] = run_rec["max_gold_samples"]
    if run_rec.get("error"):
        single["error"] = run_rec["error"]
    od.mkdir(parents=True, exist_ok=True)
    (od / "run_manifest.json").write_text(json.dumps(single, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
