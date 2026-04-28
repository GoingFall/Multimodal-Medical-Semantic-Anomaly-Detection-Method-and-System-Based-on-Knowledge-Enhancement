#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分层金标 → 对每层单独跑 export_group_engineering_metrics + export_detection_prf，
输出到 paper_draft/thesis_metrics/stratified_ke_<slice>_<date>/。

须 conda 环境 cma、GPU/Milvus 与论文主快照一致（见 STRATIFIED_KE_ABLATION.md）。

  # 仅生成分层 JSONL 与 manifest，不跑导出
  python scripts/run_stratified_ke_ablation.py --dry-run

  # 全部分层（默认）
  python scripts/run_stratified_ke_ablation.py --stub-only --rag-profile mock

  # 指定分层与输出根
  python scripts/run_stratified_ke_ablation.py --slices semantic_semi logical_semi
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


def _workspace_root() -> Path:
    return _REPO.parent


def _paper_draft_metrics() -> Path:
    return _workspace_root() / "paper_draft" / "thesis_metrics"


def _default_gold() -> Path:
    return _REPO / "data" / "thesis_eval" / "medical_eval_gold.jsonl"


def _default_slices_dir() -> Path:
    return _REPO / "data" / "thesis_eval" / "slices"


def _slice_specs() -> Dict[str, Tuple[List[str], Optional[Path]]]:
    causal = _REPO / "data" / "thesis_eval" / "causal_logical_subset_8.jsonl"
    return {
        "semantic_semi": (["ss_sem_"], None),
        "logical_semi": (["ss_log_", "neg_"], None),
        "logical_causal8": (["ss_log_"], causal if causal.exists() else None),
        "cross_modal_conflict": (["cm_conflict_", "cm_align_"], None),
    }


def _write_slice_manifest(run_rec: Dict[str, Any]) -> None:
    od = Path(run_rec["metrics_out"])
    od.mkdir(parents=True, exist_ok=True)
    single = {
        "run": f"stratified_ke_{run_rec['slice']}",
        "slice": run_rec["slice"],
        "slice_gold": run_rec["slice_gold"],
        "n_samples": run_rec["n_samples"],
        "metrics_out": run_rec["metrics_out"],
        "status": run_rec["status"],
        "commands_note": "见 STRATIFIED_KE_ABLATION.md；与 full_knowledge_effect 同 Milvus/缓存/ experiment_mode 时需对齐参数。",
    }
    if run_rec.get("error"):
        single["error"] = run_rec["error"]
    (od / "run_manifest.json").write_text(json.dumps(single, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_batch_manifest(suf: str, gold_path: Path, dry_run: bool, runs: List[Dict[str, Any]]) -> Path:
    root_manifest = _paper_draft_metrics() / f"stratified_ke_batch_{suf}.json"
    root_manifest.write_text(
        json.dumps(
            {
                "date_suffix": suf,
                "gold": str(gold_path.resolve()),
                "dry_run": dry_run,
                "runs": runs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return root_manifest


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


def _run_export(
    *,
    slice_jsonl: Path,
    metrics_out: Path,
    rag_profile: str,
    milvus_db: str,
    cm_cache: str,
    experiment_mode: str,
    stub_only: bool,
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
    ]
    if milvus_db.strip():
        shared += ["--milvus-lite-db", milvus_db.strip()]
    if cm_cache.strip():
        shared += ["--cross-modal-score-cache", cm_cache.strip()]
    if stub_only:
        shared.append("--stub-only")

    eng = base + [str(_SCRIPTS / "export_group_engineering_metrics.py")] + shared + [
        "--metrics-out",
        out_res,
    ]
    prf = base + [str(_SCRIPTS / "export_detection_prf.py")] + shared + ["--groups", "G1,G2,G3,G4"]

    print(json.dumps({"run": "export_group_engineering_metrics", "argv": eng[1:]}, ensure_ascii=False))
    subprocess.run(eng, cwd=str(_REPO), env=env, check=True)
    print(json.dumps({"run": "export_detection_prf", "argv": prf[1:]}, ensure_ascii=False))
    subprocess.run(prf, cwd=str(_REPO), env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="分层知识增强：过滤金标并跑工程+PRF 导出")
    parser.add_argument("--gold", type=Path, default=None, help="金标路径")
    parser.add_argument(
        "--slices",
        nargs="*",
        default=list(_slice_specs().keys()),
        help="分层名：semantic_semi logical_semi logical_causal8 cross_modal_conflict",
    )
    parser.add_argument("--date-suffix", default=None, help="目录日期后缀，默认今天 YYYYMMDD")
    parser.add_argument("--dry-run", action="store_true", help="只写 slices 与 manifest，不调用导出")
    parser.add_argument("--stub-only", action="store_true", help="传给导出脚本（BioMistral stub）")
    parser.add_argument(
        "--rag-profile",
        choices=("real_milvus", "mock"),
        default="real_milvus",
    )
    parser.add_argument(
        "--milvus-lite-db",
        default=os.environ.get("STRATIFIED_MILVUS_DB", "/root/autodl-tmp/m7_fke_20260404.db"),
    )
    parser.add_argument(
        "--cross-modal-score-cache",
        default=os.environ.get("STRATIFIED_CM_CACHE", "/root/autodl-tmp/cross_modal_gold_cache.jsonl"),
    )
    parser.add_argument(
        "--experiment-mode",
        choices=("system_robustness", "knowledge_effect"),
        default="knowledge_effect",
    )
    args = parser.parse_args()

    gold_path = args.gold or _default_gold()
    if not gold_path.exists():
        print(f"未找到金标: {gold_path}", file=sys.stderr)
        return 1

    specs = _slice_specs()
    suf = args.date_suffix or date.today().strftime("%Y%m%d")
    slices_dir = _default_slices_dir()
    slices_dir.mkdir(parents=True, exist_ok=True)

    manifest_runs: List[Dict[str, Any]] = []

    for name in args.slices:
        if name not in specs:
            print(f"未知分层: {name}，可选: {list(specs.keys())}", file=sys.stderr)
            return 1
        prefixes, intersect = specs[name]
        if name == "logical_causal8" and intersect is None:
            print(f"跳过 {name}: 未找到 causal_logical_subset_8.jsonl", file=sys.stderr)
            continue

        slice_path = slices_dir / f"{name}.jsonl"
        n = _write_slice(gold_path, slice_path, prefixes, intersect)
        out_dir = _paper_draft_metrics() / f"stratified_ke_{name}_{suf}"
        out_dir.mkdir(parents=True, exist_ok=True)

        run_rec: Dict[str, Any] = {
            "slice": name,
            "slice_gold": str(slice_path.resolve()),
            "n_samples": n,
            "id_prefixes": prefixes,
            "intersect_ids_file": str(intersect.resolve()) if intersect else None,
            "metrics_out": str(out_dir.resolve()),
        }

        if not args.dry_run and n > 0:
            try:
                _run_export(
                    slice_jsonl=slice_path,
                    metrics_out=out_dir,
                    rag_profile=args.rag_profile,
                    milvus_db=args.milvus_lite_db,
                    cm_cache=args.cross_modal_score_cache,
                    experiment_mode=args.experiment_mode,
                    stub_only=args.stub_only,
                )
                run_rec["status"] = "COMPLETED"
            except subprocess.CalledProcessError as e:
                run_rec["status"] = "FAILED"
                run_rec["error"] = str(e)
                manifest_runs.append(run_rec)
                _write_slice_manifest(run_rec)
                batch = _write_batch_manifest(suf, gold_path, args.dry_run, manifest_runs)
                print(json.dumps({"wrote_batch_manifest": str(batch), "runs": manifest_runs}, ensure_ascii=False, indent=2))
                return e.returncode
        else:
            run_rec["status"] = "DRY_RUN" if args.dry_run else "SKIPPED_EMPTY"

        manifest_runs.append(run_rec)
        _write_slice_manifest(run_rec)

    root_manifest = _write_batch_manifest(suf, gold_path, args.dry_run, manifest_runs)

    print(json.dumps({"wrote_batch_manifest": str(root_manifest), "runs": manifest_runs}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
