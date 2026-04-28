#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导出论文可用的工程指标：契约/检测相关 pytest 摘要 + 半合成生成-检测闭环统计。
输出 JSON/CSV 至 paper_draft/thesis_metrics/（相对仓库根或环境变量 THESIS_METRICS_OUT）。

- 默认：若配置中 BioMistral 路径存在且 CUDA 可用，则使用真实模型（含权重加载与推理，耗时显著）。
- 快速/无 GPU：加参数 --stub-only（或环境变量 THESIS_METRICS_STUB=1）。

每条半合成记录含：
  processing_time_ms — 与 DetectionEnvelope 一致（pipeline 内部计时，整型毫秒）
  wall_elapsed_ms — 进程内端到端 wall time（毫秒，三位小数，含加载权重等）

用法（在 conda cma 下，于本仓库根目录）:
  export ANOMALY_DATA_ROOT=/root/autodl-tmp
  python scripts/export_thesis_metrics.py
  python scripts/export_thesis_metrics.py --stub-only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _metrics_out() -> Path:
    env = os.environ.get("THESIS_METRICS_OUT", "").strip()
    if env:
        return Path(env).resolve()
    return _repo_root().parent / "paper_draft" / "thesis_metrics"


def _run_pytest_junit(repo: Path, junit_path: Path) -> Dict[str, Any]:
    """对论文相关测试子集跑 pytest 并解析 junit。"""
    tests = [
        "tests/contract/test_detection_envelope.py",
        "tests/unit/test_semantic_contradiction_detector.py",
        "tests/unit/test_logical_inconsistency_detector.py",
        "tests/unit/test_semi_synthetic_anomaly_generator.py",
    ]
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *tests,
        "-q",
        "--tb=no",
        f"--junitxml={junit_path}",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    passed = failed = errors = skipped = total = 0
    if junit_path.exists():
        try:
            tree = ET.parse(junit_path)
            root = tree.getroot()
            suites = root.findall("testsuite") if root.tag == "testsuites" else [root]
            for ts in suites:
                if ts.tag != "testsuite":
                    continue
                t = int(ts.attrib.get("tests", 0))
                f = int(ts.attrib.get("failures", 0))
                e = int(ts.attrib.get("errors", 0))
                s = int(ts.attrib.get("skipped", 0))
                total += t
                failed += f
                errors += e
                skipped += s
                passed += t - f - e - s
        except ET.ParseError:
            pass
    return {
        "pytest_command": cmd,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-4000:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-2000:] if proc.stderr else "",
        "junit_path": str(junit_path),
        "parsed": {
            "tests_total": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
        },
    }


def _biomistral_ready(cfg: Any) -> Tuple[bool, str]:
    """检查是否具备使用真实 BioMistral 的条件。"""
    path_str = (cfg.models.biomistral.path or "").strip()
    if not path_str:
        return False, "biomistral.path 为空"
    p = Path(path_str)
    if not p.is_dir() or not (p / "config.json").is_file():
        return False, f"模型目录无效或缺少 config.json: {p}"
    try:
        import torch
    except ImportError:
        return False, "未安装 torch"
    if not torch.cuda.is_available():
        return False, "CUDA 不可用"
    return True, "ok"


def _prepare_config(repo: Path, stub_only: bool) -> Tuple[Any, str]:
    sys.path.insert(0, str(repo / "src"))
    from fine_grained_anomaly.config import load_config

    cfg_path = repo / "config" / "anomaly_detection.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(cfg_path)
    cfg: Any = load_config(str(cfg_path))

    if stub_only or os.environ.get("THESIS_METRICS_STUB", "").strip() == "1":
        return (
            cfg.model_copy(
                update={
                    "models": cfg.models.model_copy(
                        update={"biomistral": cfg.models.biomistral.model_copy(update={"path": ""})}
                    )
                }
            ),
            "stub",
        )

    ok, reason = _biomistral_ready(cfg)
    if not ok:
        return (
            cfg.model_copy(
                update={
                    "models": cfg.models.model_copy(
                        update={"biomistral": cfg.models.biomistral.model_copy(update={"path": ""})}
                    )
                }
            ),
            f"stub_fallback:{reason}",
        )
    return cfg, "real_biomistral_cuda"


def _scripts_dir(repo: Path) -> Path:
    return repo / "scripts"


def _semi_synthetic_runs(repo: Path, cfg: Any, profile: str, rag_profile: str) -> List[Dict[str, Any]]:
    from fine_grained_anomaly.generation import SemiSyntheticAnomalyGenerator
    from fine_grained_anomaly.pipeline import run_anomaly_detection_envelope

    sd = _scripts_dir(repo)
    if str(sd) not in sys.path:
        sys.path.insert(0, str(sd))
    from thesis_rag_factory import build_rag_for_thesis

    rag, _ = build_rag_for_thesis(cfg, rag_profile)
    gen = SemiSyntheticAnomalyGenerator()
    original = "患者主诉：无明显不适，体格检查未见异常。"
    methods = ("fat", "bert_attack", "textfooler")
    types = ("semantic_contradiction", "logical_inconsistency")
    rows: List[Dict[str, Any]] = []
    for anomaly_type in types:
        for method in methods:
            try:
                out = gen.generate(original, anomaly_type, method=method)
            except Exception as e:
                rows.append(
                    {
                        "anomaly_type": anomaly_type,
                        "method": method,
                        "error": str(e),
                    }
                )
                continue
            t0 = time.perf_counter()
            env = run_anomaly_detection_envelope(
                out.synthetic_text,
                config=cfg,
                rag_service=rag,
                detector_types=[anomaly_type],
                inject_logical_kg=False,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000, 3)
            d = env.to_dict()
            rows.append(
                {
                    "anomaly_type": anomaly_type,
                    "method": method,
                    "status": d.get("status"),
                    "reason_code": d.get("reason_code"),
                    "processing_time_ms": d.get("processing_time_ms"),
                    "wall_elapsed_ms": wall_ms,
                    "n_anomalies": len(d.get("anomalies") or []),
                    "overall_confidence": d.get("overall_confidence"),
                    "timing_profile": profile,
                }
            )
    return rows


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = int(round(q * (len(sorted_vals) - 1)))
    idx = max(0, min(idx, len(sorted_vals) - 1))
    return sorted_vals[idx]


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 thesis_metrics/metrics.json")
    parser.add_argument(
        "--stub-only",
        action="store_true",
        help="强制 BioMistral 路径为空（快速，无 GPU）",
    )
    parser.add_argument(
        "--rag-profile",
        choices=("real_milvus", "mock"),
        default="real_milvus",
        help="半合成流水线 RAG：Milvus+句向量（默认）或 Mock",
    )
    parser.add_argument(
        "--milvus-lite-db",
        default="",
        help="覆盖 rag.milvus.lite_db_path（用于规避 Lite 文件锁）",
    )
    args = parser.parse_args()

    repo = _repo_root()
    out_dir = _metrics_out()
    out_dir.mkdir(parents=True, exist_ok=True)
    junit = out_dir / "pytest_junit.xml"

    cfg, profile = _prepare_config(repo, stub_only=args.stub_only)
    if (args.milvus_lite_db or "").strip():
        cfg = cfg.model_copy(
            update={
                "rag": cfg.rag.model_copy(
                    update={
                        "milvus": cfg.rag.milvus.model_copy(update={"lite_db_path": args.milvus_lite_db.strip()})
                    }
                )
            }
        )

    payload: Dict[str, Any] = {
        "repo_root": str(repo),
        "output_dir": str(out_dir),
        "semi_synthetic_timing_profile": profile,
        "pytest": _run_pytest_junit(repo, junit),
        "semi_synthetic": _semi_synthetic_runs(repo, cfg, profile, args.rag_profile),
        "rag_profile": args.rag_profile,
    }

    ss = payload["semi_synthetic"]
    status_c = Counter(str(r.get("status", "")) for r in ss if "status" in r)
    reason_c = Counter(str(r.get("reason_code", "")) for r in ss if r.get("reason_code"))
    times = [int(r["processing_time_ms"]) for r in ss if isinstance(r.get("processing_time_ms"), int)]
    times_sorted = sorted(times)
    walls = [float(r["wall_elapsed_ms"]) for r in ss if isinstance(r.get("wall_elapsed_ms"), (int, float))]
    walls_sorted = sorted(walls)

    payload["semi_synthetic_summary"] = {
        "n_runs": len(ss),
        "status_counts": dict(status_c),
        "reason_code_counts": dict(reason_c),
        "processing_time_ms_mean": (sum(times) / len(times)) if times else None,
        "processing_time_ms_p95": int(_percentile([float(x) for x in times_sorted], 0.95)) if times_sorted else None,
        "processing_time_ms_max": max(times) if times else None,
        "wall_elapsed_ms_mean": round(sum(walls) / len(walls), 3) if walls else None,
        "wall_elapsed_ms_p95": round(_percentile(walls_sorted, 0.95), 3) if walls_sorted else None,
        "wall_elapsed_ms_max": round(max(walls), 3) if walls else None,
    }

    json_path = out_dir / "metrics.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "semi_synthetic_runs.csv"
    if ss:
        keys = sorted({k for row in ss for k in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(ss)

    print(json.dumps({"wrote": str(json_path), "csv": str(csv_path), "profile": profile}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
