# 泛化评估可执行入口（T022, T026-T028）
# 留一类/留多类；指标 open_set_accuracy, unknown_recall, unknown_precision, auc_roc, f1
# 输出 config_snapshot、log_path；不含患者敏感信息（FR-010）
# 测试集为空或类别不全时明确提示或跳过（T027）

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

# 评估输出不含患者敏感信息（FR-010，T030）。
# 禁止写入：patient id, name, raw medical text, 病历原文, 可识别个人的健康数据。
# 仅输出 config_snapshot、log_path、指标与 baseline_comparison。自查：已确认不写入禁止字段。
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def _ensure_list(x: Any) -> list[Any]:
    if x is None:
        return []
    return list(x) if hasattr(x, "__iter__") and not isinstance(x, (str, dict)) else [x]


def _compute_metrics(
    y_true_binary: list[int],
    y_pred_binary: list[int],
    y_score: list[float] | None = None,
) -> dict[str, float]:
    """计算 open_set_accuracy, unknown_recall, unknown_precision, auc_roc, f1。"""
    try:
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
    except ImportError:
        return {
            "open_set_accuracy": 0.0,
            "unknown_recall": 0.0,
            "unknown_precision": 0.0,
            "auc_roc": 0.0,
            "f1": 0.0,
        }
    y_t = _ensure_list(y_true_binary)
    y_p = _ensure_list(y_pred_binary)
    if len(y_t) != len(y_p) or len(y_t) == 0:
        return {
            "open_set_accuracy": 0.0,
            "unknown_recall": 0.0,
            "unknown_precision": 0.0,
            "auc_roc": 0.0,
            "f1": 0.0,
        }
    open_set_accuracy = float(accuracy_score(y_t, y_p))
    unknown_recall = float(recall_score(y_t, y_p, pos_label=0, zero_division=0))
    unknown_precision = float(precision_score(y_t, y_p, pos_label=0, zero_division=0))
    f1 = float(f1_score(y_t, y_p, pos_label=0, zero_division=0))
    # y_true：0=unknown, 1=known；ood_score 越大越偏 unknown，与 pos_label=0 一致
    auc_roc = 0.0
    if y_score and len(y_score) == len(y_t):
        try:
            auc_roc = float(roc_auc_score(y_t, y_score))
        except Exception:
            pass
    return {
        "open_set_accuracy": open_set_accuracy,
        "unknown_recall": unknown_recall,
        "unknown_precision": unknown_precision,
        "auc_roc": auc_roc,
        "f1": f1,
    }


def load_eval_dataset(path: str | Path) -> list[dict[str, Any]]:
    """
    从 JSON 加载评估样本列表。
    根对象可为 `{"samples": [...]}` 或直接为列表。
    每条须含 `anomaly_type`；`confidence` 可选默认 0。
    """
    p = Path(path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, list):
        samples = data
    elif isinstance(data, dict) and isinstance(data.get("samples"), list):
        samples = data["samples"]
    else:
        return []
    out: list[dict[str, Any]] = []
    for s in samples:
        if not isinstance(s, dict) or "anomaly_type" not in s:
            continue
        out.append(s)
    return out


def _true_label_from_sample(sample: dict[str, Any]) -> int | None:
    """1=known, 0=unknown。"""
    if "open_set_label" in sample:
        v = sample["open_set_label"]
        if v in (0, 1):
            return int(v)
        if isinstance(v, bool):
            return 1 if v else 0
    if "is_unknown" in sample:
        return 0 if sample["is_unknown"] else 1
    return None


def _sample_to_upstream(sample: dict[str, Any]) -> dict[str, Any]:
    u: dict[str, Any] = {
        "anomaly_type": str(sample["anomaly_type"]),
        "confidence": float(sample.get("confidence", 0.0)),
        "evidence_chain": sample.get("evidence_chain")
        if isinstance(sample.get("evidence_chain"), list)
        else [],
    }
    if "location" in sample:
        u["location"] = sample["location"]
    if "score" in sample and sample["score"] is not None:
        try:
            u["score"] = float(sample["score"])
        except (TypeError, ValueError):
            pass
    return u


def _label_to_binary(label: str) -> int:
    return 1 if label == "known" else 0


def _build_detect_options(
    detect_mode: str,
    sample: dict[str, Any],
    *,
    skab_raad: bool,
    rag_retrieve: Any,
    llm_detect: Any,
) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "mode": detect_mode,
        "rag_retrieve": rag_retrieve,
        "llm_detect": llm_detect,
    }
    if detect_mode == "raad_llm" and skab_raad:
        t = sample.get("temporal")
        if isinstance(t, dict):
            opts["temporal_input"] = t
        sc = sample.get("semantic_context")
        if isinstance(sc, str):
            opts["semantic_context"] = sc
    return opts


def _baseline_metrics_one_class_svm(
    samples: list[dict[str, Any]],
    y_true: list[int],
) -> dict[str, Any]:
    """在已知类样本上 fit OCSVM，对全体预测并与 y_true 对齐指标。"""
    from open_set_detection.evaluation.baseline import OneClassSVMBaseline

    X_list: list[list[float]] = []
    for s in samples:
        f = s.get("features")
        if not isinstance(f, list) or not f:
            return {"skipped": True, "reason": "no_features"}
        try:
            X_list.append([float(x) for x in f])
        except (TypeError, ValueError):
            return {"skipped": True, "reason": "invalid_features"}

    n_feat = len(X_list[0])
    for row in X_list:
        if len(row) != n_feat:
            return {"skipped": True, "reason": "inconsistent_feature_dim"}

    train_idx = [i for i, y in enumerate(y_true) if y == 1]
    if not train_idx:
        return {"skipped": True, "reason": "no_known_samples_for_fit"}

    import numpy as np

    X = np.asarray(X_list, dtype=float)
    X_train = X[train_idx]
    try:
        model = OneClassSVMBaseline(kernel="rbf", gamma="auto")
        model.fit(X_train)
        raw_pred = model.predict(X)
    except Exception as e:
        return {"skipped": True, "reason": f"baseline_fit_error:{type(e).__name__}"}

    y_pred = [_label_to_binary("known" if p == 1 else "unknown") for p in raw_pred]
    metrics = _compute_metrics(y_true, y_pred)
    return {"skipped": False, "metrics": metrics, "baseline": "one_class_svm"}


def run_evaluation(
    split: str = "labeled",
    dataset_path: str | None = None,
    baseline_name: str = "one_class_svm",
    seed: int = 42,
    log_dir: str | Path = "evaluation_logs",
    held_out_type: str | None = None,
    detect_mode: str = "default",
    skab_raad: bool = False,
    rag_retrieve: Any = None,
    llm_detect: Any = None,
) -> dict[str, Any]:
    """
    加载 JSON 数据集，逐条 open_set_detect，计算指标；可选留一类真值构造。
    split: `labeled` 使用文件中的 open_set_label/is_unknown；`leave-one-class` 将 held_out_type 标为 unknown。
    """
    from open_set_detection.api import open_set_detect

    config_snapshot: dict[str, Any] = {
        "split": split,
        "dataset_path": dataset_path,
        "baseline_name": baseline_name,
        "seed": seed,
        "detect_mode": detect_mode,
        "skab_raad": skab_raad,
    }
    log_path = Path(log_dir) / "eval.jsonl"
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    logger = logging.getLogger(__name__)

    samples: list[dict[str, Any]] = []
    if dataset_path:
        samples = load_eval_dataset(dataset_path)

    if not samples:
        logger.warning("测试集为空或未加载，跳过评估并记录")
        result = {
            "skipped": True,
            "reason": "empty_or_incomplete_test_set",
            "config_snapshot": config_snapshot,
            "log_path": str(log_path),
            "open_set_accuracy": 0.0,
            "unknown_recall": 0.0,
            "unknown_precision": 0.0,
            "auc_roc": 0.0,
            "f1": 0.0,
            "baseline_comparison": {},
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result

    y_true: list[int] = []
    if split == "leave-one-class":
        types = sorted({str(s["anomaly_type"]) for s in samples})
        hot = held_out_type or (types[0] if types else "")
        config_snapshot["held_out_type"] = hot
        if not hot:
            logger.warning("留一类但无 anomaly_type，跳过")
            result = {
                "skipped": True,
                "reason": "leave_one_class_no_type",
                "config_snapshot": config_snapshot,
                "log_path": str(log_path),
                "open_set_accuracy": 0.0,
                "unknown_recall": 0.0,
                "unknown_precision": 0.0,
                "auc_roc": 0.0,
                "f1": 0.0,
                "baseline_comparison": {},
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            return result
        y_true = [0 if str(s["anomaly_type"]) == hot else 1 for s in samples]
    else:
        for s in samples:
            t = _true_label_from_sample(s)
            if t is None:
                logger.warning("样本缺少 open_set_label/is_unknown，跳过评估")
                result = {
                    "skipped": True,
                    "reason": "missing_open_set_label",
                    "config_snapshot": config_snapshot,
                    "log_path": str(log_path),
                    "open_set_accuracy": 0.0,
                    "unknown_recall": 0.0,
                    "unknown_precision": 0.0,
                    "auc_roc": 0.0,
                    "f1": 0.0,
                    "baseline_comparison": {},
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                return result
            y_true.append(t)

    y_pred: list[int] = []
    y_scores: list[float] = []
    per_item: list[dict[str, Any]] = []

    for i, s in enumerate(samples):
        upstream = _sample_to_upstream(s)
        opts = _build_detect_options(
            detect_mode, s, skab_raad=skab_raad, rag_retrieve=rag_retrieve, llm_detect=llm_detect
        )
        out = open_set_detect(upstream, options=opts)
        if out.get("error"):
            pred = 0
            score = 1.0
        else:
            pred = _label_to_binary(str(out.get("label", "unknown")))
            score = float(out.get("ood_score") if out.get("ood_score") is not None else 0.5)
        y_pred.append(pred)
        y_scores.append(score)
        per_item.append({"index": i, "anomaly_type": s.get("anomaly_type"), "pred": pred, "true": y_true[i]})

    metrics = _compute_metrics(y_true, y_pred, y_scores)

    baseline_comparison: dict[str, Any] = {}
    if baseline_name == "one_class_svm":
        baseline_comparison = _baseline_metrics_one_class_svm(samples, y_true)
    else:
        baseline_comparison = {"skipped": True, "reason": "unsupported_baseline"}

    result = {
        **metrics,
        "skipped": False,
        "config_snapshot": config_snapshot,
        "log_path": str(log_path),
        "n_samples": len(samples),
        "per_item_summary": per_item[:50],
        "baseline_comparison": baseline_comparison,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument(
        "--split",
        default="labeled",
        help="labeled（读 open_set_label）| leave-one-class",
    )
    p.add_argument("--dataset", default=None, help="JSON 数据集路径")
    p.add_argument("--held-out-type", default=None, help="留一类时指定 anomaly_type，缺省取字典序首类")
    p.add_argument("--detect-mode", default="default", help="default|zero_shot|few_shot|raad_llm")
    p.add_argument(
        "--skab-raad",
        action="store_true",
        help="raad_llm 模式下将样本中的 temporal/semantic_context 透传",
    )
    p.add_argument("--baseline", default="one_class_svm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-dir", default="evaluation_logs")
    args = p.parse_args()
    out = run_evaluation(
        split=args.split,
        dataset_path=args.dataset,
        baseline_name=args.baseline,
        seed=args.seed,
        log_dir=args.log_dir,
        held_out_type=args.held_out_type,
        detect_mode=args.detect_mode,
        skab_raad=args.skab_raad,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    sys.exit(0)


if __name__ == "__main__":
    main()
