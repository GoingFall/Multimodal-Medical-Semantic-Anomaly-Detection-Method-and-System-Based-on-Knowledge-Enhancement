# SKAB 数据加载与 RAAD-LLM 开放集验证（T028）
# 产出可复现结果与日志

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_skab_style(path: str | Path) -> dict[str, Any]:
    """
    加载 SKAB 风格数据。
    - JSON：根对象含 `samples` 列表；每项可含 anomaly_type、confidence、evidence_chain、temporal。
    - 其它后缀：占位返回空样本（保留 path 元数据）。
    """
    p = Path(path)
    if not p.exists():
        return {"samples": [], "labels": [], "meta": {"path": str(path), "loaded": False}}
    if p.suffix.lower() == ".json":
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"samples": [], "labels": [], "meta": {"path": str(path), "loaded": False, "error": "json_decode"}}
        if not isinstance(data, dict):
            return {"samples": [], "labels": [], "meta": {"path": str(path), "loaded": False}}
        samples = data.get("samples")
        if not isinstance(samples, list):
            samples = []
        labels = data.get("labels")
        if not isinstance(labels, list):
            labels = []
        return {
            "samples": samples,
            "labels": labels,
            "meta": {"path": str(path), "loaded": True, "format": "json"},
        }
    return {"samples": [], "labels": [], "meta": {"path": str(path), "loaded": True, "format": "unknown"}}


def run_skab_raad_validation(
    dataset_path: str | Path,
    log_path: str | Path = "skab_raad_log.jsonl",
    rag_retrieve: Any = None,
    llm_detect: Any = None,
) -> dict[str, Any]:
    """在 SKAB 上运行 RAAD-LLM 开放集验证，产出可复现结果与日志。"""
    from open_set_detection.api import open_set_detect

    data = load_skab_style(dataset_path)
    results: list[dict[str, Any]] = []
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    samples = data.get("samples", [])
    for i, sample in enumerate(samples[:500]):
        if not isinstance(sample, dict):
            continue
        temporal = sample.get("temporal")
        if temporal is not None and not isinstance(temporal, dict):
            temporal = None
        upstream = {
            "anomaly_type": str(sample.get("anomaly_type", "unknown")),
            "location": sample.get("location"),
            "confidence": float(sample.get("confidence", 0.0)),
            "evidence_chain": sample.get("evidence_chain") or [],
        }
        if "score" in sample and sample["score"] is not None:
            try:
                upstream["score"] = float(sample["score"])
            except (TypeError, ValueError):
                pass

        opts: dict[str, Any] = {
            "mode": "raad_llm",
            "rag_retrieve": rag_retrieve,
            "llm_detect": llm_detect,
        }
        if temporal is not None:
            opts["temporal_input"] = temporal
        if isinstance(sample.get("semantic_context"), str):
            opts["semantic_context"] = sample["semantic_context"]

        out = open_set_detect(upstream, options=opts)
        results.append({"index": i, "upstream": upstream, "open_set_result": out})

    snapshot = {
        "dataset_path": str(dataset_path),
        "log_path": str(log_path),
        "n_processed": len(results),
    }
    with open(log_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"config_snapshot": snapshot, "results": results, "log_path": str(log_path)}


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="SKAB RAAD-LLM open-set validation")
    p.add_argument("--dataset", required=True, help="Path to SKAB-style dataset (JSON)")
    p.add_argument("--log-path", default="skab_raad_log.jsonl")
    args = p.parse_args()
    out = run_skab_raad_validation(args.dataset, log_path=args.log_path)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
