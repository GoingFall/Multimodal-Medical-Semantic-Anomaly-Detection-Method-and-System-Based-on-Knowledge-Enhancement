#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端演示：半合成异常生成器 → 识别模块（DetectionEnvelope）。

用于在你的“集成计划/论文 Exp”里展示闭环：
1) 由本仓库生成“带错误的医疗报告文本”（semantic_contradiction / logical_inconsistency）
2) 再把生成文本喂给 run_anomaly_detection_envelope 做识别

说明：
- 该脚本默认使用 Stub BioMistral 与 Mock RAG（不需要 GPU / 不依赖 Milvus）。
- Hybrid 生成方法不实现（按你的要求）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, List

from fine_grained_anomaly.generation import SemiSyntheticAnomalyGenerator
from fine_grained_anomaly.pipeline import run_anomaly_detection_envelope
from fine_grained_anomaly.rag import RAGIntegrationService


def _make_stub_rag() -> RAGIntegrationService:
    """
    构造最小 RAGIntegrationService：
    - vector_store.search 返回固定 chunks（score 够用）
    - document_processor.process_query 返回固定向量维度（384）
    """

    class _Store:
        def search(self, query_vector: List[float], top_k: int = 5):
            return [
                {"content": "证据：相关医疗知识片段（用于生成 evidence_chain）。", "score": 0.9, "metadata": {}}
                for _ in range(top_k)
            ]

    class _Proc:
        def process_query(self, query: str):
            return [0.1] * 384

    return RAGIntegrationService(_Store(), _Proc(), top_k=3, min_relevance=0.5)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "src"))

    from fine_grained_anomaly.config import load_config

    cfg_path = root / "config" / "anomaly_detection.yaml"
    if not cfg_path.exists():
        print(f"未找到配置文件: {cfg_path}", file=sys.stderr)
        return 1

    cfg: Any = load_config(str(cfg_path))
    # 强制走 Stub（避免模型下载/加载）
    cfg = cfg.model_copy(
        update={
            "models": cfg.models.model_copy(
                update={"biomistral": cfg.models.biomistral.model_copy(update={"path": ""})}
            )
        }
    )

    rag_service = _make_stub_rag()
    gen = SemiSyntheticAnomalyGenerator()

    original = "患者主诉：无明显不适，体格检查未见异常。"
    anomaly_types = ["semantic_contradiction", "logical_inconsistency"]

    for anomaly_type in anomaly_types:
        out = gen.generate(original, anomaly_type, method="fat")
        env = run_anomaly_detection_envelope(
            out.synthetic_text,
            config=cfg,
            rag_service=rag_service,
            detector_types=[anomaly_type],
            inject_logical_kg=False,
        )
        print(json.dumps(env.to_dict(), ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

