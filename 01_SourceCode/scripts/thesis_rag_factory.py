#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文导出用 RAG 构建：Mock（开发回归）与 Milvus Lite + 句向量（主实验）。

与 verify_real_embeddings 对齐：384 维、paraphrase-multilingual-MiniLM-L12-v2。
"""
from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

# 在导入 sentence_transformers / huggingface 之前设置镜像（与 verify_real_embeddings 一致）
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

THESIS_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_DIM = 384


def make_mock_rag(
    top_k: int = 3,
    min_relevance: float = 0.0,
    min_chunks_for_sufficiency: int = 3,
) -> Any:
    """评测用 Mock：固定返回 top_k 条临床风格片段（仅 --rag-profile mock）。"""
    from fine_grained_anomaly.rag import RAGIntegrationService

    class _Store:
        def search(self, query_vector: List[float], top_k: int = 5):
            # 引入伪随机性，模拟真实检索质量的波动
            import random
            random.seed(42) 
            return [
                {
                    "content": f"证据：相关医疗知识片段（Mock #{i+1}）。",
                    "score": 0.85 - i * 0.05 - random.uniform(0, 0.1), # 模拟分数梯度
                    "metadata": {},
                }
                for i in range(top_k)
            ]

    class _Proc:
        def process_query(self, query: str):
            return [0.1] * VECTOR_DIM

    return RAGIntegrationService(
        _Store(),
        _Proc(),
        top_k=top_k,
        min_relevance=min_relevance,
        min_chunks_for_sufficiency=int(min_chunks_for_sufficiency),
    )


def _load_sentence_transformer():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(THESIS_EMBEDDING_MODEL)


class _SentenceTransformerDocProcessor:
    def __init__(self, encoder: Any) -> None:
        self._enc = encoder

    def process_query(self, query: str):
        return self._enc.encode(query, normalize_embeddings=True).tolist()


def make_real_milvus_rag(cfg: Any, min_chunks_for_sufficiency: Optional[int] = None) -> Tuple[Any, dict]:
    """
    Milvus Lite + SentenceTransformer。cfg 须含 rag.milvus.lite_db_path、rag.milvus.collection、rag.top_k、rag.min_relevance。

    Returns:
        (RAGIntegrationService, meta dict)
    """
    from pymilvus import MilvusClient

    from fine_grained_anomaly.rag import RAGIntegrationService
    from fine_grained_anomaly.rag.milvus_lite_adapter import MilvusLiteStore
    from fine_grained_anomaly.rag.service import DEFAULT_MIN_CHUNKS

    milvus_cfg = cfg.rag.milvus
    lite_db = (getattr(milvus_cfg, "lite_db_path", None) or "").strip()
    if not lite_db:
        raise ValueError("rag.milvus.lite_db_path 为空，无法构建真实 RAG；请先运行 scripts/build_thesis_milvus_index.py")

    collection = (getattr(milvus_cfg, "collection", None) or "medical_documents").strip()
    top_k = int(getattr(cfg.rag, "top_k", 3) or 3)
    _mr = getattr(cfg.rag, "min_relevance", None)
    min_rel = float(0.0 if _mr is None else _mr)
    sch_lim = getattr(cfg.rag, "search_candidate_limit", None)
    sch_lim = int(sch_lim) if sch_lim is not None else None
    mc = int(min_chunks_for_sufficiency) if min_chunks_for_sufficiency is not None else int(DEFAULT_MIN_CHUNKS)

    encoder = _load_sentence_transformer()
    client = MilvusClient(lite_db)
    store = MilvusLiteStore(client, collection, vector_dim=VECTOR_DIM)
    proc = _SentenceTransformerDocProcessor(encoder)
    rag = RAGIntegrationService(
        store,
        proc,
        top_k=top_k,
        min_relevance=min_rel,
        min_chunks_for_sufficiency=mc,
        search_candidate_limit=sch_lim,
    )
    meta = {
        "rag_profile": "real_milvus",
        "embedding_model": THESIS_EMBEDDING_MODEL,
        "milvus_lite_db": lite_db,
        "collection": collection,
        "vector_dim": VECTOR_DIM,
        "top_k": top_k,
        "min_relevance": min_rel,
        "min_chunks_for_sufficiency": mc,
        "search_candidate_limit": sch_lim,
    }
    return rag, meta


def build_rag_for_thesis(
    cfg: Any,
    rag_profile: str,
    *,
    min_chunks_for_sufficiency: Optional[int] = None,
) -> Tuple[Any, dict]:
    """
    rag_profile: mock | real_milvus
    """
    from fine_grained_anomaly.rag.service import DEFAULT_MIN_CHUNKS

    profile = (rag_profile or "real_milvus").strip().lower()
    mc = int(min_chunks_for_sufficiency) if min_chunks_for_sufficiency is not None else int(DEFAULT_MIN_CHUNKS)
    if profile == "mock":
        _mr = getattr(cfg.rag, "min_relevance", None)
        rag = make_mock_rag(
            top_k=int(getattr(cfg.rag, "top_k", 3) or 3),
            min_relevance=float(0.0 if _mr is None else _mr),
            min_chunks_for_sufficiency=mc,
        )
        meta = {"rag_profile": "mock", "min_chunks_for_sufficiency": mc}
        return rag, meta
    if profile == "real_milvus":
        return make_real_milvus_rag(cfg, min_chunks_for_sufficiency=min_chunks_for_sufficiency)
    raise ValueError(f"未知 rag_profile: {rag_profile!r}，可选 mock | real_milvus")
