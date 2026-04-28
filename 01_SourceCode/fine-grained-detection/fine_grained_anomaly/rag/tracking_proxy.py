"""
包装 RAGIntegrationService：按检测器「合并后」的检索是否充足更新 insufficient_knowledge。

子查询（多次 SNOMED/ICD/自由文本）各自可能 insufficient_results=True，但合并去重后
条数已够时不应把整包 Envelope 标为 retrieval_insufficient；该口径与
merged_retrieval_insufficient 一致，由检测器在合并完成后调用 notify_merged_retrieval_insufficient。
"""

from __future__ import annotations

from typing import Any, List, Optional

from fine_grained_anomaly.rag.knowledge_chunk import RetrievalResult
from fine_grained_anomaly.rag.service import RAGIntegrationService


class RAGInsufficientTrackingProxy:
    """透传 retrieve_*；由检测器在合并 RAG 结果后调用 notify 更新 insufficient_knowledge。"""

    def __init__(self, inner: RAGIntegrationService) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "insufficient_knowledge", False)

    def notify_merged_retrieval_insufficient(self, insufficient: bool) -> None:
        """语义/逻辑检测器在 _retrieve_with_standardized_priority 合并完成后调用，跨检测器 OR。"""
        cur = bool(getattr(self, "insufficient_knowledge", False))
        object.__setattr__(self, "insufficient_knowledge", cur or bool(insufficient))

    def retrieve_medical_knowledge(
        self,
        query: str,
        top_k: Optional[int] = None,
        knowledge_types: Optional[List[str]] = None,
    ) -> RetrievalResult:
        return self._inner.retrieve_medical_knowledge(query, top_k=top_k, knowledge_types=knowledge_types)

    def retrieve_with_snomed_ct(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.retrieve_with_snomed_ct(*args, **kwargs)

    def retrieve_with_icd10(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.retrieve_with_icd10(*args, **kwargs)

    def retrieve_with_snomed_ct_chunks(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        return self._inner.retrieve_with_snomed_ct_chunks(*args, **kwargs)

    def retrieve_with_icd10_chunks(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        return self._inner.retrieve_with_icd10_chunks(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
