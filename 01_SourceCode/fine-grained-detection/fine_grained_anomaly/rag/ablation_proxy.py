"""
评测用 RAG 消融包装：在不修改检测器内部逻辑的前提下，关闭显式 SNOMED/ICD 检索或自由文本 RAG。
用于论文表5/表6 中 G2（关标准化）、G3（关自由文本）对照。
"""

from __future__ import annotations

from typing import Any, List, Optional

from fine_grained_anomaly.rag.knowledge_chunk import RetrievalResult
from fine_grained_anomaly.rag.service import RAGIntegrationService


class AblationRAGProxy:
    """
    包装内层 RAGIntegrationService。

    - enable_standardized: 为 False 时，SNOMED/ICD chunks 检索返回空且标记 insufficient。
    - enable_free_text_rag: 为 False 时，retrieve_medical_knowledge 返回空且标记 insufficient。
    """

    def __init__(
        self,
        inner: RAGIntegrationService,
        *,
        enable_standardized: bool = True,
        enable_free_text_rag: bool = True,
    ) -> None:
        self._inner = inner
        self._enable_standardized = enable_standardized
        self._enable_free_text_rag = enable_free_text_rag

    def retrieve_medical_knowledge(
        self,
        query: str,
        top_k: Optional[int] = None,
        knowledge_types: Optional[List[str]] = None,
    ) -> RetrievalResult:
        if not self._enable_free_text_rag:
            return RetrievalResult(chunks=[], insufficient_results=True)
        return self._inner.retrieve_medical_knowledge(
            query, top_k=top_k, knowledge_types=knowledge_types
        )

    def retrieve_with_snomed_ct(self, concept: str) -> List[str]:
        if not self._enable_standardized:
            return []
        return self._inner.retrieve_with_snomed_ct(concept)

    def retrieve_with_icd10(self, diagnosis: str) -> List[str]:
        if not self._enable_standardized:
            return []
        return self._inner.retrieve_with_icd10(diagnosis)

    def retrieve_with_snomed_ct_chunks(self, concept: str) -> RetrievalResult:
        if not self._enable_standardized:
            return RetrievalResult(chunks=[], insufficient_results=True)
        return self._inner.retrieve_with_snomed_ct_chunks(concept)

    def retrieve_with_icd10_chunks(self, diagnosis: str) -> RetrievalResult:
        if not self._enable_standardized:
            return RetrievalResult(chunks=[], insufficient_results=True)
        return self._inner.retrieve_with_icd10_chunks(diagnosis)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
