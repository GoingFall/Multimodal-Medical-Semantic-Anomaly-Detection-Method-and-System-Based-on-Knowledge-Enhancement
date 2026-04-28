"""
RAG 检索结果与证据链数据结构。
可与 Evidence 互转，便于检测器生成证据链。需求：design 6. RAG 集成服务。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List

from fine_grained_anomaly.models.schemas import Evidence


@dataclass
class KnowledgeChunk:
    """单条检索到的医疗知识片段。"""

    content: str
    score: float  # 相似度或相关性 [0, 1]
    source: str = "RAG"  # "RAG", "SNOMED CT", "ICD-10" 等
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_evidence(self) -> Evidence:
        """转为证据链项，relevance 使用 score（需在 [0,1]）。"""
        relevance = max(0.0, min(1.0, float(self.score)))
        return Evidence(
            source=self.source,
            content=self.content,
            relevance=relevance,
            metadata=self.metadata,
        )


@dataclass
class RetrievalResult:
    """检索结果封装，含不足标记供置信度调整。"""

    chunks: List[KnowledgeChunk]
    insufficient_results: bool = False  # 条数不足或含弱相关回填等仍降置信度时为 True
