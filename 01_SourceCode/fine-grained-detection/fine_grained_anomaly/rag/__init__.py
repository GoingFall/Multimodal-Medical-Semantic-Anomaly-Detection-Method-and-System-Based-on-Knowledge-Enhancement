# RAG 集成与医疗知识检索。复用主项目 VectorStore 与 DocumentProcessor 时由调用方注入。
from fine_grained_anomaly.rag.knowledge_chunk import KnowledgeChunk, RetrievalResult
from fine_grained_anomaly.rag.ablation_proxy import AblationRAGProxy
from fine_grained_anomaly.rag.service import RAGIntegrationService

try:
    from fine_grained_anomaly.rag.milvus_lite_adapter import MilvusLiteStore
except ImportError:
    MilvusLiteStore = None

__all__ = [
    "AblationRAGProxy",
    "KnowledgeChunk",
    "RetrievalResult",
    "RAGIntegrationService",
    "MilvusLiteStore",
]
