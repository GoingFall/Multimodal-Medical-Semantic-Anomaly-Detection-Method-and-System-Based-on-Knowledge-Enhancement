"""
Milvus Lite 薄封装：实现 VectorStoreProtocol，供 RAG 与 2.2.2 测试使用。
无需独立 Milvus 服务，使用 MilvusClient(本地 db 路径) 嵌入式运行。
"""
from typing import Any, Dict, List


class MilvusLiteStore:
    """基于 MilvusClient（Lite）实现 VectorStoreProtocol.search。"""

    def __init__(
        self,
        client: Any,  # MilvusClient
        collection_name: str,
        vector_dim: int = 384,
        vector_field_name: str = "embedding",
        metric_type: str = "IP",
    ):
        self._client = client
        self._collection_name = collection_name
        self._dim = vector_dim
        self._vector_field = vector_field_name
        self._metric_type = metric_type

    def search(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        vec = (
            query_vector[: self._dim]
            if len(query_vector) >= self._dim
            else query_vector + [0.0] * (self._dim - len(query_vector))
        )
        results = self._client.search(
            collection_name=self._collection_name,
            data=[vec],
            limit=min(top_k, 100),
            output_fields=["content"],
            anns_field=self._vector_field,
            search_params={"metric_type": self._metric_type},
        )
        out: List[Dict[str, Any]] = []
        for hits in results:
            for h in hits:
                score = float(h.get("distance", 0.0))
                content = h.get("content") or ""
                if not isinstance(content, str):
                    content = str(content)
                out.append({"content": content, "score": score, "metadata": {}})
        return out
