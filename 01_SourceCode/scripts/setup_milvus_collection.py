#!/usr/bin/env python3
"""
创建配置中指定的 Milvus collection（medical_documents），含向量字段 embedding dim=384。
用法：在 Milvus 已启动（localhost:19530）时运行：
  conda activate cma
  cd fine-grained-anomaly-detection
  python scripts/setup_milvus_collection.py
"""
import sys
from pathlib import Path

# 项目根
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)


def main():
    from fine_grained_anomaly.config.config_loader import load_config

    cfg = load_config(str(root / "config" / "anomaly_detection.yaml"))
    host = cfg.rag.milvus.host
    port = cfg.rag.milvus.port
    collection_name = cfg.rag.milvus.collection
    dim = 384

    print(f"连接 Milvus {host}:{port} ...")
    connections.connect(host=host, port=port)

    if utility.has_collection(collection_name):
        print(f"集合 {collection_name} 已存在，删除后重建。")
        utility.drop_collection(collection_name)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
    ]
    schema = CollectionSchema(fields=fields, description="medical_documents for RAG")
    coll = Collection(name=collection_name, schema=schema)

    # 索引：内积（与 test 中 metric_type=IP 一致）
    index_params = {"metric_type": "IP", "index_type": "FLAT", "params": {}}
    coll.create_index(field_name="embedding", index_params=index_params)

    # 插入少量占位数据以便 search 有结果（id 为 auto_id 不需传入）
    import random
    num = 3
    coll.insert(
        data=[
            [[random.uniform(-0.1, 0.1) for _ in range(dim)] for _ in range(num)],
            [f"medical chunk {i}" for i in range(num)],
        ]
    )
    coll.flush()
    coll.load()
    print(f"集合 {collection_name} 已创建并加载，向量维度 {dim}，已插入 {num} 条。")
    connections.disconnect(host)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print("错误:", e)
        sys.exit(1)
