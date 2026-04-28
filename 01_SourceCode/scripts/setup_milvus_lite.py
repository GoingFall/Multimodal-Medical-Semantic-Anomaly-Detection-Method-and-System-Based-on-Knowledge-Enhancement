#!/usr/bin/env python3
"""
创建 Milvus Lite 本地库与 medical_documents collection（embedding dim=384 + content）。
用法：配置 rag.milvus.lite_db_path 或 export MILVUS_LITE_DB=/root/autodl-tmp/milvus_lite.db 后运行：
  conda activate cma
  cd fine-grained-anomaly-detection
  python scripts/setup_milvus_lite.py
"""
import argparse
import os
import random
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))


def _get_lite_db_path(force_path: str | None) -> str:
    if force_path:
        return force_path
    from fine_grained_anomaly.config.config_loader import load_config

    try:
        cfg = load_config(str(root / "config" / "anomaly_detection.yaml"))
        path = getattr(cfg.rag.milvus, "lite_db_path", None) if cfg.rag.milvus else None
        if path:
            return path
    except Exception:
        pass
    return os.environ.get("MILVUS_LITE_DB", "/root/autodl-tmp/milvus_lite.db")


def main() -> int:
    parser = argparse.ArgumentParser(description="创建 Milvus Lite 库与 medical_documents collection")
    parser.add_argument("--force-path", type=str, default=None, help="覆盖 lite db 路径")
    parser.add_argument("--skip-drop", action="store_true", help="若 collection 已存在则不 drop，直接退出")
    args = parser.parse_args()

    db_path = _get_lite_db_path(args.force_path)
    collection_name = "medical_documents"
    dim = 384

    try:
        from pymilvus import DataType, MilvusClient
    except ImportError as e:
        print("错误: 未安装 pymilvus，请 pip install pymilvus", e)
        return 1

    client = MilvusClient(db_path)  # Lite: 本地路径

    if client.has_collection(collection_name):
        if args.skip_drop:
            print(f"集合 {collection_name} 已存在，跳过（--skip-drop）。Lite 库路径: {db_path}")
            return 0
        client.drop_collection(collection_name)
        print(f"已删除已有集合 {collection_name}，正在重建。")

    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        index_type="AUTOINDEX",
        metric_type="IP",
    )
    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
    )

    num = 3
    data = [
        {
            "embedding": [random.uniform(-0.1, 0.1) for _ in range(dim)],
            "content": f"medical chunk {i}",
        }
        for i in range(num)
    ]
    client.insert(collection_name=collection_name, data=data)
    print(f"集合 {collection_name} 已创建并插入 {num} 条。Lite 库路径: {db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
