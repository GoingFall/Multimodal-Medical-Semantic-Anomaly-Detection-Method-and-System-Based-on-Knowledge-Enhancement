#!/usr/bin/env python3
"""
验证：接入正式嵌入模型（sentence-transformers）时，检索到的相关文档越多、越准，
证据链越充实，置信度随 rag_result.chunks 提升。

说明：
- 该脚本验证的是 detector/RAG 证据链与置信度的“趋势”，默认未走 `run_anomaly_detection_envelope`。
- `DetectionEnvelope` 契约以 `tests/contract/test_detection_envelope.py` 与 `scripts/run_demo.py` 为准。
- 可选：加 `--envelope` 在场景 B 的 RAG 上对 SAMPLE1 调用一次编排入口，打印单条契约 JSON 冒烟。

需先设置 HF 镜像（国内直连常不可达）：
  export HF_ENDPOINT=https://hf-mirror.com
  python scripts/verify_real_embeddings.py

依赖：pip install sentence-transformers（可选，见 pyproject [embedding]）；cma 环境需已安装。
"""
# 必须在任何 huggingface / sentence_transformers 导入前设置，否则仍会连 huggingface.co
import os
import sys
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))

DIM = 384
COLLECTION = "medical_documents"
SAMPLE1 = "患者主诉胸痛、气短。查体：心肺听诊正常，双肺未闻及干湿性啰音。"


def _cblue_chunks(max_chunks: int = 50) -> list[str]:
    cblue = Path("/root/autodl-tmp/cblue/ChineseBLUE_datasets/CMDD/train")
    if not cblue.exists():
        return []
    chunks = []
    for f in sorted(cblue.glob("*.json"))[:max_chunks]:
        try:
            with open(f) as fp:
                d = json.load(fp)
            for turn in (d.get("dialogue-content") or []):
                s = (turn.get("sentence") or "").strip()
                if len(s) > 4 and "你好" not in s and "在吗" not in s:
                    chunks.append(s)
                    if len(chunks) >= max_chunks:
                        return chunks
        except Exception:
            continue
    return chunks


def _load_encoder():
    """加载 384 维句向量模型；失败则返回 None。"""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    except Exception as e:
        print(f"加载 sentence-transformers 失败: {e}")
        print("请设置 export HF_ENDPOINT=https://hf-mirror.com 后重试，或先运行 pytest tests/unit/test_semantic_contradiction_detector.py::test_rag_chunks_affect_confidence_and_evidence_chain 验证结论。")
        return None


def main() -> int:
    encoder = _load_encoder()
    if encoder is None:
        return 1

    from pymilvus import DataType, MilvusClient
    from fine_grained_anomaly.config import load_config
    from fine_grained_anomaly.rag import RAGIntegrationService
    from fine_grained_anomaly.rag.milvus_lite_adapter import MilvusLiteStore
    from fine_grained_anomaly.ml import MedicalNLPStub
    from fine_grained_anomaly.detectors.semantic_contradiction import SemanticContradictionDetector

    cfg = load_config(str(root / "config" / "anomaly_detection.yaml"))
    lite_db = (getattr(cfg.rag.milvus, "lite_db_path", None) or "").strip()
    if not lite_db:
        lite_db = "/root/autodl-tmp/milvus_lite_verify.db"

    class DocProcessor:
        def __init__(self, enc):
            self._enc = enc
        def process_query(self, query: str):
            return self._enc.encode(query, normalize_embeddings=True).tolist()

    def setup_collection(client, texts: list[str]) -> None:
        if client.has_collection(COLLECTION):
            client.drop_collection(COLLECTION)
        schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
        schema.add_field("id", datatype=DataType.INT64, is_primary=True)
        schema.add_field("embedding", datatype=DataType.FLOAT_VECTOR, dim=DIM)
        schema.add_field("content", datatype=DataType.VARCHAR, max_length=65535)
        idx = client.prepare_index_params()
        idx.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type="IP")
        client.create_collection(collection_name=COLLECTION, schema=schema, index_params=idx)
        vecs = encoder.encode(texts, normalize_embeddings=True).tolist()
        data = [{"embedding": v, "content": t} for v, t in zip(vecs, texts)]
        client.insert(collection_name=COLLECTION, data=data)
        client.flush(collection_name=COLLECTION)

    def run_detection(db_path: str) -> tuple[int, float]:
        client = MilvusClient(db_path)
        store = MilvusLiteStore(client, COLLECTION, vector_dim=DIM)
        proc = DocProcessor(encoder)
        rag = RAGIntegrationService(
            store,
            proc,
            top_k=cfg.rag.top_k,
            min_relevance=cfg.rag.min_relevance,
            search_candidate_limit=cfg.rag.search_candidate_limit,
        )
        detector = SemanticContradictionDetector(rag, MedicalNLPStub(), contradiction_threshold=cfg.detection.confidence_threshold)
        anomalies = detector.detect(SAMPLE1)
        chain_len = 0
        conf = 0.0
        for a in anomalies:
            ev = getattr(a, "evidence_chain", None) or []
            if ev:
                chain_len = max(chain_len, len(ev))
            conf = max(conf, getattr(a, "confidence", 0.0))
        return chain_len, conf

    print("===== 正式嵌入模型验证：检索越多/越准 → 证据链越充实、置信度提升 =====\n")

    client = MilvusClient(lite_db)

    # 场景 A：仅 3 条与样本语义较远的 CBLUE 句（如儿科/大便），检索时相关度低，可能被 min_relevance 滤掉
    unrelated = ["这个粑粑正常吗？", "从你发的图片看，孩子的大便有点稀。", "大便当中有粘液。"]
    setup_collection(client, unrelated)
    chain_a, conf_a = run_detection(lite_db)
    print("场景 A（3 条与「胸痛/心肺」语义较远的文档）")
    print(f"  证据链长度: {chain_a}, 置信度: {conf_a}\n")

    # 场景 B：样本原文 + 多条 CBLUE 医学句（含症状/体征相关表述），检索命中多、证据链充实
    relevant = [SAMPLE1] + _cblue_chunks(49)
    setup_collection(client, relevant)
    chain_b, conf_b = run_detection(lite_db)
    print("场景 B（样本原文 + 约 50 条 CBLUE 医学句，与查询语义相近）")
    print(f"  证据链长度: {chain_b}, 置信度: {conf_b}\n")

    print("----- 结论 -----")
    if chain_b >= chain_a and conf_b >= conf_a and (chain_b > chain_a or conf_b > conf_a):
        print("成立：正式嵌入下，相关文档越多/越准，证据链越充实，置信度随 rag_result.chunks 提升。")
    else:
        print("本次运行 A/B 差异见上；若 min_relevance 过滤较严可适当调低 config 中 min_relevance 再试。")

    if "--envelope" in sys.argv:
        from fine_grained_anomaly.pipeline import run_anomaly_detection_envelope

        client_b = MilvusClient(lite_db)
        store_b = MilvusLiteStore(client_b, COLLECTION, vector_dim=DIM)
        rag_b = RAGIntegrationService(
            store_b,
            DocProcessor(encoder),
            top_k=cfg.rag.top_k,
            min_relevance=cfg.rag.min_relevance,
            search_candidate_limit=cfg.rag.search_candidate_limit,
        )
        env = run_anomaly_detection_envelope(
            SAMPLE1,
            config=cfg,
            rag_service=rag_b,
            detector_types=["semantic_contradiction", "logical_inconsistency"],
            allow_download=False,
            inject_logical_kg=False,
        )
        print("\n----- Envelope 冒烟（场景 B 同一 RAG） -----")
        print(json.dumps(env.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
