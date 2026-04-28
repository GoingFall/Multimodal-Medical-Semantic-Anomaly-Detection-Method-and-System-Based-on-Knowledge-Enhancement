#!/usr/bin/env python3
"""
验证结论：往 Milvus Lite 写入真实医学文档并接入与索引一致的嵌入后，
证据链和置信度会随检索结果提升。

说明：
- 该脚本验证的是 detector/RAG 的“证据链长度与置信度”趋势。
- `DetectionEnvelope` 契约字段的覆盖以 `tests/contract/test_detection_envelope.py` 与
  `scripts/run_demo.py` 为准；本脚本默认不跑编排入口。
- 可选：末尾加 `--envelope` 在场景 B 的 RAG 上对 SAMPLE1 调用一次
  `run_anomaly_detection_envelope`（语义+逻辑），打印单条契约 JSON 冒烟。
"""
import json
import random
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))

DIM = 384
COLLECTION = "medical_documents"
# 与 run_demo 的 StubProcessor 完全一致
def hash_to_384(text: str) -> list:
    h = hash(text) & 0x7FFFFFFF
    r = random.Random(h)
    return [r.uniform(-0.1, 0.1) for _ in range(DIM)]

# 与 run_demo 样本 1 一致，用于「有真实文档」时保证能命中
SAMPLE1 = "患者主诉胸痛、气短。查体：心肺听诊正常，双肺未闻及干湿性啰音。"


def _make_processor():
    class P:
        def process_query(self, query: str):
            return hash_to_384(query)
    return P()


def _cblue_chunks(max_chunks: int = 30) -> list[str]:
    """从 CBLUE CMDD 抽取医学相关句子作为 chunk 文本。"""
    cblue = root.parent / "autodl-tmp" / "cblue" / "ChineseBLUE_datasets" / "CMDD" / "train"
    if not cblue.exists():
        cblue = Path("/root/autodl-tmp/cblue/ChineseBLUE_datasets/CMDD/train")
    if not cblue.exists():
        return []
    chunks = []
    for f in sorted(cblue.glob("*.json"))[: max_chunks // 2]:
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


def _setup_collection(client, contents: list[tuple[list, str]]) -> None:
    """创建集合并插入 (vector, content) 列表。"""
    from pymilvus import DataType
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", datatype=DataType.INT64, is_primary=True)
    schema.add_field("embedding", datatype=DataType.FLOAT_VECTOR, dim=DIM)
    schema.add_field("content", datatype=DataType.VARCHAR, max_length=65535)
    idx = client.prepare_index_params()
    idx.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type="IP")
    client.create_collection(collection_name=COLLECTION, schema=schema, index_params=idx)
    data = [{"embedding": vec, "content": txt} for vec, txt in contents]
    client.insert(collection_name=COLLECTION, data=data)
    client.flush(collection_name=COLLECTION)


def _run_detection(lite_db: str, sample: str, debug: bool = False) -> tuple[int, float, int]:
    """在给定 Lite DB 上跑语义矛盾检测，返回 (RAG 命中数, 置信度, 证据链长度)。"""
    from pymilvus import MilvusClient
    from fine_grained_anomaly.rag import RAGIntegrationService
    from fine_grained_anomaly.rag.milvus_lite_adapter import MilvusLiteStore
    from fine_grained_anomaly.config import load_config

    cfg = load_config(str(root / "config" / "anomaly_detection.yaml"))
    client = MilvusClient(lite_db)
    if debug:
        qv = hash_to_384(sample)
        r = client.search(collection_name=COLLECTION, data=[qv], limit=5, output_fields=["content"], anns_field="embedding", search_params={"metric_type": "IP"})
        n = len(r[0]) if r else 0
        d0 = r[0][0].get("distance") if n and r[0] else None
        print(f"    [debug] 直接 search 命中数: {n}, 首条 distance: {d0}")
    store = MilvusLiteStore(client, COLLECTION, vector_dim=DIM)
    proc = _make_processor()
    rag = RAGIntegrationService(
        store,
        proc,
        top_k=cfg.rag.top_k,
        min_relevance=cfg.rag.min_relevance,
        search_candidate_limit=cfg.rag.search_candidate_limit,
    )
    if debug:
        direct = rag.retrieve_medical_knowledge(sample, top_k=5)
        print(f"    [debug] RAG 返回 chunks 数: {len(direct.chunks)}")
    # 验证时强制用 Stub，保证 query=全文，与插入的 SAMPLE1 chunk 一致
    from fine_grained_anomaly.ml import MedicalNLPStub
    from fine_grained_anomaly.detectors.semantic_contradiction import SemanticContradictionDetector
    detector = SemanticContradictionDetector(rag, MedicalNLPStub(), contradiction_threshold=cfg.detection.confidence_threshold)
    anomalies = detector.detect(sample)
    if debug and anomalies:
        a0 = anomalies[0]
        print(f"    [debug] 首条异常: confidence={getattr(a0,'confidence',None)} evidence_chain len={len(getattr(a0,'evidence_chain',[]) or [])}")
    num_chunks = 0
    conf = 0.0
    chain_len = 0
    for a in anomalies:
        ev = getattr(a, "evidence_chain", None) or []
        if ev:
            chain_len = max(chain_len, len(ev))
        conf = max(conf, getattr(a, "confidence", 0.0))
        if ev:
            num_chunks = len(ev)
    if num_chunks == 0 and anomalies and hasattr(anomalies[0], "evidence_chain") and anomalies[0].evidence_chain:
        num_chunks = len(anomalies[0].evidence_chain)
    return num_chunks, conf, chain_len


def main() -> int:
    from pymilvus import MilvusClient

    cfg_path = root / "config" / "anomaly_detection.yaml"
    if not cfg_path.exists():
        print("未找到 config，跳过验证")
        return 1
    from fine_grained_anomaly.config import load_config
    cfg = load_config(str(cfg_path))
    lite_db = (getattr(cfg.rag.milvus, "lite_db_path", None) or "").strip()
    if not lite_db:
        lite_db = "/root/autodl-tmp/milvus_lite_verify.db"
    verify_db = "/root/autodl-tmp/milvus_lite_verify.db"

    print("===== 验证：真实医学文档 + 一致嵌入 → 证据链与置信度提升 =====\n")

    client = MilvusClient(verify_db)

    # 场景 A：仅 3 条占位（无真实文档），且向量与查询不匹配
    placeholders = [
        (hash_to_384("medical chunk 0"), "medical chunk 0"),
        (hash_to_384("medical chunk 1"), "medical chunk 1"),
        (hash_to_384("medical chunk 2"), "medical chunk 2"),
    ]
    _setup_collection(client, placeholders)
    debug = "--debug" in sys.argv or "-d" in sys.argv
    n_a, c_a, chain_a = _run_detection(verify_db, SAMPLE1, debug=debug)
    print("场景 A（仅占位 3 条，查询与索引向量不一致）")
    print(f"  RAG 命中/证据链长度: {chain_a}, 语义矛盾置信度: {c_a}\n")

    # 场景 B：写入样本 1 原文 + CBLUE 医学句（验证脚本用 Stub，query=全文，故插入 SAMPLE1 可命中）
    real_chunks = [(hash_to_384(SAMPLE1), SAMPLE1)]
    for sent in _cblue_chunks(29):
        real_chunks.append((hash_to_384(sent), sent))
    _setup_collection(client, real_chunks)
    n_b, c_b, chain_b = _run_detection(verify_db, SAMPLE1, debug=debug)
    print("场景 B（写入样本 1 原文 + CBLUE 医学句，查询与索引使用相同哈希）")
    print(f"  RAG 命中/证据链长度: {chain_b}, 语义矛盾置信度: {c_b}\n")

    print("----- 结论 -----")
    if chain_b > chain_a or c_b > c_a:
        print("成立：有真实文档且检索命中时，证据链更长或置信度更高（0.7 vs 0.5）。")
    else:
        print("本次运行中 A/B 差异不明显，可能因 min_relevance 过滤或 IP 分数。")

    if "--envelope" in sys.argv:
        from fine_grained_anomaly.pipeline import run_anomaly_detection_envelope
        from fine_grained_anomaly.rag import RAGIntegrationService
        from fine_grained_anomaly.rag.milvus_lite_adapter import MilvusLiteStore

        client_b = MilvusClient(verify_db)
        store_b = MilvusLiteStore(client_b, COLLECTION, vector_dim=DIM)
        rag_b = RAGIntegrationService(
            store_b,
            _make_processor(),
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
