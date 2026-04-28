#!/usr/bin/env python3
"""使用实际配置与数据运行细粒度异常检测（契约输出 DetectionEnvelope）。

需已配置 config/anomaly_detection.yaml，且 RAG 使用 Milvus Lite 时已执行 scripts/setup_milvus_lite.py。

输出为 `run_anomaly_detection_envelope` 返回的 Envelope 字典（JSON），与
`specs/001-baseline-spec/contracts/anomaly-detect.md` 对齐。

用法：
  cd fine-grained-anomaly-detection
  python scripts/run_demo.py
  python scripts/run_demo.py --json-lines   # 每行一条 Envelope JSON（便于管道）
  python scripts/run_demo.py --quiet        # 无横幅，仍为多段缩进 JSON
  python scripts/run_demo.py --detector-types semantic_contradiction,logical_inconsistency
  python scripts/run_demo.py --cross-modal-http-url http://127.0.0.1:8765 --image-ref img-1
  python scripts/run_demo.py --with-cross-modal-http  # 内置临时 HTTP 评分服务，跑齐三类检测
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))

# 示例报告文本（含典型矛盾/不一致）
SAMPLES = [
    "患者主诉胸痛、气短。查体：心肺听诊正常，双肺未闻及干湿性啰音。",  # 语义矛盾：胸痛 vs 心肺听诊正常
    "血压正常，心电图正常。诊断：高血压。",                             # 逻辑不一致：血压正常 vs 诊断高血压
    "患者头痛，伴恶心。神经系统检查未见异常。",                         # 语义矛盾：头痛 vs 神经系统检查未见异常
]

# 演示仅跑语义+逻辑，避免 cross_modal_conflict 因缺 image_ref 或 HTTP 而整批 degraded
_DEMO_TYPES = ["semantic_contradiction", "logical_inconsistency"]


def _parse_detector_types(value: str | None, default: list[str]) -> list[str]:
    if value is None or not str(value).strip():
        return list(default)
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _start_temp_cross_modal_score_server() -> tuple[HTTPServer, str, threading.Thread]:
    """本地最小 /score 服务，返回固定 score=0.2；用于三模块冒烟。"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            if ln:
                _ = self.rfile.read(ln)
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"score": 0.2}).encode("utf-8"))

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server, base_url, th


def _make_doc_processor(dim: int = 384):
    """简易文档处理器：按查询字符串生成确定性 384 维向量，供 Milvus 检索（无真实嵌入模型时使用）。"""
    class StubProcessor:
        def process_query(self, query: str):
            h = hash(query) & 0x7FFFFFFF
            import random

            r = random.Random(h)
            return [r.uniform(-0.1, 0.1) for _ in range(dim)]

    return StubProcessor()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="运行细粒度异常检测，输出 DetectionEnvelope 字典（JSON）")
    p.add_argument(
        "--json-lines",
        action="store_true",
        help="仅输出 NDJSON：每个样本一行 env.to_dict()，无其它说明文字",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="不打印横幅与「样本 i」标题（仍输出 JSON 正文）",
    )
    p.add_argument(
        "--detector-types",
        default=None,
        metavar="TYPES",
        help="逗号分隔检测类型，默认仅 semantic_contradiction,logical_inconsistency",
    )
    p.add_argument(
        "--cross-modal-http-url",
        default=None,
        help="跨模态 HTTP 评分服务根 URL（非空则启用 HttpCrossModalScorer，与进程内对齐二选一）",
    )
    p.add_argument(
        "--cross-modal-http-path",
        default="/score",
        help="跨模态 HTTP path，默认 /score",
    )
    p.add_argument(
        "--image-ref",
        default=None,
        help="跨模态 image_ref（HTTP 模式下可为任意标识字符串；进程内对齐须为本地图像路径）",
    )
    p.add_argument(
        "--with-cross-modal-http",
        action="store_true",
        help="启动内置临时 HTTP 评分服务，并跑 semantic+logical+cross_modal 三类（无需外部服务）",
    )
    args = p.parse_args(argv)

    from fine_grained_anomaly.config import load_config
    from fine_grained_anomaly.pipeline import run_anomaly_detection_envelope
    from fine_grained_anomaly.rag import RAGIntegrationService
    from fine_grained_anomaly.rag.milvus_lite_adapter import MilvusLiteStore

    config_path = root / "config" / "anomaly_detection.yaml"
    if not config_path.exists():
        print(f"未找到配置: {config_path}")
        return 1
    cfg = load_config(str(config_path))

    lite_db = getattr(cfg.rag.milvus, "lite_db_path", None) or ""
    if not (lite_db and lite_db.strip()):
        print("配置中 rag.milvus.lite_db_path 为空，请设置 Milvus Lite 路径后重试。")
        return 1

    try:
        from pymilvus import MilvusClient
    except ImportError:
        print("请安装 pymilvus: pip install pymilvus")
        return 1

    try:
        client = MilvusClient(lite_db.strip())
    except Exception as e:
        print(f"Milvus Lite 连接失败 ({lite_db}): {e}")
        return 1

    cross_server: HTTPServer | None = None
    try:
        if args.with_cross_modal_http:
            cross_server, http_url, _ = _start_temp_cross_modal_score_server()
            cfg = cfg.model_copy(
                update={
                    "cross_modal": cfg.cross_modal.model_copy(
                        update={
                            "http_base_url": http_url,
                            "http_timeout": 2.0,
                            "http_path": "/score",
                        }
                    )
                }
            )
            demo_types = ["semantic_contradiction", "logical_inconsistency", "cross_modal_conflict"]
        else:
            demo_types = _parse_detector_types(args.detector_types, _DEMO_TYPES)
            if args.cross_modal_http_url and str(args.cross_modal_http_url).strip():
                hp = (args.cross_modal_http_path or "/score").strip() or "/score"
                cfg = cfg.model_copy(
                    update={
                        "cross_modal": cfg.cross_modal.model_copy(
                            update={
                                "http_base_url": str(args.cross_modal_http_url).strip(),
                                "http_path": hp,
                            }
                        )
                    }
                )

        collection_name = cfg.rag.milvus.collection
        dim = 384
        store = MilvusLiteStore(client, collection_name, vector_dim=dim)
        proc = _make_doc_processor(dim)
        rag_service = RAGIntegrationService(
            store,
            proc,
            top_k=cfg.rag.top_k,
            min_relevance=cfg.rag.min_relevance,
            search_candidate_limit=cfg.rag.search_candidate_limit,
        )

        image_ref = (args.image_ref or "").strip() or None
        if "cross_modal_conflict" in demo_types:
            http_on = bool((getattr(cfg.cross_modal, "http_base_url", None) or "").strip())
            if http_on and not image_ref:
                image_ref = "demo-synthetic-image-ref"

        if not args.json_lines and not args.quiet:
            print("===== 细粒度异常检测示例（DetectionEnvelope） =====\n")
            print(f"检测类型: {', '.join(demo_types)}\n")

        for i, text in enumerate(SAMPLES, 1):
            if not args.json_lines and not args.quiet:
                print(f"--- 样本 {i} ---")
                print(f"文本: {text}\n")
            env = run_anomaly_detection_envelope(
                text,
                config=cfg,
                rag_service=rag_service,
                detector_types=demo_types,
                allow_download=False,
                inject_logical_kg=False,
                image_ref=image_ref,
            )
            d = env.to_dict()
            if args.json_lines:
                print(json.dumps(d, ensure_ascii=False), flush=True)
            else:
                print(json.dumps(d, ensure_ascii=False, indent=2))
                print()

        if not args.json_lines and not args.quiet:
            print("===== 完成 =====")
        return 0
    finally:
        if cross_server is not None:
            cross_server.shutdown()


if __name__ == "__main__":
    sys.exit(main())
