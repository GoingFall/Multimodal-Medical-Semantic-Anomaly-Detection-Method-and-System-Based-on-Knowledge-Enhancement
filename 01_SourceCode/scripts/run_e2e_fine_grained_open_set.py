#!/usr/bin/env python3
"""端到端：细粒度 DetectionEnvelope → 开放集 open_set_detect_each_anomaly_from_envelope。

对应 open_set_detection/docs/tasks.md「主系统下一步」参考实现。

前置条件：
  - 本仓库已配置 config/anomaly_detection.yaml（含 rag.milvus.lite_db_path），Milvus Lite 可用；
  - **open_set_detection** 可导入：默认尝试与本仓库并列目录下的 ``../open_set_detection/src``，
    或通过环境变量 ``OPEN_SET_DETECTION_ROOT`` 指向该仓库根目录；
  - 建议：``pip install -e ../open_set_detection`` 或将上述 src 加入 PYTHONPATH。

跨模态：本脚本仅支持 **HTTP 评分**（``--with-cross-modal-http`` 或 ``--cross-modal-http-url``）
或 **不包含** cross_modal_conflict；与进程内 CrossModalAlignmentScorer 不同路径，勿混用。

用法：
  conda activate cma
  cd fine-grained-anomaly-detection
  export OPEN_SET_DETECTION_ROOT=/path/to/open_set_detection   # 可选
  python scripts/run_e2e_fine_grained_open_set.py
  python scripts/run_e2e_fine_grained_open_set.py --json-lines --quiet
  python scripts/run_e2e_fine_grained_open_set.py --with-cross-modal-http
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

from fine_grained_anomaly.integration.open_set_paths import (  # noqa: E402
    OpenSetPackageNotFoundError,
    ensure_open_set_importable,
)

SAMPLES = [
    "患者主诉胸痛、气短。查体：心肺听诊正常，双肺未闻及干湿性啰音。",
    "血压正常，心电图正常。诊断：高血压。",
]

_DEMO_TYPES = ["semantic_contradiction", "logical_inconsistency"]


def _parse_detector_types(value: str | None, default: list[str]) -> list[str]:
    if value is None or not str(value).strip():
        return list(default)
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _start_temp_cross_modal_score_server() -> tuple[HTTPServer, str, threading.Thread]:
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
    class StubProcessor:
        def process_query(self, query: str):
            h = hash(query) & 0x7FFFFFFF
            import random

            r = random.Random(h)
            return [r.uniform(-0.1, 0.1) for _ in range(dim)]

    return StubProcessor()


def main(argv: list[str] | None = None) -> int:
    try:
        ensure_open_set_importable(fine_grained_repo_root=root)
    except OpenSetPackageNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    try:
        from open_set_detection.fine_grained_bridge import (
            open_set_detect_each_anomaly_from_envelope,
        )
    except ImportError as e:
        print("无法导入 open_set_detection.fine_grained_bridge: {}".format(e), file=sys.stderr)
        return 2

    p = argparse.ArgumentParser(
        description="E2E：run_anomaly_detection_envelope → open_set_detect_each_anomaly_from_envelope",
    )
    p.add_argument("--json-lines", action="store_true", help="每样本一行合并 JSON")
    p.add_argument("--quiet", action="store_true", help="减少说明文字")
    p.add_argument(
        "--detector-types",
        default=None,
        metavar="TYPES",
        help="逗号分隔检测类型，默认 semantic_contradiction,logical_inconsistency",
    )
    p.add_argument("--cross-modal-http-url", default=None, help="跨模态 HTTP 根 URL")
    p.add_argument("--cross-modal-http-path", default="/score", help="跨模态 HTTP path")
    p.add_argument("--image-ref", default=None, help="跨模态 image_ref（HTTP 下可合成 ID）")
    p.add_argument(
        "--with-cross-modal-http",
        action="store_true",
        help="内置临时 HTTP 评分服务并跑齐三类",
    )
    p.add_argument(
        "--open-set-all-anomalies",
        action="store_true",
        help="开放集处理全部 anomalies 项（默认仅 hit 非 False 的项）",
    )
    args = p.parse_args(argv)

    from fine_grained_anomaly.config import load_config
    from fine_grained_anomaly.pipeline import run_anomaly_detection_envelope
    from fine_grained_anomaly.rag import RAGIntegrationService
    from fine_grained_anomaly.rag.milvus_lite_adapter import MilvusLiteStore

    config_path = root / "config" / "anomaly_detection.yaml"
    if not config_path.exists():
        print(f"未找到配置: {config_path}", file=sys.stderr)
        return 1
    cfg = load_config(str(config_path))

    lite_db = getattr(cfg.rag.milvus, "lite_db_path", None) or ""
    if not (lite_db and lite_db.strip()):
        print("配置中 rag.milvus.lite_db_path 为空。", file=sys.stderr)
        return 1

    try:
        from pymilvus import MilvusClient
    except ImportError:
        print("请安装 pymilvus。", file=sys.stderr)
        return 1

    try:
        client = MilvusClient(lite_db.strip())
    except Exception as e:
        print(f"Milvus Lite 连接失败: {e}", file=sys.stderr)
        return 1

    only_hit = not args.open_set_all_anomalies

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

        # 契约测试同款：避免加载真实 BioMistral（缺 accelerate 时易 degraded）
        new_bio = cfg.models.biomistral.model_copy(update={"path": ""})
        new_models = cfg.models.model_copy(update={"biomistral": new_bio})
        cfg = cfg.model_copy(update={"models": new_models})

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
            print("===== E2E：细粒度 Envelope → 开放集 =====\n")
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
            env_dict = env.to_dict()
            open_set_results = open_set_detect_each_anomaly_from_envelope(
                env_dict,
                options=None,
                only_hit=only_hit,
            )
            merged = {"envelope": env_dict, "open_set": open_set_results}
            if args.json_lines:
                print(json.dumps(merged, ensure_ascii=False), flush=True)
            else:
                print(json.dumps(merged, ensure_ascii=False, indent=2))
                print()

        if not args.json_lines and not args.quiet:
            print("===== 完成 =====")
        return 0
    finally:
        if cross_server is not None:
            cross_server.shutdown()


if __name__ == "__main__":
    sys.exit(main())
