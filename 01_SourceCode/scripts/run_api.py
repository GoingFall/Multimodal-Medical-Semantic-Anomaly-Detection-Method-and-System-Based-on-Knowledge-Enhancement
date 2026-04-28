#!/usr/bin/env python3
"""
启动最小 HTTP API（需已安装 pip install -e ".[api]"，conda 环境建议 cma）。

环境变量：
  ANOMALY_CONFIG_PATH   配置文件路径（默认仓库 config/anomaly_detection.yaml）
  ANOMALY_DATA_ROOT     数据盘根目录，如 /root/autodl-tmp
  RAG_PROFILE           mock（默认）| real_milvus
  CORS_ALLOW_ORIGINS    逗号分隔，默认含 http://127.0.0.1:5173 与 http://localhost:5173
  API_PORT              监听端口，默认 8000
  CROSS_MODAL_INTEGRATION_MODE  未设置则不校验；off 时请求勿含 cross_modal_conflict
"""
from __future__ import annotations

import os
import sys


def main() -> None:
    try:
        import uvicorn
    except ImportError as e:
        print("请先安装 API 依赖: pip install -e '.[api]'", file=sys.stderr)
        raise SystemExit(1) from e

    port = int(os.environ.get("API_PORT", "8000"))
    host = os.environ.get("API_HOST", "0.0.0.0")
    uvicorn.run(
        "fine_grained_anomaly.api.server:app",
        host=host,
        port=port,
        reload=os.environ.get("API_RELOAD", "").strip() in ("1", "true", "yes"),
    )


if __name__ == "__main__":
    main()
