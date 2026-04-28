#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最小 HTTP 跨模态评分桩（与 HttpCrossModalScorer 契约一致）。

用途：在 **无 GPU / 无真实 CLIP·BiomedCLIP** 时跑通 `export_detection_prf.py`、
`export_group_engineering_metrics.py` 等评测脚本的 HTTP 路径，验证配置与融合逻辑。

POST {host}:{port}/score
Body: {"image_ref": "...", "text": "...", "method_id": "..."}
Resp: {"score": 0.0-1.0}

论文正式实验请改用:
  scripts/cross_modal_score_server.py
  scripts/cross_modal_biomedclip_score_server.py
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


def main() -> int:
    p = argparse.ArgumentParser(description="Mock cross-modal HTTP /score (fixed score)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--score",
        type=float,
        default=0.55,
        help="返回的 consistency_score，越高表示图文越一致",
    )
    args = p.parse_args()
    score = max(0.0, min(1.0, float(args.score)))

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/score", "/score/"):
                self.send_error(404)
                return
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln) if ln else b""
            body = json.dumps({"score": score}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = HTTPServer((args.host, args.port), _Handler)
    print(
        json.dumps(
            {"ok": True, "bind": f"{args.host}:{args.port}", "score": score},
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
