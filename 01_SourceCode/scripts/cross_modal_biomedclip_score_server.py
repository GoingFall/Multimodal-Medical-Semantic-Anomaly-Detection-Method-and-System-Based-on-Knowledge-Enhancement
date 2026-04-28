#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第二路跨模态评分 HTTP 服务（BiomedCLIP / open_clip），契约与 HttpCrossModalScorer 一致。

POST {base}/score
Body: {"image_ref": "/abs/path/to.jpg", "text": "...", "method_id": "biomed_v1"}
Resp: {"score": 0.0-1.0}，score = (cosine + 1) / 2。

依赖（需单独安装）:
  pip install open_clip_torch torch pillow

默认模型（与论文口径一致，医疗域代理指标，非放射科专用 VLM）:
  hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224

双进程示例（与通用 CLIP 基线并行）::

  # 终端 1 — 通用 CLIP（默认 8765）
  python scripts/cross_modal_score_server.py --host 127.0.0.1 --port 8765

  # 终端 2 — BiomedCLIP（默认 8766，避免端口冲突）
  python scripts/cross_modal_biomedclip_score_server.py --host 127.0.0.1 --port 8766

  # config/anomaly_detection.yaml 片段:
  # cross_modal:
  #   default_method_id: fusion_v1
  #   ensemble_backends:
  #     - { http_base_url: "http://127.0.0.1:8765", method_id: "http_v1", weight: 0.5 }
  #     - { http_base_url: "http://127.0.0.1:8766", method_id: "biomed_v1", weight: 0.5 }
  #   fusion: { mode: linear }
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Optional, Tuple

if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

DEFAULT_BIOMED_MODEL = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class _BiomedCLIPBackend:
    def __init__(self, model_id: str) -> None:
        try:
            import open_clip  # type: ignore[import-untyped]
            import torch
        except ImportError as e:
            raise RuntimeError(
                "需要安装 open_clip_torch 与 torch：pip install open_clip_torch torch pillow"
            ) from e

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_id)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_id)

    def score(self, image_path: str, text: str) -> Tuple[Optional[float], Optional[str]]:
        from PIL import Image

        p = Path(image_path)
        if not p.is_file():
            return None, f"image_not_found:{image_path}"
        try:
            image = Image.open(p).convert("RGB")
        except Exception as e:
            return None, f"image_load_error:{e}"

        t = self._torch
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        text_tokens = self.tokenizer([str(text)]).to(self.device)
        with t.no_grad():
            image_features = self.model.encode_image(image_tensor)
            text_features = self.model.encode_text(text_tokens)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            cos = (image_features * text_features).sum(dim=-1).clamp(-1.0, 1.0)
            s = float(((cos + 1.0) / 2.0).item())
            s = max(0.0, min(1.0, s))
        return s, None


_backend: Optional[_BiomedCLIPBackend] = None


def get_backend(model_id: str) -> _BiomedCLIPBackend:
    global _backend
    if _backend is None:
        _backend = _BiomedCLIPBackend(model_id)
    return _backend


def make_handler(model_id: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/score" and not self.path.endswith("/score"):
                self.send_error(404)
                return
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                self._json(400, {"error": "invalid_json"})
                return
            image_ref = (body.get("image_ref") or "").strip()
            text = body.get("text") or ""
            if not image_ref:
                self._json(400, {"error": "empty_image_ref"})
                return
            try:
                be = get_backend(model_id)
                score, err = be.score(image_ref, str(text))
            except RuntimeError as e:
                self._json(500, {"error": str(e)})
                return
            if score is None:
                self._json(200, {"error": err or "score_failed"})
                return
            self._json(200, {"score": score})

        def _json(self, code: int, d: dict[str, Any]) -> None:
            b = json.dumps(d, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description="BiomedCLIP 跨模态评分 HTTP 服务（open_clip）")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--model", default=DEFAULT_BIOMED_MODEL, help="open_clip 模型 id（含 hf-hub: 前缀）")
    args = p.parse_args()

    print(
        json.dumps(
            {
                "listening": f"http://{args.host}:{args.port}",
                "path": "/score",
                "model": args.model,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    server = HTTPServer((args.host, args.port), make_handler(args.model))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
