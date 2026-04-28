#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨模态一致性 HTTP 评分服务（与 HttpCrossModalScorer 契约一致）。

POST {base}/score
Body: {"image_ref": "/abs/path/to.jpg", "text": "...", "method_id": "http_v1"}
Resp: {"score": 0.0-1.0}  越高表示图文越一致。

实现：CLIP 图文余弦相似度映射到 [0,1]，即 score = (cosine + 1) / 2。
非放射科专用 VLM，作工程可复现的「真实多模态」代理指标。

依赖（与 biomistral 栈一致）: torch, transformers, Pillow

用法:
  export HF_ENDPOINT=https://hf-mirror.com
  python scripts/cross_modal_score_server.py --host 127.0.0.1 --port 8765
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

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


class _CLIPBackend:
    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def score(self, image_path: str, text: str) -> Tuple[Optional[float], Optional[str]]:
        from PIL import Image

        p = Path(image_path)
        if not p.is_file():
            return None, f"image_not_found:{image_path}"
        try:
            image = Image.open(p).convert("RGB")
        except Exception as e:
            return None, f"image_load_error:{e}"

        # CLIP 文本上下文窗口固定较短（常见 77 token），需显式截断避免长报告触发异常。
        inputs = self.processor(
            text=[text],
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        pv = inputs["pixel_values"].to(self.device)
        ids = inputs["input_ids"].to(self.device)
        mask = inputs.get("attention_mask")
        if mask is not None:
            mask = mask.to(self.device)
        with self._torch.no_grad():
            ie = self.model.get_image_features(pixel_values=pv)
            te = self.model.get_text_features(input_ids=ids, attention_mask=mask)
            if hasattr(ie, "pooler_output"):
                ie = ie.pooler_output
            if hasattr(te, "pooler_output"):
                te = te.pooler_output
            ie = ie / ie.norm(dim=-1, keepdim=True)
            te = te / te.norm(dim=-1, keepdim=True)
            cos = (ie * te).sum(dim=-1).clamp(-1.0, 1.0)
            s = float(((cos + 1.0) / 2.0).item())
            s = max(0.0, min(1.0, s))
        return s, None


_backend: Optional[_CLIPBackend] = None


def get_backend(model_id: str) -> _CLIPBackend:
    global _backend
    if _backend is None:
        _backend = _CLIPBackend(model_id)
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
            be = get_backend(model_id)
            score, err = be.score(image_ref, str(text))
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
    p = argparse.ArgumentParser(description="CLIP 跨模态评分 HTTP 服务")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", default=DEFAULT_CLIP_MODEL, help="HuggingFace CLIP 模型 id")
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
