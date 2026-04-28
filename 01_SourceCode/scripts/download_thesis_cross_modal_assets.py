#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载论文跨模态金标准用的公开域图像（胸片类 vs 无关自然图），写入 data/thesis_eval/cross_modal_images/。

- thesis_align.jpg：胸部 X 线缩略图（Wikimedia Commons，需在论文参考文献/致谢中注明来源与许可）。
- thesis_conflict.jpg：与报告文本语义明显无关的示例图（猫照片，同上）。

用法:
  python scripts/download_thesis_cross_modal_assets.py

若下载失败，请检查网络或自行替换同路径下两张 JPG 后运行 build_medical_eval_gold.py。
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


# 稳定缩略图直链（Commons）
URL_ALIGN = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/"
    "8/81/Chest_radiograph_in_influensa_and_H349_virus_infection.jpg/"
    "512px-Chest_radiograph_in_influensa_and_H349_virus_infection.jpg"
)
URL_CONFLICT = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/"
    "4/4d/Cat_November_2010-1a.jpg/512px-Cat_November_2010-1a.jpg"
)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "thesis-cross-modal-assets/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())


def _write_synthetic_fallback(align: Path, conflict: Path) -> None:
    """无网络时的占位图：灰度辐射状渐变 vs 高饱和色块，便于 CLIP 与中文报告拉开分差。"""
    from PIL import Image, ImageDraw

    align.parent.mkdir(parents=True, exist_ok=True)
    w, h = 512, 512
    g = Image.new("RGB", (w, h))
    px = g.load()
    for y in range(h):
        for x in range(w):
            v = int(40 + (x + y) * 0.35) % 200
            px[x, y] = (v, v, min(255, v + 15))
    g.save(align, quality=88)

    c = Image.new("RGB", (w, h), (20, 180, 90))
    d = ImageDraw.Draw(c)
    d.ellipse((80, 80, 420, 420), fill=(240, 200, 40))
    d.rectangle((200, 100, 320, 400), fill=(180, 40, 200))
    c.save(conflict, quality=88)


def main() -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--synthetic-fallback",
        action="store_true",
        help="跳过下载，生成本地合成 JPEG（离线/无网；论文正式稿建议改用 Commons 下载）",
    )
    args = p.parse_args()

    out_dir = _repo_root() / "data" / "thesis_eval" / "cross_modal_images"
    align = out_dir / "thesis_align.jpg"
    conflict = out_dir / "thesis_conflict.jpg"
    meta = out_dir / "IMAGE_SOURCES.md"

    if args.synthetic_fallback:
        print("使用合成占位图（--synthetic-fallback）…", file=sys.stderr)
        _write_synthetic_fallback(align, conflict)
    else:
        try:
            print("下载 thesis_align.jpg …")
            _download(URL_ALIGN, align)
            print("下载 thesis_conflict.jpg …")
            _download(URL_CONFLICT, conflict)
        except Exception as e:
            print(f"下载失败: {e}；改用合成占位图。", file=sys.stderr)
            _write_synthetic_fallback(align, conflict)

    meta.write_text(
        """# 跨模态评测用图像来源

| 文件 | 说明 |
|------|------|
| thesis_align.jpg | 首选：Commons 胸片缩略图；若离线生成则为灰度渐变占位图 |
| thesis_conflict.jpg | 首选：Commons 示例图；若离线生成则为高饱和几何占位图 |

请在论文中按学校要求著录 Commons 文件页与作者/许可信息；若使用 `--synthetic-fallback`，须在方法节注明为受控合成影像对。
""",
        encoding="utf-8",
    )
    print(f"已写入: {align}\n{conflict}\n{meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
