#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线拟合跨模态融合分数的 Platt / 保序回归校准参数（开发/校准集，勿用测试集）。

输入：JSONL，每行至少包含：
  - \"score\" 或 \"fused_score\"：一致性分数 ∈ [0,1]
  - \"label\"：1=图文冲突（正类），0=对齐

输出 JSON（与 cross_modal.calibration.file_path 及 apply_calibration_scalar 一致）：
  - kind=platt: {\"kind\":\"platt\",\"a\":...,\"b\":...}
  - kind=isotonic: {\"kind\":\"isotonic\",\"x\":[...],\"y\":[...]}（锚点单调）

用法示例::

  python scripts/fit_cross_modal_calibration.py \\
    --input dev_scores.jsonl \\
    --out paper_draft/thesis_metrics/calibration/cross_modal_platt.json \\
    --kind platt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _load_pairs(path: Path) -> List[Tuple[float, int]]:
    rows: List[Tuple[float, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        s = r.get("fused_score", r.get("score"))
        if s is None:
            continue
        lab = int(r.get("label", -1))
        if lab not in (0, 1):
            continue
        rows.append((max(0.0, min(1.0, float(s))), lab))
    return rows


def _fit_platt_gradient(
    pairs: List[Tuple[float, int]], *, lr: float = 0.5, steps: int = 5000
) -> Tuple[float, float]:
    """Logistic regression on scalar score -> P(label=1)."""
    if not pairs:
        return 0.0, 0.0
    a, b = 0.0, 0.0
    n = len(pairs)
    for _ in range(steps):
        ga = gb = 0.0
        for s, y in pairs:
            z = a * s + b
            p = 1.0 / (1.0 + math.exp(-z)) if z < 20 else 1.0
            if z < -20:
                p = 0.0
            err = p - float(y)
            ga += err * s
            gb += err
        ga /= n
        gb /= n
        a -= lr * ga
        b -= lr * gb
    return a, b


def _fit_isotonic_anchors(pairs: List[Tuple[float, int]], n_bins: int = 12) -> Tuple[List[float], List[float]]:
    """按分箱聚合后做非递减修正（保序近似），输出锚点 (x_center, y)。"""
    if not pairs:
        return [], []
    pairs = sorted(pairs, key=lambda t: t[0])
    lo, hi = pairs[0][0], pairs[-1][0]
    if hi <= lo:
        hi = lo + 1e-6
    bins: List[List[Tuple[float, int]]] = [[] for _ in range(n_bins)]
    for s, y in pairs:
        idx = min(n_bins - 1, int((s - lo) / (hi - lo + 1e-9) * n_bins))
        bins[idx].append((s, y))
    xs: List[float] = []
    ys: List[float] = []
    for bucket in bins:
        if not bucket:
            continue
        sx = sum(t[0] for t in bucket) / len(bucket)
        sy = sum(float(t[1]) for t in bucket) / len(bucket)
        xs.append(sx)
        ys.append(sy)
    if len(xs) < 2:
        return [0.0, 1.0], [ys[0], ys[0]]
    sorted_idx = sorted(range(len(xs)), key=lambda i: xs[i])
    xs_o = [xs[i] for i in sorted_idx]
    ys_inc: List[float] = []
    cur = 0.0
    for i in sorted_idx:
        cur = max(cur, ys[i])
        ys_inc.append(cur)
    return xs_o, ys_inc


def main() -> int:
    ap = argparse.ArgumentParser(description="拟合跨模态校准参数（Platt / isotonic）")
    ap.add_argument("--input", required=True, help="带 score/fused_score 与 label 的 JSONL")
    ap.add_argument("--out", required=True, help="输出 JSON 路径")
    ap.add_argument("--kind", choices=("platt", "isotonic"), default="platt")
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.is_file():
        print(f"输入不存在: {inp}", file=sys.stderr)
        return 1

    pairs = _load_pairs(inp)
    if len(pairs) < 3:
        print(f"有效样本不足（需>=3），当前 {len(pairs)}", file=sys.stderr)
        return 1

    out: Dict[str, Any]
    if args.kind == "platt":
        a, b = _fit_platt_gradient(pairs)
        out = {"kind": "platt", "a": a, "b": b, "n_samples": len(pairs)}
    else:
        xs, ys = _fit_isotonic_anchors(pairs)
        out = {"kind": "isotonic", "x": xs, "y": ys, "n_samples": len(pairs)}

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(outp), **out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
