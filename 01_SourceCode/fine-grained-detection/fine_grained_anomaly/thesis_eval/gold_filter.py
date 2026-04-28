# -*- coding: utf-8 -*-
"""金标 JSONL 过滤（分层评测），供脚本与测试复用。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set


def load_gold_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def load_id_allowlist_from_jsonl(path: Path) -> Set[str]:
    """每行 JSON 含 id 字段（与 thesis_primary_endpoint.load_id_allowlist_jsonl 语义一致）。"""
    out: Set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        sid = str(obj.get("id", "")).strip()
        if sid:
            out.add(sid)
    return out


def filter_gold_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    id_prefixes: Optional[List[str]] = None,
    id_allowlist: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    - id_prefixes：任一前缀匹配即保留（OR）；为空则不过滤前缀。
    - id_allowlist：非空时仅保留 id 在该集合内的行；为空则不过滤。
    - 二者同时给出时为 AND。
    """
    prefixes = [p for p in (id_prefixes or []) if p]
    allow = id_allowlist

    out: List[Dict[str, Any]] = []
    for r in rows:
        sid = str(r.get("id", "")).strip()
        if not sid:
            continue
        if prefixes and not any(sid.startswith(p) for p in prefixes):
            continue
        if allow is not None and sid not in allow:
            continue
        out.append(r)
    return out


def write_gold_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
