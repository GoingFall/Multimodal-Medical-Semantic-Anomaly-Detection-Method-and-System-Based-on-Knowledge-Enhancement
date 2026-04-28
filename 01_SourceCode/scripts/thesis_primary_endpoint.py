#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论文「知识对齐主终点」子集：供 export_group_engineering_metrics / export_detection_prf 共用。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


def parse_comma_separated_types(s: str) -> Set[str]:
    return {x.strip() for x in (s or "").split(",") if x.strip()}


def load_id_allowlist_jsonl(path: Path) -> Set[str]:
    out: Set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sid = row.get("id")
        if sid is not None and str(sid).strip():
            out.add(str(sid).strip())
    return out


def subset_row_indices(
    gold_rows: List[Dict[str, Any]],
    *,
    any_gold_types: Optional[Set[str]] = None,
    id_allowlist: Optional[Set[str]] = None,
) -> List[int]:
    """按金标文件顺序返回入选行的下标（与导出脚本中 enumerate 顺序一致）。"""
    indices: List[int] = []
    for i, row in enumerate(gold_rows):
        sid = str(row.get("id", "")).strip()
        gset = {str(x) for x in (row.get("gold_types") or [])}
        if id_allowlist is not None and sid not in id_allowlist:
            continue
        if any_gold_types is not None and not (gset & any_gold_types):
            continue
        indices.append(i)
    return indices


def build_subset_rule_dict(
    any_gold_types: Optional[Set[str]],
    ids_file: Optional[Path],
) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    if any_gold_types:
        d["any_gold_type"] = sorted(any_gold_types)
    if ids_file is not None:
        d["gold_path_ids_file"] = str(ids_file.resolve())
    return d


def default_primary_endpoint_id(compare_group: str, target_type: str) -> str:
    """未显式传 --primary-endpoint-id 时的预注册 ID（与主文图表题可对照）。"""
    if compare_group == "G4" and target_type == "logical_inconsistency":
        return "kg_logical_positives_v1"
    if compare_group == "G2" and target_type == "semantic_contradiction":
        return "rag_semantic_ablate_standard_v1"
    if compare_group == "G3" and target_type == "semantic_contradiction":
        return "rag_semantic_ablate_free_text_v1"
    if compare_group == "G5" and target_type == "cross_modal_conflict":
        return "cross_modal_ablate_detector_v1"
    return "custom_primary_v1"


def default_primary_rationale(compare_group: str, target_type: str) -> str:
    if compare_group == "G4" and target_type == "logical_inconsistency":
        return (
            "G4 使用 inject_logical_kg=False；主终点为子集内样本在 "
            "logical_inconsistency 上的二元检出是否与金标一致（与图谱验证机制对齐）。"
        )
    if compare_group == "G2" and target_type == "semantic_contradiction":
        return (
            "G2 关闭标准化检索（SNOMED/ICD 等）仅保留自由文本 RAG；"
            "主终点为 semantic_contradiction 金标子集上 G1 与 G2 的二元检出一致率"
            "（与 RAG 证据来源消融对齐，不与 G4/逻辑图谱关断混用）。"
        )
    if compare_group == "G3" and target_type == "semantic_contradiction":
        return (
            "G3 关闭自由文本 RAG 仅保留标准化检索；"
            "主终点为 semantic_contradiction 金标子集上 G1 与 G3 的二元检出一致率"
            "（与 RAG 证据来源消融对齐，不与 G4/逻辑图谱关断混用）。"
        )
    if compare_group == "G5" and target_type == "cross_modal_conflict":
        return (
            "G5 不启用 cross_modal_conflict 检测器；主终点为该类型子集上 "
            "G1 与 G5 的二元检出一致率（跨模态通路消融）。"
        )
    return (
        f"对照组 {compare_group} 相对 G1 的单一消融；主终点类型 {target_type} "
        "上子集内逐样本二元一致率及配对检验。"
    )
