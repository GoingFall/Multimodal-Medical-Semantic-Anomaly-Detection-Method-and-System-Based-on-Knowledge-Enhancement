#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IU X-Ray 图文配对：基于 indiana_reports 的 Problems 字段区分 normal / abnormal，
用于跨模态「对齐」与「语义增强错配」金标准构造。

对齐：同 uid 的 report 文本 + 首张投影图。
冲突：交替使用「正常报告文本 + 异常影像」与「异常报告文本 + 正常影像」，
使图文在语义上更易与 CLIP 分数区分（P0 数据构造增强，不换模型）。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

UidImageText = Tuple[str, str, str]  # uid, abs_image_path, report_text


def pick_report_text(row: dict[str, str]) -> str:
    imp = (row.get("impression") or "").strip()
    if imp:
        return imp
    return (row.get("findings") or "").strip()


def is_normal_problems(problems: str) -> bool:
    return problems.strip().lower() == "normal"


def is_abnormal_problems(problems: str) -> bool:
    p = problems.strip()
    if not p:
        return False
    return p.lower() != "normal"


def load_uid_to_report_row(reports_csv: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with reports_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = (row.get("uid") or "").strip()
            if not uid:
                continue
            if uid not in out:
                out[uid] = {k: (row.get(k) or "") for k in row}
    return out


def load_first_image_per_uid(proj_csv: Path, images_dir: Path) -> dict[str, str]:
    """uid -> 首张存在文件的绝对路径。"""
    uid_to_path: dict[str, str] = {}
    with proj_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = (row.get("uid") or "").strip()
            fn = (row.get("filename") or "").strip()
            if not uid or not fn or uid in uid_to_path:
                continue
            p = (images_dir / fn).resolve()
            if p.is_file():
                uid_to_path[uid] = str(p)
    return uid_to_path


def build_normal_abnormal_lists(
    archive_dir: Path,
    images_dir: Path,
    min_text_len: int = 20,
) -> tuple[list[UidImageText], list[UidImageText]]:
    """
    返回 (normal_list, abnormal_list)，元素为 (uid, image_path, text)，按 uid 数值排序。
    """
    reports_csv = archive_dir / "indiana_reports.csv"
    proj_csv = archive_dir / "indiana_projections.csv"
    uid_rows = load_uid_to_report_row(reports_csv)
    uid_img = load_first_image_per_uid(proj_csv, images_dir)

    normal: list[UidImageText] = []
    abnormal: list[UidImageText] = []

    for uid in sorted(uid_rows.keys(), key=lambda x: int(x)):
        row = uid_rows[uid]
        problems = row.get("Problems") or ""
        txt = pick_report_text(row).strip()
        if len(txt) < min_text_len:
            continue
        img = uid_img.get(uid)
        if not img:
            continue
        item: UidImageText = (uid, img, txt)
        if is_normal_problems(problems):
            normal.append(item)
        elif is_abnormal_problems(problems):
            abnormal.append(item)

    return normal, abnormal


def filter_by_used_uids(
    items: list[UidImageText],
    used: set[str],
) -> list[UidImageText]:
    return [x for x in items if x[0] not in used]


def build_semantic_conflict_pair(
    normal_list: list[UidImageText],
    abnormal_list: list[UidImageText],
    index: int,
) -> tuple[str, str, str, str, str]:
    """
    返回 (text_uid, image_uid, text, image_path, strategy)。
    strategy: normal_text_abnormal_image | abnormal_text_normal_image
    """
    if index % 2 == 0:
        nu, ni, nt = normal_list[index]
        au, ai, _at = abnormal_list[index]
        return nu, au, nt, ai, "normal_text_abnormal_image"
    au, ai, at = abnormal_list[index]
    nu, ni, _nt = normal_list[index]
    return au, nu, at, ni, "abnormal_text_normal_image"
