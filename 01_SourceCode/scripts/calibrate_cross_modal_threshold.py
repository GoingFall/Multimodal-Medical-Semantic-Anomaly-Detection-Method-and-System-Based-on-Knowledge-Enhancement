#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨模态阈值可部署定标（约束式目标 + 开发/验证分离 + 分层阈值 + 灰区二判）。

目标函数（默认）：
- 在 Precision >= min_precision 约束下最大化 Recall；
- 若并列，优先 F1，再优先更高阈值（减少漏检）。

输出：
- JSON: 阈值扫描全指标、最优阈值、分层阈值、灰区二判结果
- CSV : 每个阈值的混淆矩阵与指标

说明：
- 当前 medical_eval_gold.jsonl 的 16 条跨模态样本仅作开发集（dev）
- 验证集（val）从 IU X-Ray 剩余 uid 构建（含 hard negatives）
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from fine_grained_anomaly.cross_modal.scoring import (  # noqa: E402
    apply_calibration_scalar,
    fuse_scores,
    load_calibration_json,
)

from iu_xray_pairing import (  # noqa: E402
    build_normal_abnormal_lists,
    build_semantic_conflict_pair,
    filter_by_used_uids,
)


@dataclass
class Sample:
    sample_id: str
    text: str
    image_ref: str
    label: int  # 1=conflict, 0=aligned
    split: str  # dev/val
    bucket: str  # short/long
    is_hard_negative: bool


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _fuse_two(
    a: float | None,
    b: float | None,
    mode: str,
    wa: float,
    wb: float,
) -> float | None:
    pairs: List[Tuple[float, float]] = []
    if a is not None and a == a:
        pairs.append((float(a), float(wa)))
    if b is not None and b == b:
        pairs.append((float(b), float(wb)))
    if not pairs:
        return None
    return fuse_scores(mode, pairs)


def _post_score(base_url: str, image_ref: str, text: str, method_id: str = "http_v1") -> float | None:
    payload = {"image_ref": image_ref, "text": text, "method_id": method_id}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/score",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.loads(r.read().decode("utf-8"))
        if isinstance(body, dict) and body.get("score") is not None:
            return float(body["score"])
        return None
    except Exception:
        return None


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _metrics(labels: Sequence[int], preds: Sequence[int]) -> Dict[str, float | int]:
    tp = fp = fn = tn = 0
    for y, p in zip(labels, preds):
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 1 and p == 0:
            fn += 1
        else:
            tn += 1
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0
    tpr = recall
    tnr = _safe_div(tn, tn + fp)
    bal_acc = (tpr + tnr) / 2.0
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / mcc_den) if mcc_den else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "mcc": round(mcc, 4),
    }


def _parse_uid_from_image(image_ref: str) -> str:
    name = Path(image_ref).name
    m = re.match(r"^(\d+)_IM-", name)
    return m.group(1) if m else ""


def _collect_used_uids_from_gold(gold_path: Path) -> set[str]:
    """收集 cm_* 样本涉及的 uid（影像文件名 + 语义错配 notes 中的 text_uid/image_uid）。"""
    used: set[str] = set()
    for line in gold_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = str(r.get("id", ""))
        if not sid.startswith("cm_"):
            continue
        img = str(r.get("image_ref") or "")
        u = _parse_uid_from_image(img)
        if u:
            used.add(u)
        notes = str(r.get("notes") or "")
        for key in ("text_uid=", "image_uid="):
            if key not in notes:
                continue
            try:
                part = notes.split(key, 1)[1]
                tok = part.split()[0].strip().rstrip("，,;")
                if tok.isdigit():
                    used.add(tok)
            except Exception:
                pass
    return used


def _load_dev_from_gold(gold_path: Path) -> List[Sample]:
    rows = [json.loads(x) for x in gold_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    cm_rows = [r for r in rows if str(r.get("id", "")).startswith("cm_")]
    lengths = [len(str(r.get("text") or "")) for r in cm_rows]
    cutoff = int(statistics.median(lengths)) if lengths else 120
    out: List[Sample] = []
    for r in cm_rows:
        sid = str(r.get("id"))
        txt = str(r.get("text") or "")
        img = str(r.get("image_ref") or "")
        label = 1 if "cross_modal_conflict" in set(r.get("gold_types") or []) else 0
        bucket = "long" if len(txt) >= cutoff else "short"
        out.append(
            Sample(
                sample_id=sid,
                text=txt,
                image_ref=img,
                label=label,
                split="dev",
                bucket=bucket,
                is_hard_negative=(label == 0 and len(txt) >= cutoff),
            )
        )
    return out


def _build_val_samples_semantic(
    archive_dir: Path,
    images_dir: Path,
    used_uids: set[str],
    n_each: int = 24,
) -> List[Sample]:
    normal_list, abnormal_list = build_normal_abnormal_lists(archive_dir, images_dir)
    n_norm = filter_by_used_uids(normal_list, used_uids)
    n_ab = filter_by_used_uids(abnormal_list, used_uids)
    if len(n_norm) < n_each or len(n_ab) < n_each:
        raise ValueError(
            f"验证集需要 normal/abnormal 各至少 {n_each} 条（排除 dev 后），"
            f"实际 normal={len(n_norm)} abnormal={len(n_ab)}"
        )

    half = n_each // 2
    rest = n_each - half
    align_blocks = n_norm[:half] + n_ab[:rest]
    lengths = [len(x[2]) for x in align_blocks]
    cutoff = int(statistics.median(lengths)) if lengths else 120

    out: List[Sample] = []
    for uid, img, txt in align_blocks:
        out.append(
            Sample(
                sample_id=f"val_align_{uid}",
                text=txt,
                image_ref=img,
                label=0,
                split="val",
                bucket="long" if len(txt) >= cutoff else "short",
                is_hard_negative=(len(txt) >= cutoff),
            )
        )
    for i in range(n_each):
        txt_uid, img_uid, text, img, _strategy = build_semantic_conflict_pair(
            n_norm, n_ab, i
        )
        out.append(
            Sample(
                sample_id=f"val_conflict_{txt_uid}_to_{img_uid}",
                text=text,
                image_ref=img,
                label=1,
                split="val",
                bucket="long" if len(text) >= cutoff else "short",
                is_hard_negative=False,
            )
        )
    return out


def _normalize_text(text: str) -> str:
    x = text.replace("XXXX", " ").replace("x-XXXX", " ")
    x = re.sub(r"\s+", " ", x).strip()
    return x


def _predict_with_threshold(score: float | None, threshold: float) -> int:
    if score is None:
        return 0
    return 1 if score < threshold else 0


def _choose_threshold(rows: List[Dict[str, float | int]], min_precision: float) -> float:
    cands = [r for r in rows if float(r["precision"]) >= min_precision]
    base = cands if cands else rows
    base = sorted(
        base,
        key=lambda r: (float(r["recall"]), float(r["f1"]), float(r["threshold"])),
        reverse=True,
    )
    return float(base[0]["threshold"])


def main() -> int:
    p = argparse.ArgumentParser(description="跨模态阈值可部署定标")
    p.add_argument("--base-url", default="http://127.0.0.1:8765")
    p.add_argument("--method-id", default="http_v1")
    p.add_argument("--secondary-base-url", default="", help="第二路 HTTP（可选，与 base-url 融合）")
    p.add_argument("--secondary-method-id", default="biomed_v1")
    p.add_argument("--fusion-mode", choices=("linear", "min", "max"), default="linear")
    p.add_argument("--primary-weight", type=float, default=0.5)
    p.add_argument("--secondary-weight", type=float, default=0.5)
    p.add_argument(
        "--calibration-json",
        default="",
        help="校准 JSON（fit_cross_modal_calibration.py 输出），用于在融合分数上再扫描阈值",
    )
    p.add_argument("--min-th", type=float, default=0.50)
    p.add_argument("--max-th", type=float, default=0.90)
    p.add_argument("--step", type=float, default=0.02)
    p.add_argument("--min-precision", type=float, default=0.80)
    p.add_argument("--gray-delta", type=float, default=0.03, help="灰区半径")
    p.add_argument("--val-each", type=int, default=24, help="验证集中每类样本条数")
    p.add_argument(
        "--val-precision-target",
        type=float,
        default=0.0,
        help="可选：若 >0 且验证集阈值扫描无法达到该 precision，则进程以退出码 3 结束（用于 CI/门禁）",
    )
    args = p.parse_args()

    repo = _repo_root()
    gold_path = repo / "data" / "thesis_eval" / "medical_eval_gold.jsonl"
    iu_archive = Path("/root/autodl-tmp/cross_modal_alignment_data/iu_xray_openi/archive")
    iu_images = iu_archive / "images" / "images_normalized"

    dev = _load_dev_from_gold(gold_path)
    used_uids = _collect_used_uids_from_gold(gold_path)

    val = _build_val_samples_semantic(
        iu_archive, iu_images, used_uids=used_uids, n_each=args.val_each
    )
    all_samples = dev + val

    sec_url = (args.secondary_base_url or "").strip()
    cal_path = (args.calibration_json or "").strip()
    cal_data = load_calibration_json(cal_path) if cal_path else None

    # 一次打分缓存
    score_cache: Dict[Tuple[str, str], float | None] = {}
    score_cache_b: Dict[Tuple[str, str], float | None] = {}
    fused_cache: Dict[Tuple[str, str], float | None] = {}
    fused_cal_cache: Dict[Tuple[str, str], float | None] = {}
    norm_score_cache: Dict[Tuple[str, str], float | None] = {}
    for s in all_samples:
        key = (s.image_ref, s.text)
        if key not in score_cache:
            score_cache[key] = _post_score(args.base_url, s.image_ref, s.text, args.method_id)
        if sec_url and key not in score_cache_b:
            score_cache_b[key] = _post_score(sec_url, s.image_ref, s.text, args.secondary_method_id)
        if key not in fused_cache:
            if sec_url:
                fused_cache[key] = _fuse_two(
                    score_cache[key],
                    score_cache_b.get(key),
                    args.fusion_mode,
                    args.primary_weight,
                    args.secondary_weight,
                )
            else:
                fused_cache[key] = score_cache[key]
        if key not in fused_cal_cache:
            fs = fused_cache[key]
            if fs is not None and cal_data and str(cal_data.get("kind")) in ("platt", "linear", "isotonic"):
                fused_cal_cache[key] = apply_calibration_scalar(fs, cal_data)
            else:
                fused_cal_cache[key] = fs
        ntext = _normalize_text(s.text)
        nkey = (s.image_ref, ntext)
        if nkey not in norm_score_cache:
            norm_score_cache[nkey] = _post_score(args.base_url, s.image_ref, ntext, args.method_id)

    thresholds: List[float] = []
    t = args.min_th
    while t <= args.max_th + 1e-9:
        thresholds.append(round(t, 2))
        t += args.step

    def eval_split(
        samples: List[Sample],
        threshold: float,
        use_gray_rule: bool = False,
        score_map: Dict[Tuple[str, str], float | None] | None = None,
    ) -> Dict[str, float | int]:
        sm = score_map if score_map is not None else score_cache
        ys: List[int] = []
        ps: List[int] = []
        for s in samples:
            y = s.label
            raw = sm[(s.image_ref, s.text)]
            pred = _predict_with_threshold(raw, threshold)
            if use_gray_rule and raw is not None and (threshold - args.gray_delta) <= raw <= (threshold + args.gray_delta):
                nr = norm_score_cache[(s.image_ref, _normalize_text(s.text))]
                # 灰区仅当 raw 与 norm 都支持冲突时判冲突，优先压 FP
                pred = 1 if (nr is not None and raw < threshold and nr < threshold) else 0
            ys.append(y)
            ps.append(pred)
        return _metrics(ys, ps)

    # 1) 全局单阈值扫描（dev）
    dev_scan: List[Dict[str, float | int]] = []
    for th in thresholds:
        m = eval_split(dev, th, use_gray_rule=False)
        m["threshold"] = th
        dev_scan.append(m)
    best_global = _choose_threshold(dev_scan, args.min_precision)

    # 2) 分层阈值（按文本长度桶）
    buckets = ("short", "long")
    best_by_bucket: Dict[str, float] = {}
    for b in buckets:
        sb = [x for x in dev if x.bucket == b]
        scan_b: List[Dict[str, float | int]] = []
        for th in thresholds:
            m = eval_split(sb, th, use_gray_rule=False)
            m["threshold"] = th
            scan_b.append(m)
        best_by_bucket[b] = _choose_threshold(scan_b, args.min_precision)

    def eval_stratified(samples: List[Sample], use_gray_rule: bool) -> Dict[str, float | int]:
        ys: List[int] = []
        ps: List[int] = []
        for s in samples:
            th = best_by_bucket[s.bucket]
            raw = score_cache[(s.image_ref, s.text)]
            pred = _predict_with_threshold(raw, th)
            if use_gray_rule and raw is not None and (th - args.gray_delta) <= raw <= (th + args.gray_delta):
                nr = norm_score_cache[(s.image_ref, _normalize_text(s.text))]
                pred = 1 if (nr is not None and raw < th and nr < th) else 0
            ys.append(s.label)
            ps.append(pred)
        return _metrics(ys, ps)

    dev_global = eval_split(dev, best_global, use_gray_rule=False)
    val_global = eval_split(val, best_global, use_gray_rule=False)
    dev_strat = eval_stratified(dev, use_gray_rule=False)
    val_strat = eval_stratified(val, use_gray_rule=False)
    dev_strat_gray = eval_stratified(dev, use_gray_rule=True)
    val_strat_gray = eval_stratified(val, use_gray_rule=True)

    # 验证集上「仅阈值」全扫描（与 dev 同一 score_map），用于诊断可分性上限
    val_scan_primary: List[Dict[str, float | int]] = []
    for th in thresholds:
        m = eval_split(val, th, use_gray_rule=False, score_map=score_cache)
        m["threshold"] = th
        val_scan_primary.append(m)
    best_val_prec = max(float(r["precision"]) for r in val_scan_primary)
    ties = [float(r["threshold"]) for r in val_scan_primary if float(r["precision"]) == best_val_prec]
    best_val_row = max(val_scan_primary, key=lambda r: (float(r["precision"]), float(r["recall"]), -float(r["threshold"])))

    val_scan_fused: List[Dict[str, float | int]] = []
    best_val_fused_prec_opt: float | None = None
    ties_fused: List[float] = []
    best_val_fused_row: Dict[str, float | int] | None = None

    ensemble_extra: Dict[str, Any] = {}
    if sec_url:
        dev_scan_fused: List[Dict[str, float | int]] = []
        for th in thresholds:
            m = eval_split(dev, th, use_gray_rule=False, score_map=fused_cache)
            m["threshold"] = th
            dev_scan_fused.append(m)
        best_fused = _choose_threshold(dev_scan_fused, args.min_precision)
        val_fused = eval_split(val, best_fused, use_gray_rule=False, score_map=fused_cache)
        for th in thresholds:
            m = eval_split(val, th, use_gray_rule=False, score_map=fused_cache)
            m["threshold"] = th
            val_scan_fused.append(m)
        best_val_fused_prec_opt = max(float(r["precision"]) for r in val_scan_fused)
        ties_fused = [float(r["threshold"]) for r in val_scan_fused if float(r["precision"]) == best_val_fused_prec_opt]
        best_val_fused_row = max(
            val_scan_fused,
            key=lambda r: (float(r["precision"]), float(r["recall"]), -float(r["threshold"])),
        )
        ensemble_extra["fusion"] = {
            "mode": args.fusion_mode,
            "primary_weight": args.primary_weight,
            "secondary_weight": args.secondary_weight,
            "secondary_base_url": sec_url,
            "secondary_method_id": args.secondary_method_id,
            "dev_scan_fused": dev_scan_fused,
            "best_global_threshold_fused_on_dev": best_fused,
            "val_at_best_fused_threshold": val_fused,
        }
    if cal_data:
        dev_scan_cal: List[Dict[str, float | int]] = []
        for th in thresholds:
            m = eval_split(dev, th, use_gray_rule=False, score_map=fused_cal_cache)
            m["threshold"] = th
            dev_scan_cal.append(m)
        best_cal = _choose_threshold(dev_scan_cal, args.min_precision)
        val_cal = eval_split(val, best_cal, use_gray_rule=False, score_map=fused_cal_cache)
        ensemble_extra["calibration"] = {
            "file": cal_path,
            "kind": cal_data.get("kind"),
            "dev_scan_calibrated": dev_scan_cal,
            "best_global_threshold_calibrated_on_dev": best_cal,
            "val_at_best_calibrated_threshold": val_cal,
        }

    # hard negatives 诊断（验证集）
    hard_negs = [s for s in val if s.is_hard_negative and s.label == 0]
    ys_h = [0 for _ in hard_negs]
    ps_h = []
    for s in hard_negs:
        th = best_by_bucket[s.bucket]
        raw = score_cache[(s.image_ref, s.text)]
        pred = _predict_with_threshold(raw, th)
        if raw is not None and (th - args.gray_delta) <= raw <= (th + args.gray_delta):
            nr = norm_score_cache[(s.image_ref, _normalize_text(s.text))]
            pred = 1 if (nr is not None and raw < th and nr < th) else 0
        ps_h.append(pred)
    hard_fp = sum(1 for y, p2 in zip(ys_h, ps_h) if y == 0 and p2 == 1)

    out_dir = repo.parent / "paper_draft" / "thesis_metrics" / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_json = out_dir / "cross_modal_deploy_calibration.json"
    payload = {
        "pairing_strategy": "iu_xray_p0_semantic_normal_abnormal",
        "objective": {
            "type": "constraint",
            "rule": f"Precision >= {args.min_precision} 下最大化 Recall（并列按 F1、threshold）",
        },
        "scan_range": {"min": args.min_th, "max": args.max_th, "step": args.step},
        "splits": {
            "dev_size": len(dev),
            "val_size": len(val),
            "val_hard_negatives": len(hard_negs),
        },
        "dev_scan": dev_scan,
        "best_global_threshold_on_dev": best_global,
        "best_threshold_by_bucket_on_dev": best_by_bucket,
        "evaluation": {
            "dev_global": dev_global,
            "val_global": val_global,
            "dev_stratified": dev_strat,
            "val_stratified": val_strat,
            "dev_stratified_with_gray_zone": dev_strat_gray,
            "val_stratified_with_gray_zone": val_strat_gray,
            "val_hard_negative_fp_after_gray_zone": hard_fp,
            "val_threshold_scan_primary": val_scan_primary,
            "val_best_row_among_threshold_sweep": {
                "threshold": best_val_row["threshold"],
                "precision": best_val_row["precision"],
                "recall": best_val_row["recall"],
                "f1": best_val_row["f1"],
            },
            **(
                {
                    "val_threshold_scan_fused": val_scan_fused,
                    "val_best_row_among_threshold_sweep_fused": {
                        "threshold": best_val_fused_row["threshold"],
                        "precision": best_val_fused_row["precision"],
                        "recall": best_val_fused_row["recall"],
                        "f1": best_val_fused_row["f1"],
                    },
                }
                if best_val_fused_row is not None
                else {}
            ),
        },
        "diagnostics": {
            "val_max_precision": round(best_val_prec, 6),
            "thresholds_achieving_val_max_precision": ties,
            **(
                {
                    "val_max_precision_fused": round(float(best_val_fused_prec_opt), 6),
                    "thresholds_achieving_val_max_precision_fused": ties_fused,
                }
                if best_val_fused_prec_opt is not None
                else {}
            ),
            "note_zh": (
                "若正负样本 CLIP 分数分布严重重叠，则仅靠阈值平移无法将验证集 precision 推到很高；"
                "需换/加更贴近放射报告的模型、多路融合+校准、或在灰区做二次判别（特征空间砍 FP）。"
            ),
        },
        "ensemble_and_calibration": ensemble_extra,
    }
    scan_ensemble = out_dir / "cross_modal_ensemble_scan.json"
    scan_ensemble.write_text(
        json.dumps(
            {
                "primary": {"base_url": args.base_url, "method_id": args.method_id},
                "ensemble_and_calibration": ensemble_extra,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    out_val_csv = out_dir / "cross_modal_val_threshold_scan.csv"
    with out_val_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "threshold",
                "tp",
                "fp",
                "fn",
                "tn",
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
                "mcc",
            ]
        )
        for r in val_scan_primary:
            w.writerow(
                [
                    r["threshold"],
                    r["tp"],
                    r["fp"],
                    r["fn"],
                    r["tn"],
                    r["precision"],
                    r["recall"],
                    r["f1"],
                    r["balanced_accuracy"],
                    r["mcc"],
                ]
            )

    out_val_fused_csv: str | None = None
    if val_scan_fused:
        out_val_fused_csv = str(out_dir / "cross_modal_val_threshold_scan_fused.csv")
        with Path(out_val_fused_csv).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "threshold",
                    "tp",
                    "fp",
                    "fn",
                    "tn",
                    "precision",
                    "recall",
                    "f1",
                    "balanced_accuracy",
                    "mcc",
                ]
            )
            for r in val_scan_fused:
                w.writerow(
                    [
                        r["threshold"],
                        r["tp"],
                        r["fp"],
                        r["fn"],
                        r["tn"],
                        r["precision"],
                        r["recall"],
                        r["f1"],
                        r["balanced_accuracy"],
                        r["mcc"],
                    ]
                )

    out_csv = out_dir / "cross_modal_dev_threshold_scan.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "threshold",
                "tp",
                "fp",
                "fn",
                "tn",
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
                "mcc",
            ]
        )
        for r in dev_scan:
            w.writerow(
                [
                    r["threshold"],
                    r["tp"],
                    r["fp"],
                    r["fn"],
                    r["tn"],
                    r["precision"],
                    r["recall"],
                    r["f1"],
                    r["balanced_accuracy"],
                    r["mcc"],
                ]
            )

    exit_code = 0
    tgt = float(args.val_precision_target or 0.0)
    if tgt > 0:
        met_primary = best_val_prec + 1e-9 >= tgt
        met_fused = best_val_fused_prec_opt is not None and best_val_fused_prec_opt + 1e-9 >= tgt
        if not met_primary and not met_fused:
            exit_code = 3
            print(
                json.dumps(
                    {
                        "error": "val_precision_target_not_met",
                        "val_max_precision_primary": best_val_prec,
                        "val_max_precision_fused": best_val_fused_prec_opt,
                        "val_precision_target": tgt,
                        "hint_zh": (
                            "验证集上主路或融合分数的阈值扫描均未达到目标 precision；"
                            "可调整融合权重/第二路模型、校准或换模型后重跑。"
                        ),
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )

    summary: Dict[str, Any] = {
        "wrote_json": str(out_json),
        "wrote_csv": str(out_csv),
        "wrote_val_csv": str(out_val_csv),
        "wrote_ensemble_scan": str(scan_ensemble),
        "best_global_threshold_on_dev": best_global,
        "best_threshold_by_bucket_on_dev": best_by_bucket,
        "val_max_precision_on_sweep_primary": best_val_prec,
        "val_stratified_with_gray_zone": val_strat_gray,
    }
    if out_val_fused_csv:
        summary["wrote_val_fused_csv"] = out_val_fused_csv
        summary["val_max_precision_on_sweep_fused"] = best_val_fused_prec_opt
    print(json.dumps(summary, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

