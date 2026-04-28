#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比两条 detection_envelopes.jsonl（如 system_robustness vs knowledge_effect）在固定样本上的因果诊断摘要。

读取预注册 ID 列表，按 sample_id × group 抽取：
- 预测类型（logical_inconsistency / semantic_contradiction / cross_modal_conflict，仅 hit=true）
- metadata.kg_verify
- 证据链是否含图谱类 source（启发式）
- envelope.reason_code

用法:
  python scripts/summarize_envelope_causal.py \\
    --ids-file data/thesis_eval/causal_logical_subset_8.jsonl \\
    --system-envelopes /path/to/full_system_robustness_20260404/detection_envelopes.jsonl \\
    --knowledge-envelopes /path/to/full_knowledge_effect_20260404/detection_envelopes.jsonl \\
    --groups G1,G4 \\
    --out-json /path/to/envelope_causal_logical8_summary.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from thesis_primary_endpoint import load_id_allowlist_jsonl  # noqa: E402

_KG_SOURCE_RE = re.compile(
    r"(kg|kuzu|neo4j|graphrag|knowledge[\s_]?graph|ontology|图谱)",
    re.IGNORECASE,
)


def _load_envelope_index(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """(sample_id, group) -> 整行记录。"""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        sid = str(rec.get("sample_id", "")).strip()
        g = str(rec.get("group", "")).strip()
        if sid and g:
            out[(sid, g)] = rec
    return out


def _hit_types_and_flags(env: Dict[str, Any]) -> Tuple[List[str], bool, bool]:
    """返回 (命中类型列表按出现顺序), 任一 kg_verify, 任一证据链含 KG 类 source。"""
    types_out: List[str] = []
    kg_verify_any = False
    kg_like_evidence = False
    for a in env.get("anomalies") or []:
        if not bool(a.get("hit", True)):
            continue
        t = str(a.get("type") or "")
        if t:
            types_out.append(t)
        md = a.get("metadata") or {}
        if md.get("kg_verify"):
            kg_verify_any = True
        for ev in a.get("evidence_chain") or []:
            src = str(ev.get("source") or "")
            if _KG_SOURCE_RE.search(src):
                kg_like_evidence = True
    return types_out, kg_verify_any, kg_like_evidence


def _summarize_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    env = rec.get("envelope") or {}
    types_h, kg_v, kg_ev = _hit_types_and_flags(env)
    return {
        "status": env.get("status"),
        "reason_code": env.get("reason_code") or "",
        "hit_types": types_h,
        "has_logical_hit": "logical_inconsistency" in types_h,
        "has_semantic_hit": "semantic_contradiction" in types_h,
        "kg_verify": kg_v,
        "kg_like_evidence_source": kg_ev,
        "milvus_lite_db": (rec.get("rag_meta") or {}).get("milvus_lite_db"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="双 mode envelope 因果诊断摘要")
    p.add_argument(
        "--ids-file",
        type=Path,
        required=True,
        help="JSONL，每行含 id 字段（与 thesis_primary_endpoint 一致）",
    )
    p.add_argument("--system-envelopes", type=Path, required=True)
    p.add_argument("--knowledge-envelopes", type=Path, required=True)
    p.add_argument("--groups", type=str, default="G1,G4", help="逗号分隔组别")
    p.add_argument("--out-json", type=Path, default=None, help="写入结构化摘要 JSON")
    p.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="可选：写入 Markdown 对照表",
    )
    args = p.parse_args()

    if not args.ids_file.exists():
        print(f"未找到 ID 文件: {args.ids_file}", file=sys.stderr)
        return 1
    if not args.system_envelopes.exists():
        print(f"未找到 system JSONL: {args.system_envelopes}", file=sys.stderr)
        return 1
    if not args.knowledge_envelopes.exists():
        print(f"未找到 knowledge JSONL: {args.knowledge_envelopes}", file=sys.stderr)
        return 1

    ids = sorted(load_id_allowlist_jsonl(args.ids_file))
    groups = tuple(g.strip() for g in args.groups.split(",") if g.strip())

    idx_sr = _load_envelope_index(args.system_envelopes)
    idx_ke = _load_envelope_index(args.knowledge_envelopes)

    per_row: List[Dict[str, Any]] = []
    missing: List[str] = []
    rc_sr = Counter()
    rc_ke = Counter()

    for sid in ids:
        for g in groups:
            key = (sid, g)
            r_sr = idx_sr.get(key)
            r_ke = idx_ke.get(key)
            if r_sr is None:
                missing.append(f"system:{sid}:{g}")
            if r_ke is None:
                missing.append(f"knowledge_effect:{sid}:{g}")

            s_sr = _summarize_record(r_sr) if r_sr else None
            s_ke = _summarize_record(r_ke) if r_ke else None
            if s_sr is not None:
                rc_sr[s_sr["reason_code"] or "(empty)"] += 1
            if s_ke is not None:
                rc_ke[s_ke["reason_code"] or "(empty)"] += 1

            per_row.append(
                {
                    "sample_id": sid,
                    "group": g,
                    "system_robustness": s_sr,
                    "knowledge_effect": s_ke,
                }
            )

    repro_caveats = (
        "历史两次全量跑若使用不同 rag_meta.milvus_lite_db，则 envelope 差异可能混有索引副本因素。"
        "严格因果对照请固定同一 Milvus Lite 路径与 cross-modal-score-cache，仅切换 --experiment-mode 重跑 "
        "scripts/export_detection_envelopes_jsonl.py。"
    )

    summary: Dict[str, Any] = {
        "ids_file": str(args.ids_file.resolve()),
        "n_ids": len(ids),
        "groups": list(groups),
        "system_envelopes": str(args.system_envelopes.resolve()),
        "knowledge_envelopes": str(args.knowledge_envelopes.resolve()),
        "missing_keys": missing,
        "reason_code_distribution": {
            "system_robustness": dict(rc_sr),
            "knowledge_effect": dict(rc_ke),
        },
        "subset_only_counters": {
            "system_robustness": {
                "logical_hit_count": sum(
                    1
                    for r in per_row
                    if r["system_robustness"] and r["system_robustness"]["has_logical_hit"]
                ),
                "kg_verify_count": sum(
                    1
                    for r in per_row
                    if r["system_robustness"] and r["system_robustness"]["kg_verify"]
                ),
            },
            "knowledge_effect": {
                "logical_hit_count": sum(
                    1
                    for r in per_row
                    if r["knowledge_effect"] and r["knowledge_effect"]["has_logical_hit"]
                ),
                "kg_verify_count": sum(
                    1
                    for r in per_row
                    if r["knowledge_effect"] and r["knowledge_effect"]["kg_verify"]
                ),
            },
        },
        "per_sample_group": per_row,
        "repro_caveats": repro_caveats,
    }

    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")

    if args.out_md:
        lines = [
            "# Envelope 因果诊断（logical 子集 × 双 mode）",
            "",
            f"- ID 列表: `{args.ids_file}`",
            f"- system_robustness: `{args.system_envelopes}`",
            f"- knowledge_effect: `{args.knowledge_envelopes}`",
            "",
            "## 复现与因果口径",
            "",
            repro_caveats,
            "",
            "## reason_code 分布（子集 × 所选组）",
            "",
            "### system_robustness",
            "",
        ]
        for k, v in sorted(rc_sr.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"- `{k}`: {v}")
        lines.extend(["", "### knowledge_effect", ""])
        for k, v in sorted(rc_ke.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"- `{k}`: {v}")
        lines.extend(["", "## 逐样本对照", "", "| sample_id | group | SR hit_types | SR logical | SR kg_verify | KE hit_types | KE logical | KE kg_verify | SR reason | KE reason |", "|---|---|---|:---:|:---:|---|:---:|:---:|---|---|"])
        for r in per_row:
            sr = r["system_robustness"] or {}
            ke = r["knowledge_effect"] or {}
            lines.append(
                "| {sid} | {g} | `{sr_t}` | {sr_l} | {sr_k} | `{ke_t}` | {ke_l} | {ke_k} | `{sr_r}` | `{ke_r}` |".format(
                    sid=r["sample_id"],
                    g=r["group"],
                    sr_t=",".join(sr.get("hit_types") or []) if sr else "—",
                    sr_l="✓" if sr and sr.get("has_logical_hit") else "",
                    sr_k="✓" if sr and sr.get("kg_verify") else "",
                    ke_t=",".join(ke.get("hit_types") or []) if ke else "—",
                    ke_l="✓" if ke and ke.get("has_logical_hit") else "",
                    ke_k="✓" if ke and ke.get("kg_verify") else "",
                    sr_r=(sr.get("reason_code") or "") if sr else "MISSING",
                    ke_r=(ke.get("reason_code") or "") if ke else "MISSING",
                )
            )
        if missing:
            lines.extend(["", "## 缺失键", ""] + [f"- `{m}`" for m in missing])
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return 0 if not missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
