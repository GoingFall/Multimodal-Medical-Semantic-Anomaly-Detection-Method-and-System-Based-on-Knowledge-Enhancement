#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
打印金标样本在「论文 RAG」下的检索明细，便于对照 G1/G4 等组别调参。

与 export_detection_prf 一致：G4 的 RAG 与 G1 相同，差异仅在 pipeline 的 inject_logical_kg；
本脚本只展示检测器内部的 RAG 调用（语义 / 逻辑各一条标准化 + 自由文本路径）。

Milvus Lite 若被长跑占用，请复制 db 后传入 --milvus-lite-db（与 export_detection_prf 相同）。

示例:
  python scripts/dump_rag_retrieval_gold_samples.py \\
    --sample-ids ss_sem_b0_m0,ss_log_b0_m0 \\
    --milvus-lite-db /root/autodl-tmp/milvus_lite_rag_dump.db

  python scripts/dump_rag_retrieval_gold_samples.py --rag-profile mock --sample-ids ss_log_b0_m0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_gold_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _pick_samples(rows: List[Dict[str, Any]], sample_ids: Sequence[str]) -> List[Dict[str, Any]]:
    want = {s.strip() for s in sample_ids if s.strip()}
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for r in rows:
        sid = str(r.get("id", ""))
        if sid in want and sid not in seen:
            out.append(r)
            seen.add(sid)
    missing = want - seen
    if missing:
        print(f"警告: 金标中未找到 id: {sorted(missing)}", file=sys.stderr)
    return out


def _apply_milvus_db(cfg: Any, lite_db: str) -> Any:
    lite_db = lite_db.strip()
    if not lite_db:
        return cfg
    return cfg.model_copy(
        update={
            "rag": cfg.rag.model_copy(
                update={"milvus": cfg.rag.milvus.model_copy(update={"lite_db_path": lite_db})}
            )
        }
    )


def _dump_standardized(
    rag: Any,
    cfg: Any,
    label: str,
    anomaly_type: str,
    free_query: str,
) -> None:
    from fine_grained_anomaly.anomaly_types.registry import ANOMALY_TYPE_MEDICAL_MAPPING

    print(f"  --- {label} (mapping={anomaly_type}) ---")
    fq = free_query[:220] + ("..." if len(free_query) > 220 else "")
    print(f"  自由文本 query: {fq!r}")
    for m in ANOMALY_TYPE_MEDICAL_MAPPING.get(anomaly_type, []):
        system = str(m.get("system") or "").upper()
        concept = str(m.get("display") or m.get("code") or "").strip()
        if not concept:
            continue
        if "SNOMED" in system:
            rr = rag.retrieve_with_snomed_ct_chunks(concept)
            q = f"SNOMED CT {concept}"
        elif "ICD-10" in system:
            rr = rag.retrieve_with_icd10_chunks(concept)
            q = f"ICD-10 {concept}"
        else:
            continue
        print(
            f"    [{system}] 概念={concept!r} query={q!r} | "
            f"chunks={len(rr.chunks)} insufficient={rr.insufficient_results}"
        )
        for i, c in enumerate(rr.chunks, 1):
            prev = c.content.replace("\n", " ")[:200]
            print(f"      #{i} score={c.score:.4f} source={c.source!r} | {prev!r}...")
    fr = rag.retrieve_medical_knowledge(free_query, top_k=cfg.rag.top_k)
    print(
        f"    [自由文本] top_k={cfg.rag.top_k} min_relevance={cfg.rag.min_relevance} | "
        f"chunks={len(fr.chunks)} insufficient={fr.insufficient_results}"
    )
    for i, c in enumerate(fr.chunks, 1):
        prev = c.content.replace("\n", " ")[:200]
        print(f"      #{i} score={c.score:.4f} source={c.source!r} | {prev!r}...")


def main() -> int:
    parser = argparse.ArgumentParser(description="金标样本 RAG 检索明细（论文 Milvus + 句向量）")
    parser.add_argument(
        "--gold",
        type=Path,
        default=None,
        help="金标准 JSONL（默认 data/thesis_eval/medical_eval_gold.jsonl）",
    )
    parser.add_argument(
        "--sample-ids",
        type=str,
        required=True,
        help="逗号分隔样本 id，顺序与列出顺序一致（仅输出存在的 id）",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="配置文件（默认 config/anomaly_detection.yaml）",
    )
    parser.add_argument(
        "--rag-profile",
        choices=("real_milvus", "mock"),
        default="real_milvus",
        help="RAG：Milvus+句向量 或 Mock",
    )
    parser.add_argument(
        "--milvus-lite-db",
        default="",
        help="覆盖 rag.milvus.lite_db_path（规避 Lite 文件锁时可指向 db 副本）",
    )
    parser.add_argument(
        "--quiet-rag-warnings",
        action="store_true",
        help="将 fine_grained_anomaly.rag 设为 ERROR，减少「检索结果不足」刷屏",
    )
    args = parser.parse_args()

    repo = _repo_root()
    gold_path = args.gold or (repo / "data" / "thesis_eval" / "medical_eval_gold.jsonl")
    if not gold_path.exists():
        print(f"未找到金标准: {gold_path}", file=sys.stderr)
        return 1

    cfg_path = args.config or (repo / "config" / "anomaly_detection.yaml")
    if not cfg_path.exists():
        print(f"未找到配置: {cfg_path}", file=sys.stderr)
        return 1

    if args.quiet_rag_warnings:
        logging.getLogger("fine_grained_anomaly.rag").setLevel(logging.ERROR)

    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, str(repo / "scripts"))

    from fine_grained_anomaly.config import load_config
    from fine_grained_anomaly.ml.biomistral_protocol import MedicalNLPStub
    from thesis_rag_factory import build_rag_for_thesis

    cfg = load_config(str(cfg_path))
    cfg = _apply_milvus_db(cfg, args.milvus_lite_db)

    try:
        rag, meta = build_rag_for_thesis(cfg, args.rag_profile)
    except Exception as e:
        print(f"构建 RAG 失败: {e}", file=sys.stderr)
        return 1

    sample_ids = [x.strip() for x in args.sample_ids.split(",") if x.strip()]
    rows = _load_gold_rows(gold_path)
    picked = _pick_samples(rows, sample_ids)
    if not picked:
        print("没有可输出的样本", file=sys.stderr)
        return 1

    # 按用户给出的 id 顺序输出
    order = {sid: i for i, sid in enumerate(sample_ids)}
    picked.sort(key=lambda r: order.get(str(r.get("id", "")), 9999))

    stub = MedicalNLPStub()
    meta_print = {k: v for k, v in meta.items() if k != "embedding_model"}
    print("RAG meta:", json.dumps(meta_print, ensure_ascii=False))
    if meta.get("embedding_model"):
        print("embedding_model:", meta.get("embedding_model"))
    if (args.milvus_lite_db or "").strip():
        print("milvus_lite_db 覆盖:", args.milvus_lite_db.strip())
    print("说明: G4 与 G1 共用同一 RAG；inject_logical_kg 仅影响图谱注入，不改变下列检索。\n")

    for r in picked:
        sid = str(r.get("id", ""))
        text = str(r.get("text", ""))
        gold_types = r.get("gold_types") or []
        print("=" * 72)
        print(f"样本 {sid} | gold_types={gold_types}")
        print(f"text 预览: {text[:160]!r}")

        ent = stub.extract_entities(text)
        q_sem = " ".join(ent) if ent else text
        _dump_standardized(rag, cfg, "语义矛盾检测器 RAG 路径", "semantic_contradiction", q_sem)

        sym, diag = stub.extract_symptoms_diagnosis(text)
        q_log = " ".join(sym + diag) if (sym or diag) else text
        print(f"  逻辑分支 heuristic 症状={sym!r} 诊断={diag!r}")
        _dump_standardized(rag, cfg, "逻辑不一致检测器 RAG 路径", "logical_inconsistency", q_log)
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
