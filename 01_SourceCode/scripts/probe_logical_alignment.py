#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
logical_hard 脱机探针：
1) NLP 格式/抽取校验
2) 实体在 Kùzu 命中校验
3) 症状-诊断路径连通校验（verify_diagnosis_logic）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from fine_grained_anomaly.config.config_loader import load_config
from fine_grained_anomaly.kg.kuzu_backend import _kuzu_execute, create_kuzu_connection
from fine_grained_anomaly.kg.service import KnowledgeGraphService
from fine_grained_anomaly.ml import create_medical_nlp


def _load_rows(path: Path, limit: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe logical_hard NLP↔KG alignment")
    ap.add_argument("--gold", required=True, type=Path, help="logical_hard 候选 jsonl")
    ap.add_argument("--limit", type=int, default=3, help="最多探针多少条，默认 3")
    ap.add_argument("--config", default="config/anomaly_detection.yaml", help="配置文件路径")
    args = ap.parse_args()

    cfg = load_config(args.config)
    nlp = create_medical_nlp(cfg.models.biomistral, allow_download=False)
    kg = KnowledgeGraphService(
        neo4j_uri=cfg.knowledge_graph.neo4j.uri,
        neo4j_user=cfg.knowledge_graph.neo4j.user,
        neo4j_password=cfg.knowledge_graph.neo4j.password,
        max_nodes=cfg.knowledge_graph.max_nodes,
        query_timeout_seconds=cfg.knowledge_graph.query_timeout,
        kuzu_db_path=cfg.knowledge_graph.kuzu_db_path,
    )
    kuzu_conn = create_kuzu_connection(cfg.knowledge_graph.kuzu_db_path)

    rows = _load_rows(args.gold, args.limit)
    print(json.dumps({"probe_rows": len(rows), "gold": str(args.gold.resolve())}, ensure_ascii=False))

    for row in rows:
        text = str(row.get("text") or "")
        sid = str(row.get("id") or "")
        symptoms, diagnoses = nlp.extract_symptoms_diagnosis(text)
        concepts = list(dict.fromkeys([*symptoms, *diagnoses]))

        kuzu_hits: List[str] = []
        if kuzu_conn is not None and concepts:
            q = "MATCH (n) WHERE n.name IN $concepts RETURN n.name AS name LIMIT 100"
            kuzu_hits = [str(x.get("name")) for x in _kuzu_execute(kuzu_conn, q, {"concepts": concepts})]

        verify_results: List[Dict[str, Any]] = []
        for diag in diagnoses[:3]:
            vr = kg.verify_diagnosis_logic(symptoms, diag)
            verify_results.append(
                {
                    "diagnosis": diag,
                    "is_reasonable": bool(vr.is_reasonable),
                    "score": float(vr.score),
                    "summary": str(vr.summary),
                }
            )

        print(
            json.dumps(
                {
                    "id": sid,
                    "symptoms": symptoms,
                    "diagnoses": diagnoses,
                    "kuzu_name_hits": kuzu_hits,
                    "verify_results": verify_results,
                },
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
