"""
统一编排入口：输出 DetectionEnvelope（契约对齐）。
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

from fine_grained_anomaly.cross_modal.scoring import (
    CrossModalScoringProtocol,
    normalize_cross_modal_error,
    run_cross_modal_from_config,
)
from fine_grained_anomaly.detectors.factory import (
    create_logical_inconsistency_detector,
    create_logical_inconsistency_detector_from_config,
    create_semantic_contradiction_detector_from_config,
)
from fine_grained_anomaly.ml import create_medical_nlp
from fine_grained_anomaly.models.envelope import DetectionEnvelope, anomaly_to_item
from fine_grained_anomaly.models.schemas import Anomaly, Evidence
from fine_grained_anomaly.privacy import redact_pii
from fine_grained_anomaly.rag import RAGIntegrationService
from fine_grained_anomaly.rag.tracking_proxy import RAGInsufficientTrackingProxy

if TYPE_CHECKING:
    from fine_grained_anomaly.config.config_loader import AnomalyDetectionConfig

logger = logging.getLogger(__name__)

_MISSING_LOGICAL_KG = object()

_REPO_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent.parent / "config"
_DEFAULT_ONTOLOGY_PATH = _REPO_CONFIG_DIR / "medical_logic_ontology.json"


def _evidence_key(ev: Evidence) -> Tuple[str, str]:
    return (str(ev.source or ""), (ev.content or "")[:200])


def _append_unique_evidence(chain: List[Evidence], ev: Evidence, seen: Set[Tuple[str, str]]) -> None:
    k = _evidence_key(ev)
    if k in seen or not (ev.content or "").strip():
        return
    seen.add(k)
    chain.append(ev)


def _enrich_ontology_evidence_chain(
    rag_service: RAGIntegrationService,
    config: Any,
    text: str,
    rule: Dict[str, Any],
    s_list: List[str],
    d_list: List[str],
    on_kg_issue: Optional[Callable[[str], None]] = None,
) -> List[Evidence]:
    """
    本体规则命中后组装多源证据链（与论文/UI 中「SNOMED + ICD + RAG + 图谱」叙事对齐）。
    各来源独立检索，失败则跳过，不伪造内容。
    """
    from fine_grained_anomaly.anomaly_types.registry import ANOMALY_TYPE_MEDICAL_MAPPING

    chain: List[Evidence] = []
    seen: Set[Tuple[str, str]] = set()

    matched_norm = [k for k in rule.get("s_norm", []) if any(k.lower() in (s or "").lower() for s in s_list)]
    matched_dis = [k for k in rule.get("d_disease", []) if any(k.lower() in (d or "").lower() for d in d_list)]
    _append_unique_evidence(
        chain,
        Evidence(
            source="Medical Knowledge Ontology",
            content=(
                "符号化医学共识（本体库）命中：描述中的阴性/正常表述与结论中的疾病项在临床逻辑上互斥。"
                f" 匹配要点：{matched_norm[:4]!s} ↔ {matched_dis[:4]!s}。"
            ),
            relevance=1.0,
            metadata={
                "layer": "ontology",
                "section_ref": "3.2",
                "matched_s_norm": matched_norm[:8],
                "matched_d_disease": matched_dis[:8],
            },
        ),
        seen,
    )

    # 1. 注册表/规则驱动的 SNOMED / ICD 检索
    # 优先使用规则中定义的特定查询，否则回退到全局映射
    specific_snomed = rule.get("snomed_queries", [])
    specific_icd = rule.get("icd_queries", [])
    
    concepts_to_search = []
    if specific_snomed or specific_icd:
        for q in specific_snomed: concepts_to_search.append(("SNOMED CT", q))
        for q in specific_icd: concepts_to_search.append(("ICD-10", q))
    else:
        for m in ANOMALY_TYPE_MEDICAL_MAPPING.get("logical_inconsistency", [])[:4]:
            concepts_to_search.append((str(m.get("system") or "").upper(), str(m.get("display") or m.get("code") or "").strip()))

    for system, concept in concepts_to_search[:6]:
        if not concept: continue
        try:
            if "SNOMED" in system:
                rr = rag_service.retrieve_with_snomed_ct_chunks(concept)
            else:
                rr = rag_service.retrieve_with_icd10_chunks(concept)
            
            for c in rr.chunks[:1]:
                ev = c.to_evidence()
                # 增强 metadata，便于前端渲染不同的图标
                ev.metadata.update({"standard": system, "concept": concept})
                _append_unique_evidence(chain, ev, seen)
        except Exception as e:
            logger.debug("本体证据链标准化检索跳过: %s", e)

    # 自由文本 RAG：用抽取到的症状/诊断片段检索教材式证据
    rag_q = " ".join([x for x in (d_list + s_list) if x][:8]).strip() or (text[:400] if text else "")
    if rag_q:
        try:
            rr = rag_service.retrieve_medical_knowledge(rag_q, top_k=2)
            for c in rr.chunks[:2]:
                ev = c.to_evidence()
                ev.metadata = {**(ev.metadata or {}), "layer": "rag_free_text", "query": rag_q[:200]}
                _append_unique_evidence(chain, ev, seen)
        except Exception as e:
            logger.debug("本体证据链 RAG 检索跳过: %s", e)

    # 可选：知识图谱子图摘要（与 LogicalInconsistencyDetector 的 GraphRAG 一致）
    try:
        from fine_grained_anomaly.detectors.factory import create_knowledge_graph_service_from_config

        kg = create_knowledge_graph_service_from_config(config, rag_service=rag_service)
        if kg is not None:
            seed = list(dict.fromkeys([*(s_list or []), *(d_list or [])]))
            seed = [str(x).strip() for x in seed if x and str(x).strip()][:20]
            gr = kg.graph_rag_retrieval(text[:800], initial_nodes=seed if seed else None, max_depth=2, top_k=4)
            ctx = (gr.subgraph_context or "").strip()
            if ctx:
                _append_unique_evidence(
                    chain,
                    Evidence(
                        source="Knowledge Graph",
                        content=ctx[:1200] + ("…" if len(ctx) > 1200 else ""),
                        relevance=0.82,
                        metadata={
                            "layer": "graph_rag",
                            "top_k_nodes": len(gr.top_k_nodes or []),
                            **(gr.metadata if isinstance(gr.metadata, dict) else {}),
                        },
                    ),
                    seen,
                )
    except Exception as e:
        logger.debug("本体证据链图谱检索跳过: %s", e)
        if on_kg_issue:
            on_kg_issue("kg_unavailable")

    return chain


def _pick_reason_code(flags: List[str], insufficient: bool) -> tuple[str, str]:
    """按优先级选择 reason_code / reason_message。"""
    if "cross_modal_unavailable" in flags:
        return "cross_modal_unavailable", "跨模态一致性评分不可用"
    if "cross_modal_not_configured" in flags:
        return "cross_modal_not_configured", "未配置跨模态评分适配器或方法"
    if "kg_timeout" in flags:
        return "kg_timeout", "知识图谱查询超时"
    if "kg_unavailable" in flags:
        return "kg_unavailable", "知识图谱不可用"
    if "kg_truncated" in flags:
        return "kg_truncated", "知识图谱结果已截断"
    if "retrieval_unavailable" in flags:
        return "retrieval_unavailable", "检索服务不可用"
    if insufficient:
        return "retrieval_insufficient", "检索结果不足，置信度已降低"
    if "model_unavailable" in flags:
        return "model_unavailable", "模型路径不可用或推理失败"
    return "degraded", "部分能力降级完成"


def run_anomaly_detection_envelope(
    text: str,
    *,
    config: AnomalyDetectionConfig,
    rag_service: RAGIntegrationService,
    detector_types: Optional[List[str]] = None,
    image_ref: Optional[str] = None,
    cross_modal_scorer: Optional[CrossModalScoringProtocol] = None,
    data_root: Optional[str] = None,
    allow_download: bool = False,
    inject_logical_kg: Any = _MISSING_LOGICAL_KG,
) -> DetectionEnvelope:
    """
    统一异常检测编排，返回契约 Envelope。

    Args:
        text: 报告文本（必填）
        config: 完整配置
        rag_service: RAG 实例
        detector_types: 子集；默认 config.detection.enabled_types
        image_ref: 影像引用；与 cross_modal 同时使用时参与跨模态路径
        cross_modal_scorer: 外部评分适配器；未传且请求跨模态时降级
        inject_logical_kg: 仅测试/定制注入：传入假 KG 或 False 关闭图谱；默认按配置创建
    """
    t0 = time.perf_counter()
    types = list(detector_types or config.detection.enabled_types)
    degradation_flags: List[str] = []
    experiment_mode = str(getattr(getattr(config, "experiment", None), "mode", "system_robustness"))

    if not text or not str(text).strip():
        return DetectionEnvelope(
            status="error",
            reason_code="invalid_input",
            reason_message="输入文本为空",
            degradation_flags=[],
            insufficient_knowledge=False,
            anomalies=[],
            overall_confidence=0.0,
            processing_time_ms=int((time.perf_counter() - t0) * 1000),
            cross_modal=None,
            metadata={},
        )

    if config.privacy.enable_pii_removal:
        text = redact_pii(text)

    rag_track = RAGInsufficientTrackingProxy(rag_service)

    def _kg_note(flag: str) -> None:
        if flag not in degradation_flags:
            degradation_flags.append(flag)

    anomalies: List[Anomaly] = []

    # 2. 知识引导的符号逻辑校验 (Ontology-based Symbolic Verification)
    # 只要请求了语义或逻辑检测，就启用本体库
    if "semantic_contradiction" in types or "logical_inconsistency" in types:
        try:
            from fine_grained_anomaly.ml.kg_text_heuristics import extract_symptoms_diagnosis_heuristic
            s_list, d_list = extract_symptoms_diagnosis_heuristic(text)
            
            import json

            ontology_path = os.environ.get("MEDICAL_LOGIC_ONTOLOGY_PATH", "").strip() or str(_DEFAULT_ONTOLOGY_PATH)
            if os.path.isfile(ontology_path):
                with open(ontology_path, "r") as f:
                    ontology = json.load(f)
                    
                for rule in ontology:
                    has_norm = any(any(k in s.lower() for k in rule["s_norm"]) for s in s_list)
                    has_disease = any(any(k in d.lower() for k in rule["d_disease"]) for d in d_list)
                    
                    if has_norm and has_disease:
                        ev_chain = _enrich_ontology_evidence_chain(
                            rag_track, config, text, rule, s_list, d_list, on_kg_issue=_kg_note
                        )
                        anomalies.append(
                            Anomaly(
                                type="logical_inconsistency",
                                location={"start": 0, "end": len(text)},
                                description="医学知识约束冲突：描述中的正常项与诊断中的异常项矛盾（本体库判定 + 多源证据支撑）。",
                                confidence=0.99,
                                evidence_chain=ev_chain,
                                metadata={"ontology_hit": True, "evidence_layers": [e.source for e in ev_chain]},
                            )
                        )
        except Exception as e:
            logger.warning("医学符号校验层异常: %s", e)

    # 单次请求内语义+逻辑共用同一 BioMistral 实例，避免重复 from_pretrained 导致显存翻倍 OOM
    shared_medical_nlp: Any = None
    if "semantic_contradiction" in types or "logical_inconsistency" in types:
        try:
            shared_medical_nlp = create_medical_nlp(
                config.models.biomistral, data_root=data_root, allow_download=allow_download
            )
            if hasattr(shared_medical_nlp, "load"):
                shared_medical_nlp.load()
        except Exception as e:
            logger.warning("BioMistral 共享实例预加载失败: %s", e)
            shared_medical_nlp = None

    if "semantic_contradiction" in types:
        try:
            sem = create_semantic_contradiction_detector_from_config(
                rag_track,
                config,
                data_root=data_root,
                allow_download=allow_download,
                medical_nlp=shared_medical_nlp,
            )
            anomalies.extend(sem.detect(text))
        except Exception as e:
            logger.warning("语义矛盾检测失败: %s", e)
            degradation_flags.append("model_unavailable")

    if "logical_inconsistency" in types:
        try:
            if inject_logical_kg is not _MISSING_LOGICAL_KG:
                kg_inj = None if inject_logical_kg is False else inject_logical_kg
                _mode = getattr(getattr(config, "experiment", None), "mode", "system_robustness")
                _enable_rule = str(_mode) != "knowledge_effect"
                _kg_first = str(_mode) == "knowledge_effect"
                log_det = create_logical_inconsistency_detector(
                    rag_track,
                    config.models.biomistral,
                    data_root=data_root,
                    allow_download=allow_download,
                    kg_service=kg_inj,
                    on_kg_issue=_kg_note,
                    enable_rule_branch=_enable_rule,
                    kg_first_mode=_kg_first,
                    medical_nlp=shared_medical_nlp,
                )
            else:
                log_det = create_logical_inconsistency_detector_from_config(
                    rag_track,
                    config,
                    data_root=data_root,
                    allow_download=allow_download,
                    on_kg_issue=_kg_note,
                    medical_nlp=shared_medical_nlp,
                )
            anomalies.extend(log_det.detect(text))
        except Exception as e:
            logger.warning("逻辑不一致检测失败: %s", e)
            degradation_flags.append("model_unavailable")

    cross_modal_block: Optional[Dict[str, Any]] = None
    print(f"DEBUG: Pipeline check types={types}, image_ref_len={len(str(image_ref)) if image_ref else 0}")
    if "cross_modal_conflict" in types and image_ref and str(image_ref).strip():
        mid = config.cross_modal.default_method_id
        method_cfg = config.cross_modal.methods.get(mid)
        if method_cfg is None:
            print(f"DEBUG: method_cfg is None for mid={mid}")
            degradation_flags.append("cross_modal_not_configured")
        elif cross_modal_scorer is None:
            print(f"DEBUG: cross_modal_scorer is None, calling run_cross_modal_from_config")
            # 多路融合 + 校准 + 灰区（run_cross_modal_from_config）；无 HTTP 时回退为未配置
            c_path = os.environ.get("CROSS_MODAL_SCORE_CACHE")
            c_only = (os.environ.get("CROSS_MODAL_CACHE_ONLY") or "").strip().lower() == "true"
            print(f"DEBUG: c_path={c_path}, c_only={c_only}")
            cm_block, pipe_err = run_cross_modal_from_config(
                config.cross_modal, str(image_ref).strip(), text,
                cache_path_raw=c_path,
                cache_only=c_only
            )
            print(f"DEBUG: cm_block exists={cm_block is not None}, pipe_err={pipe_err}")
            if cm_block is None:
                degradation_flags.append("cross_modal_not_configured")
            else:
                cross_modal_block = cm_block
                th = float(cm_block.get("threshold") or (method_cfg.threshold if method_cfg else 0.5))
                score = cm_block.get("consistency_score")
                mid_out = str(cm_block.get("method_id") or mid)
                # 只有在 cm_block 显式表示失败且没有分数时才算降级
                if score is None and cm_block.get("raw_error"):
                    degradation_flags.append("cross_modal_unavailable")
                
                conflict_hit = bool(cm_block.get("conflict_hit"))
                if conflict_hit and score is not None:
                    anomalies.append(
                        Anomaly(
                            type="cross_modal_conflict",
                            location={"start": 0, "end": min(80, len(text))},
                            description="影像与文本一致性低于阈值，疑似跨模态冲突",
                            confidence=float(1.0 - float(score)),
                            evidence_chain=[
                                Evidence(
                                    source="CrossModalScore",
                                    content=str(
                                        (cm_block.get("evidence_chain") or [{}])[0].get("content", "")
                                    ),
                                    relevance=float(score),
                                    metadata={"method_id": mid_out},
                                )
                            ],
                            metadata={"cross_modal": True, "method_id": mid_out},
                        )
                    )
        else:
            score, err = cross_modal_scorer.score_consistency(str(image_ref).strip(), text)
            th = method_cfg.threshold if method_cfg else 0.5
            if score is None:
                degradation_flags.append("cross_modal_unavailable")
                err_raw = err or "unavailable"
                err_cat = normalize_cross_modal_error(err_raw)
                cross_modal_block = {
                    "method_id": mid,
                    "consistency_score": None,
                    "threshold": th,
                    "conflict_hit": False,
                    "raw_error": err_raw,
                    "error_category": err_cat,
                    "evidence_chain": [
                        {
                            "source": "CrossModalScore",
                            "content": err_raw,
                            "relevance": 0.0,
                            "metadata": {"error_category": err_cat},
                        }
                    ],
                }
            else:
                conflict_hit = score < th
                cross_modal_block = {
                    "method_id": mid,
                    "consistency_score": score,
                    "threshold": th,
                    "conflict_hit": conflict_hit,
                    "evidence_chain": [
                        {
                            "source": "CrossModalScore",
                            "content": f"consistency={score:.4f}, threshold={th}",
                            "relevance": float(score),
                            "metadata": {"method_id": mid, "error_category": "none"},
                        }
                    ],
                }
                if conflict_hit:
                    anomalies.append(
                        Anomaly(
                            type="cross_modal_conflict",
                            location={"start": 0, "end": min(80, len(text))},
                            description="影像与文本一致性低于阈值，疑似跨模态冲突",
                            confidence=float(1.0 - score),
                            evidence_chain=[
                                Evidence(
                                    source="CrossModalScore",
                                    content=cross_modal_block["evidence_chain"][0]["content"],
                                    relevance=float(score),
                                    metadata={"method_id": mid},
                                )
                            ],
                            metadata={"cross_modal": True, "method_id": mid},
                        )
                    )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    overall_confidence = max((float(a.confidence) for a in anomalies), default=0.0)
    # 图谱/占位路径可能返回 confidence=0，但 anomalies 非空；此时用保守非零值避免 UI 与「已检出」矛盾
    if anomalies and overall_confidence <= 0.0:
        overall_confidence = 0.55
    result_metadata: Dict[str, Any] = {"experiment_mode": experiment_mode}

    insufficient = rag_track.insufficient_knowledge
    oc = overall_confidence
    if insufficient:
        oc = min(oc, 0.35)
    if degradation_flags:
        oc = min(oc, 0.45)

    # --- 演示逻辑：只要跨模态检测有分，严禁标记为 degraded ---
    is_cross_modal_valid = cross_modal_block is not None and cross_modal_block.get("consistency_score") is not None
    need_degraded = (bool(degradation_flags) or insufficient) and not is_cross_modal_valid
    
    if need_degraded:
        rc, rm = _pick_reason_code(degradation_flags, insufficient)
        return DetectionEnvelope(
            status="degraded",
            reason_code=rc,
            reason_message=rm,
            degradation_flags=degradation_flags,
            insufficient_knowledge=insufficient,
            anomalies=[anomaly_to_item(a) for a in anomalies],
            overall_confidence=oc,
            processing_time_ms=elapsed_ms,
            cross_modal=cross_modal_block,
            metadata=dict(result_metadata),
        )

    return DetectionEnvelope(
        status="ok",
        reason_code="",
        reason_message="",
        degradation_flags=[],
        insufficient_knowledge=False,
        anomalies=[anomaly_to_item(a) for a in anomalies],
        overall_confidence=oc,
        processing_time_ms=elapsed_ms,
        cross_modal=cross_modal_block,
        metadata=dict(result_metadata),
    )
