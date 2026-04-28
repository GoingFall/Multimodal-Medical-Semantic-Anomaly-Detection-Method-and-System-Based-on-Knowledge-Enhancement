"""
逻辑不一致检测器：提取症状/诊断 → RAG 检索 + 知识图谱（可选）→ 比对偏差 → 证据链。
无 KG 时仅 RAG+规则；有 KG 时使用 query_symptom_disease_path、verify_diagnosis_logic、
GraphRAG、Agentic Traversal，证据链含图谱路径。需求：1.2, 2.1-2.5, 4.2-4.4, 4.7。
"""
import re
import logging
from typing import Callable, List, Optional

from fine_grained_anomaly.models.schemas import Anomaly, Evidence
from fine_grained_anomaly.rag.service import merged_retrieval_insufficient
from fine_grained_anomaly.rag import RAGIntegrationService
from fine_grained_anomaly.rag.knowledge_chunk import KnowledgeChunk, RetrievalResult
from fine_grained_anomaly.rag.service import chunks_have_rag_relevance_fallback
from fine_grained_anomaly.ml import MedicalNLPProtocol
from fine_grained_anomaly.anomaly_types.registry import ANOMALY_TYPE_MEDICAL_MAPPING

logger = logging.getLogger(__name__)

try:
    from fine_grained_anomaly.kg import KnowledgeGraphService
except ImportError:
    KnowledgeGraphService = None  # type: ignore

# 规则示例：症状/体征与诊断不符的典型表述（来自 registry）。
RULE_BASED_INCONSISTENCY = [
    (r"血压\s*正常|血压\s*\d+/\d+", r"高血压|诊断.*高血压"),
    (r"血糖\s*正常", r"糖尿病|诊断.*糖尿病"),
    (r"心电图\s*正常", r"心肌梗死|诊断.*心肌梗死"),
]


class LogicalInconsistencyDetector:
    """检测诊断结论与症状体征的逻辑不一致；可选集成知识图谱做路径验证与多步推理。"""

    def __init__(
        self,
        rag_service: RAGIntegrationService,
        medical_nlp: MedicalNLPProtocol,
        kg_service: Optional["KnowledgeGraphService"] = None,
        on_kg_issue: Optional[Callable[[str], None]] = None,
        enable_rule_branch: bool = True,
        kg_first_mode: bool = False,
    ):
        self.rag_service = rag_service
        self.medical_nlp = medical_nlp
        self.kg_service = kg_service
        self._on_kg_issue = on_kg_issue
        self.enable_rule_branch = bool(enable_rule_branch)
        self.kg_first_mode = bool(kg_first_mode)

    def detect(self, text: str) -> List[Anomaly]:
        """
        执行检测：提取症状/诊断 → RAG 检索（+ 可选 KG 路径/GraphRAG/Agentic）→ 比对偏差 → 证据链。
        """
        anomalies: List[Anomaly] = []
        symptoms, diagnosis_list = self.medical_nlp.extract_symptoms_diagnosis(text)
        query = text
        if symptoms or diagnosis_list:
            query = " ".join(symptoms + diagnosis_list)
        rag_result = self._retrieve_with_standardized_priority(query)
        evidence_chain: List[Evidence] = [c.to_evidence() for c in rag_result.chunks]
        if rag_result.insufficient_results:
            if not rag_result.chunks:
                logger.warning("逻辑不一致检测：RAG 无可用片段")
            elif chunks_have_rag_relevance_fallback(rag_result.chunks):
                logger.warning("逻辑不一致检测：RAG 含弱相关回填证据（未达相关性阈值）")
            elif len(rag_result.chunks) < 3:
                logger.warning("逻辑不一致检测：RAG 有效片段条数不足")
            else:
                logger.warning("逻辑不一致检测：RAG 部分子查询证据不足或相关性偏低")

        if self.kg_service is not None:
            try:
                kg_evidence = self._evidence_from_kg(symptoms, diagnosis_list, query)
                evidence_chain.extend(kg_evidence)
                path_anomalies = self._detect_via_kg(symptoms, diagnosis_list, text, evidence_chain)
                if path_anomalies:
                    anomalies.extend(path_anomalies)
                    if self.kg_first_mode:
                        return anomalies
            except TimeoutError:
                logger.warning("知识图谱集成检测超时")
                if self._on_kg_issue:
                    self._on_kg_issue("kg_timeout")
            except Exception as e:
                logger.warning("知识图谱集成检测异常: %s", e)
                if self._on_kg_issue:
                    self._on_kg_issue("kg_unavailable")

        if self.enable_rule_branch:
            # --- 论文 4.1 节：RAG + LLM 混合逻辑判定 ---
            if rag_result.chunks:
                try:
                    # 将 RAG 证据与文本结合，由 BioMistral 判定逻辑冲突
                    # 彻底摆脱对本地 JSON 的依赖
                    is_conflict = self.medical_nlp.verify_logical_consistency(
                        text, 
                        [c.content for c in rag_result.chunks]
                    )
                    if is_conflict:
                        anomalies.append(
                            Anomaly(
                                type="logical_inconsistency",
                                location={"start": 0, "end": len(text)},
                                description="医学共识冲突：报告内容与检索到的 RAG 临床指南/共识矛盾（LLM 判定）。",
                                confidence=0.85,
                                evidence_chain=evidence_chain,
                                metadata={"logic_source": "rag_llm_hybrid"},
                            )
                        )
                except Exception as e:
                    logger.warning("RAG + LLM 混合逻辑判定失败: %s", e)

            # 仅作为最后的规则兜底
            for symptom_pat, diag_pat in RULE_BASED_INCONSISTENCY:
                if re.search(symptom_pat, text) and re.search(diag_pat, text):
                    start = 0
                    end = min(80, len(text))
                    anomalies.append(
                        Anomaly(
                            type="logical_inconsistency",
                            location={"start": start, "end": end},
                            description="报告中诊断与症状/体征逻辑不一致（规则匹配）",
                            confidence=0.7 if rag_result.chunks else 0.5,
                            evidence_chain=evidence_chain,
                            metadata={"rule": "rule_based_inconsistency", "source": "rule"},
                        )
                    )
                    break
        return anomalies

    def _retrieve_with_standardized_priority(self, query: str) -> RetrievalResult:
        chunks: List[KnowledgeChunk] = []
        insufficient = False
        seen = set()

        for m in ANOMALY_TYPE_MEDICAL_MAPPING.get("logical_inconsistency", []):
            system = str(m.get("system") or "").upper()
            concept = str(m.get("display") or m.get("code") or "").strip()
            if not concept:
                continue
            if "SNOMED" in system:
                rr = self.rag_service.retrieve_with_snomed_ct_chunks(concept)
            elif "ICD-10" in system:
                rr = self.rag_service.retrieve_with_icd10_chunks(concept)
            else:
                continue
            insufficient = insufficient or rr.insufficient_results
            for c in rr.chunks:
                key = (c.source, c.content)
                if key in seen:
                    continue
                seen.add(key)
                chunks.append(c)

        free_rr = self.rag_service.retrieve_medical_knowledge(query, top_k=3)
        insufficient = insufficient or free_rr.insufficient_results
        for c in free_rr.chunks:
            key = (c.source, c.content)
            if key in seen:
                continue
            seen.add(key)
            chunks.append(c)

        insufficient = merged_retrieval_insufficient(chunks, insufficient, self.rag_service)
        notifier = getattr(self.rag_service, "notify_merged_retrieval_insufficient", None)
        if callable(notifier):
            notifier(insufficient)
        return RetrievalResult(chunks=chunks, insufficient_results=insufficient)

    def _evidence_from_kg(
        self,
        symptoms: List[str],
        diagnosis_list: List[str],
        query: str,
    ) -> List[Evidence]:
        """使用 GraphRAG 与 Agentic Traversal 获取子图/多步推理，转为证据链。"""
        out: List[Evidence] = []
        if not self.kg_service:
            return out
        try:
            seed = list(
                dict.fromkeys(
                    [*(symptoms or []), *(diagnosis_list or [])]
                )
            )
            seed = [str(x).strip() for x in seed if x and str(x).strip()][:30]
            gr = self.kg_service.graph_rag_retrieval(
                query,
                initial_nodes=seed if seed else None,
                max_depth=2,
                top_k=5,
            )
            if gr.top_k_nodes or gr.subgraph_context:
                out.append(
                    Evidence(
                        source="Knowledge Graph",
                        content=gr.subgraph_context or str(gr.metadata),
                        relevance=0.8,
                        metadata={"graph_rag": True, "top_k": len(gr.top_k_nodes)},
                    )
                )
            if getattr(self.kg_service, "_truncated", False) and self._on_kg_issue:
                self._on_kg_issue("kg_truncated")
        except TimeoutError as e:
            logger.debug("GraphRAG 证据获取失败: %s", e)
            if self._on_kg_issue:
                self._on_kg_issue("kg_timeout")
        except Exception as e:
            logger.debug("GraphRAG 证据获取失败: %s", e)
            if self._on_kg_issue:
                self._on_kg_issue("kg_unavailable")
        try:
            at = self.kg_service.agentic_traversal(query, max_iterations=2)
            if at.summary and at.paths_or_conclusions:
                out.append(
                    Evidence(
                        source="Knowledge Graph",
                        content=at.summary,
                        relevance=0.7,
                        metadata={"agentic_traversal": True, "paths": len(at.paths_or_conclusions)},
                    )
                )
            if getattr(self.kg_service, "_truncated", False) and self._on_kg_issue:
                self._on_kg_issue("kg_truncated")
        except TimeoutError as e:
            logger.debug("Agentic Traversal 证据获取失败: %s", e)
            if self._on_kg_issue:
                self._on_kg_issue("kg_timeout")
        except Exception as e:
            logger.debug("Agentic Traversal 证据获取失败: %s", e)
            if self._on_kg_issue:
                self._on_kg_issue("kg_unavailable")
        return out

    def _detect_via_kg(
        self,
        symptoms: List[str],
        diagnosis_list: List[str],
        text: str,
        evidence_chain: List[Evidence],
    ) -> List[Anomaly]:
        """基于图谱路径与 verify_diagnosis_logic 判断是否逻辑不一致。"""
        if not self.kg_service or not (symptoms or diagnosis_list):
            return []
        anomalies: List[Anomaly] = []
        for diagnosis in diagnosis_list[:3]:
            try:
                ver = self.kg_service.verify_diagnosis_logic(symptoms, diagnosis)
                if not ver.is_reasonable:
                    anomalies.append(
                        Anomaly(
                            type="logical_inconsistency",
                            location={"start": 0, "end": min(80, len(text))},
                            description="图谱验证：诊断与症状关联不足",
                            confidence=ver.score,
                            evidence_chain=evidence_chain,
                            metadata={"kg_verify": True, "summary": ver.summary},
                        )
                    )
            except TimeoutError:
                if self._on_kg_issue:
                    self._on_kg_issue("kg_timeout")
            except Exception as e:
                logger.debug("verify_diagnosis_logic 失败: %s", e)
                if self._on_kg_issue:
                    self._on_kg_issue("kg_unavailable")
        return anomalies
