"""
语义矛盾检测器：流程为 实体提取 → RAG 检索 → NLI 判断 → 证据链。
BioMistral 通过协议注入，可选用真实 BioMistral（工厂）或 Stub；规则示例保证无模型时可测。需求：1.1, 2.1-2.5。
"""
import re
import logging
from typing import List

from fine_grained_anomaly.models.schemas import Anomaly, Evidence
from fine_grained_anomaly.rag import RAGIntegrationService, RetrievalResult
from fine_grained_anomaly.rag.knowledge_chunk import KnowledgeChunk
from fine_grained_anomaly.rag.service import chunks_have_rag_relevance_fallback, merged_retrieval_insufficient
from fine_grained_anomaly.ml import MedicalNLPProtocol
from fine_grained_anomaly.anomaly_types.registry import ANOMALY_TYPE_MEDICAL_MAPPING

logger = logging.getLogger(__name__)

# 规则示例：典型矛盾短语对（症状 vs 体征），Stub 或无 NLI 命中时仍可测。来自 registry 示例。
RULE_BASED_PAIRS = [
    (r"胸痛", r"心肺听诊正常"),
    (r"发热", r"体温.*正常"),
    (r"头痛", r"神经系统检查未见异常"),
]

# 简单分句：按句号、问号、感叹号、换行切分，用于 NLI 比对
def _split_segments(text: str, max_segments: int = 5) -> List[str]:
    segments = re.split(r"[。！？\n]+", text)
    segments = [s.strip() for s in segments if len(s.strip()) >= 2]
    return segments[:max_segments]


class SemanticContradictionDetector:
    """检测报告中的语义矛盾（如症状与体征矛盾）。"""

    def __init__(
        self,
        rag_service: RAGIntegrationService,
        medical_nlp: MedicalNLPProtocol,
        contradiction_threshold: float = 0.6,
        enable_rule_branch: bool = True,
        rule_confidence_cap: float = 1.0,
        nli_only_mode: bool = False,
    ):
        self.rag_service = rag_service
        self.medical_nlp = medical_nlp
        self.contradiction_threshold = contradiction_threshold
        self.enable_rule_branch = bool(enable_rule_branch)
        self.rule_confidence_cap = max(0.0, min(1.0, float(rule_confidence_cap)))
        self.nli_only_mode = bool(nli_only_mode)

    def detect(self, text: str) -> List[Anomaly]:
        """
        执行检测：提取实体 → RAG 检索 → NLI 判断 → 生成证据链。
        规则示例保证无模型时可测；真实 BioMistral 时还会用 NLI 比对文本片段与 RAG 内容。
        """
        anomalies: List[Anomaly] = []
        # 1) 实体提取（Stub 常返回空，真实 BioMistral 会返回实体）
        entities = self.medical_nlp.extract_entities(text)
        query = text
        if entities:
            query = " ".join(entities)
        # 2) RAG 检索（优先标准化 SNOMED/ICD，再补充自由文本检索）
        rag_result = self._retrieve_with_standardized_priority(query)
        evidence_chain = self._chunks_to_evidence(rag_result.chunks)
        if rag_result.insufficient_results:
            if not rag_result.chunks:
                logger.warning("语义矛盾检测：RAG 无可用片段，置信度将受影响")
            elif chunks_have_rag_relevance_fallback(rag_result.chunks):
                logger.warning("语义矛盾检测：RAG 含弱相关回填证据（未达相关性阈值），置信度将受影响")
            elif len(rag_result.chunks) < 3:
                logger.warning("语义矛盾检测：RAG 有效片段条数不足，置信度将受影响")
            else:
                logger.warning("语义矛盾检测：RAG 部分子查询证据不足或相关性偏低，置信度将受影响")
        # 3) 规则示例：典型矛盾对（可通过 experiment mode 关闭）
        if self.enable_rule_branch and not self.nli_only_mode:
            for left_pat, right_pat in RULE_BASED_PAIRS:
                if re.search(left_pat, text) and re.search(right_pat, text):
                    start = 0
                    end = min(50, len(text))
                    rule_conf = 0.7 if rag_result.chunks else 0.5
                    rule_conf = min(rule_conf, self.rule_confidence_cap)
                    anomalies.append(
                        Anomaly(
                            type="semantic_contradiction",
                            location={"start": start, "end": end},
                            description=f"报告中存在语义矛盾（规则匹配：{left_pat} 与 {right_pat}）",
                            confidence=rule_conf,
                            evidence_chain=evidence_chain,
                            metadata={"rule": "rule_based_pair", "source": "rule"},
                        )
                    )
                    break
        # 4) NLI 分支：文本片段与 RAG 知识比对，真实 BioMistral 时生效（Stub 的 nli 恒为 0）
        segments = _split_segments(text)
        for seg in segments:
            for chunk in rag_result.chunks[:3]:
                score = self.medical_nlp.nli_contradiction(seg, chunk.content)
                if score >= self.contradiction_threshold:
                    anomalies.append(
                        Anomaly(
                            type="semantic_contradiction",
                            location={"start": 0, "end": min(len(seg), len(text))},
                            description="报告中存在与知识库矛盾的表述（NLI 判定）",
                            confidence=float(score),
                            evidence_chain=evidence_chain,
                            metadata={"source": "nli", "segment": seg[:100]},
                        )
                    )
                    return anomalies
        return anomalies

    def _chunks_to_evidence(self, chunks: List[KnowledgeChunk]) -> List[Evidence]:
        return [c.to_evidence() for c in chunks]

    def _retrieve_with_standardized_priority(self, query: str) -> RetrievalResult:
        chunks: List[KnowledgeChunk] = []
        insufficient = False
        seen = set()

        for m in ANOMALY_TYPE_MEDICAL_MAPPING.get("semantic_contradiction", []):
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
