"""
BioMistral 占位接口与 Stub 实现。
检测器仅依赖本协议；有算力后由任务 2.3 提供真实实现并注入。需求：2.2, 10.1, 10.4；tasks 2.3 跳过。
"""
from typing import List, Protocol, Tuple


class MedicalNLPProtocol(Protocol):
    """医疗实体/关系/NLI 接口，与 BioMistral 能力对齐。"""

    def extract_entities(self, text: str) -> List[str]:
        """从文本中提取医学实体（症状、体征、诊断等）。"""
        ...

    def extract_symptoms_diagnosis(self, text: str) -> Tuple[List[str], List[str]]:
        """提取症状列表与诊断列表，供逻辑不一致检测使用。"""
        ...

    def nli_contradiction(self, sent1: str, sent2: str) -> float:
        """NLI 矛盾分数 [0, 1]，越高表示两句越矛盾。"""
        ...

    def verify_logical_consistency(self, text: str, evidence: List[str]) -> bool:
        """根据 RAG 证据校验文本逻辑一致性；返回 True 表示存在逻辑冲突。"""
        ...


class MedicalNLPStub:
    """占位实现：不加载模型；症状/诊断用轻量规则抽取以支持 Kùzu 路径（见 kg_text_heuristics）。"""

    def extract_entities(self, text: str) -> List[str]:
        return []

    def extract_symptoms_diagnosis(self, text: str) -> Tuple[List[str], List[str]]:
        from fine_grained_anomaly.ml.kg_text_heuristics import (
            extract_symptoms_diagnosis_heuristic,
        )

        return extract_symptoms_diagnosis_heuristic(text)

    def nli_contradiction(self, sent1: str, sent2: str) -> float:
        return 0.0

    def verify_logical_consistency(self, text: str, evidence: List[str]) -> bool:
        return False
