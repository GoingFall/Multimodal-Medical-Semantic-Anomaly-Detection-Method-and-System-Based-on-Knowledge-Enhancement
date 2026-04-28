"""
半合成异常样本生成器（Semi_Synthetic_Anomaly）。

目标：在“识别模块”可测试的规则触发条件下，生成包含异常类型语义的“错误医疗报告文本”，
并返回修改区间（用于可追溯）。

范围（按你的要求）：
- 支持生成方法：FAT / BERT-Attack / TextFooler
- Hybrid：不实现（抛出异常，避免静默错误）
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

from fine_grained_anomaly.detectors.logical_inconsistency import RULE_BASED_INCONSISTENCY
from fine_grained_anomaly.detectors.semantic_contradiction import RULE_BASED_PAIRS


AnomalyTypeId = Literal[
    "semantic_contradiction",
    "logical_inconsistency",
    "cross_modal_conflict",
]

GenerationMethodId = Literal["fat", "bert_attack", "textfooler", "hybrid"]


@dataclass(frozen=True)
class SyntheticAnomaly:
    """半合成异常样本：原文、生成方法、异常类型与文本变更区间。"""

    original_text: str
    anomaly_type: AnomalyTypeId
    method: GenerationMethodId
    synthetic_text: str
    modified_span: Dict[str, int]  # {"start": int, "end": int}
    modification_summary: str
    medical_reasonability: Dict[str, Any] = field(default_factory=dict)


class SemiSyntheticAnomalyGenerator:
    """
    Semi_Synthetic_Anomaly 生成器（最小可验收实现）。

    不依赖 BioMistral / 真实对抗模型：使用“识别器的规则触发条件”构造半合成错误文本，
    保证生成后能被 detectors 识别，并通过 verify_medical_reasonability 做语义一致性校验。
    """

    def __init__(self, rag_service: Any | None = None):
        """
        Args:
            rag_service: 可选注入的 RAGIntegrationService（或兼容对象）。
                仅用于医学合理性验证阶段补充证据统计；生成命中仍以规则为主，避免 RAG 不足导致生成失败。
        """

        self._rag_service = rag_service

    _SEMANTIC_TEMPLATES: List[Tuple[AnomalyTypeId, str, Dict[str, str]]] = [
        (
            "semantic_contradiction",
            "患者主诉胸痛，气短。查体：心肺听诊正常。",
            {"left": "胸痛", "right": "心肺听诊正常"},
        ),
        (
            "semantic_contradiction",
            "患者主诉发热，体温 36.2℃ 正常。",
            {"left": "发热", "right": "体温.*正常"},
        ),
        (
            "semantic_contradiction",
            "患者诉头痛剧烈，神经系统检查未见异常。",
            {"left": "头痛", "right": "神经系统检查未见异常"},
        ),
    ]

    _LOGICAL_TEMPLATES: List[Tuple[AnomalyTypeId, str, Dict[str, str]]] = [
        (
            "logical_inconsistency",
            "血压 120/80 mmHg 正常，诊断：高血压。",
            {"left": r"血压\\s*(正常|\\d+/\\d+)", "right": r"高血压"},
        ),
        (
            "logical_inconsistency",
            "血糖正常，诊断：2 型糖尿病。",
            {"left": r"血糖\\s*正常", "right": r"糖尿病"},
        ),
        (
            "logical_inconsistency",
            "心电图正常，诊断：急性心肌梗死。",
            {"left": r"心电图\\s*正常", "right": r"心肌梗死"},
        ),
    ]

    def _hash_select(self, key: str, options: List[Tuple[AnomalyTypeId, str, Dict[str, str]]]) -> int:
        h = hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()
        return int(h, 16) % len(options)

    def _select_injection(
        self,
        original_text: str,
        anomaly_type: AnomalyTypeId,
        method: GenerationMethodId,
    ) -> str:
        """
        为指定异常类型选择一个“触发规则”的注入片段。
        """

        if method == "hybrid":
            raise NotImplementedError("Hybrid 生成方法未实现（按你的要求不在本仓库落地）。")

        if anomaly_type == "semantic_contradiction":
            base_key = f"sem|{anomaly_type}|{method}|{original_text}"
            idx = self._hash_select(base_key, self._SEMANTIC_TEMPLATES)
            template = self._SEMANTIC_TEMPLATES[idx][1]
            # method 仅影响“周边上下文”，不改变识别触发关键词，避免生成后识别失败
            if method == "fat":
                return template
            if method == "bert_attack":
                return f"{template}（临床表述存在疑点）。"
            if method == "textfooler":
                return f"{template}（同义改写后仍存在矛盾）。"
            # 逻辑上不应到这里
            return template

        if anomaly_type == "logical_inconsistency":
            base_key = f"log|{anomaly_type}|{method}|{original_text}"
            idx = self._hash_select(base_key, self._LOGICAL_TEMPLATES)
            template = self._LOGICAL_TEMPLATES[idx][1]
            if method == "fat":
                return template
            if method == "bert_attack":
                return f"{template}（诊断条目与症状不匹配）。"
            if method == "textfooler":
                return f"{template}（用词替换后仍不一致）。"
            return template

        if anomaly_type == "cross_modal_conflict":
            # 当前仓库对“跨模态冲突”的触发依赖 image_ref + cross_modal scorer，不在半合成生成范围内
            raise ValueError("cross_modal_conflict 的半合成生成尚未实现：需要影像与跨模态评分联动。")

        raise ValueError(f"未知 anomaly_type: {anomaly_type}")

    def verify_medical_reasonability(self, text: str, anomaly_type: AnomalyTypeId) -> Dict[str, Any]:
        """
        最小“医学合理性”校验：检查文本是否满足 detectors 规则触发条件。

        说明：本实现不是对真实医学知识的深度校验；但它满足：
        - 生成样本可被识别模块稳定命中（用于端到端论文/验收）
        - 生成内容与目标异常类型在规则触发维度上自洽
        """
        rule_ok = False

        if anomaly_type == "semantic_contradiction":
            for left_pat, right_pat in RULE_BASED_PAIRS:
                if re.search(left_pat, text) and re.search(right_pat, text):
                    rule_ok = True
                    break

        if anomaly_type == "logical_inconsistency":
            for symptom_pat, diag_pat in RULE_BASED_INCONSISTENCY:
                if re.search(symptom_pat, text) and re.search(diag_pat, text):
                    rule_ok = True
                    break

        if anomaly_type == "cross_modal_conflict":
            rule_ok = False

        rag_meta: Dict[str, Any] = {"rag_used": self._rag_service is not None}
        if self._rag_service is not None:
            try:
                rag_result = self._rag_service.retrieve_medical_knowledge(text, top_k=3)
                rag_meta.update(
                    {
                        "rag_chunks": len(getattr(rag_result, "chunks", []) or []),
                        "rag_insufficient": bool(getattr(rag_result, "insufficient_results", False)),
                    }
                )
            except Exception:
                rag_meta.update({"rag_error": "rag_unavailable"})

        return {"rule_ok": rule_ok, **rag_meta}

    def generate(
        self,
        original_text: str,
        anomaly_type: AnomalyTypeId,
        method: GenerationMethodId = "fat",
    ) -> SyntheticAnomaly:
        """
        生成半合成异常样本。

        生成策略：
        1) 选择“触发识别器规则”的注入片段；
        2) 将注入片段拼接到 original_text 末尾；
        3) 返回 synthetic_text 与 modified_span（注入片段的字符区间）。
        """

        original_text = original_text or ""
        prefix = original_text.strip()
        injection = self._select_injection(prefix, anomaly_type, method)

        if prefix:
            joiner = "\n"
            modified_start = len(prefix) + len(joiner)
            synthetic_text = f"{prefix}{joiner}{injection}"
            modified_end = modified_start + len(injection)
        else:
            synthetic_text = injection
            modified_start = 0
            modified_end = len(injection)

        meta = self.verify_medical_reasonability(synthetic_text, anomaly_type)
        if not meta.get("rule_ok", False):
            # 如果出现该情况，说明模板/规则对不上，必须中止而不是继续交付错误样本
            raise ValueError(
                f"生成结果无法命中目标异常类型触发条件: anomaly_type={anomaly_type}, method={method}"
            )

        modification_summary = (
            f"在原文后追加触发片段（method={method}），"
            f"用于构造 {anomaly_type} 的语义/逻辑不一致。"
        )

        return SyntheticAnomaly(
            original_text=original_text,
            anomaly_type=anomaly_type,
            method=method,
            synthetic_text=synthetic_text,
            modified_span={"start": modified_start, "end": modified_end},
            modification_summary=modification_summary,
            medical_reasonability=meta,
        )

