"""
解释生成器。

当前阶段（MVP）提供 evidence-only 解释：
- 基于 `envelope["anomalies"][]` 的 `description` + `evidence_chain` 拼装解释文本与结构化 evidence_sources。
- 后续在 explain-generator-biomistral 待办中升级：如 BioMistral 可用，生成自然语言解释并融合医学概念映射。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fine_grained_anomaly.anomaly_types.registry import ANOMALY_TYPE_MEDICAL_MAPPING


def evidence_only_explain(envelope_dict: Dict[str, Any], *, detail_level: str = "medium") -> List[Dict[str, Any]]:
    anomalies: List[Dict[str, Any]] = list(envelope_dict.get("anomalies") or [])
    explanations: List[Dict[str, Any]] = []

    for item in anomalies:
        atype = str(item.get("type") or "")
        hit = bool(item.get("hit"))
        confidence = float(item.get("confidence") or 0.0)
        description = str(item.get("description") or "")
        evidence_chain = list(item.get("evidence_chain") or [])

        evidence_sources: List[Dict[str, Any]] = []
        reasoning_steps: List[str] = []
        if evidence_chain:
            reasoning_steps.append("根据证据链进行一致性推断")
            for ev in evidence_chain:
                evidence_sources.append(
                    {
                        "type": ev.get("source"),
                        "content": ev.get("content"),
                        "relevance": ev.get("relevance"),
                        "metadata": ev.get("metadata") or {},
                    }
                )
        else:
            reasoning_steps.append("未获取到可用证据链（可能处于检索不足或降级路径）")

        mapped_concepts = ANOMALY_TYPE_MEDICAL_MAPPING.get(atype, [])

        explanation_text = description
        if mapped_concepts:
            concepts_preview = ", ".join(
                [f"{c.get('system')}:{c.get('code')}" for c in mapped_concepts if c.get("system") and c.get("code")][:3]
            )
            explanation_text = f"{description}（相关医学概念：{concepts_preview}）"

        explanations.append(
            {
                "type": atype,
                "hit": hit,
                "confidence": confidence,
                "explanation": explanation_text,
                "evidence_sources": evidence_sources,
                "reasoning_steps": reasoning_steps,
                "medical_concepts": mapped_concepts,
            }
        )

    return explanations


def biomistral_explain(
    envelope_dict: Dict[str, Any],
    *,
    medical_nlp: Any,
    detail_level: str = "medium",
) -> List[Dict[str, Any]]:
    """
    BioMistral 自然语言解释（尽力而为）。

    若 medical_nlp 不包含可用生成接口或生成失败，则调用方应降级到 evidence-only。
    """

    anomalies: List[Dict[str, Any]] = list(envelope_dict.get("anomalies") or [])
    if not hasattr(medical_nlp, "_generate"):
        return evidence_only_explain(envelope_dict, detail_level=detail_level)

    explanations: List[Dict[str, Any]] = []
    for item in anomalies:
        atype = str(item.get("type") or "")
        hit = bool(item.get("hit"))
        confidence = float(item.get("confidence") or 0.0)
        description = str(item.get("description") or "")
        evidence_chain = list(item.get("evidence_chain") or [])

        # Evidence 展开成 prompt 可读片段，避免泄露原始医疗文本
        evidence_texts: List[str] = []
        evidence_sources: List[Dict[str, Any]] = []
        for ev in evidence_chain:
            evidence_texts.append(f"[{ev.get('source')}|rel={ev.get('relevance')}] {ev.get('content')}")
            evidence_sources.append(
                {
                    "type": ev.get("source"),
                    "content": ev.get("content"),
                    "relevance": ev.get("relevance"),
                    "metadata": ev.get("metadata") or {},
                }
            )

        mapped_concepts = ANOMALY_TYPE_MEDICAL_MAPPING.get(atype, [])
        concept_preview = ", ".join(
            [f"{c.get('system')}:{c.get('code')}" for c in mapped_concepts if c.get("system") and c.get("code")][:3]
        )

        prompt = (
            "你是医疗文本异常检测助手。请根据输入的异常描述与证据链，生成中文、可解释且可追溯的解释。\n"
            f"异常类型: {atype}\n"
            f"description: {description}\n"
            f"医疗概念映射(可用于术语引用): {concept_preview}\n"
            f"证据链(evidence_chain)如下：\n" + "\n".join(evidence_texts) + "\n"
            "要求：\n"
            "- 先概述异常原因（1-2 句）\n"
            "- 再列出与证据链对应的要点（3-5 条短句）\n"
            "- 最后给出置信度（confidence=0-1）及不确定性来源（如检索不足）\n"
            "不要输出任何原始患者个人隐私信息。"
        )

        try:
            # _generate 是 BioMistralNLP 中的受保护方法；这里尽力调用
            gen_text = medical_nlp._generate(prompt, max_new_tokens=180, temperature=0.3)  # type: ignore[attr-defined]
            gen_text = str(gen_text).strip()
        except Exception:
            # 任何生成失败都降级
            gen_text = ""

        if not gen_text:
            explanations.extend(evidence_only_explain(envelope_dict, detail_level=detail_level))
            break

        reasoning_steps = ["根据描述与证据链生成自然语言解释"]
        if evidence_texts:
            reasoning_steps.append(f"证据条目数={len(evidence_texts)}")
        if detail_level == "high":
            reasoning_steps.append("detail_level=high：尽量展开要点")

        explanations.append(
            {
                "type": atype,
                "hit": hit,
                "confidence": confidence,
                "explanation": gen_text,
                "evidence_sources": evidence_sources,
                "reasoning_steps": reasoning_steps,
                "medical_concepts": mapped_concepts,
            }
        )

    # 若中途降级 explanations 可能被 extend，兜底
    if not explanations:
        explanations = evidence_only_explain(envelope_dict, detail_level=detail_level)
    return explanations

