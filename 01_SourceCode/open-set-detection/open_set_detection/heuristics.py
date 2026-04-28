"""
开放集占位启发式：与 detector / zero_shot / RAAD-LLM 路径共用，便于 tasks.md:14 统一行为。

规则：将上游 confidence 限幅到 [0,1]；label = known 当且仅当限幅后 confidence >= 0.5；
ood_score = 1 - confidence_clamped。后续可替换为学习式 OOD，接口保持不变。
"""

from __future__ import annotations

# 与 zeroshot_fewshot / raad_llm 历史约定一致
KNOWN_CONFIDENCE_THRESHOLD = 0.5


def clamp_unit_interval(value: float) -> float:
    """将标量限制在闭区间 [0.0, 1.0]。"""
    return min(max(float(value), 0.0), 1.0)


def label_ood_from_upstream_confidence(confidence_raw: float) -> tuple[str, float, float]:
    """
    由原始上游 confidence 得到 (label, confidence_clamped, ood_score)。

    Returns:
        label: "known" | "unknown"
        confidence_clamped: [0,1]
        ood_score: 1 - confidence_clamped
    """
    c = clamp_unit_interval(confidence_raw)
    label = "known" if c >= KNOWN_CONFIDENCE_THRESHOLD else "unknown"
    ood_score = 1.0 - c
    return label, c, ood_score
