# 开放集判定核心（T009-T010, T013-T014）
# 输入为已校验的上游结果，输出 label/confidence/ood_score；入口处调用 T004 校验
#
# 判定要点：
# - 先将上游 confidence clamp 到 [0,1] 得 c0；可选从 evidence_chain 中 dict 项的 relevance 取均值，
#   按 c_eff = clamp(c0 + w * (r_bar - 0.5)) 做有界增强（无 relevance 时 r_bar 视为 0.5，不偏移）。
# - known/unknown：c_eff >= tau（tau 来自 RuntimeConfig / 环境变量 OPEN_SET_KNOWN_THRESHOLD）。
# - ood_score：与 c_eff 单调负相关，避免死用 1−confidence。对 u=1−c_eff 在 u0=0.5 处分段幂曲线且连续：
#   u >= u0 时 ood = u^(1/gamma)（低置信、u 大，相对线性放大）；u < u0 时 ood = B * u^gamma，B = u0^(1/gamma − gamma)
#   （高置信、u 小，相对线性压缩）。gamma 默认 1.5，来自 OPEN_SET_OOD_GAMMA。
# - 返回的 confidence 仍为上游原始 float；c_eff / 曲线参数写入 evidence_chain 末条供可解释性。

from __future__ import annotations

from typing import Any

from open_set_detection.config import RuntimeConfig
from open_set_detection.errors import UpstreamSchemaError
from open_set_detection.schemas import open_set_result, validate_upstream_input

# 分段曲线结点（u = 1 − c_eff）；固定为 0.5 使实现简单且可单测
_OOD_U_KNOT = 0.5


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _evidence_relevance_mean(evidence_chain: list[Any]) -> float | None:
    """从证据链中提取 dict 项的 relevance 数值均值；无则 None。"""
    vals: list[float] = []
    for item in evidence_chain:
        if isinstance(item, dict) and "relevance" in item:
            v = item["relevance"]
            if isinstance(v, (int, float)):
                vals.append(float(v))
    if not vals:
        return None
    return sum(vals) / len(vals)


def effective_confidence(
    c0: float,
    evidence_chain: list[Any],
    evidence_weight: float,
) -> tuple[float, float | None]:
    """
    有效置信度 c_eff 与 relevance 均值 r_bar。
    c0 建议已为 [0,1] clamp；evidence_weight 为 w。
    """
    c0b = _clamp01(c0)
    w = _clamp01(evidence_weight)
    r_bar = _evidence_relevance_mean(evidence_chain)
    adj_source = r_bar if r_bar is not None else 0.5
    c_eff = _clamp01(c0b + w * (adj_source - 0.5))
    return c_eff, r_bar


def ood_score_from_effective_confidence(c_eff: float, gamma: float) -> float:
    """
    由 c_eff 计算 ood_score ∈ [0,1]，随 c_eff 增大严格（弱）单调不增。
    使用 u=1−c_eff 在 u0=_OOD_U_KNOT 处的连续分段幂映射，非简单的 1−confidence。
    """
    g = max(float(gamma), 1e-9)
    c = _clamp01(c_eff)
    u = 1.0 - c
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    inv_g = 1.0 / g
    u0 = _OOD_U_KNOT
    if u >= u0:
        return float(_clamp01(u**inv_g))
    b = u0 ** (inv_g - g)
    return float(_clamp01(b * (u**g)))


def _core_detect(
    validated_upstream: dict[str, Any],
    evidence_extra: list[Any],
    *,
    runtime: RuntimeConfig | None = None,
) -> dict[str, Any]:
    """核心判定：已知/未知、OOD；输出 confidence 保持上游原值。"""
    cfg = runtime or RuntimeConfig.from_env()
    confidence_raw = float(validated_upstream.get("confidence", 0.0))
    upstream_chain = list(validated_upstream.get("evidence_chain") or [])

    c0 = _clamp01(confidence_raw)
    chain_for_eff = list(upstream_chain) + list(evidence_extra)
    c_eff, r_bar = effective_confidence(
        c0, chain_for_eff, cfg.evidence_weight
    )
    tau = cfg.known_threshold
    gamma = cfg.ood_gamma
    label = "known" if c_eff >= tau else "unknown"
    ood = ood_score_from_effective_confidence(c_eff, gamma)

    explain: dict[str, Any] = {
        "source": "open_set_detector",
        "c0": c0,
        "c_eff": c_eff,
        "relevance_bar": r_bar,
        "known_threshold": tau,
        "ood_gamma": gamma,
        "ood_u_knot": _OOD_U_KNOT,
        "ood_curve": "piecewise_power_continuous",
    }
    evidence_chain = list(upstream_chain) + list(evidence_extra) + [explain]

    return open_set_result(
        label=label,
        confidence=confidence_raw,
        evidence_chain=evidence_chain,
        ood_score=ood,
        knowledge_refs=[],
    )


def finalize_open_set_for_raad(
    confidence_upstream_raw: float,
    calibrated_base: float,
    upstream_evidence_only: list[Any],
    raad_evidence_extra: list[Any],
    knowledge_refs: list[Any],
    *,
    runtime: RuntimeConfig | None = None,
) -> dict[str, Any]:
    """
    RAAD-LLM 路径的最终开放集输出：以融合后的 calibrated_base 为起点，
    仅用上链证据链对 c_eff 做有界调整（与 effective_confidence 一致）；
    返回的 confidence 仍为上游原始值。
    """
    cfg = runtime or RuntimeConfig.from_env()
    c_upstream = float(confidence_upstream_raw)
    c0_upstream = _clamp01(c_upstream)
    c_cal = _clamp01(float(calibrated_base))
    c_eff, r_bar = effective_confidence(
        c_cal, list(upstream_evidence_only), cfg.evidence_weight
    )
    tau = cfg.known_threshold
    gamma = cfg.ood_gamma
    label = "known" if c_eff >= tau else "unknown"
    ood = ood_score_from_effective_confidence(c_eff, gamma)
    explain: dict[str, Any] = {
        "source": "open_set_detector",
        "c0_upstream": c0_upstream,
        "calibrated_base": c_cal,
        "c_eff": c_eff,
        "relevance_bar": r_bar,
        "known_threshold": tau,
        "ood_gamma": gamma,
        "ood_u_knot": _OOD_U_KNOT,
        "ood_curve": "piecewise_power_continuous",
        "path": "raad_llm",
    }
    evidence_chain = (
        list(upstream_evidence_only)
        + list(raad_evidence_extra)
        + [explain]
    )
    return open_set_result(
        label=label,
        confidence=c_upstream,
        evidence_chain=evidence_chain,
        ood_score=ood,
        knowledge_refs=list(knowledge_refs),
    )


def text_path_detect(
    validated_upstream: dict[str, Any],
    *,
    runtime: RuntimeConfig | None = None,
) -> dict[str, Any]:
    """仅文本路径：核心开放集判定（RAG+LLM 见 zeroshot / raad_llm 模式）。"""
    return _core_detect(validated_upstream, [], runtime=runtime)


def temporal_semantic_path_detect(
    validated_upstream: dict[str, Any],
    *,
    runtime: RuntimeConfig | None = None,
) -> dict[str, Any]:
    """时序+语义路径：与文本路径共享核心；完整 RAAD-LLM 见 raad_llm 模块。"""
    return _core_detect(validated_upstream, [], runtime=runtime)


def detect(
    upstream_result: dict[str, Any],
    *,
    use_text_path: bool = True,
    runtime: RuntimeConfig | None = None,
) -> dict[str, Any] | UpstreamSchemaError:
    """
    开放集检测入口。先校验上游输入（T010），失败返回 UpstreamSchemaError；
    成功则执行判定并返回开放集结果。
    """
    validated = validate_upstream_input(upstream_result)
    if isinstance(validated, UpstreamSchemaError):
        return validated
    if use_text_path:
        return text_path_detect(validated, runtime=runtime)
    return temporal_semantic_path_detect(validated, runtime=runtime)
