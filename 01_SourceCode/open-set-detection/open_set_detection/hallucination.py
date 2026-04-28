# 可选幻觉维度（FR-015）：五类类型常量、校验与结果合并
#
# 与 VERITAS 类「忠实度 / 可验证性」评测框架的概念对齐（本模块不绑定某一具体论文或服务实现）：
# - contradiction_with_evidence：与检索或证据链明示事实冲突（证据违背 / grounding failure）
# - unsupported_claim：检索上下文无法支撑的外在断言（无据编造 / extrinsic）
# - intrinsic_inconsistency：同一输出内部逻辑或陈述自相矛盾（intrinsic）
# - irrelevant_or_off_topic：偏离异常类型、任务或临床上下文的无关内容（relevance）
# - temporal_or_source_mismatch：时效、版本、来源或引用与上下文不一致（provenance / temporal）
#
# 调用方通过 options["hallucination_assess"] 注入评估逻辑；未注入时即使开启开关也不输出幻觉字段。

from __future__ import annotations

from typing import Any, Callable

from open_set_detection.config import RuntimeConfig

# 五类幻觉的合法 type 字符串（与 data-model §2 hallucination_type 对齐）
HALLUCINATION_TYPES: frozenset[str] = frozenset(
    {
        "contradiction_with_evidence",
        "unsupported_claim",
        "intrinsic_inconsistency",
        "irrelevant_or_off_topic",
        "temporal_or_source_mismatch",
    }
)

HallucinationAssessor = Callable[..., dict[str, Any] | None]


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def validate_hallucination_type(s: str | None) -> str | None:
    """若 s 为合法五类之一则返回原字符串，否则返回 None（非法取值不写入结果）。"""
    if s is None or not isinstance(s, str):
        return None
    t = s.strip()
    if t in HALLUCINATION_TYPES:
        return t
    return None


def _normalize_fidelity(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return _clamp01(float(v))
    return None


def merge_hallucination_into_result(
    result: dict[str, Any],
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    将 payload 中的 hallucination_type / hallucination_fidelity 校验后合并进结果副本。
    非法 type 省略；fidelity 无法解析则省略。
    """
    out = dict(result)
    if not payload:
        return out
    t = validate_hallucination_type(payload.get("hallucination_type"))
    f = _normalize_fidelity(payload.get("hallucination_fidelity"))
    if t is not None:
        out["hallucination_type"] = t
    if f is not None:
        out["hallucination_fidelity"] = f
    return out


def _coerce_enable_flag(v: Any) -> bool | None:
    """显式 True/False；无法识别时返回 None（表示未指定）。"""
    if v is True:
        return True
    if v is False:
        return False
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
    return None


def is_hallucination_enabled(
    options: dict[str, Any],
    runtime: RuntimeConfig | None = None,
) -> bool:
    """
    是否启用幻觉维度输出。options["enable_hallucination"] 优先于 RuntimeConfig.hallucination_enabled。
    """
    if "enable_hallucination" in options:
        coerced = _coerce_enable_flag(options.get("enable_hallucination"))
        if coerced is not None:
            return coerced
    cfg = runtime or RuntimeConfig.from_env()
    return bool(cfg.hallucination_enabled)


def run_hallucination_assess(
    assess: HallucinationAssessor | None,
    *,
    validated_upstream: dict[str, Any],
    open_set_result: dict[str, Any],
    options: dict[str, Any],
) -> dict[str, Any] | None:
    """调用注入的 assessor；非可调用或异常时返回 None（不修改开放集主结果）。"""
    if assess is None or not callable(assess):
        return None
    try:
        raw = assess(validated_upstream, open_set_result, options)
    except Exception:
        return None
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return None
    return raw
