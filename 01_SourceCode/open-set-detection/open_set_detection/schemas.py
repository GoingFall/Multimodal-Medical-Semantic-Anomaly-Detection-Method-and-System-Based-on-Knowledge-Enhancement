# 与上游契约及开放集输出对应的数据结构（T004, T005）
# 校验必填与类型，失败时返回明确错误（reason, field/schema_info），不降级、不透传

from typing import Any

from open_set_detection.errors import UpstreamSchemaError
from open_set_detection.hallucination import validate_hallucination_type


# --- 上游输入（contracts/upstream-input.md）---

def validate_upstream_input(data: dict[str, Any]) -> dict[str, Any] | UpstreamSchemaError:
    """
    校验上游输入与契约一致。
    返回校验后的 dict 或 UpstreamSchemaError（含 reason, field, schema_info）。
    """
    if not isinstance(data, dict):
        return UpstreamSchemaError(
            reason="upstream result must be a dict",
            field=None,
            schema_info={"expected": "dict", "got": type(data).__name__},
        )

    # anomaly_type: string 必填
    if "anomaly_type" not in data:
        return UpstreamSchemaError(
            reason="missing required field: anomaly_type",
            field="anomaly_type",
            schema_info={"required": True, "type": "string"},
        )
    if not isinstance(data["anomaly_type"], str):
        return UpstreamSchemaError(
            reason="anomaly_type must be string",
            field="anomaly_type",
            schema_info={"expected": "string", "got": type(data["anomaly_type"]).__name__},
        )

    # confidence: number 必填
    if "confidence" not in data:
        return UpstreamSchemaError(
            reason="missing required field: confidence",
            field="confidence",
            schema_info={"required": True, "type": "number"},
        )
    val = data["confidence"]
    if not isinstance(val, (int, float)):
        return UpstreamSchemaError(
            reason="confidence must be number",
            field="confidence",
            schema_info={"expected": "number", "got": type(val).__name__},
        )

    # location: string | object 依上游约定，不强制类型
    if "location" in data:
        loc = data["location"]
        if not isinstance(loc, (str, dict)):
            return UpstreamSchemaError(
                reason="location must be string or object",
                field="location",
                schema_info={"expected": "string|object", "got": type(loc).__name__},
            )

    # evidence_chain: array 可选
    if "evidence_chain" in data:
        ec = data["evidence_chain"]
        if not isinstance(ec, list):
            return UpstreamSchemaError(
                reason="evidence_chain must be array",
                field="evidence_chain",
                schema_info={"expected": "array", "got": type(ec).__name__},
            )

    # score: number 可选
    if "score" in data:
        s = data["score"]
        if not isinstance(s, (int, float)):
            return UpstreamSchemaError(
                reason="score must be number",
                field="score",
                schema_info={"expected": "number", "got": type(s).__name__},
            )

    return {
        "anomaly_type": data["anomaly_type"],
        "location": data.get("location"),
        "confidence": float(data["confidence"]),
        "evidence_chain": data.get("evidence_chain") if data.get("evidence_chain") is not None else [],
        "score": float(data["score"]) if "score" in data and data["score"] is not None else None,
    }


# --- 开放集检测结果（data-model §2）---

def open_set_result(
    label: str,
    confidence: float,
    evidence_chain: list[Any],
    ood_score: float | None = None,
    knowledge_refs: list[Any] | None = None,
    hallucination_type: str | None = None,
    hallucination_fidelity: float | None = None,
) -> dict[str, Any]:
    """构建符合 data-model 的开放集检测结果。"""
    out: dict[str, Any] = {
        "label": label,
        "confidence": confidence,
        "evidence_chain": evidence_chain,
        "ood_score": ood_score,
        "knowledge_refs": knowledge_refs if knowledge_refs is not None else [],
    }
    ht = validate_hallucination_type(hallucination_type)
    if ht is not None:
        out["hallucination_type"] = ht
    if hallucination_fidelity is not None and isinstance(hallucination_fidelity, (int, float)):
        fv = float(hallucination_fidelity)
        if 0.0 <= fv <= 1.0:
            out["hallucination_fidelity"] = fv
    return out
