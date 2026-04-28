"""
统一检测输出 Envelope（契约对齐 specs/001-baseline-spec/data-model.md）。
双轨：保留 AnomalyDetectionResult，通过 from_legacy / legacy_from_anomalies 转换。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from fine_grained_anomaly.models.schemas import Anomaly, AnomalyDetectionResult, Evidence


def _evidence_to_dict(e: Evidence) -> Dict[str, Any]:
    return {
        "source": e.source,
        "content": e.content,
        "relevance": e.relevance,
        "metadata": dict(e.metadata),
    }


def anomaly_to_item(a: Anomaly) -> Dict[str, Any]:
    """契约 AnomalyItem：含 hit（列表内条目视为命中）。"""
    return {
        "type": a.type,
        "hit": True,
        "location": dict(a.location) if a.location else None,
        "description": a.description,
        "confidence": a.confidence,
        "evidence_chain": [_evidence_to_dict(ev) for ev in a.evidence_chain],
        "metadata": dict(a.metadata),
    }


@dataclass
class DetectionEnvelope:
    """对外统一结构：成功/失败/降级字段齐全。"""

    schema_version: str = "1.0"
    status: str = "ok"  # ok | degraded | error
    reason_code: str = ""
    reason_message: str = ""
    degradation_flags: List[str] = field(default_factory=list)
    insufficient_knowledge: bool = False
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    overall_confidence: float = 0.0
    processing_time_ms: int = 0
    cross_modal: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in ("ok", "degraded", "error"):
            raise ValueError("status 必须为 ok|degraded|error")
        if not 0.0 <= self.overall_confidence <= 1.0:
            raise ValueError("overall_confidence 必须在 [0,1]")
        if self.processing_time_ms < 0:
            raise ValueError("processing_time_ms 不能为负")
        if self.status != "ok" and (not self.reason_code or not self.reason_message):
            raise ValueError("degraded/error 时 reason_code 与 reason_message 必填")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def from_legacy(
    legacy: AnomalyDetectionResult,
    *,
    status: str = "ok",
    reason_code: str = "",
    reason_message: str = "",
    degradation_flags: Optional[List[str]] = None,
    insufficient_knowledge: bool = False,
    cross_modal: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> DetectionEnvelope:
    """将旧聚合结果转为 Envelope（不改变 anomalies 语义）。"""
    if status == "ok":
        rc, rm = "", ""
    else:
        rc, rm = reason_code, reason_message
        if not rc or not rm:
            raise ValueError("非 ok 状态必须提供 reason_code/reason_message")
    meta = dict(legacy.metadata)
    if extra_metadata:
        meta.update(extra_metadata)
    return DetectionEnvelope(
        status=status,
        reason_code=rc,
        reason_message=rm,
        degradation_flags=list(degradation_flags or []),
        insufficient_knowledge=insufficient_knowledge,
        anomalies=[anomaly_to_item(a) for a in legacy.anomalies],
        overall_confidence=legacy.overall_confidence,
        processing_time_ms=legacy.processing_time_ms,
        cross_modal=cross_modal,
        metadata=meta,
    )


def legacy_from_anomalies(
    anomalies: List[Anomaly],
    processing_time_ms: int = 0,
    metadata: Optional[Dict[str, Any]] = None,
) -> AnomalyDetectionResult:
    oc = max((a.confidence for a in anomalies), default=0.0)
    return AnomalyDetectionResult(
        anomalies=list(anomalies),
        overall_confidence=float(oc),
        processing_time_ms=processing_time_ms,
        metadata=dict(metadata or {}),
    )
