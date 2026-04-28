"""
API 入口的请求/响应结构（lib-only）。

说明：
- 本仓库不直接提供 FastAPI 服务实现；这些 schema 用于外部服务（或你后续的 FastAPI wrapper）映射请求字段。
- 说明文档端点契约参考 docs/spec.md 中 /api/anomaly/detect、/api/anomaly/types、/api/anomaly/explain。
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class AnomalyDetectRequest(BaseModel):
    """检测请求。"""

    text: str
    image_ref: Optional[str] = None
    anomaly_types: Optional[List[str]] = Field(
        default=None,
        description="需要检测的异常类型 id 列表；未指定时按 config.detection.enabled_types 执行。",
    )
    # 预留可扩展项：例如 include_evidence / confidence_threshold（当前 pipeline 已以 config 为准）
    options: Dict[str, Any] = Field(default_factory=dict)


class AnomalyExplainRequest(BaseModel):
    """解释请求。"""

    # 解释的来源通常是已生成的 envelope（外部可直接把 detect 输出透传进来）
    envelope: Dict[str, Any]
    # 解释强度：low/medium/high（当前 evidence-only 实现会忽略或粗略映射）
    detail_level: Literal["low", "medium", "high"] = "medium"


class AnomalyDetectResponse(BaseModel):
    """detect handler 输出，直接透传 envelope 字典。"""

    envelope: Dict[str, Any]


class AnomalyExplainResponse(BaseModel):
    """explain handler 输出。"""

    explanations: List[Dict[str, Any]]
    status: Literal["ok", "degraded"] = "ok"
    reason_message: str = ""

