"""
Lib-only API handlers（不直接依赖 FastAPI）。

外部服务可在其 HTTP 层把请求结构映射为本模块的输入参数，
再调用 detect/types/explain handler 获得 DetectionEnvelope 或解释 payload。
"""

from .handlers import detect_handler, types_handler, explain_handler
from .schemas import (
    AnomalyDetectRequest,
    AnomalyExplainRequest,
    AnomalyDetectResponse,
    AnomalyExplainResponse,
)

__all__ = [
    "detect_handler",
    "types_handler",
    "explain_handler",
    "AnomalyDetectRequest",
    "AnomalyExplainRequest",
    "AnomalyDetectResponse",
    "AnomalyExplainResponse",
]

