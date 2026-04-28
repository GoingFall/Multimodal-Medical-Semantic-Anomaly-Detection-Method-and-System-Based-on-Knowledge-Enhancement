"""
与 open_set_detection 的集成：路径解析、跨模态策略校验、Envelope→开放集流水线。
"""

from fine_grained_anomaly.integration.cross_modal_policy import (
    CrossModalPolicyError,
    cross_modal_mode_from_environ,
    validate_cross_modal_against_config,
    validate_cross_modal_integration_policy,
)
from fine_grained_anomaly.integration.open_set_paths import (
    OpenSetPackageNotFoundError,
    ensure_open_set_importable,
)
from fine_grained_anomaly.integration.open_set_pipeline import run_fine_grained_then_open_set

__all__ = [
    "CrossModalPolicyError",
    "OpenSetPackageNotFoundError",
    "cross_modal_mode_from_environ",
    "ensure_open_set_importable",
    "run_fine_grained_then_open_set",
    "validate_cross_modal_against_config",
    "validate_cross_modal_integration_policy",
]
