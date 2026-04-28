# 异常检测器：语义矛盾、逻辑不一致。可通过工厂按配置注入真实 BioMistral 或 Stub。
from fine_grained_anomaly.detectors.factory import (
    create_logical_inconsistency_detector,
    create_logical_inconsistency_detector_from_config,
    create_semantic_contradiction_detector,
    create_semantic_contradiction_detector_from_config,
)
from fine_grained_anomaly.detectors.logical_inconsistency import LogicalInconsistencyDetector
from fine_grained_anomaly.detectors.semantic_contradiction import SemanticContradictionDetector

__all__ = [
    "SemanticContradictionDetector",
    "LogicalInconsistencyDetector",
    "create_semantic_contradiction_detector",
    "create_semantic_contradiction_detector_from_config",
    "create_logical_inconsistency_detector",
    "create_logical_inconsistency_detector_from_config",
]
