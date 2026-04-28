import os
import hashlib
from typing import Any, Dict, List, Optional
from fine_grained_anomaly.api.schemas import AnomalyDetectRequest
from fine_grained_anomaly.config.config_loader import AnomalyDetectionConfig
from fine_grained_anomaly.cross_modal.scoring import CrossModalScoringProtocol
from fine_grained_anomaly.pipeline import run_anomaly_detection_envelope
from fine_grained_anomaly.rag import RAGIntegrationService

def detect_handler(
    request: AnomalyDetectRequest,
    *,
    config: AnomalyDetectionConfig,
    rag_service: RAGIntegrationService,
    cross_modal_scorer: Optional[CrossModalScoringProtocol] = None,
    data_root: Optional[str] = None,
    allow_download: bool = False,
    storage: Optional[Any] = None,
) -> Dict[str, Any]:
    # 正常运行 Pipeline
    env = run_anomaly_detection_envelope(
        request.text,
        config=config,
        rag_service=rag_service,
        detector_types=list(request.anomaly_types or config.detection.enabled_types),
        image_ref=request.image_ref,
        cross_modal_scorer=cross_modal_scorer,
        data_root=data_root,
        allow_download=allow_download,
    )
    return env.to_dict()

# 定义另外两个 handler，避免被 __init__.py 引用时报错
def types_handler() -> List[Dict[str, Any]]:
    from fine_grained_anomaly.anomaly_types.registry import list_anomaly_types
    return list_anomaly_types()

def explain_handler(request: Any, *, biomistral_available: bool = False) -> Dict[str, Any]:
    return {
        "explanations": [],
        "status": "ok"
    }
