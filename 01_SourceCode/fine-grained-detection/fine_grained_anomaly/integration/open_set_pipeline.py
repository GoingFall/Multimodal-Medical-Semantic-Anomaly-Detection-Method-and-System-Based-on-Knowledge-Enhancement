"""
细粒度 Envelope → 开放集：可嵌入业务服务的一条同步流水线（与 run_e2e 脚本核心一致）。
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from fine_grained_anomaly.integration.cross_modal_policy import (
    cross_modal_mode_from_environ,
    validate_cross_modal_against_config,
)
from fine_grained_anomaly.integration.open_set_paths import ensure_open_set_importable
from fine_grained_anomaly.pipeline import run_anomaly_detection_envelope

if TYPE_CHECKING:
    from fine_grained_anomaly.config.config_loader import AnomalyDetectionConfig
    from fine_grained_anomaly.cross_modal.scoring import CrossModalScoringProtocol
    from fine_grained_anomaly.rag import RAGIntegrationService

logger = logging.getLogger(__name__)


def _open_set_each_with_optional_timeout(
    envelope_dict: Dict[str, Any],
    options: Dict[str, Any] | None,
    *,
    only_hit: bool,
    timeout_per_item_sec: float | None,
) -> List[Dict[str, Any]]:
    """与 fine_grained_bridge 同序输出；可选对每条 open_set_detect 设超时。"""
    from open_set_detection.api import open_set_detect
    from open_set_detection.fine_grained_bridge import envelope_anomalies_to_upstream_inputs

    opt = dict(options or {})
    upstream_list = envelope_anomalies_to_upstream_inputs(envelope_dict, only_hit=only_hit)
    results: List[Dict[str, Any]] = []
    for u in upstream_list:
        atype = u.get("anomaly_type")

        def _call() -> Dict[str, Any]:
            return open_set_detect(u, opt)

        try:
            if timeout_per_item_sec is not None and timeout_per_item_sec > 0:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut: Future[Dict[str, Any]] = pool.submit(_call)
                    r = fut.result(timeout=timeout_per_item_sec)
            else:
                r = _call()
        except FuturesTimeoutError:
            logger.warning(
                "开放集单条调用超时 anomaly_type=%s timeout_sec=%s",
                atype,
                timeout_per_item_sec,
            )
            r = {
                "error": True,
                "label": "timeout",
                "message": "open_set_detect 超时",
                "fine_grained_anomaly_type": atype,
            }
            results.append(r)
            continue
        except Exception as e:
            logger.exception("开放集单条调用失败 anomaly_type=%s", atype)
            r = {
                "error": True,
                "label": "exception",
                "message": str(e),
                "fine_grained_anomaly_type": atype,
            }
            results.append(r)
            continue

        if isinstance(r, dict) and not r.get("error"):
            r = {**r, "fine_grained_anomaly_type": u["anomaly_type"]}
        else:
            r = {**r, "fine_grained_anomaly_type": u.get("anomaly_type")}
        if r.get("error"):
            logger.warning(
                "开放集返回 error anomaly_type=%s payload=%s",
                atype,
                {k: r.get(k) for k in ("label", "message") if k in r},
            )
        results.append(r)
    return results


def run_fine_grained_then_open_set(
    text: str,
    *,
    config: AnomalyDetectionConfig,
    rag_service: RAGIntegrationService,
    detector_types: Optional[List[str]] = None,
    image_ref: Optional[str] = None,
    cross_modal_scorer: Optional[CrossModalScoringProtocol] = None,
    data_root: Optional[str] = None,
    allow_download: bool = False,
    inject_logical_kg: Any = None,
    open_set_options: Optional[Dict[str, Any]] = None,
    only_hit: bool = True,
    ensure_open_set_on_path: bool = True,
    fine_grained_repo_root: Path | None = None,
    cross_modal_mode: Optional[str] = None,
    open_set_timeout_per_item_sec: float | None = None,
) -> Dict[str, Any]:
    """
    执行 ``run_anomaly_detection_envelope``，再对 Envelope 做开放集逐条判定。

    返回结构与 E2E 脚本一致：``{"envelope": dict, "open_set": list}``。

    Args:
        ensure_open_set_on_path: 为 True 时调用 :func:`ensure_open_set_importable`。
        cross_modal_mode: 显式策略 ``http`` / ``off`` / ``inproc``；为 ``None`` 时若环境变量
            ``CROSS_MODAL_INTEGRATION_MODE`` 已设置则用之，否则不做跨模态策略校验。
        open_set_timeout_per_item_sec: 每条 ``open_set_detect`` 的最大等待秒数；``None`` 表示不限制。
    """
    if ensure_open_set_on_path:
        ensure_open_set_importable(fine_grained_repo_root=fine_grained_repo_root)

    types = list(detector_types if detector_types is not None else config.detection.enabled_types)
    mode = cross_modal_mode if cross_modal_mode is not None else cross_modal_mode_from_environ()
    if mode is not None:
        validate_cross_modal_against_config(
            mode=mode,
            config=config,
            detector_types=types,
            cross_modal_scorer=cross_modal_scorer,
            image_ref=image_ref,
        )

    logger.info(
        "fine_grained→open_set 流水线开始 detector_types=%s cross_modal_mode=%s",
        types,
        mode,
    )
    inject_kw: Dict[str, Any] = {}
    if inject_logical_kg is not None:
        inject_kw["inject_logical_kg"] = inject_logical_kg

    env = run_anomaly_detection_envelope(
        text,
        config=config,
        rag_service=rag_service,
        detector_types=types,
        image_ref=image_ref,
        cross_modal_scorer=cross_modal_scorer,
        data_root=data_root,
        allow_download=allow_download,
        **inject_kw,
    )
    env_dict = env.to_dict()
    open_set_results = _open_set_each_with_optional_timeout(
        env_dict,
        open_set_options,
        only_hit=only_hit,
        timeout_per_item_sec=open_set_timeout_per_item_sec,
    )
    logger.info(
        "fine_grained→open_set 流水线结束 envelope_status=%s open_set_n=%s",
        env_dict.get("status"),
        len(open_set_results),
    )
    return {"envelope": env_dict, "open_set": open_set_results}
