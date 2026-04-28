"""
跨模态集成策略：与 docs/CROSS_MODAL_INTEGRATION.md、open_set_detection/docs/tasks.md 一致，
禁止在同一条编排请求中混用「HTTP 评分」与「进程内 CrossModalAlignmentScorer」两套选型。
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, List, Optional

if TYPE_CHECKING:
    from fine_grained_anomaly.config.config_loader import AnomalyDetectionConfig


class CrossModalPolicyError(ValueError):
    """跨模态集成模式与当前参数不一致。"""


def cross_modal_mode_from_environ() -> Optional[str]:
    """
    读取环境变量 ``CROSS_MODAL_INTEGRATION_MODE``（不区分大小写）。

    合法取值：``http`` | ``off`` | ``inproc``；未设置或空串时返回 ``None``（不做策略校验）。
    """
    raw = os.environ.get("CROSS_MODAL_INTEGRATION_MODE", "").strip().lower()
    if not raw:
        return None
    if raw not in ("http", "off", "inproc"):
        raise CrossModalPolicyError(
            "CROSS_MODAL_INTEGRATION_MODE 须为 http、off、inproc 之一，当前: {!r}".format(raw)
        )
    return raw


def validate_cross_modal_integration_policy(
    *,
    mode: str,
    detector_types: List[str],
    cross_modal_scorer: Any | None,
    http_base_url: str,
    image_ref: Optional[str],
) -> None:
    """
    按固定模式校验一次 ``run_anomaly_detection_envelope`` 调用的跨模态参数。

    Args:
        mode: ``http`` | ``off`` | ``inproc``（建议由 ``cross_modal_mode_from_environ()`` 提供）。
        detector_types: 本次检测类型列表。
        cross_modal_scorer: 进程内评分器；HTTP 模式下必须为 ``None``。
        http_base_url: 配置中的 ``cross_modal.http_base_url``（已 strip 或原始均可，内部会 strip）。
        image_ref: 影像引用；含跨模态类型时须非空。
    """
    m = mode.strip().lower()
    if m not in ("http", "off", "inproc"):
        raise CrossModalPolicyError("mode 须为 http、off、inproc 之一，当前: {!r}".format(mode))

    types_set = set(detector_types or [])
    has_cm = "cross_modal_conflict" in types_set
    url = (http_base_url or "").strip()
    img = (image_ref or "").strip()

    if m == "off":
        if has_cm:
            raise CrossModalPolicyError(
                "CROSS_MODAL_INTEGRATION_MODE=off 时不应在 detector_types 中包含 cross_modal_conflict"
            )
        return

    if not has_cm:
        return

    if not img:
        raise CrossModalPolicyError(
            "detector_types 含 cross_modal_conflict 时须提供非空 image_ref（当前策略: {!r}）".format(
                m
            )
        )

    if m == "http":
        if cross_modal_scorer is not None:
            raise CrossModalPolicyError(
                "CROSS_MODAL_INTEGRATION_MODE=http 时不应注入进程内 cross_modal_scorer，"
                "请使用 cross_modal.http_base_url 与 HttpCrossModalScorer"
            )
        if not url:
            raise CrossModalPolicyError(
                "CROSS_MODAL_INTEGRATION_MODE=http 且含 cross_modal_conflict 时须配置 "
                "cross_modal.http_base_url"
            )
        return

    # inproc
    if cross_modal_scorer is None:
        raise CrossModalPolicyError(
            "CROSS_MODAL_INTEGRATION_MODE=inproc 且含 cross_modal_conflict 时须注入 cross_modal_scorer "
            "（见 detect_anomaly_envelope / build_cross_modal_alignment_scorer）"
        )
    if url:
        raise CrossModalPolicyError(
            "CROSS_MODAL_INTEGRATION_MODE=inproc 时不应同时配置 cross_modal.http_base_url，"
            "避免与 HTTP 路径混用；请清空 http_base_url 或改用 mode=http"
        )


def validate_cross_modal_against_config(
    *,
    mode: str,
    config: AnomalyDetectionConfig,
    detector_types: List[str],
    cross_modal_scorer: Any | None,
    image_ref: Optional[str],
) -> None:
    """从 ``config.cross_modal.http_base_url`` 读取 URL 后调用 :func:`validate_cross_modal_integration_policy`。"""
    url = getattr(config.cross_modal, "http_base_url", "") or ""
    validate_cross_modal_integration_policy(
        mode=mode,
        detector_types=detector_types,
        cross_modal_scorer=cross_modal_scorer,
        http_base_url=url,
        image_ref=image_ref,
    )
