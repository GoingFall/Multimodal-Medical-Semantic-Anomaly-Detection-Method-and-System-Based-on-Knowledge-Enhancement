"""
日志脱敏接线：将 SensitiveDataFilter 接入真实日志链路。

目标：满足 FR-071，确保日志输出不会泄露原始医疗文本/敏感字段。
"""

from __future__ import annotations

import logging
from typing import Optional

from fine_grained_anomaly.config.config_loader import PrivacyConfig
from fine_grained_anomaly.privacy.log_filter import SensitiveDataFilter


def setup_logging_privacy(
    config: PrivacyConfig,
    *,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    将敏感信息过滤器挂到 logger（默认 root logger）。

    规则：
    - 当 `config.log_sensitive_info=True` 时，认为允许敏感信息记录，不注入过滤器。
    - 当 `config.log_sensitive_info=False` 时，注入过滤器以脱敏 record.msg 与 record.args。
    - 幂等：避免重复添加过滤器。
    """

    if config.log_sensitive_info:
        return

    target = logger or logging.getLogger()
    existing = [f for f in getattr(target, "filters", []) or [] if isinstance(f, SensitiveDataFilter)]
    if existing:
        return
    target.addFilter(SensitiveDataFilter())

