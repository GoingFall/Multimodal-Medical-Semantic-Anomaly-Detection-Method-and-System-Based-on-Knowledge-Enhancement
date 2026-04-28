"""
日志过滤器：对日志消息中的敏感模式进行脱敏，确保日志不包含患者敏感信息。需求：spec 11.5。
"""

import logging
import re

from .pii import redact_pii


# 额外敏感模式：可扩展
_SENSITIVE_PATTERNS = [
    re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),  # 身份证
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),   # 11 位手机号
]


def _redact_message(msg: str) -> str:
    """对日志消息做 PII 脱敏并打码其他敏感模式。"""
    out = redact_pii(msg)
    for pat in _SENSITIVE_PATTERNS:
        out = pat.sub("***", out)
    return out


class SensitiveDataFilter(logging.Filter):
    """
     logging Filter：在记录前对 LogRecord.msg 与 args 中的字符串进行脱敏。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _redact_message(record.msg)
        if record.args and isinstance(record.args, tuple):
            record.args = tuple(
                _redact_message(str(x)) if isinstance(x, str) else x for x in record.args
            )
        return True
