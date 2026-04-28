# 日志配置（T008）：格式与落盘位置
# 不记录患者敏感信息（FR-014）

import logging
import sys
from pathlib import Path

# 禁止写入的字段类型（FR-014，T030）：不得记录患者敏感信息。
# 禁止字段类型包括：patient id、patient name、raw medical text、病历原文、可识别个人的健康数据。
# 仅记录与检测/评估流程、配置、指标、错误与降级原因相关的内容。自查：已确认本模块不写入上述禁止字段。

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: int = logging.INFO,
    log_path: str | Path | None = None,
) -> None:
    """配置根 logger：格式、级别、可选落盘。"""
    root = logging.getLogger()
    root.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    if root.handlers:
        for h in root.handlers[:]:
            root.removeHandler(h)

    h_console = logging.StreamHandler(sys.stdout)
    h_console.setFormatter(formatter)
    root.addHandler(h_console)

    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        h_file = logging.FileHandler(log_path, encoding="utf-8")
        h_file.setFormatter(formatter)
        root.addHandler(h_file)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
