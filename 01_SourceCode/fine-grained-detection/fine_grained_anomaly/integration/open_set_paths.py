"""
开放集包路径：与 scripts/run_e2e_fine_grained_open_set.py 行为一致，供服务启动与自检复用。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


class OpenSetPackageNotFoundError(ImportError):
    """未找到 open_set_detection 仓库或 src 目录。"""


def ensure_open_set_importable(*, fine_grained_repo_root: Path | None = None) -> Path:
    """
    将 open_set_detection 的 ``src`` 目录加入 ``sys.path``（若尚未加入），便于 ``import open_set_detection``。

    解析顺序：
    1. 环境变量 ``OPEN_SET_DETECTION_ROOT``（指向 open_set_detection **仓库根目录**）
    2. 与 fine-grained 仓库**并列**的 ``../open_set_detection``

    Args:
        fine_grained_repo_root: 本仓库（fine-grained-anomaly-detection）根目录；默认根据本文件位置推断。

    Returns:
        open_set_detection 仓库根路径（用于日志/诊断）。

    Raises:
        OpenSetPackageNotFoundError: 未找到 ``<root>/src`` 目录。
    """
    fg_root = fine_grained_repo_root
    if fg_root is None:
        # .../src/fine_grained_anomaly/integration/open_set_paths.py -> 仓库根为 parents[3]
        fg_root = Path(__file__).resolve().parents[3]
    default_root = fg_root.parent / "open_set_detection"
    env_root = os.environ.get("OPEN_SET_DETECTION_ROOT", "").strip()
    base = Path(env_root) if env_root else default_root
    src = base / "src"
    if not src.is_dir():
        raise OpenSetPackageNotFoundError(
            "未找到 open_set_detection（期望存在目录: {}）。请设置 OPEN_SET_DETECTION_ROOT 或 "
            "pip install -e <open_set_detection 仓库>。".format(base)
        )
    p = str(src.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)
    return base
