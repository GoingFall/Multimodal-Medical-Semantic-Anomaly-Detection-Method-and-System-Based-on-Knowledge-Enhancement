#!/usr/bin/env python3
"""启动自检：本仓库 + open_set_detection 均可 import（与集成闭环部署清单一致）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="校验 fine_grained_anomaly 与 open_set_detection 同进程可导入")
    p.add_argument(
        "--skip-open-set-path",
        action="store_true",
        help="不修改 sys.path，假定已通过 pip install -e 安装 open_set_detection",
    )
    args = p.parse_args(argv)

    sys.path.insert(0, str(root / "src"))

    try:
        import fine_grained_anomaly  # noqa: F401
    except ImportError as e:
        print("无法导入 fine_grained_anomaly: {}".format(e), file=sys.stderr)
        return 2

    if not args.skip_open_set_path:
        from fine_grained_anomaly.integration.open_set_paths import ensure_open_set_importable

        try:
            base = ensure_open_set_importable(fine_grained_repo_root=root)
        except Exception as e:
            print("{}".format(e), file=sys.stderr)
            return 2
        print("open_set_detection 路径: {}".format(base))
    try:
        import open_set_detection  # noqa: F401
        from open_set_detection.fine_grained_bridge import (  # noqa: F401
            open_set_detect_each_anomaly_from_envelope,
        )
    except ImportError as e:
        print("无法导入 open_set_detection: {}".format(e), file=sys.stderr)
        return 2

    print("ok: fine_grained_anomaly + open_set_detection")
    return 0


if __name__ == "__main__":
    sys.exit(main())
