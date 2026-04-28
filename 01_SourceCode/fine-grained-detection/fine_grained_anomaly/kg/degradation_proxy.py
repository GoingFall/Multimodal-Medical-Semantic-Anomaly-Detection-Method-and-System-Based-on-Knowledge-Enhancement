"""
包装 KnowledgeGraphService：在超时/异常时记录 degradation_flags 供编排层写入 Envelope。
检测器内部 catch 异常后，flags 已在 raise 前写入。
"""

from __future__ import annotations

from typing import Any, Callable, List


class KGDegradationProxy:
    """代理所有可调用方法；超时或异常时追加 kg_timeout / kg_unavailable。"""

    def __init__(self, inner: Any):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "flags", [])

    def __getattr__(self, name: str) -> Any:
        inner = object.__getattribute__(self, "_inner")
        attr = getattr(inner, name)
        if not callable(attr):
            return attr
        flags: List[str] = object.__getattribute__(self, "flags")

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return attr(*args, **kwargs)
            except TimeoutError:
                if "kg_timeout" not in flags:
                    flags.append("kg_timeout")
                raise
            except Exception as exc:
                msg = str(exc).lower()
                if "timeout" in msg or "timed out" in msg:
                    if "kg_timeout" not in flags:
                        flags.append("kg_timeout")
                else:
                    if "kg_unavailable" not in flags:
                        flags.append("kg_unavailable")
                raise

        return wrapper
