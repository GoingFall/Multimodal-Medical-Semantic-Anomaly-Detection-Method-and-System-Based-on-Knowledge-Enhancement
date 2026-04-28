# 上游违反契约时的结构化错误类型（T007）
# 不提供 fallback 或透传，校验路径中使用

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class UpstreamSchemaError:
    """上游 schema 违反契约时的错误，含 reason、field、schema_info。"""

    reason: str
    field: str | None = None
    schema_info: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"reason": self.reason}
        if self.field is not None:
            d["field"] = self.field
        if self.schema_info is not None:
            d["schema_info"] = self.schema_info
        return d
