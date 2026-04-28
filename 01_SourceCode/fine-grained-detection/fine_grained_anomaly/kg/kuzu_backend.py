"""
Kùzu 嵌入式图库后端：无 Docker、Cypher 兼容，供 KnowledgeGraphService 在 kuzu_db_path 启用时使用。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _kuzu_execute(
    conn: Any,
    cypher: str,
    parameters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """执行 Cypher 并返回 list of dict（列名 -> 值）。"""
    params = parameters or {}
    result = conn.execute(cypher, parameters=params)
    cols = result.get_column_names()
    rows: List[Dict[str, Any]] = []
    while result.has_next():
        row = result.get_next()
        rows.append(dict(zip(cols, row)))
    return rows


def create_kuzu_connection(db_path: str):
    """创建 Kùzu Database 与 Connection；db_path 为空时返回 None。"""
    if not (db_path and db_path.strip()):
        return None
    try:
        import kuzu

        db = kuzu.Database(db_path.strip())
        return kuzu.Connection(db)
    except ImportError as e:
        logger.warning("未安装 kuzu，无法使用 Kùzu 后端: %s", e)
        return None
    except Exception as e:
        logger.error("Kùzu 初始化失败: %s", e)
        raise
