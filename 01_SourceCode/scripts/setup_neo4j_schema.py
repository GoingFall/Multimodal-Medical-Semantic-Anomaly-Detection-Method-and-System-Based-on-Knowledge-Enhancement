#!/usr/bin/env python3
"""
创建 Neo4j 知识图谱 schema 与示例数据：Symptom -[:INDICATES]-> Disease -[:TREATS]-> Treatment。
供 RUN_NEO4J_TESTS=1 时测试使用；配置见 config/anomaly_detection.yaml 或环境变量 NEO4J_*。

用法：
  export NEO4J_PASSWORD=your_password
  python scripts/setup_neo4j_schema.py
"""
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))


def main() -> int:
    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("请先安装 neo4j 驱动: pip install neo4j>=5.0", file=sys.stderr)
        return 1

    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "")
    if not password:
        try:
            from fine_grained_anomaly.config.config_loader import load_config
            cfg = load_config(str(root / "config" / "anomaly_detection.yaml"))
            password = cfg.knowledge_graph.neo4j.password
        except Exception:
            pass
        if not password:
            print("请设置 NEO4J_PASSWORD 或在 config 中配置 knowledge_graph.neo4j.password", file=sys.stderr)
            return 1

    driver = GraphDatabase.driver(
        uri,
        auth=(user, password),
        connection_timeout=10.0,
    )

    def run(tx, cypher, **kwargs):
        tx.run(cypher, **kwargs)

    with driver.session() as session:
        # 清空示例数据（仅删除本脚本创建的标签，避免误删其他数据）
        session.execute_write(run, """
            MATCH (s:Symptom)-[:INDICATES]->(d:Disease)-[:TREATS]->(t:Treatment)
            WHERE s.name IN $names
            DETACH DELETE s, d, t
        """, names=["test_symptom", "头痛", "发热"])

        # 创建示例路径：test_symptom -> test_disease -> test_treatment（供单元测试 query_symptom_disease_path(["test_symptom"])）
        session.execute_write(run, """
            MERGE (s:Symptom {name: 'test_symptom'})
            MERGE (d:Disease {name: 'test_disease'})
            MERGE (t:Treatment {name: 'test_treatment'})
            MERGE (s)-[:INDICATES]->(d)
            MERGE (d)-[:TREATS]->(t)
        """)

        # 额外示例：头痛->感冒->对症治疗；发热->感冒->退热
        session.execute_write(run, """
            MERGE (s1:Symptom {name: '头痛'})
            MERGE (s2:Symptom {name: '发热'})
            MERGE (d:Disease {name: '感冒'})
            MERGE (t1:Treatment {name: '对症治疗'})
            MERGE (t2:Treatment {name: '退热'})
            MERGE (s1)-[:INDICATES]->(d)
            MERGE (s2)-[:INDICATES]->(d)
            MERGE (d)-[:TREATS]->(t1)
            MERGE (d)-[:TREATS]->(t2)
        """)

    driver.close()
    print("Neo4j schema 与示例数据已创建（Symptom -[:INDICATES]-> Disease -[:TREATS]-> Treatment）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
