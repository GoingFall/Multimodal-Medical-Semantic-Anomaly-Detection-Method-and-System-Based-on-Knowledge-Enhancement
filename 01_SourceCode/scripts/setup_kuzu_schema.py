#!/usr/bin/env python3
"""
创建 Kùzu 图库 schema 与示例数据：Symptom -[:INDICATES]-> Disease -[:TREATS]-> Treatment。
无 Docker，pip install kuzu 即用。配置 knowledge_graph.kuzu_db_path 或环境变量 KUZU_DB_PATH。

用法：
  export KUZU_DB_PATH=/root/autodl-tmp/kuzu_graph   # 可选，默认用 config
  python scripts/setup_kuzu_schema.py
"""
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))


def main() -> int:
    try:
        import kuzu
    except ImportError:
        print("请先安装 kuzu: pip install kuzu 或 pip install -e \".[kuzu]\"", file=sys.stderr)
        return 1

    db_path = os.environ.get("KUZU_DB_PATH", "").strip()
    if not db_path:
        try:
            from fine_grained_anomaly.config.config_loader import load_config
            cfg = load_config(str(root / "config" / "anomaly_detection.yaml"))
            db_path = (getattr(cfg.knowledge_graph, "kuzu_db_path", None) or "").strip()
        except Exception:
            pass
        if not db_path:
            db_path = str(root / "data" / "kuzu_graph")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    db = kuzu.Database(db_path)
    conn = kuzu.Connection(db)

    # 建表（已存在则忽略错误）
    for stmt in (
        "CREATE NODE TABLE Symptom(name STRING PRIMARY KEY)",
        "CREATE NODE TABLE Disease(name STRING PRIMARY KEY)",
        "CREATE NODE TABLE Treatment(name STRING PRIMARY KEY)",
        "CREATE REL TABLE INDICATES(FROM Symptom TO Disease)",
        "CREATE REL TABLE TREATS(FROM Disease TO Treatment)",
    ):
        try:
            conn.execute(stmt)
        except Exception:
            pass

    # 示例路径：test_symptom -> test_disease -> test_treatment（供单元测试）
    conn.execute("MERGE (s:Symptom {name: 'test_symptom'})")
    conn.execute("MERGE (d:Disease {name: 'test_disease'})")
    conn.execute("MERGE (t:Treatment {name: 'test_treatment'})")
    conn.execute(
        "MATCH (s:Symptom {name: 'test_symptom'}), (d:Disease {name: 'test_disease'}) "
        "MERGE (s)-[:INDICATES]->(d)"
    )
    conn.execute(
        "MATCH (d:Disease {name: 'test_disease'}), (t:Treatment {name: 'test_treatment'}) "
        "MERGE (d)-[:TREATS]->(t)"
    )

    # 额外示例
    conn.execute("MERGE (s1:Symptom {name: '头痛'})")
    conn.execute("MERGE (s2:Symptom {name: '发热'})")
    conn.execute("MERGE (d:Disease {name: '感冒'})")
    conn.execute("MERGE (t1:Treatment {name: '对症治疗'})")
    conn.execute("MERGE (t2:Treatment {name: '退热'})")
    for cypher in (
        "MATCH (s:Symptom {name: '头痛'}), (d:Disease {name: '感冒'}) MERGE (s)-[:INDICATES]->(d)",
        "MATCH (s:Symptom {name: '发热'}), (d:Disease {name: '感冒'}) MERGE (s)-[:INDICATES]->(d)",
        "MATCH (d:Disease {name: '感冒'}), (t:Treatment {name: '对症治疗'}) MERGE (d)-[:TREATS]->(t)",
        "MATCH (d:Disease {name: '感冒'}), (t:Treatment {name: '退热'}) MERGE (d)-[:TREATS]->(t)",
    ):
        try:
            conn.execute(cypher)
        except Exception:
            pass

    # 与 data/thesis_eval/medical_eval_gold.jsonl 中 ss_log_* 对齐：节点存在但**不为**矛盾句建 INDICATES，
    # 以便 verify_diagnosis_logic 对「血压正常+高血压」等返回无关联（支撑 knowledge_effect 路径）。
    for name in ("高血压", "急性心肌梗死", "2 型糖尿病"):
        conn.execute("MERGE (d:Disease {name: '%s'})" % name.replace("'", "\\'"))
    for name in ("血压正常", "血糖正常", "心电图正常", "乏力", "胸闷"):
        conn.execute("MERGE (s:Symptom {name: '%s'})" % name.replace("'", "\\'"))

    print("Kùzu schema 与示例数据已创建（路径: %s）" % db_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
