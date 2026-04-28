#!/usr/bin/env bash
# 一键：启动 Neo4j（Docker）、执行种子脚本、运行知识图谱相关测试。
# 需本机已安装 Docker 且守护进程运行。密码默认 testpass123，可通过 NEO4J_PASSWORD 覆盖。
set -e
cd "$(dirname "$0")/.."
PASSWORD="${NEO4J_PASSWORD:-testpass123}"

echo "==> 1. 启动 Neo4j 容器（若已存在则先移除）..."
docker rm -f neo4j 2>/dev/null || true
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/$PASSWORD \
  neo4j:5

echo "==> 2. 等待 Neo4j 就绪（约 15 秒）..."
for i in $(seq 1 30); do
  if nc -z localhost 7687 2>/dev/null; then
    sleep 3
    break
  fi
  sleep 1
done
nc -z localhost 7687 || { echo "Neo4j 未在 7687 端口就绪"; exit 1; }

echo "==> 3. 执行 schema 种子脚本..."
export NEO4J_PASSWORD=$PASSWORD
python scripts/setup_neo4j_schema.py

echo "==> 4. 运行知识图谱单元测试（RUN_NEO4J_TESTS=1）..."
export RUN_NEO4J_TESTS=1
pytest tests/unit/test_knowledge_graph_service.py -v

echo "==> 完成。若要停止 Neo4j： docker stop neo4j"
