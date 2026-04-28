#!/usr/bin/env bash
# 后端 API 验收：短请求 + 单次 detect（长耗时，默认 400s）
set -euo pipefail
BASE="${1:-http://127.0.0.1:8000}"
echo ">>> BASE=$BASE"

curl -sS --max-time 15 "${BASE}/api/health" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d.get('status')=='ok'; print('health:', d['status'])"

curl -sS --max-time 15 "${BASE}/api/anomaly/types" | python3 -c "import sys,json; d=json.load(sys.stdin); t=d.get('types',d); print('types:', len(t) if isinstance(t,list) else 'ok')"

echo ">>> POST /api/anomaly/detect (max 400s) ..."
curl -sS --max-time 400 -X POST "${BASE}/api/anomaly/detect" \
  -H 'Content-Type: application/json' \
  -d '{"text":"影像发现：双肺野清晰，透亮度正常。结论：左下肺大叶性肺炎。","anomaly_types":["semantic_contradiction","logical_inconsistency"],"options":{"persist_history":false}}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); assert d.get('status') in ('ok','degraded'); assert len(d.get('anomalies',[]))>=1; print('detect:', d['status'], 'anomalies=', len(d['anomalies']), 'ms=', d.get('processing_time_ms'))"

echo ">>> api_acceptance PASS"
