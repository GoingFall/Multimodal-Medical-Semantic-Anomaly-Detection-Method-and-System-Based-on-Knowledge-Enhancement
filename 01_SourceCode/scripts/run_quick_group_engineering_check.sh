#!/usr/bin/env bash
# 快速抽检：每模式仅跑金标准前 N 条 × G1–G4，约 5～10 分钟级（视 GPU 与 N 而定）。
# 用法：
#   bash scripts/run_quick_group_engineering_check.sh          # 默认 N=6
#   bash scripts/run_quick_group_engineering_check.sh 8
#
# 输出：paper_draft/thesis_metrics/quick_group_eng_smoke/<knowledge_effect|system_robustness>/
# 正式论文表请勿使用本目录数字；全量请用 run_export_group_engineering_cuda.sh 且勿传 --max-gold-samples。

set -euo pipefail
N="${1:-6}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(cd "$ROOT/.." && pwd)"
BASE="$WORK/paper_draft/thesis_metrics/quick_group_eng_smoke"

if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  unset CUDA_VISIBLE_DEVICES
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

: "${ANOMALY_DATA_ROOT:=/root/autodl-tmp}"
export HF_HOME="${HF_HOME:-$ANOMALY_DATA_ROOT/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"

source "${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate cma

DB_COPY="$ANOMALY_DATA_ROOT/m7_quick_$$.db"
cp -f "$ANOMALY_DATA_ROOT/milvus_lite.db" "$DB_COPY"

for mode in knowledge_effect system_robustness; do
  OUT="$BASE/$mode"
  mkdir -p "$OUT"
  echo "=== quick run mode=$mode N=$N out=$OUT ===" >&2
  cd "$ROOT"
  python scripts/export_group_engineering_metrics.py \
    --max-gold-samples "$N" \
    --metrics-out "$OUT" \
    --rag-profile real_milvus \
    --milvus-lite-db "$DB_COPY" \
    --cross-modal-base-url "${THESIS_CROSS_MODAL_URL:-http://127.0.0.1:8765}" \
    --experiment-mode "$mode"
done

echo "=== done: $BASE/knowledge_effect and $BASE/system_robustness ===" >&2
