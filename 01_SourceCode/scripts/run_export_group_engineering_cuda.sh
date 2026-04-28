#!/usr/bin/env bash
# 论文表7工程指标：与 export_detection_prf 同口径时需真实 BioMistral + CUDA。
# 用法（示例）：
#   export THESIS_METRICS_OUT=/path/to/paper_draft/thesis_metrics/knowledge_effect_run_v2_YYYYMMDD
#   export ANOMALY_DATA_ROOT=/root/autodl-tmp
#   bash scripts/run_export_group_engineering_cuda.sh knowledge_effect
#   bash scripts/run_export_group_engineering_cuda.sh system_robustness
#
# 注意：若 shell 中 CUDA_VISIBLE_DEVICES 为空字符串，会屏蔽全部 GPU；本脚本在启动前删除空值。

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:?用法: $0 <knowledge_effect|system_robustness>}"
case "$MODE" in
  knowledge_effect|system_robustness) ;;
  *) echo "未知 mode: $MODE" >&2; exit 1 ;;
esac

if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  unset CUDA_VISIBLE_DEVICES
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

: "${THESIS_METRICS_OUT:?请设置 THESIS_METRICS_OUT 到 thesis_metrics 下某一 run 目录}"
: "${ANOMALY_DATA_ROOT:=/root/autodl-tmp}"
export HF_HOME="${HF_HOME:-$ANOMALY_DATA_ROOT/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"

# Milvus Lite 限制：数据库**文件名**（不含路径）长度须 < 36，过长会在连接时立即报错退出。
case "$MODE" in
  knowledge_effect) SHORT_TAG="ke" ;;
  system_robustness) SHORT_TAG="sr" ;;
esac
MILVUS_COPY="${ANOMALY_DATA_ROOT}/m7_${SHORT_TAG}_$$.db"
cp -f "${ANOMALY_DATA_ROOT}/milvus_lite.db" "$MILVUS_COPY"

source "${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate cma
cd "$ROOT"
exec python scripts/export_group_engineering_metrics.py \
  --rag-profile real_milvus \
  --milvus-lite-db "$MILVUS_COPY" \
  --cross-modal-base-url "${THESIS_CROSS_MODAL_URL:-http://127.0.0.1:8765}" \
  --experiment-mode "$MODE"
