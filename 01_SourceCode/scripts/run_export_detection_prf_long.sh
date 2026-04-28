#!/usr/bin/env bash
# 长跑导出 detection P/R/F1：默认 nohup + 数据盘日志，避免 SSH/Agent 断连或前台超时杀进程。
# 完成判据：日志最后一行附近出现 JSON，且含 "wrote" 键（见 scripts/export_detection_prf.py）。
#
# 用法:
#   bash scripts/run_export_detection_prf_long.sh [传给 export_detection_prf.py 的参数...]
#
# 环境变量:
#   ANOMALY_DATA_ROOT / HF_HOME / TRANSFORMERS_CACHE — 建议指向数据盘（如 /root/autodl-tmp）
#   THESIS_METRICS_OUT — 输出目录；未设置时默认为 $LOG_DIR/thesis_metrics_<时间戳>
#   EXPORT_PRF_LOG_DIR — 日志目录，默认 $ANOMALY_DATA_ROOT/logs
#   CONDA_SH — conda.sh 路径，默认 $HOME/miniconda3/etc/profile.d/conda.sh
#   RUN_FOREGROUND=1 — 前台运行（不调 nohup，便于快速 --stub-only 冒烟）
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${ANOMALY_DATA_ROOT:-/root/autodl-tmp}"
export ANOMALY_DATA_ROOT="$DATA_ROOT"
export HF_HOME="${HF_HOME:-$DATA_ROOT/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$DATA_ROOT/huggingface/transformers}"

LOG_DIR="${EXPORT_PRF_LOG_DIR:-$DATA_ROOT/logs}"
mkdir -p "$LOG_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/export_detection_prf_${TS}.log"

if [[ -z "${THESIS_METRICS_OUT:-}" ]]; then
  export THESIS_METRICS_OUT="$LOG_DIR/thesis_metrics_${TS}"
fi
mkdir -p "$THESIS_METRICS_OUT"

CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
if [[ ! -f "$CONDA_SH" ]]; then
  echo "未找到 conda 初始化脚本: $CONDA_SH （可设置环境变量 CONDA_SH）" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$CONDA_SH"
conda activate cma

PY=(python scripts/export_detection_prf.py)

if [[ "${RUN_FOREGROUND:-0}" == "1" ]]; then
  echo "==> 前台运行（RUN_FOREGROUND=1），日志同时写入: $LOG_FILE"
  "${PY[@]}" "$@" 2>&1 | tee "$LOG_FILE"
  exit "${PIPESTATUS[0]}"
fi

echo "==> 后台启动 export_detection_prf（nohup）"
echo "    日志: $LOG_FILE"
echo "    指标输出: $THESIS_METRICS_OUT"
nohup "${PY[@]}" "$@" >>"$LOG_FILE" 2>&1 &
PID=$!
echo "    PID: $PID"
echo "    跟踪: tail -f $LOG_FILE"
echo "    完成: grep -E '\"wrote\"' $LOG_FILE"
