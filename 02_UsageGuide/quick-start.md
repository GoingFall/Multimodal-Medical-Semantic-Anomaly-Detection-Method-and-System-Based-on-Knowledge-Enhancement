# 医疗语义异常检测系统 - 快速使用指南

本指南介绍如何运行系统执行医疗报告的异常检测。

## 1. 运行 Demo 示例

系统提供了一个便捷的演示脚本，可以快速查看 DetectionEnvelope 的结构化输出：

```bash
# 运行基础演示（输出摘要）
python scripts/run_demo.py

# 获取完整结构化 JSON 输出（推荐用于系统集成）
python scripts/run_demo.py --json-lines
```

## 2. 运行端到端检测流水线 (细粒度 -> 开放集)

如果您已安装 `open-set-detection` 模块，可以运行全链路集成测试：

```bash
python scripts/run_e2e_fine_grained_open_set.py --quiet
```

## 3. 启动 API 服务

系统支持通过 FastAPI 暴露 REST 接口：

```bash
# 安装 API 依赖
pip install -e ".[api]"

# 启动服务 (默认 8000 端口)
python scripts/run_api.py
```

### 核心接口说明：
- `POST /api/anomaly/detect`: 输入文本/影像引用，返回 `DetectionEnvelope` 结果。
- `POST /api/anomaly/explain`: 对检测出的异常进行证据链解释。
- `GET /api/health`: 检查系统组件（RAG, 图谱, 跨模态）状态。

## 4. 运行实验评估与消融实验

复现论文中的实验结果：

```bash
# 运行分层消融实验脚本
python scripts/run_stratified_ke_ablation.py
```
评估结果将输出到 `evaluation_logs/` 目录下。
