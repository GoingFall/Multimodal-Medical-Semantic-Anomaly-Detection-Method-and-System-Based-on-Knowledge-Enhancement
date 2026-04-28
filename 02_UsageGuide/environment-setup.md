# 医疗语义异常检测系统 - 环境配置指南

本指南详细说明了如何配置「基于知识增强的多模态医疗语义异常检测系统」的运行环境。

## 1. 软件环境要求

- **操作系统**: Linux (推荐 Ubuntu 20.04+)
- **Python 版本**: 3.10+
- **Conda 环境**: 推荐使用 `cma` 环境名

## 2. 快速安装步骤

在项目根目录下执行以下命令：

```bash
# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh # 请按实际路径调整
conda activate cma

# 以可编辑模式安装核心包
pip install -e ".[dev,api,kuzu]"
```

## 3. 环境变量配置

系统高度依赖环境变量来定位数据与外部服务。建议在 `.env` 文件或 shell 中设置：

| 变量名 | 说明 | 推荐值/示例 |
|---|---|---|
| `ANOMALY_DATA_ROOT` | 核心数据存放根目录 | `/root/autodl-tmp` |
| `HF_HOME` | HuggingFace 缓存目录 | `/root/autodl-tmp/huggingface` |
| `OPEN_SET_DETECTION_ROOT` | 开放集识别模块源码路径 | `/path/to/open_set_detection` |
| `RUN_BIOMISTRAL_TESTS` | 是否运行 BioMistral 模型测试 | `1` (需要 GPU) |
| `RUN_CROSS_MODAL_TESTS` | 是否运行跨模态 HTTP 接口测试 | `1` |

## 4. 外部组件配置

### 4.1 知识图谱 (Kùzu)
本系统推荐使用嵌入式知识图谱 Kùzu。
- 初始化 Schema: `python scripts/setup_kuzu_schema.py`
- 配置路径: 在 `config/anomaly_detection.yaml` 中设置 `knowledge_graph.kuzu_db_path`。

### 4.2 向量数据库 (Milvus Lite)
用于 RAG 模块：
- 执行 `scripts/setup_milvus_lite.py` 准备本地向量库。

### 4.3 跨模态评分服务
如果启用跨模态冲突检测，需要配置 HTTP 评分接口：
- `CROSS_MODAL_INTEGRATION_MODE=http`
- 设置 `cross_modal.http_base_url` 指向您的评分服务。
