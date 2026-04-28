# 医疗语义异常检测系统 - API 规范与契约定义 (DetectionEnvelope)

为了确保检测结果在不同模块与前端系统间的一致性，系统定义了统一的输出契约：`DetectionEnvelope`。

## 1. 核心状态定义 (Status)

系统运行状态由 `status` 字段表征：
- `ok`: 检测成功完成，证据充分。
- `degraded`: 部分模块（如 RAG 或跨模态）不可用，系统以基础能力/缓存数据完成检测。
- `error`: 系统核心故障，无法返回有效判定。

## 2. 数据结构定义

```json
{
  "schema_version": "1.0.0",
  "status": "ok",
  "reason_code": null,
  "anomalies": [
    {
      "type": "LogicalInconsistency",
      "location": "..." ,
      "confidence": 0.85,
      "description": "诊断结果与临床体征不符...",
      "evidence_chain": [
        {
          "source": "SNOMED-CT",
          "content": "[116288000] Aspirin is contraindicated..."
        }
      ]
    }
  ],
  "overall_confidence": 0.82,
  "insufficient_knowledge": false,
  "metadata": {
    "processing_time_ms": 120,
    "pii_redacted": true
  }
}
```

## 3. 核心字段语义

| 字段名 | 语义说明 |
|---|---|
| `reason_code` | 降级或错误时的机器可读码（如 `cross_modal_unavailable`）。 |
| `insufficient_knowledge` | 为 `true` 时表示 RAG 召回片段不足，置信度已受收敛惩罚。 |
| `evidence_chain` | 结构化证据列表，包含来源（SNOMED/ICD/RAG）与内容。 |
| `location` | 异常在原文中的定位信息。 |
