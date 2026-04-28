"""
异常类型枚举、SNOMED CT/ICD-10 映射与典型示例。需求：spec 1.1-1.5。
"""

from enum import Enum
from typing import Any, Dict, List

# 类型 id 与枚举值
ANOMALY_TYPE_IDS = (
    "semantic_contradiction",
    "logical_inconsistency",
    "cross_modal_conflict",
)


class AnomalyTypeEnum(str, Enum):
    """三类细粒度异常类型（与 spec 1.1-1.3 对应）。"""
    SEMANTIC_CONTRADICTION = "semantic_contradiction"
    LOGICAL_INCONSISTENCY = "logical_inconsistency"
    CROSS_MODAL_CONFLICT = "cross_modal_conflict"


# 异常类型 -> 中文名、描述
ANOMALY_TYPE_INFO: Dict[str, Dict[str, Any]] = {
    "semantic_contradiction": {
        "name": "语义矛盾",
        "description": "报告中存在相互矛盾的医学陈述（症状与体征矛盾、诊断与检查结果矛盾等）",
    },
    "logical_inconsistency": {
        "name": "逻辑不一致",
        "description": "诊断结论与症状体征不符（诊断逻辑错误、治疗方案与诊断不符等）",
    },
    "cross_modal_conflict": {
        "name": "跨模态冲突",
        "description": "医学影像与文本报告不一致（影像与文本描述冲突、实验室数据与临床描述冲突等）",
    },
}

# 异常类型 -> SNOMED CT / ICD-10 相关概念（用于 RAG 与可解释性）
ANOMALY_TYPE_MEDICAL_MAPPING: Dict[str, List[Dict[str, str]]] = {
    "semantic_contradiction": [
        {"system": "SNOMED CT", "code": "29857009", "display": "Chest pain"},
        {"system": "SNOMED CT", "code": "386661006", "display": "Fever"},
        {"system": "ICD-10", "code": "R10", "display": "腹痛和盆腔痛"},
    ],
    "logical_inconsistency": [
        {"system": "SNOMED CT", "code": "38341003", "display": "Hypertensive disorder"},
        {"system": "ICD-10", "code": "I10", "display": "原发性高血压"},
        {"system": "SNOMED CT", "code": "75367002", "display": "Blood pressure"},
    ],
    "cross_modal_conflict": [
        {"system": "SNOMED CT", "code": "266556003", "display": "Finding of lung"},
        {"system": "ICD-10", "code": "R91", "display": "肺野异常影像"},
        {"system": "SNOMED CT", "code": "363787002", "display": "Radiographic imaging"},
    ],
}

# 每个异常类型至少 3 个典型示例（需求 1.5）
ANOMALY_TYPE_EXAMPLES: Dict[str, List[str]] = {
    "semantic_contradiction": [
        "患者主诉胸痛，心肺听诊正常。",
        "发热，体温 36.2℃ 正常。",
        "诉头痛剧烈，神经系统检查未见异常。",
    ],
    "logical_inconsistency": [
        "血压 120/80 mmHg 正常，诊断高血压。",
        "血糖正常，诊断 2 型糖尿病。",
        "心电图正常，诊断急性心肌梗死。",
    ],
    "cross_modal_conflict": [
        "影像显示肺部阴影，报告描述双肺未见异常。",
        "CT 见肝占位，报告结论为肝脏未见异常。",
        "X 线示骨折，报告描述骨骼未见明显异常。",
    ],
}


def get_anomaly_type_registry() -> Dict[str, Dict[str, Any]]:
    """
    返回完整异常类型注册表：id、name、description、examples、medical_mapping。
    供 GET /api/anomaly/types 与 Agent 技能使用。
    """
    result: Dict[str, Dict[str, Any]] = {}
    for type_id in ANOMALY_TYPE_IDS:
        result[type_id] = {
            "id": type_id,
            "name": ANOMALY_TYPE_INFO[type_id]["name"],
            "description": ANOMALY_TYPE_INFO[type_id]["description"],
            "examples": ANOMALY_TYPE_EXAMPLES[type_id],
            "medical_mapping": ANOMALY_TYPE_MEDICAL_MAPPING[type_id],
        }
    return result


def list_anomaly_types() -> List[Dict[str, Any]]:
    """异常类型查询接口：返回类型列表（含 id/name/description/examples）。"""
    return list(get_anomaly_type_registry().values())


def id_to_enum(type_id: str) -> AnomalyTypeEnum:
    """字符串 id 转枚举。"""
    return AnomalyTypeEnum(type_id)


def enum_to_id(e: AnomalyTypeEnum) -> str:
    """枚举转字符串 id。"""
    return e.value
