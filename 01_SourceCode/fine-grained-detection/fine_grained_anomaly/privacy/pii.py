"""
PII 检测与脱敏（基础版）。需求：spec 11.1（处理前移除/脱敏姓名、身份证号、地址）。
"""

import re
from dataclasses import dataclass
from typing import List


@dataclass
class Span:
    """PII 片段在文本中的位置。"""
    start: int
    end: int
    kind: str  # "name", "id_number", "address"
    masked: str  # 脱敏后的替换串


# 中国大陆 18 位身份证（前后非数字以界定）
_ID_NUMBER_PATTERN = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
# 简单姓名：2-4 个汉字，前后有边界或标点（避免误伤疾病名）
_NAME_PATTERN = re.compile(
    r"(?:^|[\s，。、；：])"
    r"([\u4e00-\u9fa5]{2,4})"
    r"(?=[\s，。、；：]|$)"
)
# 地址：含“省/市/区/县/路/街/号/村”等关键词的片段（简化）
_ADDRESS_PATTERN = re.compile(
    r"[\u4e00-\u9fa5\d\s]{4,}(?:省|市|区|县|路|街|道|号|村|组|室)(?:[\u4e00-\u9fa5\d\s]{2,})?"
)

# 医疗触发词黑名单：避免 PII 脱敏误伤医疗关键字
# 说明：本仓库当前“识别器规则触发”依赖若干固定中文片段（如 体温/血压/血糖/心电图等）。
# 若将其遮蔽，会导致 detectors 无法命中规则，从而破坏“生成后再识别”的闭环验收。
_MEDICAL_TERM_BLACKLIST = {
    "胸痛",
    "发热",
    "头痛",
    "神经系统",
    "体温",
    "血压",
    "血糖",
    "心电图",
    "高血压",
    "糖尿病",
    "心肌梗死",
    "诊断",
    "正常",
}


def _mask_id(s: str) -> str:
    return s[:6] + "********" + s[-4:] if len(s) >= 18 else "***"


def _mask_name(s: str) -> str:
    if len(s) <= 1:
        return "*"
    return s[0] + "*" * (len(s) - 1)


def _mask_address(s: str) -> str:
    if len(s) <= 4:
        return "***"
    return s[:2] + "***" + s[-2:] if len(s) > 6 else "***"


def detect_pii(text: str) -> List[Span]:
    """
    检测文本中的 PII 片段（姓名、身份证号、地址），返回位置与脱敏串。
    """
    spans: List[Span] = []
    # 身份证号
    for m in _ID_NUMBER_PATTERN.finditer(text):
        spans.append(Span(m.start(), m.end(), "id_number", _mask_id(m.group())))
    # 姓名（可能重叠已加入的 span，按 start 排序后调用方可按需去重）
    for m in _NAME_PATTERN.finditer(text):
        name = m.group(1)
        # 避免将医疗关键字（含组合词，如“血糖正常”）误当“姓名”
        if any(term in name for term in _MEDICAL_TERM_BLACKLIST):
            continue
        # 排除纯数字或常见非人名词
        if name.isdigit():
            continue
        spans.append(Span(m.start(1), m.end(1), "name", _mask_name(name)))
    # 地址
    for m in _ADDRESS_PATTERN.finditer(text):
        addr = m.group(0).strip()
        if len(addr) < 6:
            continue
        spans.append(Span(m.start(), m.end(), "address", _mask_address(addr)))
    # 按 start 排序，合并重叠区间时保留先出现的
    spans.sort(key=lambda s: (s.start, -s.end))
    return spans


def redact_pii(text: str) -> str:
    """
    对文本进行 PII 脱敏，返回不包含原始 PII 的字符串。
    从后向前替换，避免偏移变化。
    """
    spans = detect_pii(text)
    if not spans:
        return text
    # 按 start 降序，从后往前替换
    for s in sorted(spans, key=lambda x: -x.start):
        text = text[: s.start] + s.masked + text[s.end :]
    return text
