"""
轻量级中文医学报告解析器：支持影像描述(Symptoms/Findings)与结论(Diagnoses)的结构化抽取。
"""
import re
from typing import List, Tuple

# 影像描述行（Symptoms/Findings/Examination）
_FINDINGS_PAT = re.compile(r"(?:影像发现|描述|检查示|示|辅助检查|影像所见)[:：]?\s*([^\n。]+?)(?:[。\n]|结论|诊断|$)")
# 结论行（Diagnoses/Impression/Advice）
_IMPRESSION_PAT = re.compile(r"(?:结论|诊断|诊断建议|印象|诊断为|考虑)[:：]?\s*([^\n。]+?)(?:[。\n（]|$)")

def extract_medical_entities_heuristic(text: str) -> Tuple[List[str], List[str]]:
    """
    通过正则引擎模拟医学报告的结构化抽取。
    """
    findings = []
    impressions = []
    
    # 抽取描述
    for m in _FINDINGS_PAT.finditer(text):
        findings.append(m.group(1).strip())
    
    # 抽取结论
    for m in _IMPRESSION_PAT.finditer(text):
        impressions.append(m.group(1).strip())
        
    # 3) 增强逻辑：如果结果较少，尝试对全文本执行“正常/异常”热词发现
    if not findings:
        norm_hits = re.findall(r"([^。，；]{1,10}(?:正常|清晰|未见异常|正常参考范围内)[^。，；]{0,10})", text)
        findings.extend(norm_hits)
    
    if not impressions:
        disease_hits = re.findall(r"(?:心肌梗死|AMI|肺炎|积液|实变|气胸|哮喘|梗死)", text)
        impressions.extend(disease_hits)

    # 4) 兜底：如果完全没有结构化关键字，尝试按分号/句号拆分
    if not findings and not impressions:
        parts = re.split(r'[。；;]', text)
        if len(parts) > 1:
            findings.append(parts[0])
            impressions.append(parts[-1])
            
    return findings, impressions

def extract_symptoms_diagnosis_heuristic(text: str) -> Tuple[List[str], List[str]]:
    # 保持接口兼容
    return extract_medical_entities_heuristic(text)
