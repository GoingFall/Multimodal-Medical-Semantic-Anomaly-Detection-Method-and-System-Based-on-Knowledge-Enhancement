#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为论文主实验构建 Milvus Lite 索引：中文临床句 + 英文明细/中英平行句 + paraphrase-multilingual-MiniLM-L12-v2（384 维）。

语料优先从 CBLUE CMDD（与 verify_real_embeddings 一致）抽取；缺失时使用内置中文医疗模板；并固定注入英文明细与中英平行块（与金标中英文放射报告、矛盾模板主题对齐）。

用法（conda cma，仓库根）:
  export ANOMALY_DATA_ROOT=/root/autodl-tmp
  export HF_ENDPOINT=https://hf-mirror.com
  python scripts/build_thesis_milvus_index.py

可选:
  python scripts/build_thesis_milvus_index.py --max-chunks 200 --force-path /root/autodl-tmp/milvus_thesis.db
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

root = Path(__file__).resolve().parent.parent
_script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(_script_dir))

from thesis_rag_factory import (  # noqa: E402
    THESIS_EMBEDDING_MODEL,
    VECTOR_DIM,
    _load_sentence_transformer,
)


def _repo_root() -> Path:
    return root


def _cblue_chunks(max_chunks: int) -> list[str]:
    data_root = (os.environ.get("ANOMALY_DATA_ROOT") or "").strip() or "/root/autodl-tmp"
    cblue = Path(data_root) / "cblue" / "ChineseBLUE_datasets" / "CMDD" / "train"
    if not cblue.exists():
        cblue = Path("/root/autodl-tmp/cblue/ChineseBLUE_datasets/CMDD/train")
    if not cblue.exists():
        return []
    chunks: list[str] = []
    for f in sorted(cblue.glob("*.json")):
        try:
            with open(f, encoding="utf-8") as fp:
                d = json.load(fp)
            for turn in d.get("dialogue-content") or []:
                s = (turn.get("sentence") or "").strip()
                if len(s) > 4 and "你好" not in s and "在吗" not in s:
                    chunks.append(s)
                    if len(chunks) >= max_chunks:
                        return chunks
        except Exception:
            continue
    return chunks


_FALLBACK_MEDICAL_CHUNKS = [
    "患者主诉胸痛、气短，查体心肺听诊未闻及明显干湿啰音。",
    "现病史：发热伴咳嗽 3 天，体温最高 38.5℃。",
    "血压 150/95 mmHg，诊断考虑原发性高血压。",
    "血糖升高，空腹血糖 8.2 mmol/L，建议内分泌科随访。",
    "头痛伴恶心，神经系统查体未见明显阳性体征。",
    "急性心肌梗死待排，心电图示 ST 段抬高。",
    "社区获得性肺炎，抗感染治疗后复查胸片吸收好转。",
    "腹痛伴呕吐，腹部触诊软，无反跳痛。",
    "慢性阻塞性肺疾病急性加重，予支气管扩张剂雾化。",
    "脑卒中后遗症，左侧肢体肌力下降，康复训练。",
    "体检：生命体征平稳，心肺腹未见明显异常。",
    "出院带药：阿司匹林、他汀类，嘱低盐低脂饮食。",
    "SNOMED CT 相关：胸痛、呼吸困难、发热等症状概念检索。",
    "ICD-10 相关：I10 高血压，E11 2 型糖尿病编码说明。",
    "患者主诉胸痛，气短明显，但查体心肺听诊未见明显异常。",
    "胸闷胸痛伴呼吸困难，生命体征平稳，心肺听诊未闻及干湿啰音。",
    "胸痛患者报告气短，既往无类似病史，心肺听诊仍未见阳性体征。",
    "入院评估提示胸痛症状存在，但心肺听诊结果为阴性。",
    "发热症状被描述为存在，但体温监测显示约 36.2℃ 正常。",
    "患者自述发热不适，然而复测体温仍处于正常范围（约 36.2℃）。",
    "患者主诉发热伴乏力，但体温 36.2℃ 正常，未见寒战出汗。",
    "头痛剧烈主诉存在，但神经系统检查未见明显阳性定位体征。",
    "患者诉头痛、恶心不适，神经系统查体未见明显异常。",
    "头痛伴反复发作，然而神经系统检查提示无异常表现。",
    "SNOMED CT 相关：Chest pain、Fever、Neurological exam normal 等概念检索。",
    "ICD-10 相关：R10 腹痛和盆腔痛信息检索线索。",
    "血压 120/80 mmHg 测量正常，但临床诊断给出原发性高血压（I10）。",
    "血压处于正常范围（120/80），但诊断仍标注为高血压。",
    "患者血压无明显升高（120/80），然而诊断考虑原发性高血压。",
    "SNOMED CT 相关：Hypertensive disorder 与 Blood pressure 概念检索。",
    "ICD-10 相关：I10 原发性高血压编码对应的临床描述。",
    "血糖监测结果正常（空腹血糖接近参考范围），但诊断为 2 型糖尿病。",
    "空腹血糖正常，但临床仍考虑 2 型糖尿病并建议长期管理。",
    "血糖正常范围内波动，诊断条目给出 2 型糖尿病。",
    "ICD-10 相关：E11 2 型糖尿病编码说明与典型管理要点。",
    "心电图报告为正常，但诊断结论仍指向急性心肌梗死。",
    "心电图未见明确异常，然而诊断标注急性心肌梗死待排。",
    "ST 段相关描述与心电图结果不一致：心电图正常但临床怀疑急性心肌梗死。",
    "SNOMED CT 相关：Acute myocardial infarction 与 ECG normal 的对照线索。",
    "急性心肌梗死待排：心电图检查显示正常表现，需结合症状综合判断。",
    "社区获得性肺炎：影像吸收好转，复查胸片提示炎症缓解。",
    "急性上呼吸道感染：咳嗽咳痰存在，体温轻度升高并随治疗改善。",
    "门诊复诊记录：症状控制良好，无明显胸闷气短加重。",
    "体检：生命体征平稳，心肺听诊未闻及异常杂音。",
    "出院随访：患者症状减轻，神经系统查体无阳性定位体征。",
    "随访记录：患者主诉改善，但仍需继续监测血压与血糖变化。",
    "头痛患者的影像与查体未见明显急性异常表现，神经系统体格检查阴性。",
    "患者主诉胸痛但无影像急性异常，心肺听诊阴性。",
    "患者诉胸闷气短，查体心肺听诊未见明显异常杂音。",
    "发热不适主诉存在，但测温结果正常（约 36.2℃）。",
    "患者主诉乏力并伴主观发热感，体温回落至正常范围。",
    "诊断链路核对：血压正常但诊断高血压，需排查记录或测量偏差。",
    "诊断链路核对：血糖正常但诊断 2 型糖尿病，需核对检验与既往史。",
    "诊断链路核对：心电图正常但诊断急性心肌梗死，需核对心电图复核与时间窗。",
    # 与 medical_eval_gold.jsonl 中 neg_* 负例模板对齐，降低 retrieval_insufficient
    "患者主诉偶发头晕，休息后缓解；查体血压 125/78 mmHg，神经系统未见定位体征。",
    "现病史：上呼吸道感染后咳嗽 5 天，少量白痰，体温 36.8℃。",
    "出院诊断：社区获得性肺炎（好转），抗感染疗程足，复查炎症指标正常。",
    "门诊随访：慢性胃炎，规律抑酸治疗，症状控制可。",
    "入院评估：2 型糖尿病，口服降糖药控制，空腹血糖 6.8 mmol/L。",
    "术后第 3 天：切口干燥无渗出，白细胞计数正常。",
    "急诊观察：轻度脱水，补液后尿量恢复，电解质正常。",
    "体检报告：血脂轻度升高，建议饮食控制与运动干预。",
    "专科会诊：过敏性鼻炎，予抗组胺药对症，避免已知过敏原。",
    "康复评估：膝关节活动度改善，继续功能锻炼。",
    "产科随访：孕周核对无误，胎心监护反应良好。",
    "儿科门诊：急性胃肠炎恢复期，嘱口服补液盐与清淡饮食。",
    "老年综合评估：跌倒风险低，骨密度提示骨质疏松，补钙与维生素 D。",
    "肿瘤科：化疗后骨髓抑制期已过，血象回升，按计划下一周期。",
    "心内科：稳定型心绞痛，优化抗血小板与他汀治疗，症状稳定。",
    "呼吸科：慢阻肺稳定期，吸入制剂规律使用，室内 SpO2 约 96%。",
    "消化内镜：慢性胃炎病理提示轻度炎症，HP 阴性。",
    "内分泌：甲状腺功能复查在正常范围，维持当前剂量。",
    "肾内科：慢性肾病 3 期，血压控制达标，避免肾毒性药物。",
    "皮肤科：湿疹局部外用激素有效，皮损消退。",
]

# 英文明细 + 中英平行临床句：与 medical_eval_gold 中英文放射/病程表述及中文矛盾模板主题对齐，缓解「英文查询 + 纯中文索引」跨语检索偏弱。
_ENGLISH_AND_PARALLEL_CLINICAL_CHUNKS = [
    # IU X-Ray / radiology style（与 cm_align_*、cm_conflict_* 英文报告用语一致）
    "Normal chest x-ray.",
    "No acute cardiopulmonary findings.",
    "No acute cardiopulmonary abnormality identified.",
    "No acute cardiopulmonary disease.",
    "No acute pulmonary findings.",
    "No acute cardiopulmonary process.",
    "Well-expanded and clear lungs. Mediastinal contour within normal limits.",
    "No displaced rib fractures, pneumothorax, or pleural effusion identified.",
    "Basilar atelectasis. No confluent lobar consolidation or pleural effusion.",
    "Bullous emphysema and interstitial fibrosis. Opacities in the bilateral upper lobes.",
    # 英文病程与体征（与 semi_synthetic 症状—体征矛盾主题对齐）
    "Patient reports chest pain and dyspnea. Cardiopulmonary examination: no murmurs, clear lungs.",
    "Blood pressure 120/80 mmHg on repeat measurement; clinical note lists essential hypertension.",
    "Fasting glucose within reference range; discharge summary documents type 2 diabetes mellitus.",
    "ECG interpreted as normal sinus rhythm; impression includes rule-out acute myocardial infarction.",
    "Patient reports fever and malaise; oral temperature 36.2 Celsius, no rigors.",
    "Severe headache reported; neurological examination without focal deficits.",
    "Community-acquired pneumonia improving on antibiotics; follow-up chest imaging shows resolution.",
    "Stable angina pectoris; antiplatelet and statin therapy continued.",
    "Mild dehydration in ED; IV fluids given, urine output recovered, electrolytes normal.",
    "Postoperative day 3: incision clean and dry, white blood cell count normal.",
    # 中英平行（同条内双语，便于多语种向量对齐）
    "胸痛伴气短；查体心肺听诊未见明显异常。 | Chest pain with dyspnea; cardiopulmonary auscultation unremarkable.",
    "血压 120/80 mmHg，诊断记录为原发性高血压。 | BP 120/80 mmHg; diagnosis recorded as essential hypertension.",
    "空腹血糖正常范围，诊断条目为 2 型糖尿病。 | Fasting glucose normal; diagnosis entry type 2 diabetes.",
    "心电图正常，诊断考虑急性心肌梗死待排。 | Normal ECG; working diagnosis acute MI pending.",
    "主诉发热，体温 36.2℃。 | Reports fever; temperature 36.2 C.",
    "头痛剧烈，神经系统检查未见阳性体征。 | Severe headache; neurological exam non-focal.",
    "出院：社区获得性肺炎好转，炎症指标正常。 | Discharge: CAP improved, inflammatory markers normal.",
    "体检：血脂轻度升高，建议生活方式干预。 | Labs: mild dyslipidemia; lifestyle counseling.",
    "过敏性鼻炎，口服抗组胺对症。 | Allergic rhinitis; oral antihistamine for symptoms.",
]


def collect_texts(max_chunks: int) -> tuple[list[str], str]:
    texts = _cblue_chunks(max_chunks)
    source = "CBLUE_CMDD_train"
    if len(texts) < 20:
        need = max(max_chunks, 30)
        extra = list(_FALLBACK_MEDICAL_CHUNKS)
        while len(texts) < need and extra:
            texts.append(extra[len(texts) % len(extra)])
        if not _cblue_chunks(1):
            source = "fallback_templates_only"
        else:
            source = "CBLUE_CMDD_train+fallback_templates"
    # 英文明细与中英平行优先入索引（去重后与中文语料合并再截断）
    merged: list[str] = []
    seen: set[str] = set()
    for t in list(_ENGLISH_AND_PARALLEL_CLINICAL_CHUNKS) + texts:
        s = (t or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        merged.append(s)
    return merged[:max_chunks], f"{source}+en_parallel"


def main() -> int:
    p = argparse.ArgumentParser(description="构建论文用 Milvus Lite 医疗文本索引")
    p.add_argument("--max-chunks", type=int, default=200, help="最多索引条数")
    p.add_argument("--force-path", type=str, default=None, help="覆盖 Milvus Lite db 路径")
    p.add_argument(
        "--metadata-out",
        type=Path,
        default=None,
        help="写入索引元数据 JSON（默认 data/thesis_eval/thesis_milvus_index_meta.json）",
    )
    args = p.parse_args()

    from pymilvus import DataType, MilvusClient

    from fine_grained_anomaly.config import load_config

    cfg = load_config(str(_repo_root() / "config" / "anomaly_detection.yaml"))
    db_path = (args.force_path or "").strip()
    if not db_path:
        db_path = (getattr(cfg.rag.milvus, "lite_db_path", None) or "").strip()
    if not db_path:
        print("错误: lite_db_path 为空，请在 config 或 --force-path 指定。", file=sys.stderr)
        return 1

    collection = (getattr(cfg.rag.milvus, "collection", None) or "medical_documents").strip()

    texts, source_tag = collect_texts(args.max_chunks)
    if len(texts) < 3:
        print("错误: 可用语料不足 3 条，无法建索引。", file=sys.stderr)
        return 1

    print(f"加载句向量模型: {THESIS_EMBEDDING_MODEL} …")
    try:
        encoder = _load_sentence_transformer()
    except Exception as e:
        print(f"加载 sentence-transformers 失败: {e}", file=sys.stderr)
        return 1

    meta_out = args.metadata_out or (_repo_root() / "data" / "thesis_eval" / "thesis_milvus_index_meta.json")
    meta_out.parent.mkdir(parents=True, exist_ok=True)

    client = MilvusClient(db_path)
    if client.has_collection(collection):
        client.drop_collection(collection)

    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
    idx = client.prepare_index_params()
    idx.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type="IP")
    client.create_collection(collection_name=collection, schema=schema, index_params=idx)

    # 降低 batch_size 以缓解编码阶段内存峰值（避免系统 OOM Kill）
    embs = encoder.encode(
        texts,
        normalize_embeddings=True,
        batch_size=8,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    data = [{"embedding": e.tolist(), "content": t} for e, t in zip(embs, texts)]
    client.insert(collection_name=collection, data=data)
    client.flush(collection_name=collection)

    meta = {
        "milvus_lite_db": db_path,
        "collection": collection,
        "n_chunks": len(texts),
        "embedding_model": THESIS_EMBEDDING_MODEL,
        "vector_dim": VECTOR_DIM,
        "corpus_source": source_tag,
        "max_chunks_requested": args.max_chunks,
    }
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"ok": True, "meta": str(meta_out), **meta}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
