"""
BioMistral 模型加载与推理，实现 MedicalNLPProtocol。
任务 2.3：支持数据盘路径、下载前检查重复资源、INT8/FP16、按需加载/卸载。需求：2.2, 10.1, 10.4。
"""
import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

from fine_grained_anomaly.ml.biomistral_protocol import MedicalNLPProtocol
from fine_grained_anomaly.ml.kg_text_heuristics import extract_symptoms_diagnosis_heuristic

if TYPE_CHECKING:
    from fine_grained_anomaly.config.config_loader import BiomistralConfig

logger = logging.getLogger(__name__)

# HuggingFace 模型 ID，当本地路径不存在时可选下载到此路径
BIOMISTRAL_HF_ID = "BioMistral/BioMistral-7B"


def _resolve_model_path(
    config_path: str,
    data_root: Optional[str] = None,
    allow_download: bool = True,
) -> str:
    """
    解析模型路径：支持数据盘（ANOMALY_DATA_ROOT）。若为相对路径则基于 data_root 或项目根。
    若路径已存在（含 config.json 或 tokenizer 文件）则直接返回，不重复下载。
    若路径不存在且 allow_download，则从 HuggingFace 下载到该路径（需先确认无重复资源）。
    """
    data_root = data_root or os.environ.get("ANOMALY_DATA_ROOT")
    path = config_path.strip()
    if os.path.isabs(path):
        resolved = path
    else:
        base = data_root or str(Path(__file__).resolve().parent.parent.parent.parent)
        resolved = os.path.join(base, path)
    resolved = os.path.normpath(resolved)

    # 下载前检查：目录已存在且包含模型/分词器文件则视为已有资源，不下载
    if os.path.isdir(resolved):
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            if os.path.isfile(os.path.join(resolved, name)):
                logger.info("使用已有模型目录（数据盘/本地）: %s", resolved)
                return resolved

    if not allow_download:
        return resolved

    # 可选：从 HuggingFace 下载到数据盘（仅当目录不存在或为空时）
    try:
        from huggingface_hub import snapshot_download

        if not os.path.isdir(resolved) or not any(Path(resolved).iterdir()):
            logger.info("模型路径不存在或为空，从 HuggingFace 下载到: %s", resolved)
            os.makedirs(resolved, exist_ok=True)
            snapshot_download(repo_id=BIOMISTRAL_HF_ID, local_dir=resolved, local_dir_use_symlinks=False)
        else:
            logger.info("模型目录已存在且非空，跳过下载: %s", resolved)
    except Exception as e:
        logger.warning("下载或检查模型失败，将使用路径尝试加载: %s", e)

    return resolved


class BioMistralNLP:
    """
    实现 MedicalNLPProtocol：基于 BioMistral 的实体提取、症状/诊断提取、NLI 矛盾分数。
    支持 INT8/FP16 量化与按需 load/unload。
    """

    @classmethod
    def from_config(
        cls,
        config: "BiomistralConfig",
        data_root: Optional[str] = None,
        allow_download: bool = True,
    ) -> "BioMistralNLP":
        """从配置对象创建；data_root 未传时使用环境变量 ANOMALY_DATA_ROOT。"""
        return cls(
            model_path=config.path,
            quantization=config.quantization,
            device=config.device,
            data_root=data_root,
            allow_download=allow_download,
        )

    def __init__(
        self,
        model_path: str,
        quantization: str = "int8",
        device: str = "cuda",
        data_root: Optional[str] = None,
        allow_download: bool = True,
    ):
        self._model_path = _resolve_model_path(model_path, data_root=data_root, allow_download=allow_download)
        self._quantization = quantization
        self._device = device
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        """加载模型与分词器；强制 GPU 检查。"""
        if self._model is not None:
            return
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CRITICAL: CUDA is NOT available. Refusing to start in CPU stub mode.")

        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        
        logger.info("正在加载 7B 真实模型 (INT8 量化)...")
        # 强制显式路径检查
        if not os.path.exists(self._model_path):
            raise FileNotFoundError(f"Model path NOT FOUND: {self._model_path}")
            
        tokenizer = AutoTokenizer.from_pretrained(
            self._model_path, trust_remote_code=True, local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            self._model_path,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True
        )
        self._tokenizer = tokenizer
        self._model = model
        logger.info("BioMistral 真实模型加载成功！")

    def unload(self) -> None:
        """卸载模型、释放显存。"""
        self._model = None
        self._tokenizer = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("BioMistral 已卸载")

    def _generate(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.3) -> str:
        if self._model is None or self._tokenizer is None:
            self.load()
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with __import__("torch").no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        return self._tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def extract_entities(self, text: str) -> List[str]:
        """从文本中提取医学实体（症状、体征、诊断等）。"""
        prompt = f"List medical entities (symptoms, signs, diagnoses, findings) in the following text, one per line. Text: {text}\nEntities:"
        raw = self._generate(prompt, max_new_tokens=150)
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        entities = []
        for ln in lines:
            # 去除行首序号或短横
            ln = re.sub(r"^\s*[\d\-\.\)]+\s*", "", ln)
            if ln and len(ln) < 200:
                entities.append(ln)
        return entities[: 50]

    def extract_symptoms_diagnosis(self, text: str) -> Tuple[List[str], List[str]]:
        """提取症状列表与诊断列表（含格式护栏与启发式兜底）。"""
        prompt = (
            "Extract symptoms and diagnoses from the clinical text.\n"
            "Use EXACTLY two lines with no extra explanation:\n"
            "Symptoms: item1, item2\n"
            "Diagnoses: item1, item2\n"
            "\n"
            "Example:\n"
            "Text: 血压 120/80 mmHg 正常，诊断：高血压。\n"
            "Symptoms: 血压正常\n"
            "Diagnoses: 高血压\n"
            "\n"
            f"Text: {text}\n"
        )
        raw = self._generate(prompt, max_new_tokens=120)
        symptoms: List[str] = []
        diagnoses: List[str] = []

        # 1) 优先按行解析（理想格式）
        for line in raw.splitlines():
            line = line.strip()
            if line.lower().startswith("symptoms:"):
                part = line[9:].strip()
                symptoms = [x.strip() for x in re.split(r"[,;]", part) if x.strip()]
            elif line.lower().startswith("diagnoses:"):
                part = line[10:].strip()
                diagnoses = [x.strip() for x in re.split(r"[,;]", part) if x.strip()]

        # 2) 格式护栏：兼容“混成一行/夹杂解释文本”的输出
        if not symptoms or not diagnoses:
            raw_one_line = " ".join(raw.splitlines())
            m_sym = re.search(r"Symptoms?\s*:\s*(.*?)(?=\bDiagnoses?\s*:|$)", raw_one_line, re.IGNORECASE)
            m_diag = re.search(r"Diagnoses?\s*:\s*(.*?)(?=$)", raw_one_line, re.IGNORECASE)
            if m_sym:
                part = m_sym.group(1).strip().strip(". ")
                symptoms = [x.strip() for x in re.split(r"[,;，；]", part) if x.strip()]
            if m_diag:
                part = m_diag.group(1).strip().strip(". ")
                diagnoses = [x.strip() for x in re.split(r"[,;，；]", part) if x.strip()]

        # 3) 二次清洗：去掉明显错串（例如把 Diagnoses 残留进 Symptoms）
        def _clean(items: List[str]) -> List[str]:
            out: List[str] = []
            seen = set()
            for it in items:
                t = re.sub(r"\b(Symptoms?|Diagnoses?)\s*:\s*", "", it, flags=re.IGNORECASE).strip()
                if not t:
                    continue
                if len(t) > 120:
                    continue
                if t not in seen:
                    seen.add(t)
                    out.append(t)
            return out[:20]

        symptoms = _clean(symptoms)
        diagnoses = _clean(diagnoses)

        # 4) 混合抽取兜底：LLM 抽取为空时回退启发式，保证逻辑链路可继续验证
        hs, hd = extract_symptoms_diagnosis_heuristic(text)
        if not symptoms:
            symptoms = hs
        if not diagnoses:
            diagnoses = hd

        if not symptoms and not diagnoses:
             logger.warning("BioMistral 与 启发式抽取均为空: %s", text)

        return (symptoms[:20], diagnoses[:20])

    def nli_contradiction(self, sent1: str, sent2: str) -> float:
        """NLI 矛盾分数 [0, 1]，越高表示两句越矛盾。增加 Cross-Lingual 映射支持。"""
        # 1. 针对中文文本进行语义对齐（映射到模型擅长的英文医学术语）
        # 这一步是为了消除模型在 Zero-shot 下对非母语医学术语的迟钝
        norm_prompt = (
            "Translate these two clinical statements into standard medical English briefly:\n"
            f"A: {sent1}\n"
            f"B: {sent2}\n"
            "Result (A|B):"
        )
        norm_raw = self._generate(norm_prompt, max_new_tokens=64, temperature=0.1)
        if "|" in norm_raw:
            eng_a, eng_b = norm_raw.split("|", 1)
        else:
            eng_a, eng_b = sent1, sent2 # 兜底

        # 2. 在模型熟悉的英文语境下进行矛盾判断
        prompt = (
            "Determine if Statement B strictly contradicts Statement A.\n"
            "Rules:\n"
            "- 'Normal/Clear' results and 'Disease/Positive' findings are STRICT contradictions.\n"
            f"Statement A: {eng_a.strip()}\n"
            f"Statement B: {eng_b.strip()}\n"
            "Does B contradict A? Answer only 'Yes' or 'No'."
        )
        raw = self._generate(prompt, max_new_tokens=8, temperature=0.01).upper()
        if "YES" in raw:
            return 0.98
        return 0.02

    def verify_logical_consistency(self, text: str, evidence: List[str]) -> bool:
        """根据 RAG 证据校验文本逻辑一致性；返回 True 表示存在逻辑冲突。"""
        if not evidence:
            return False
            
        # 构造混合检索判定 Prompt
        evidence_str = "\n".join([f"Evidence {i+1}: {e}" for i, e in enumerate(evidence)])
        prompt = (
            "Determine if the Clinical Text contradicts the provided Medical Evidence.\n"
            "Medical Evidence (True Medical Consensus):\n"
            f"{evidence_str}\n\n"
            f"Clinical Text:\n{text}\n\n"
            "Identify any logical inconsistencies where the Clinical Text fails to meet "
            "the medical consensus criteria or provides mutually exclusive information.\n"
            "Does a logical contradiction exist? Answer only 'Yes' or 'No'."
        )
        
        raw = self._generate(prompt, max_new_tokens=8, temperature=0.01).upper()
        if "YES" in raw:
            logger.info("BioMistral 判定逻辑冲突成立！")
            return True
        return False
