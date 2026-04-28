"""
配置加载与验证。支持从 YAML 加载、环境变量占位符替换（如 ${NEO4J_PASSWORD}）、必填项与范围校验。
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator


def _substitute_env(value: Any) -> Any:
    """递归将字符串中的 ${VAR} 替换为环境变量值。"""
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")
        return pattern.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _substitute_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env(v) for v in value]
    return value


class DetectionConfig(BaseModel):
    """检测开关与阈值。"""
    enabled_types: list[str]
    confidence_threshold: float
    timeout_seconds: int

    @field_validator("confidence_threshold")
    @classmethod
    def confidence_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence_threshold 必须在 [0, 1] 范围内")
        return v

    @field_validator("timeout_seconds")
    @classmethod
    def timeout_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("timeout_seconds 必须大于 0")
        return v


class BiomistralConfig(BaseModel):
    path: str
    quantization: str  # int8 | fp16 | fp32
    device: str = "cuda"

    @field_validator("quantization")
    @classmethod
    def quantization_allowed(cls, v: str) -> str:
        if v not in ("int8", "fp16", "fp32"):
            raise ValueError("quantization 必须为 int8 | fp16 | fp32")
        return v


class FAPromptConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/FAPrompt"


class ModelsConfig(BaseModel):
    biomistral: BiomistralConfig
    faprompt: FAPromptConfig


class MilvusConfig(BaseModel):
    host: str = "localhost"
    port: int = 19530
    collection: str = "medical_documents"
    lite_db_path: Optional[str] = None  # 非空时优先使用 Milvus Lite（嵌入式），见 MILVUS_SETUP.md


class RAGConfig(BaseModel):
    milvus: MilvusConfig
    top_k: int = 3
    min_relevance: float = 0.0
    # 向量检索向 Milvus 请求的候选条数上限；None 时由 RAGIntegrationService 按 top_k 与 min_chunks 自动计算
    search_candidate_limit: Optional[int] = None

    @field_validator("min_relevance")
    @classmethod
    def relevance_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("min_relevance 必须在 [0, 1] 范围内")
        return v

    @field_validator("search_candidate_limit")
    @classmethod
    def search_candidate_limit_range(cls, v: Optional[int]) -> Optional[int]:
        if v is None:
            return v
        if not 1 <= int(v) <= 100:
            raise ValueError("search_candidate_limit 须为 1～100 的整数或留空（None）")
        return int(v)


class Neo4jConfig(BaseModel):
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = ""


class KnowledgeGraphConfig(BaseModel):
    kuzu_db_path: Optional[str] = None  # 非空时优先使用 Kùzu 嵌入式图库（无 Docker）
    neo4j: Neo4jConfig
    max_depth: int = 3
    max_nodes: int = 100
    query_timeout: int = 5

    @field_validator("max_nodes")
    @classmethod
    def max_nodes_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("max_nodes 必须大于 0")
        return v

    @field_validator("query_timeout")
    @classmethod
    def query_timeout_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("query_timeout 必须大于 0")
        return v


class AgentSkillConfig(BaseModel):
    trigger_keywords: list[str]


class AgentConfig(BaseModel):
    anomaly_skill: AgentSkillConfig
    hallucination_skill: AgentSkillConfig


class PrivacyConfig(BaseModel):
    enable_pii_removal: bool = True
    encrypt_storage: bool = True
    log_sensitive_info: bool = False


class PerformanceConfig(BaseModel):
    batch_size: int = 10
    enable_cache: bool = True
    log_metrics: bool = True

    @field_validator("batch_size")
    @classmethod
    def batch_size_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("batch_size 必须大于 0")
        return v


class CrossModalMethodEntry(BaseModel):
    """跨模态评分方法及其阈值（量纲仅在本方法内有效，禁止混用）。"""

    threshold: float = 0.5

    @field_validator("threshold")
    @classmethod
    def threshold_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("threshold 必须在 [0, 1]")
        return v


class CrossModalBackendEntry(BaseModel):
    """多模型集成中的一路 HTTP 评分后端。"""

    http_base_url: str = ""
    method_id: str = "http_v1"
    weight: float = 1.0
    http_path: str = "/score"
    http_headers: Dict[str, str] = Field(default_factory=dict)

    @field_validator("weight")
    @classmethod
    def weight_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("ensemble backend weight 必须 >= 0")
        return v


class CrossModalFusionConfig(BaseModel):
    """融合 fused_score（与 default_method_id 对应 methods 条目的 threshold 比较）。"""

    mode: str = "linear"  # linear | min | max

    @field_validator("mode")
    @classmethod
    def mode_allowed(cls, v: str) -> str:
        if v not in ("linear", "min", "max"):
            raise ValueError("fusion.mode 必须为 linear | min | max")
        return v


class CrossModalCalibrationConfig(BaseModel):
    """离线校准参数文件（由 scripts/fit_cross_modal_calibration.py 生成）。"""

    kind: str = "none"  # none | platt | linear
    file_path: str = ""

    @field_validator("kind")
    @classmethod
    def kind_allowed(cls, v: str) -> str:
        if v not in ("none", "platt", "linear", "isotonic"):
            raise ValueError("calibration.kind 必须为 none | platt | linear | isotonic")
        return v


class CrossModalGrayZoneConfig(BaseModel):
    """灰区：接近阈值时二次判别以压 FP。"""

    enabled: bool = False
    delta: float = 0.03
    suppress_on_disagreement: bool = True
    rescore_normalized_text: bool = False

    @field_validator("delta")
    @classmethod
    def delta_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("gray_zone.delta 必须 >= 0")
        return v


class CrossModalConfig(BaseModel):
    default_method_id: str = "stub_v1"
    methods: Dict[str, CrossModalMethodEntry] = Field(
        default_factory=lambda: {"stub_v1": CrossModalMethodEntry(threshold=0.5)}
    )
    # 非空时可用 HttpCrossModalScorer 对接外部服务（默认空，避免误连）
    http_base_url: str = ""
    http_timeout: float = 3.0
    http_path: str = "/score"
    http_headers: Dict[str, str] = Field(default_factory=dict)
    # 若 ensemble_backends 非空，则按融合模式调用多路；否则仅 http_base_url 单路
    ensemble_backends: List[CrossModalBackendEntry] = Field(default_factory=list)
    fusion: CrossModalFusionConfig = Field(default_factory=CrossModalFusionConfig)
    calibration: CrossModalCalibrationConfig = Field(default_factory=CrossModalCalibrationConfig)
    gray_zone: CrossModalGrayZoneConfig = Field(default_factory=CrossModalGrayZoneConfig)

    @field_validator("http_timeout")
    @classmethod
    def http_timeout_positive(cls, v: Union[int, float]) -> float:
        f = float(v)
        if f <= 0:
            raise ValueError("http_timeout 必须大于 0")
        return f


class ExperimentConfig(BaseModel):
    """实验论证模式配置。"""

    mode: str = "system_robustness"  # system_robustness | knowledge_effect

    @field_validator("mode")
    @classmethod
    def mode_allowed(cls, v: str) -> str:
        allowed = {"system_robustness", "knowledge_effect"}
        if v not in allowed:
            raise ValueError("experiment.mode 必须为 system_robustness | knowledge_effect")
        return v


class AnomalyDetectionConfig(BaseModel):
    """根配置模型。"""
    detection: DetectionConfig
    models: ModelsConfig
    rag: RAGConfig
    knowledge_graph: KnowledgeGraphConfig
    agent: AgentConfig
    privacy: PrivacyConfig
    performance: PerformanceConfig
    cross_modal: CrossModalConfig = Field(default_factory=CrossModalConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)


def load_config(config_path: Optional[str] = None) -> AnomalyDetectionConfig:
    """
    从 YAML 文件加载配置，替换环境变量占位符并验证。

    Args:
        config_path: 配置文件路径。若为 None，则使用模块 config 目录下的 anomaly_detection.yaml。

    Returns:
        验证后的配置对象。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 配置文件为空或验证失败。
    """
    if config_path is None:
        base = Path(__file__).resolve().parent.parent.parent.parent  # 到 experiments/fine_grained_anomaly
        config_path = str(base / "config" / "anomaly_detection.yaml")
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ValueError("配置文件为空")
    data = _substitute_env(data)
    return AnomalyDetectionConfig.model_validate(data)
