"""
检测器工厂：按配置创建语义矛盾、逻辑不一致检测器，优先注入真实 BioMistral（路径可用时），否则 Stub。
逻辑不一致检测器可选注入 KnowledgeGraphService（从 config.knowledge_graph 创建）。
"""
from typing import TYPE_CHECKING, Callable, Optional

from fine_grained_anomaly.detectors.logical_inconsistency import LogicalInconsistencyDetector
from fine_grained_anomaly.detectors.semantic_contradiction import SemanticContradictionDetector
from fine_grained_anomaly.ml import create_medical_nlp
from fine_grained_anomaly.ml.biomistral_protocol import MedicalNLPProtocol
from fine_grained_anomaly.rag import RAGIntegrationService

try:
    from fine_grained_anomaly.kg import KnowledgeGraphService
except ImportError:
    KnowledgeGraphService = None  # type: ignore


def create_semantic_contradiction_detector(
    rag_service: RAGIntegrationService,
    biomistral_config: "BiomistralConfig",
    data_root: Optional[str] = None,
    allow_download: bool = False,
    contradiction_threshold: Optional[float] = None,
    enable_rule_branch: bool = True,
    rule_confidence_cap: float = 1.0,
    nli_only_mode: bool = False,
    medical_nlp: Optional[MedicalNLPProtocol] = None,
) -> SemanticContradictionDetector:
    """
    创建语义矛盾检测器。当 config.models.biomistral 路径有效时使用真实 BioMistral，否则 Stub。
    contradiction_threshold 未传时使用 config.detection.confidence_threshold。
    若传入 medical_nlp（与逻辑检测器共享同一实例），避免单次请求内重复加载 7B 权重导致 OOM。
    """
    if medical_nlp is not None:
        nlp = medical_nlp
    else:
        if not biomistral_config.path or not str(biomistral_config.path).strip():
            raise ValueError("CRITICAL: BioMistral model path is empty. Model-driven detection required.")
        nlp = create_medical_nlp(biomistral_config, data_root=data_root, allow_download=allow_download)
        if hasattr(nlp, "load"):
            nlp.load()

    threshold = contradiction_threshold if contradiction_threshold is not None else 0.6
    return SemanticContradictionDetector(
        rag_service=rag_service,
        medical_nlp=nlp,
        contradiction_threshold=threshold,
        enable_rule_branch=enable_rule_branch,
        rule_confidence_cap=rule_confidence_cap,
        nli_only_mode=nli_only_mode,
    )


def create_logical_inconsistency_detector(
    rag_service: RAGIntegrationService,
    biomistral_config: "BiomistralConfig",
    data_root: Optional[str] = None,
    allow_download: bool = False,
    kg_service: Optional["KnowledgeGraphService"] = None,
    on_kg_issue: Optional[Callable[[str], None]] = None,
    enable_rule_branch: bool = True,
    kg_first_mode: bool = False,
    medical_nlp: Optional[MedicalNLPProtocol] = None,
) -> LogicalInconsistencyDetector:
    """
    创建逻辑不一致检测器。当 config.models.biomistral 路径有效时使用真实 BioMistral，否则 Stub。
    可选注入 kg_service，启用图谱路径验证与 GraphRAG/Agentic Traversal。
    """
    if medical_nlp is not None:
        nlp = medical_nlp
    else:
        nlp = create_medical_nlp(biomistral_config, data_root=data_root, allow_download=allow_download)
    return LogicalInconsistencyDetector(
        rag_service=rag_service,
        medical_nlp=nlp,
        kg_service=kg_service,
        on_kg_issue=on_kg_issue,
        enable_rule_branch=enable_rule_branch,
        kg_first_mode=kg_first_mode,
    )


def create_semantic_contradiction_detector_from_config(
    rag_service: RAGIntegrationService,
    config: "AnomalyDetectionConfig",
    data_root: Optional[str] = None,
    allow_download: bool = False,
    medical_nlp: Optional[MedicalNLPProtocol] = None,
) -> SemanticContradictionDetector:
    """从完整配置创建语义矛盾检测器（优先真实 BioMistral）。"""
    mode = getattr(getattr(config, "experiment", None), "mode", "system_robustness")
    enable_rule_branch = mode != "knowledge_effect"
    nli_only_mode = mode == "knowledge_effect"
    rule_conf_cap = 1.0 if mode == "system_robustness" else 0.35
    return create_semantic_contradiction_detector(
        rag_service=rag_service,
        biomistral_config=config.models.biomistral,
        data_root=data_root,
        allow_download=allow_download,
        contradiction_threshold=config.detection.confidence_threshold,
        enable_rule_branch=enable_rule_branch,
        rule_confidence_cap=rule_conf_cap,
        nli_only_mode=nli_only_mode,
        medical_nlp=medical_nlp,
    )


def create_knowledge_graph_service_from_config(
    config: "AnomalyDetectionConfig",
    rag_service: Optional[RAGIntegrationService] = None,
) -> Optional["KnowledgeGraphService"]:
    """从 config.knowledge_graph 创建 KnowledgeGraphService；kuzu_db_path 非空时用 Kùzu（无 Docker）。"""
    if KnowledgeGraphService is None:
        return None
    kg = config.knowledge_graph
    neo = kg.neo4j
    kuzu_path = getattr(kg, "kuzu_db_path", None) or ""
    return KnowledgeGraphService(
        neo4j_uri=neo.uri,
        neo4j_user=neo.user,
        neo4j_password=neo.password,
        max_nodes=kg.max_nodes,
        query_timeout_seconds=kg.query_timeout,
        rag_service=rag_service,
        kuzu_db_path=kuzu_path if kuzu_path else None,
    )


def create_logical_inconsistency_detector_from_config(
    rag_service: RAGIntegrationService,
    config: "AnomalyDetectionConfig",
    data_root: Optional[str] = None,
    allow_download: bool = False,
    kg_service: Optional["KnowledgeGraphService"] = None,
    on_kg_issue: Optional[Callable[[str], None]] = None,
    medical_nlp: Optional[MedicalNLPProtocol] = None,
) -> LogicalInconsistencyDetector:
    """从完整配置创建逻辑不一致检测器（优先真实 BioMistral）；若未传 kg_service 则按 config 尝试创建。"""
    mode = getattr(getattr(config, "experiment", None), "mode", "system_robustness")
    enable_rule_branch = mode != "knowledge_effect"
    kg_first_mode = mode == "knowledge_effect"
    if kg_service is None and KnowledgeGraphService is not None:
        kg_service = create_knowledge_graph_service_from_config(config, rag_service=rag_service)
    return create_logical_inconsistency_detector(
        rag_service=rag_service,
        biomistral_config=config.models.biomistral,
        data_root=data_root,
        allow_download=allow_download,
        kg_service=kg_service,
        on_kg_issue=on_kg_issue,
        enable_rule_branch=enable_rule_branch,
        kg_first_mode=kg_first_mode,
        medical_nlp=medical_nlp,
    )


if TYPE_CHECKING:
    from fine_grained_anomaly.config.config_loader import AnomalyDetectionConfig, BiomistralConfig
