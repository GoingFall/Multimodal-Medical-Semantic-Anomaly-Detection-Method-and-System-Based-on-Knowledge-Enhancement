# 医疗 NLP 接口与工厂。BioMistral 实现延迟导入，避免 Stub 路径下加载 torch。
from typing import TYPE_CHECKING, Dict, Optional, Tuple

from fine_grained_anomaly.ml.biomistral_protocol import MedicalNLPProtocol, MedicalNLPStub

_NLP_CACHE: Dict[str, MedicalNLPProtocol] = {}


def _get_biomistral_impl() -> Tuple[Optional[type], Optional[object]]:
    try:
        from fine_grained_anomaly.ml.biomistral_impl import BioMistralNLP, _resolve_model_path

        return BioMistralNLP, _resolve_model_path
    except ImportError:
        return None, None


def create_medical_nlp(
    biomistral_config: "BiomistralConfig",
    data_root: Optional[str] = None,
    allow_download: bool = False,
) -> MedicalNLPProtocol:
    """
    按配置创建 MedicalNLPProtocol：路径有效且 BioMistral 可用时返回 BioMistralNLP，否则返回 MedicalNLPStub。
    """
    if not biomistral_config.path or not biomistral_config.path.strip():
        return MedicalNLPStub()
    BioMistralNLP, _resolve_model_path = _get_biomistral_impl()
    if BioMistralNLP is None or _resolve_model_path is None:
        return MedicalNLPStub()
    import os

    resolved = _resolve_model_path(
        biomistral_config.path.strip(),
        data_root=data_root or os.environ.get("ANOMALY_DATA_ROOT"),
        allow_download=False,
    )
    if not os.path.isdir(resolved) or not os.path.isfile(os.path.join(resolved, "config.json")):
        if allow_download and BioMistralNLP is not None:
            return BioMistralNLP.from_config(biomistral_config, data_root=data_root, allow_download=True)
        return MedicalNLPStub()
    cache_key = "|".join(
        [
            resolved,
            str(getattr(biomistral_config, "quantization", "")),
            str(getattr(biomistral_config, "device", "")),
        ]
    )
    cached = _NLP_CACHE.get(cache_key)
    if cached is not None:
        return cached
    nlp = BioMistralNLP.from_config(biomistral_config, data_root=data_root, allow_download=allow_download)
    _NLP_CACHE[cache_key] = nlp
    return nlp


if TYPE_CHECKING:
    from fine_grained_anomaly.config.config_loader import BiomistralConfig

BioMistralNLP = None  # 延迟加载，请用 create_medical_nlp
__all__ = ["MedicalNLPProtocol", "MedicalNLPStub", "BioMistralNLP", "create_medical_nlp"]
