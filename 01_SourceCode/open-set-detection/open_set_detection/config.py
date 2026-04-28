# 运行时配置：从文件/环境变量加载（T006）
# 选项如 mode、prompt 覆盖等
#
# T029/FR-012/FR-013：仅使用本地/项目 LLM 与 RAG，不将原始医疗数据发送至外部 API。
# 本模块不调用外部 API；调用方须保证 rag_retrieve/llm_detect 为本地或项目内实现。

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any


def _float_env(key: str, default: float) -> float:
    """从环境变量读取 float；未设置或空串则用默认值。"""
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _truthy_env(key: str) -> bool:
    """环境变量为 1/true/yes/on（大小写不敏感）时为真。"""
    raw = (os.environ.get(key) or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


@dataclass
class RuntimeConfig:
    """运行时选项。"""

    mode: str = "zero_shot"
    prompt_template_override: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    config_path: str | None = None
    # 开放集 detector：已知/未知阈值与 OOD 曲线（见 detector.py）
    known_threshold: float = 0.5
    ood_gamma: float = 1.5
    evidence_weight: float = 0.1
    # RAAD-LLM：检索均值 / LLM 初置信 / 上游置信 融合权重（归一化后和为 1）
    raad_w_rag: float = 0.2
    raad_w_llm: float = 0.3
    raad_w_upstream: float = 0.5
    # 可选幻觉维度：与 options.enable_hallucination 配合；后者优先
    hallucination_enabled: bool = False
    _extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        """从环境变量加载。"""
        ood_gamma = _float_env("OPEN_SET_OOD_GAMMA", 1.5)
        if ood_gamma <= 0:
            ood_gamma = 1.5
        known_threshold = _float_env("OPEN_SET_KNOWN_THRESHOLD", 0.5)
        known_threshold = max(0.0, min(1.0, known_threshold))
        evidence_weight = _float_env("OPEN_SET_EVIDENCE_WEIGHT", 0.1)
        evidence_weight = max(0.0, min(1.0, evidence_weight))
        wr = max(0.0, _float_env("OPEN_SET_RAAD_W_RAG", 0.2))
        wl = max(0.0, _float_env("OPEN_SET_RAAD_W_LLM", 0.3))
        wu = max(0.0, _float_env("OPEN_SET_RAAD_W_UPSTREAM", 0.5))
        s = wr + wl + wu
        if s <= 0:
            wr, wl, wu = 0.2, 0.3, 0.5
        else:
            wr, wl, wu = wr / s, wl / s, wu / s
        return cls(
            mode=os.environ.get("OPEN_SET_MODE", "zero_shot"),
            prompt_template_override=os.environ.get("OPEN_SET_PROMPT_OVERRIDE") or None,
            temperature=float(t) if (t := os.environ.get("OPEN_SET_TEMPERATURE")) else None,
            max_tokens=int(m) if (m := os.environ.get("OPEN_SET_MAX_TOKENS")) else None,
            config_path=os.environ.get("OPEN_SET_CONFIG_PATH") or None,
            known_threshold=known_threshold,
            ood_gamma=ood_gamma,
            evidence_weight=evidence_weight,
            raad_w_rag=wr,
            raad_w_llm=wl,
            raad_w_upstream=wu,
            hallucination_enabled=_truthy_env("OPEN_SET_HALLUCINATION"),
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> "RuntimeConfig":
        """从 path 或环境变量指定路径加载；未指定则仅用环境变量。"""
        cfg = cls.from_env()
        p = path or cfg.config_path
        if p and Path(p).exists():
            # 简单键值文件或 JSON 可在此解析，此处仅占位
            cfg._extra["config_file"] = str(p)
        return cfg


def apply_runtime_overrides(
    base: RuntimeConfig,
    overrides: dict[str, Any] | None,
) -> RuntimeConfig:
    """用 dict 覆盖 RuntimeConfig 中的数值字段（用于 API options.runtime_overrides）。"""
    if not overrides:
        return base
    updates: dict[str, Any] = {}
    for k in (
        "known_threshold",
        "ood_gamma",
        "evidence_weight",
        "raad_w_rag",
        "raad_w_llm",
        "raad_w_upstream",
    ):
        if k not in overrides or overrides[k] is None:
            continue
        try:
            fv = float(overrides[k])
        except (TypeError, ValueError):
            continue
        if k in ("known_threshold", "evidence_weight"):
            fv = max(0.0, min(1.0, fv))
        if k == "ood_gamma" and fv <= 0:
            continue
        updates[k] = fv
    if "temperature" in overrides and overrides["temperature"] is not None:
        try:
            updates["temperature"] = float(overrides["temperature"])
        except (TypeError, ValueError):
            pass
    if "max_tokens" in overrides and overrides["max_tokens"] is not None:
        try:
            updates["max_tokens"] = int(overrides["max_tokens"])
        except (TypeError, ValueError):
            pass
    if "prompt_template_override" in overrides and overrides["prompt_template_override"] is not None:
        pto = overrides["prompt_template_override"]
        if isinstance(pto, str):
            updates["prompt_template_override"] = pto
    if "hallucination_enabled" in overrides and overrides["hallucination_enabled"] is not None:
        he = overrides["hallucination_enabled"]
        if isinstance(he, bool):
            updates["hallucination_enabled"] = he
        elif isinstance(he, str):
            updates["hallucination_enabled"] = he.strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
    if not updates:
        return base
    return replace(base, **updates)
