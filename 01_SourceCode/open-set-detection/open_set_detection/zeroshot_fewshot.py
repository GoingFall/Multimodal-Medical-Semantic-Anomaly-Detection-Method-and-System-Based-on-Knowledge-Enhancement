# 零样本/少样本配置与推理（T015-T017）
# 零样本：提示 + RAG 检索，经 _core_detect 与默认开放集曲线对齐
# 少样本：配置加载与存储；<3 示例时降级为零样本并记录警告

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from open_set_detection.config import RuntimeConfig, apply_runtime_overrides
from open_set_detection.detector import _core_detect
from open_set_detection.logging_config import get_logger
from open_set_detection.raad_llm import normalize_snippets

logger = get_logger(__name__)

# 少样本配置：type_or_pattern_id, examples≥3, prompt_template, temperature, max_tokens（data-model §3）
FewShotConfig = dict[str, Any]  # type_or_pattern_id, examples, prompt_template?, temperature?, max_tokens?

_config_store: dict[str, FewShotConfig] = {}


def load_fewshot_config(configs: list[FewShotConfig]) -> None:
    """加载少样本配置列表并存储。"""
    for c in configs:
        tid = c.get("type_or_pattern_id")
        if not tid:
            continue
        _config_store[str(tid)] = c


def load_fewshot_config_from_path(path: str | Path) -> None:
    """
    从 JSON 文件加载少样本配置：根为列表，或 `{"configs": [...]}`。
    """
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        load_fewshot_config(raw)
    elif isinstance(raw, dict) and isinstance(raw.get("configs"), list):
        load_fewshot_config(raw["configs"])
    else:
        raise ValueError("fewshot JSON 须为列表或含 configs 数组的对象")


def get_fewshot_config(type_or_pattern_id: str) -> FewShotConfig | None:
    """按类型/模式 ID 获取少样本配置。"""
    return _config_store.get(type_or_pattern_id)


def _merge_fewshot_runtime(
    rt: RuntimeConfig, cfg: FewShotConfig | None
) -> RuntimeConfig:
    """少样本配置中的 temperature/max_tokens 覆盖运行时（若存在）。"""
    if not cfg:
        return rt
    t = cfg.get("temperature")
    m = cfg.get("max_tokens")
    if t is None and m is None:
        return rt
    kw: dict[str, Any] = {}
    if t is not None:
        try:
            kw["temperature"] = float(t)
        except (TypeError, ValueError):
            pass
    if m is not None:
        try:
            kw["max_tokens"] = int(m)
        except (TypeError, ValueError):
            pass
    return replace(rt, **kw) if kw else rt


def _build_fewshot_query(
    cfg: FewShotConfig,
    validated_upstream: dict[str, Any],
    user_prompt: str | None,
) -> str | None:
    at = str(validated_upstream.get("anomaly_type", ""))
    tmpl = cfg.get("prompt_template")
    if tmpl and isinstance(tmpl, str):
        try:
            return tmpl.format(anomaly_type=at)
        except Exception:
            return f"{tmpl} {at}".strip()
    examples = cfg.get("examples") or []
    heads: list[str] = [at]
    for ex in examples[:3]:
        if isinstance(ex, dict):
            heads.append(str(ex.get("text") or ex)[:100])
        else:
            heads.append(str(ex)[:100])
    base = " | ".join(heads)
    if user_prompt:
        return f"{user_prompt} {base}".strip()
    return base or at


def zero_shot_detect(
    validated_upstream: dict[str, Any],
    prompt: str | None = None,
    rag_retrieve: Any = None,
    *,
    runtime: RuntimeConfig | None = None,
    runtime_overrides: dict[str, Any] | None = None,
    prefix_evidence: list[Any] | None = None,
) -> dict[str, Any]:
    """
    零样本：RAG 检索片段带 relevance，与 _core_detect 统一 label/ood_score。
    """
    rt = apply_runtime_overrides(runtime or RuntimeConfig.from_env(), runtime_overrides)
    evidence_extra: list[Any] = list(prefix_evidence or [])

    evidence_extra.append(
        {
            "source": "zeroshot_prompt_meta",
            "prompt_template_override_set": rt.prompt_template_override is not None,
            "temperature": rt.temperature,
            "max_tokens": rt.max_tokens,
            "query_prompt_head": (prompt or "")[:120],
        }
    )

    knowledge_refs: list[Any] = []
    query = (prompt or "").strip() or str(validated_upstream.get("anomaly_type", ""))

    if rag_retrieve is not None and callable(rag_retrieve):
        try:
            raw = rag_retrieve(query)
            snippets = normalize_snippets(raw)
            knowledge_refs = [s.get("id") for s in snippets[:5]]
            evidence_extra.append(
                {
                    "source": "zeroshot_rag",
                    "query_head": query[:120],
                    "n_snippets": len(snippets),
                }
            )
            # 顶层带 relevance，供 effective_confidence 聚合（勿嵌套在单条 dict 内）
            for s in snippets[:12]:
                evidence_extra.append(
                    {
                        "source": "zeroshot_snippet",
                        "relevance": s["relevance"],
                        "ref_id": s.get("id"),
                    }
                )
        except Exception as e:
            logger.warning("RAG retrieval failed in zero_shot_detect: %s", e)

    out = _core_detect(validated_upstream, evidence_extra, runtime=rt)
    out["knowledge_refs"] = knowledge_refs
    return out


def fewshot_or_zeroshot_for_type(
    type_or_pattern_id: str,
    validated_upstream: dict[str, Any],
    prompt: str | None = None,
    rag_retrieve: Any = None,
    *,
    runtime: RuntimeConfig | None = None,
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    按类型选择少样本或零样本（T016-T017）。
    少样本示例数 <3 时对该类型走零样本路径并记录警告。
    """
    cfg = get_fewshot_config(type_or_pattern_id)
    examples = (cfg or {}).get("examples") if cfg else None
    rt0 = apply_runtime_overrides(runtime or RuntimeConfig.from_env(), runtime_overrides)
    rt = _merge_fewshot_runtime(rt0, cfg)

    if not examples or len(examples) < 3:
        logger.warning(
            "少样本示例不足，已降级为零样本 type_or_pattern_id=%s",
            type_or_pattern_id,
        )
        return zero_shot_detect(
            validated_upstream,
            prompt=prompt,
            rag_retrieve=rag_retrieve,
            runtime=rt,
        )

    assert cfg is not None
    few_meta: dict[str, Any] = {
        "source": "few_shot_examples",
        "n": len(examples),
        "example_ids": [
            (ex.get("id") if isinstance(ex, dict) else i) for i, ex in enumerate(examples[:8])
        ],
        "text_heads": [
            (str(ex.get("text"))[:80] if isinstance(ex, dict) else str(ex)[:80])
            for ex in examples[:5]
        ],
    }
    combined_prompt = _build_fewshot_query(cfg, validated_upstream, prompt)
    return zero_shot_detect(
        validated_upstream,
        prompt=combined_prompt,
        rag_retrieve=rag_retrieve,
        runtime=rt,
        prefix_evidence=[few_meta],
    )
