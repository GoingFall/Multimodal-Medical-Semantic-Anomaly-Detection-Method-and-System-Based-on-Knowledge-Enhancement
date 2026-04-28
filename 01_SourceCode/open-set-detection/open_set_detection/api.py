# 同步 open_set_detect / detect_anomaly 入口（T011-T012）
# 符合 contracts/open-set-api.md；响应始终含 evidence_chain 与 knowledge_refs
# T029/FR-013：本模块不将原始医疗数据发送至外部 API；仅使用传入的本地/项目 rag_retrieve 与 llm_detect。

from typing import Any

from open_set_detection.config import RuntimeConfig, apply_runtime_overrides
from open_set_detection.detector import detect
from open_set_detection.errors import UpstreamSchemaError
from open_set_detection.hallucination import (
    is_hallucination_enabled,
    merge_hallucination_into_result,
    run_hallucination_assess,
)
from open_set_detection.schemas import validate_upstream_input


def _runtime_for_options(options: dict[str, Any]) -> RuntimeConfig:
    """与各 mode 子路径一致：runtime_config + runtime_overrides 合并。"""
    rt = options.get("runtime_config")
    base = rt if isinstance(rt, RuntimeConfig) else RuntimeConfig.from_env()
    ro = options.get("runtime_overrides")
    return apply_runtime_overrides(base, ro if isinstance(ro, dict) else None)


def open_set_detect(
    upstream_result: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    同步开放集检测。接受上游结果与可选 options。
    成功返回开放集结果（含 label, confidence, evidence_chain, knowledge_refs）；
    上游违反契约时返回明确错误（reason, field/schema_info），不降级。
    可选 options：use_text_path, mode (default/zero_shot/few_shot/raad_llm), rag_retrieve, llm_detect，
    temporal_input, semantic_context, runtime_config, runtime_overrides，
    prompt, few_shot_type_id；enable_hallucination、hallucination_assess（可选幻觉维度，见 contracts）。
    """
    options = options or {}
    validated = validate_upstream_input(upstream_result)
    if isinstance(validated, UpstreamSchemaError):
        return {"error": True, **validated.to_dict()}

    mode = options.get("mode", "default")
    rag_retrieve = options.get("rag_retrieve")
    llm_detect = options.get("llm_detect")

    if mode == "raad_llm":
        from open_set_detection.raad_llm import raad_llm_detect

        rt = options.get("runtime_config")
        runtime = rt if isinstance(rt, RuntimeConfig) else None
        ro = options.get("runtime_overrides")
        runtime_overrides = ro if isinstance(ro, dict) else None
        out = raad_llm_detect(
            validated,
            rag_retrieve=rag_retrieve,
            llm_detect=llm_detect,
            temporal_input=options.get("temporal_input"),
            semantic_context=options.get("semantic_context"),
            runtime=runtime,
            runtime_overrides=runtime_overrides,
        )
    elif mode == "zero_shot":
        from open_set_detection.zeroshot_fewshot import zero_shot_detect

        rt = options.get("runtime_config")
        runtime = rt if isinstance(rt, RuntimeConfig) else None
        ro = options.get("runtime_overrides")
        runtime_overrides = ro if isinstance(ro, dict) else None
        out = zero_shot_detect(
            validated,
            prompt=options.get("prompt"),
            rag_retrieve=rag_retrieve,
            runtime=runtime,
            runtime_overrides=runtime_overrides,
        )
    elif mode == "few_shot":
        from open_set_detection.zeroshot_fewshot import fewshot_or_zeroshot_for_type

        rt = options.get("runtime_config")
        runtime = rt if isinstance(rt, RuntimeConfig) else None
        ro = options.get("runtime_overrides")
        runtime_overrides = ro if isinstance(ro, dict) else None
        tid = options.get("few_shot_type_id") or validated.get("anomaly_type") or ""
        out = fewshot_or_zeroshot_for_type(
            str(tid),
            validated,
            prompt=options.get("prompt"),
            rag_retrieve=rag_retrieve,
            runtime=runtime,
            runtime_overrides=runtime_overrides,
        )
    else:
        out = detect(upstream_result, use_text_path=options.get("use_text_path", True))
        if isinstance(out, UpstreamSchemaError):
            return {"error": True, **out.to_dict()}

    if "evidence_chain" not in out:
        out["evidence_chain"] = []
    if "knowledge_refs" not in out:
        out["knowledge_refs"] = []

    rt_cfg = _runtime_for_options(options)
    if (
        is_hallucination_enabled(options, rt_cfg)
        and out.get("error") is not True
    ):
        assess = options.get("hallucination_assess")
        payload = run_hallucination_assess(
            assess,
            validated_upstream=validated,
            open_set_result=out,
            options=options,
        )
        if payload:
            out = merge_hallucination_into_result(out, payload)

    return out


def detect_anomaly(
    upstream_result: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """别名，与 open_set_detect 行为一致。"""
    return open_set_detect(upstream_result, options)
