# RAAD-LLM 流程与知识校准（T018-T021）
# RAG 检索 → LLM 初判 → 有界融合校准 → 与 detector 同曲线的 label/ood_score
# 支持时序（SKAB 风格）摘要 + 语义上下文增强检索查询

from __future__ import annotations

from typing import Any, Callable

from open_set_detection.config import RuntimeConfig, apply_runtime_overrides
from open_set_detection.detector import finalize_open_set_for_raad, ood_score_from_effective_confidence
from open_set_detection.logging_config import get_logger
from open_set_detection.schemas import open_set_result

logger = get_logger(__name__)

# 降级错误码（T021）
ERROR_RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"
ERROR_LLM_UNAVAILABLE = "llm_unavailable"

_DEFAULT_QUERY_MAX_LEN = 512
_TEMPORAL_SUMMARY_MAX_LEN = 500


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def summarize_temporal_skab_style(temporal_input: dict[str, Any] | None) -> str:
    """
    轻量时序摘要（无外部 LLM）：支持 series 字典或 columns+window 表格。
    """
    if not temporal_input or not isinstance(temporal_input, dict):
        return ""

    parts: list[str] = []

    series = temporal_input.get("series")
    if isinstance(series, dict):
        for name, vals in series.items():
            nums: list[float] = []
            if isinstance(vals, (list, tuple)):
                for x in vals:
                    if isinstance(x, (int, float)):
                        nums.append(float(x))
            if not nums:
                continue
            m = sum(nums) / len(nums)
            var = sum((x - m) ** 2 for x in nums) / max(len(nums), 1)
            sd = var**0.5
            parts.append(f"{name}:n={len(nums)},μ={m:.4g},σ={sd:.4g},last={nums[-1]:.4g}")

    window = temporal_input.get("window")
    columns = temporal_input.get("columns")
    if isinstance(window, list) and isinstance(columns, list) and window:
        for j, cname in enumerate(columns):
            col_vals: list[float] = []
            for row in window:
                if isinstance(row, (list, tuple)) and j < len(row):
                    v = row[j]
                    if isinstance(v, (int, float)):
                        col_vals.append(float(v))
            if not col_vals:
                continue
            m = sum(col_vals) / len(col_vals)
            rng = max(col_vals) - min(col_vals)
            parts.append(f"{cname}:μ={m:.4g},range={rng:.4g},end={col_vals[-1]:.4g}")

    out = "; ".join(parts)
    return out[:_TEMPORAL_SUMMARY_MAX_LEN] if out else ""


def _semantic_hints_from_evidence_chain(evidence_chain: list[Any], max_len: int) -> str:
    """从上游证据链中抽取简短文本，避免写入敏感长原文到查询（截断）。"""
    chunks: list[str] = []
    for item in evidence_chain:
        if not isinstance(item, dict):
            continue
        for key in ("content", "text", "snippet", "summary"):
            v = item.get(key)
            if isinstance(v, str) and v.strip():
                chunks.append(v.strip()[:200])
                break
    if not chunks:
        return ""
    joined = " | ".join(chunks)
    return joined[:max_len]


def build_raad_query(
    anomaly_type: str,
    *,
    semantic_context: str | None = None,
    temporal_summary: str = "",
    max_len: int = _DEFAULT_QUERY_MAX_LEN,
) -> str:
    parts: list[str] = [anomaly_type.strip() or "anomaly"]
    sc = (semantic_context or "").strip()
    if sc:
        parts.append(sc)
    ts = (temporal_summary or "").strip()
    if ts:
        parts.append(ts)
    q = " ".join(parts).strip()
    return q[:max_len] if len(q) > max_len else q


def normalize_snippets(raw: Any) -> list[dict[str, Any]]:
    """将 rag_retrieve 返回值规范为 dict 列表，含 relevance ∈ [0,1]（缺省 0.5）。"""
    if raw is None:
        return []
    items = list(raw) if isinstance(raw, (list, tuple)) else []
    out: list[dict[str, Any]] = []
    for i, s in enumerate(items):
        if not isinstance(s, dict):
            out.append(
                {
                    "id": i,
                    "content": str(s)[:500],
                    "relevance": 0.5,
                }
            )
            continue
        rel = s.get("relevance")
        if isinstance(rel, (int, float)):
            r = _clamp01(float(rel))
        else:
            r = 0.5
        text = s.get("content") or s.get("text") or ""
        sid = s.get("id")
        out.append(
            {
                "id": sid if sid is not None else i,
                "content": str(text)[:500],
                "relevance": r,
            }
        )
    return out


def _mean_relevance(snippets: list[dict[str, Any]]) -> float:
    if not snippets:
        return 0.5
    return sum(float(s["relevance"]) for s in snippets) / len(snippets)


def _c_llm_from_output(llm_out: dict[str, Any], c0: float) -> float:
    pc = llm_out.get("prelim_confidence")
    if isinstance(pc, (int, float)):
        return _clamp01(float(pc))
    pl = llm_out.get("prelim_label")
    if pl == "known":
        return 0.75
    if pl == "unknown":
        return 0.25
    return c0


def raad_llm_detect(
    validated_upstream: dict[str, Any],
    *,
    rag_retrieve: Callable[..., Any] | None = None,
    llm_detect: Callable[..., Any] | None = None,
    temporal_input: dict[str, Any] | None = None,
    semantic_context: str | None = None,
    runtime: RuntimeConfig | None = None,
    runtime_overrides: dict[str, Any] | None = None,
    query_max_len: int = _DEFAULT_QUERY_MAX_LEN,
) -> dict[str, Any]:
    """
    RAAD-LLM：RAG 检索 → 可选 LLM 初判 → 有界融合校准 → 与全局开放集曲线对齐。
    llm_detect 签名建议：fn(validated, *, snippets, temporal_summary) -> dict
    """
    cfg = apply_runtime_overrides(runtime or RuntimeConfig.from_env(), runtime_overrides)
    evidence_chain = list(validated_upstream.get("evidence_chain") or [])
    upstream_only = list(evidence_chain)
    knowledge_refs: list[Any] = []
    raad_extra: list[Any] = []

    c0 = _clamp01(float(validated_upstream.get("confidence", 0.0)))
    temporal_summary = summarize_temporal_skab_style(temporal_input)

    hints = semantic_context
    if not (hints and hints.strip()):
        hints = _semantic_hints_from_evidence_chain(upstream_only, max_len=200)

    query = build_raad_query(
        validated_upstream.get("anomaly_type") or "",
        semantic_context=hints,
        temporal_summary=temporal_summary,
        max_len=query_max_len,
    )

    snippets: list[dict[str, Any]] = []
    if rag_retrieve is not None:
        try:
            raw = rag_retrieve(query) if callable(rag_retrieve) else []
            snippets = normalize_snippets(raw)
            knowledge_refs = [s.get("id") for s in snippets[:5]]
            slim_rag: list[dict[str, Any]] = []
            for s in snippets[:8]:
                slim_rag.append(
                    {
                        "source": "raad_snippet",
                        "relevance": s["relevance"],
                        "ref_id": s.get("id"),
                    }
                )
            raad_extra.append(
                {
                    "source": "raad_rag",
                    "query_head": query[:120],
                    "n_snippets": len(snippets),
                    "snippets_meta": slim_rag,
                }
            )
        except Exception as e:
            logger.warning("RAG retrieval failed: %s", e)
            return _degradation_response(
                validated_upstream,
                evidence_chain,
                knowledge_refs,
                error_code=ERROR_RETRIEVAL_UNAVAILABLE,
                degradation_reason="retrieval_unavailable",
                runtime=cfg,
            )
    else:
        logger.debug("RAG retrieve not provided, skipping retrieval")

    r_mean = _mean_relevance(snippets)
    llm_out: dict[str, Any] = {}
    if llm_detect is not None and callable(llm_detect):
        try:
            llm_out = llm_detect(
                validated_upstream,
                snippets=snippets,
                temporal_summary=temporal_summary,
            )
            if not isinstance(llm_out, dict):
                llm_out = {}
        except Exception as e:
            logger.warning("LLM detect failed: %s", e)
            return _degradation_response(
                validated_upstream,
                evidence_chain + raad_extra,
                knowledge_refs,
                error_code=ERROR_LLM_UNAVAILABLE,
                degradation_reason="llm_unavailable",
                runtime=cfg,
            )
    c_llm = _c_llm_from_output(llm_out, c0)
    wr, wl, wu = cfg.raad_w_rag, cfg.raad_w_llm, cfg.raad_w_upstream
    s = wr + wl + wu
    if s <= 0:
        wr, wl, wu = 0.2, 0.3, 0.5
        s = 1.0
    else:
        wr, wl, wu = wr / s, wl / s, wu / s
    c_cal = _clamp01(wr * r_mean + wl * c_llm + wu * c0)

    rationale = llm_out.get("calibration_rationale") if llm_out else None
    if not isinstance(rationale, str):
        rationale = "fused_rag_llm_upstream"

    raad_extra.append(
        {
            "source": "raad_calibration",
            "rationale": rationale[:500],
            "r_mean": r_mean,
            "c_llm": c_llm,
            "c_cal": c_cal,
            "weights": {"w_rag": wr, "w_llm": wl, "w_upstream": wu},
            "temporal_summary_head": temporal_summary[:120] if temporal_summary else "",
        }
    )

    return finalize_open_set_for_raad(
        float(validated_upstream.get("confidence", 0.0)),
        c_cal,
        upstream_only,
        raad_extra,
        knowledge_refs,
        runtime=cfg,
    )


def _degradation_response(
    validated_upstream: dict[str, Any],
    evidence_chain: list[Any],
    knowledge_refs: list[Any],
    error_code: str,
    degradation_reason: str,
    *,
    runtime: RuntimeConfig | None = None,
) -> dict[str, Any]:
    """T021：降级时与成功同结构，并含 degradation_reason / error_code。"""
    cfg = runtime or RuntimeConfig.from_env()
    ood = ood_score_from_effective_confidence(0.0, cfg.ood_gamma)
    out = open_set_result(
        label="unknown",
        confidence=0.0,
        evidence_chain=list(evidence_chain),
        ood_score=ood,
        knowledge_refs=list(knowledge_refs),
    )
    out["degradation_reason"] = degradation_reason
    out["error_code"] = error_code
    return out


def temporal_semantic_detect(
    validated_upstream: dict[str, Any],
    temporal_input: dict[str, Any] | None = None,
    *,
    rag_retrieve: Callable[..., Any] | None = None,
    llm_detect: Callable[..., Any] | None = None,
    semantic_context: str | None = None,
    runtime: RuntimeConfig | None = None,
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """时序+语义路径：对 temporal_input 做摘要并参与检索与 LLM 上下文。"""
    return raad_llm_detect(
        validated_upstream,
        rag_retrieve=rag_retrieve,
        llm_detect=llm_detect,
        temporal_input=temporal_input,
        semantic_context=semantic_context,
        runtime=runtime,
        runtime_overrides=runtime_overrides,
    )
