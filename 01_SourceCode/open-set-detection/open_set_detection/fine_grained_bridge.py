"""
将 fine-grained-anomaly-detection 的 DetectionEnvelope（dict）与开放集入口对齐。

契约：`specs/001-open-set-from-docs/contracts/upstream-input.md` 要求单条上游结果
（anomaly_type、confidence、location、evidence_chain），与 Envelope 中 `anomalies[]`
单项（AnomalyItem：`type`、`hit`、`confidence` 等）字段名不同，在此做显式映射。

调用语义：对 Envelope 中**每条**待消费的异常项依次调用 `open_set_detect`（一拍一条），
便于与 US-04「开放集消费结构化输出」一致；若需批量契约需另扩接口。
"""

from __future__ import annotations

from typing import Any

from open_set_detection.api import open_set_detect


def anomaly_item_to_upstream_dict(item: dict[str, Any]) -> dict[str, Any]:
    """
    将 `DetectionEnvelope.to_dict()["anomalies"]` 中单项映射为 `validate_upstream_input` 可接受的 dict。

    映射：type -> anomaly_type；其余 confidence / location / evidence_chain 原样传递（缺省补全）。
    """
    if not isinstance(item, dict):
        raise TypeError("anomaly item must be a dict")
    t = item.get("type")
    if not isinstance(t, str) or not t.strip():
        raise ValueError("anomaly item missing string field: type")
    conf = item.get("confidence")
    if conf is None:
        raise ValueError("anomaly item missing confidence")
    upstream: dict[str, Any] = {
        "anomaly_type": t,
        "confidence": float(conf),
        "evidence_chain": list(item.get("evidence_chain") or []),
    }
    loc = item.get("location")
    if loc is not None:
        upstream["location"] = loc
    if "score" in item and item["score"] is not None:
        upstream["score"] = float(item["score"])
    return upstream


def envelope_anomalies_to_upstream_inputs(
    envelope_dict: dict[str, Any],
    *,
    only_hit: bool = True,
) -> list[dict[str, Any]]:
    """
    从 Envelope 字典提取 `anomalies`，并转为上游契约 dict 列表。

    Args:
        envelope_dict: `DetectionEnvelope.to_dict()` 的结果。
        only_hit: 为 True 时跳过 `hit is False` 的项（默认可疑项仍参与开放集时改为 False）。
    """
    anomalies = envelope_dict.get("anomalies")
    if not isinstance(anomalies, list):
        return []
    out: list[dict[str, Any]] = []
    for it in anomalies:
        if not isinstance(it, dict):
            continue
        if only_hit and it.get("hit") is False:
            continue
        out.append(anomaly_item_to_upstream_dict(it))
    return out


def open_set_detect_each_anomaly_from_envelope(
    envelope_dict: dict[str, Any],
    options: dict[str, Any] | None = None,
    *,
    only_hit: bool = True,
) -> list[dict[str, Any]]:
    """
    对 Envelope 中每条异常项依次调用 `open_set_detect`。

    Returns:
        与 `envelope_anomalies_to_upstream_inputs` 顺序一致；每项为开放集 API 的返回 dict，
        并附加 `fine_grained_anomaly_type`（与上游 anomaly_type 相同）便于对齐。
    """
    opt = dict(options or {})
    upstream_list = envelope_anomalies_to_upstream_inputs(
        envelope_dict, only_hit=only_hit
    )
    results: list[dict[str, Any]] = []
    for u in upstream_list:
        r = open_set_detect(u, opt)
        if isinstance(r, dict) and not r.get("error"):
            r = {**r, "fine_grained_anomaly_type": u["anomaly_type"]}
        else:
            r = {**r, "fine_grained_anomaly_type": u.get("anomaly_type")}
        results.append(r)
    return results
