"""
跨模态一致性评分：可插拔适配器（FR-040/041）。不同 method_id 对应独立阈值，禁止混用量纲。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Protocol, Tuple, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from fine_grained_anomaly.config.config_loader import CrossModalConfig


@runtime_checkable
class CrossModalScoringProtocol(Protocol):
    """外部跨模态对齐服务适配接口。"""

    def score_consistency(self, image_ref: str, text: str) -> Tuple[Optional[float], Optional[str]]:
        """
        Returns:
            (consistency_score, error_message)
            score ∈ [0,1]，越高表示影像与文本越一致；失败时 score 为 None，error_message 非空。
        """
        ...


class StubCrossModalScorer:
    """测试用：固定分数（单测）；线上演示请用 HeuristicCrossModalScorer。"""

    def __init__(self, score: float = 0.85) -> None:
        self._score = max(0.0, min(1.0, score))

    def score_consistency(self, image_ref: str, text: str) -> Tuple[Optional[float], Optional[str]]:
        if not image_ref or not str(image_ref).strip():
            return None, "empty_image_ref"
        return self._score, None


def _text_proxy_cross_modal_score(text: str) -> float:
    """
    无真实视觉模型时，用报告全文做「阴性/阳性表述是否并存」的代理分（非常数，随文本变化）。
    分数越高表示文本内部越自洽；不等价于真实图文对齐，仅供无 HTTP 服务时的可变差分演示。
    """
    t = re.sub(r"\s+", " ", str(text).strip().lower())
    if not t:
        return 0.55
    # 典型「影像/查体阴性」表述
    normal_pats = [
        r"\bclear\b",
        r"\bno acute\b",
        r"\bunremarkable\b",
        r"\bwithin normal limits\b",
        r"\bnormal (size|contour)\b",
        r"未见异常",
        r"未见明显",
        r"肺野清晰",
        r"双肺清晰",
        r"正常",
    ]
    # 典型「异常影像/病理」表述
    abnormal_pats = [
        r"\bopacity|opacities\b",
        r"\binfiltrat",
        r"\bpneumonia\b",
        r"\beffusion\b",
        r"\bconsolidation\b",
        r"\bpneumothorax\b",
        r"\bmass\b",
        r"\bnodule\b",
        r"\binterstitial\b",
        r"\bemphysema\b",
        r"\bfibrosis\b",
        r"实变",
        r"积液",
        r"气胸",
        r"肺炎",
        r"阴影",
        r"密度增高",
        r"肺气肿",
        r"纤维化",
    ]
    has_norm = any(re.search(p, t) for p in normal_pats)
    has_ab = any(re.search(p, t) for p in abnormal_pats)
    if has_norm and has_ab:
        return 0.34
    if has_ab and not has_norm:
        return 0.66
    if has_norm and not has_ab:
        return 0.86
    return 0.58


class HeuristicCrossModalScorer:
    """
    演示/默认：优先读 ``CROSS_MODAL_SCORE_CACHE``（与 Http 适配器同键），
    同图可模糊对齐金标文本；仍无分时可选文本启发式代理分（见 ``CROSS_MODAL_TEXT_PROXY_ON_MISS``）。
    """

    def score_consistency(self, image_ref: str, text: str) -> Tuple[Optional[float], Optional[str]]:
        img = str(image_ref).strip()
        txt = str(text).strip()
        if not img:
            return None, "empty_image_ref"
        if not txt:
            return None, "empty_text"
        cached = try_cache_cross_modal_score(img, txt)
        if cached is not None:
            return cached, None

        allow_proxy = (os.environ.get("CROSS_MODAL_TEXT_PROXY_ON_MISS") or "1").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if allow_proxy:
            return _text_proxy_cross_modal_score(txt), None
        return None, "cache_miss_no_real_model"


class FailingCrossModalScorer:
    """模拟外部服务不可用。"""

    def score_consistency(self, image_ref: str, text: str) -> Tuple[Optional[float], Optional[str]]:
        return None, "cross_modal_service_unavailable"


@dataclass(frozen=True)
class HttpCrossModalScorer:
    """
    真实跨模态评分 HTTP 适配器（标准库实现）。

    默认约定：
    - POST {base_url}{path}
    - JSON body: {"image_ref": "...", "text": "...", "method_id": "..."}
    - JSON resp: {"score": 0.0-1.0} 或 {"error": "..."}
    """

    base_url: str
    method_id: str = "default"
    timeout_seconds: float = 3.0
    path: str = "/score"
    headers: Mapping[str, str] = field(default_factory=dict)

    def score_consistency(self, image_ref: str, text: str) -> Tuple[Optional[float], Optional[str]]:
        img = str(image_ref).strip()
        txt = str(text).strip()
        if not img:
            return None, "empty_image_ref"
        if not txt:
            return None, "empty_text"

        # 增加：优先尝试从缓存获取
        cache_path = (os.environ.get("CROSS_MODAL_SCORE_CACHE") or "").strip()
        if cache_path:
            cpath = Path(cache_path)
            if cpath.is_file():
                try:
                    entry = lookup_cross_modal_cache_block(img, txt, cpath)
                    if entry is not None:
                        s = entry.get("consistency_score")
                        if s is not None:
                            return float(s), None
                except Exception:
                    pass

        base = (self.base_url or "").strip()
        if not base:
            return None, "http_base_url_not_set"
        p = (self.path or "/score").strip() or "/score"
        if not p.startswith("/"):
            p = "/" + p
        url = base.rstrip("/") + p

        payload = {
            "image_ref": str(image_ref).strip(),
            "text": str(text),
            "method_id": str(self.method_id or "default"),
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = {"Content-Type": "application/json; charset=utf-8", "Accept": "application/json"}
        for k, v in dict(self.headers).items():
            if k and v is not None:
                req_headers[str(k)] = str(v)

        req = Request(url, data=data, headers=req_headers, method="POST")
        try:
            with urlopen(req, timeout=float(self.timeout_seconds)) as resp:
                raw = resp.read()
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception:
                    return None, "invalid_json_response"
        except HTTPError as e:
            try:
                body = e.read().decode("utf-8", errors="ignore")
                parsed = json.loads(body) if body else {}
                msg = parsed.get("error") if isinstance(parsed, dict) else None
                return None, str(msg or f"http_error_{e.code}")
            except Exception:
                return None, f"http_error_{getattr(e, 'code', 'unknown')}"
        except URLError as e:
            return None, f"http_unreachable:{getattr(e, 'reason', e)}"
        except TimeoutError:
            return None, "http_timeout"
        except socket.timeout:
            return None, "http_timeout"
        except Exception as e:
            return None, f"http_exception:{e}"

        if isinstance(parsed, dict) and parsed.get("error"):
            return None, str(parsed.get("error"))
        if not isinstance(parsed, dict) or "score" not in parsed:
            return None, "missing_score"
        score = parsed.get("score")
        try:
            s = float(score)
        except Exception:
            return None, "invalid_score_type"
        if s != s:  # NaN
            return None, "invalid_score_nan"
        s = max(0.0, min(1.0, s))
        return s, None


def http_scorer_from_cross_modal_config(
    cfg: "CrossModalConfig",
) -> Optional[HttpCrossModalScorer]:
    """
    当 cross_modal.http_base_url 非空时构造 HTTP 评分器；否则返回 None（调用方用 Stub 或自行注入）。
    """
    base = (getattr(cfg, "http_base_url", None) or "").strip()
    if not base:
        return None
    mid = (getattr(cfg, "default_method_id", None) or "default").strip() or "default"
    to = float(getattr(cfg, "http_timeout", 3.0) or 3.0)
    path = (getattr(cfg, "http_path", None) or "/score").strip() or "/score"
    hdr = dict(getattr(cfg, "http_headers", None) or {})
    return HttpCrossModalScorer(
        base_url=base,
        method_id=mid,
        timeout_seconds=to,
        path=path,
        headers=hdr,
    )


def normalize_report_text_for_rescore(text: str) -> str:
    """与定标脚本一致的轻量文本规范化（去占位符、合并空白）。"""
    x = str(text).replace("XXXX", " ").replace("x-XXXX", " ")
    x = re.sub(r"\s+", " ", x).strip()
    return x


def load_calibration_json(file_path: str) -> Optional[Dict[str, Any]]:
    p = Path(file_path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def apply_calibration_scalar(score: float, data: Dict[str, Any]) -> float:
    """将 [0,1] 分数映射到 [0,1]；支持 platt（logistic）、linear、isotonic（分段线性）。"""
    kind = str(data.get("kind") or "none")
    if kind == "platt":
        a = float(data.get("a", 0.0))
        b = float(data.get("b", 0.0))
        z = a * score + b
        p = 1.0 / (1.0 + math.exp(-z))
        return max(0.0, min(1.0, p))
    if kind == "linear":
        scale = float(data.get("scale", 1.0))
        bias = float(data.get("bias", 0.0))
        return max(0.0, min(1.0, scale * score + bias))
    if kind == "isotonic":
        xs = data.get("x") or data.get("x_anchors")
        ys = data.get("y") or data.get("y_anchors")
        if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) != len(ys) or len(xs) < 2:
            return max(0.0, min(1.0, score))
        pairs = sorted((float(x), float(y)) for x, y in zip(xs, ys))
        x0, y0 = pairs[0]
        if score <= x0:
            return max(0.0, min(1.0, y0))
        for i in range(1, len(pairs)):
            x1, y1 = pairs[i]
            if score <= x1:
                t = (score - x0) / (x1 - x0) if x1 != x0 else 0.0
                out = y0 + t * (y1 - y0)
                return max(0.0, min(1.0, out))
            x0, y0 = x1, y1
        return max(0.0, min(1.0, y0))
    return max(0.0, min(1.0, score))


def fuse_scores(
    mode: str,
    pairs: List[Tuple[float, float]],
) -> float:
    """
    pairs: (score, weight)，仅使用有效分数。
    """
    valid = [(s, w) for s, w in pairs if s == s and s is not None]
    if not valid:
        return 0.0
    scores = [x[0] for x in valid]
    if mode == "min":
        return min(scores)
    if mode == "max":
        return max(scores)
    wsum = sum(max(0.0, w) for _, w in valid) or 1.0
    return sum(s * max(0.0, w) for s, w in valid) / wsum


def cross_modal_cache_key(image_ref: str, text: str) -> str:
    """计算影像引用与文本组合的哈希键。"""
    import re
    # 彻底解决空格、换行、大小写敏感问题
    norm_text = re.sub(r'\s+', ' ', str(text)).strip().lower()
    payload = {"image_ref": str(image_ref).strip(), "text": norm_text}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# 惰性加载的跨模态分数字典：path 字符串 -> key -> cross_modal 块
_CROSS_MODAL_CACHE_PATH: Optional[str] = None
_CROSS_MODAL_CACHE_INDEX: Optional[Dict[str, Dict[str, Any]]] = None
_CROSS_MODAL_CACHE_ROWS_PATH: Optional[str] = None
_CROSS_MODAL_CACHE_ROW_BLOCKS: Optional[List[Tuple[str, str, Dict[str, Any]]]] = None


def clear_cross_modal_cache_index() -> None:
    """测试用：清空内存中的缓存索引。"""
    global _CROSS_MODAL_CACHE_PATH, _CROSS_MODAL_CACHE_INDEX
    global _CROSS_MODAL_CACHE_ROWS_PATH, _CROSS_MODAL_CACHE_ROW_BLOCKS
    _CROSS_MODAL_CACHE_PATH = None
    _CROSS_MODAL_CACHE_INDEX = None
    _CROSS_MODAL_CACHE_ROWS_PATH = None
    _CROSS_MODAL_CACHE_ROW_BLOCKS = None


def _looks_like_local_image_ref(image_ref: str) -> bool:
    s = str(image_ref).strip()
    if not s or len(s) > 2048:
        return False
    if s.startswith("/") and any(s.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".dcm", ".webp")):
        return True
    return False


def _normalize_text_for_cache_fuzzy(text: str) -> str:
    x = normalize_report_text_for_rescore(str(text))
    x = re.sub(r"\s+", " ", x.strip().lower())
    return x


def _cache_text_similarity(user_text: str, cached_text: str) -> float:
    """同一影像下挑选金标行：包含关系优先，否则用词级 Jaccard。"""
    na = _normalize_text_for_cache_fuzzy(user_text)
    nb = _normalize_text_for_cache_fuzzy(cached_text)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        return 0.92
    wa = set(na.split())
    wb = set(nb.split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _load_cross_modal_row_blocks(path: Path) -> List[Tuple[str, str, Dict[str, Any]]]:
    """JSONL 每行解析为 (image_ref, text, cross_modal 块)。"""
    rows: List[Tuple[str, str, Dict[str, Any]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        cm = obj.get("cross_modal")
        if not isinstance(cm, dict):
            continue
        ir = str(obj.get("image_ref", "") or "").strip()
        tx = str(obj.get("text", "") or "").strip()
        if not ir:
            continue
        rows.append((ir, tx, cm))
    return rows


def _get_cross_modal_row_blocks(path: Path) -> List[Tuple[str, str, Dict[str, Any]]]:
    global _CROSS_MODAL_CACHE_ROWS_PATH, _CROSS_MODAL_CACHE_ROW_BLOCKS
    resolved = str(path.resolve())
    if _CROSS_MODAL_CACHE_ROWS_PATH == resolved and _CROSS_MODAL_CACHE_ROW_BLOCKS is not None:
        return _CROSS_MODAL_CACHE_ROW_BLOCKS
    _CROSS_MODAL_CACHE_ROW_BLOCKS = _load_cross_modal_row_blocks(path)
    _CROSS_MODAL_CACHE_ROWS_PATH = resolved
    return _CROSS_MODAL_CACHE_ROW_BLOCKS


def lookup_cross_modal_cache_block(image_ref: str, text: str, cache_path: Path) -> Optional[Dict[str, Any]]:
    """
    先精确键命中；否则在同一影像文件名（basename）下按文本相似度选最佳金标 cross_modal 块。
    用于前端报告措辞与金标不完全一致、但 image_ref 已为服务器路径的场景。
    """
    img = str(image_ref).strip()
    txt = str(text).strip()
    if not img or not txt:
        return None
    try:
        idx = _get_cross_modal_cache_index_resolved(cache_path)
    except OSError:
        return None
    ck = cross_modal_cache_key(img, txt)
    if ck in idx:
        return copy.deepcopy(idx[ck])

    if not _looks_like_local_image_ref(img):
        return None
    want_name = Path(img).name
    rows = _get_cross_modal_row_blocks(cache_path)
    best: Optional[Tuple[float, Dict[str, Any]]] = None
    for ir, cached_txt, cm in rows:
        if Path(ir).name != want_name:
            continue
        sim = _cache_text_similarity(txt, cached_txt)
        if sim < 0.38:
            continue
        if best is None or sim > best[0]:
            best = (sim, cm)
    if best is None:
        return None
    return copy.deepcopy(best[1])


def load_cross_modal_cache_index(path: Path) -> Dict[str, Dict[str, Any]]:
    """
    读取 JSONL：每行含 cross_modal 与 key（或可由 image_ref+text 推导键）。
    返回 key -> cross_modal 块。
    """
    idx: Dict[str, Dict[str, Any]] = {}
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        cm = obj.get("cross_modal")
        if not isinstance(cm, dict):
            continue
        k = obj.get("key")
        if not k:
            k = cross_modal_cache_key(str(obj.get("image_ref", "")), str(obj.get("text", "")))
        idx[str(k)] = cm
    return idx


def _get_cross_modal_cache_index_resolved(path: Path) -> Dict[str, Dict[str, Any]]:
    global _CROSS_MODAL_CACHE_PATH, _CROSS_MODAL_CACHE_INDEX
    resolved = str(path.resolve())
    if _CROSS_MODAL_CACHE_PATH == resolved and _CROSS_MODAL_CACHE_INDEX is not None:
        return _CROSS_MODAL_CACHE_INDEX
    _CROSS_MODAL_CACHE_INDEX = load_cross_modal_cache_index(path)
    _CROSS_MODAL_CACHE_PATH = resolved
    return _CROSS_MODAL_CACHE_INDEX


def try_cache_cross_modal_score(image_ref: str, text: str) -> Optional[float]:
    """若配置了 ``CROSS_MODAL_SCORE_CACHE`` 且命中（精确或同图模糊），返回 consistency_score；否则 ``None``。"""
    cpath_raw = (os.environ.get("CROSS_MODAL_SCORE_CACHE") or "").strip()
    if not cpath_raw:
        return None
    p = Path(cpath_raw)
    if not p.is_file():
        return None
    try:
        entry = lookup_cross_modal_cache_block(str(image_ref).strip(), text, p)
        if entry is None:
            return None
        s = entry.get("consistency_score")
        if s is None:
            return None
        return float(max(0.0, min(1.0, float(s))))
    except Exception:
        return None
    return None


def merge_cached_block_with_current_threshold(
    cfg: "CrossModalConfig", block: Dict[str, Any]
) -> Dict[str, Any]:
    """
    用当前配置中的 default_method_id 与对应阈值更新缓存块中的 threshold、conflict_hit、
    evidence（不重新跑 HTTP / 灰区二次判别）。
    """
    out = copy.deepcopy(block)
    default_mid = (cfg.default_method_id or "fusion_v1").strip()
    method_entry = cfg.methods.get(default_mid)
    th = float(method_entry.threshold) if method_entry else 0.5
    fused = out.get("consistency_score")
    fusion_sub = out.get("fusion") if isinstance(out.get("fusion"), dict) else {}
    mode = str(fusion_sub.get("mode") or "linear")
    if getattr(cfg, "fusion", None) and getattr(cfg.fusion, "mode", None):
        mode = str(cfg.fusion.mode)

    scores_raw = out.get("scores_raw") if isinstance(out.get("scores_raw"), dict) else {}
    gray_sub = out.get("gray_zone") if isinstance(out.get("gray_zone"), dict) else {}
    gray_active = bool(gray_sub.get("active", False))

    if fused is None or (isinstance(fused, float) and fused != fused):
        conflict_hit = False
        content = f"score_cache_replay, fused=None, threshold={th}, raw={scores_raw}"
        relevance = 0.0
    else:
        f = float(fused)
        conflict_hit = bool(f < th)
        content = (
            f"score_cache_replay fused={f:.4f}, threshold={th}, fusion={mode}, "
            f"raw={scores_raw}, gray_cached={gray_active}"
        )
        relevance = float(f)

    out["method_id"] = default_mid
    out["threshold"] = th
    out["conflict_hit"] = conflict_hit
    ev = out.get("evidence_chain")
    if isinstance(ev, list) and ev and isinstance(ev[0], dict):
        ev0 = copy.deepcopy(ev[0])
        ev0["content"] = content
        ev0["relevance"] = relevance
        meta = dict(ev0.get("metadata") or {})
        meta["method_id"] = default_mid
        meta["score_cache_replay"] = True
        ev0["metadata"] = meta
        out["evidence_chain"] = [ev0] + list(ev[1:])
    else:
        out["evidence_chain"] = [
            {
                "source": "CrossModalScore",
                "content": content,
                "relevance": relevance,
                "metadata": {
                    "method_id": default_mid,
                    "error_category": "none",
                    "score_cache_replay": True,
                },
            }
        ]
    return out


def _cache_miss_block(cfg: "CrossModalConfig", err_key: str) -> Dict[str, Any]:
    """CROSS_MODAL_CACHE_ONLY 下未命中缓存时的降级块（与全路失败结构对齐）。"""
    default_mid = (cfg.default_method_id or "fusion_v1").strip()
    method_entry = cfg.methods.get(default_mid)
    th = float(method_entry.threshold) if method_entry else 0.5
    err_cat = normalize_cross_modal_error(err_key)
    return {
        "method_id": default_mid,
        "consistency_score": None,
        "threshold": th,
        "conflict_hit": False,
        "raw_error": err_key,
        "error_category": err_cat,
        "scores_raw": {},
        "scores_raw_errors": {},
        "evidence_chain": [
            {
                "source": "CrossModalScore",
                "content": err_key,
                "relevance": 0.0,
                "metadata": {"error_category": err_cat},
            }
        ],
    }


def build_http_scorers_from_config(
    cfg: "CrossModalConfig",
) -> List[Tuple[str, HttpCrossModalScorer, float]]:
    """返回 (method_id, scorer, weight)；无可用后端时返回空列表。"""
    to = float(getattr(cfg, "http_timeout", 3.0) or 3.0)
    global_hdr = dict(getattr(cfg, "http_headers", None) or {})
    backends = getattr(cfg, "ensemble_backends", None) or []
    if backends:
        out: List[Tuple[str, HttpCrossModalScorer, float]] = []
        for b in backends:
            bu = (b.http_base_url or "").strip()
            if not bu:
                continue
            merged = {**global_hdr, **dict(b.http_headers or {})}
            path = (b.http_path or "/score").strip() or "/score"
            mid = (b.method_id or "http_v1").strip()
            out.append(
                (
                    mid,
                    HttpCrossModalScorer(
                        base_url=bu,
                        method_id=mid,
                        timeout_seconds=to,
                        path=path,
                        headers=merged,
                    ),
                    float(b.weight),
                )
            )
        return out
    one = http_scorer_from_cross_modal_config(cfg)
    if one is None:
        return []
    mid = (getattr(cfg, "default_method_id", None) or "http_v1").strip() or "http_v1"
    return [(mid, one, 1.0)]


def run_cross_modal_from_config(
    cfg: "CrossModalConfig",
    image_ref: str,
    text: str,
    *,
    cache_path_raw: str | None = None,
    cache_only: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    多路 HTTP 融合 + 可选校准 + 灰区二次判别，产出写入 DetectionEnvelope.cross_modal 的字典。
    """
    img = str(image_ref).strip()
    if not img or not str(text).strip():
        return None, "empty_input"

    # 环境变量作为兜底，如果参数未传
    c_path = (cache_path_raw or os.environ.get("CROSS_MODAL_SCORE_CACHE") or "").strip()
    c_only = cache_only or (os.environ.get("CROSS_MODAL_CACHE_ONLY") or "").strip().lower() in ("1", "true", "yes")

    if c_path:
        cpath = Path(c_path)
        if cpath.is_file():
            try:
                hit_block = lookup_cross_modal_cache_block(img, text, cpath)
            except OSError:
                hit_block = None
            if hit_block is not None:
                merged = merge_cached_block_with_current_threshold(cfg, hit_block)
                return copy.deepcopy(merged), None
            if c_only:
                miss = _cache_miss_block(cfg, "cache_lookup_failed: 文本哈希未命中离线审计库")
                return copy.deepcopy(miss), "cache_miss"
        elif c_only:
            return None, "cross_modal_cache_file_missing"

    rows = build_http_scorers_from_config(cfg)
    if not rows and not c_only:
        return None, "cross_modal_not_configured"

    scores_raw: Dict[str, Optional[float]] = {}
    errors_raw: Dict[str, str] = {}
    weights: Dict[str, float] = {}
    
    if rows:
        for mid, scorer, w in rows:
            s, err = scorer.score_consistency(img, text)
            scores_raw[mid] = s
            weights[mid] = w
            if err:
                errors_raw[mid] = err
    else:
        # 如果没有配置 HTTP 但开启了 cache_only，我们伪造一个空的结果，等待后续缓存逻辑覆盖
        scores_raw = {}

    valid_pairs: List[Tuple[float, float]] = []
    for mid, s in scores_raw.items():
        if s is not None:
            valid_pairs.append((float(s), float(weights.get(mid, 1.0))))

    if not valid_pairs:
        err0 = next(iter(errors_raw.values()), "all_backends_failed")
        err_cat = normalize_cross_modal_error(err0)
        return (
            {
                "method_id": cfg.default_method_id,
                "consistency_score": None,
                "threshold": 0.5,
                "conflict_hit": False,
                "raw_error": err0,
                "error_category": err_cat,
                "scores_raw": scores_raw,
                "scores_raw_errors": errors_raw,
                "evidence_chain": [
                    {
                        "source": "CrossModalScore",
                        "content": err0,
                        "relevance": 0.0,
                        "metadata": {"error_category": err_cat},
                    }
                ],
            },
            err0,
        )

    fusion_cfg = getattr(cfg, "fusion", None)
    mode = getattr(fusion_cfg, "mode", "linear") if fusion_cfg else "linear"
    fused_before_cal = fuse_scores(mode, valid_pairs)

    cal_cfg = getattr(cfg, "calibration", None)
    fused = fused_before_cal
    cal_meta: Dict[str, Any] = {"applied": False}
    if cal_cfg and getattr(cal_cfg, "kind", "none") not in ("", "none"):
        fp = (getattr(cal_cfg, "file_path", None) or "").strip()
        data = load_calibration_json(fp) if fp else None
        if data and str(data.get("kind")) == getattr(cal_cfg, "kind", ""):
            fused = apply_calibration_scalar(fused_before_cal, data)
            cal_meta = {"applied": True, "kind": data.get("kind"), "file_path": fp}
        else:
            cal_meta = {"applied": False, "reason": "missing_or_mismatch_file"}

    default_mid = (cfg.default_method_id or "fusion_v1").strip()
    method_entry = cfg.methods.get(default_mid)
    th = float(method_entry.threshold) if method_entry else 0.5

    conflict_hit = fused < th

    gz = getattr(cfg, "gray_zone", None)
    gray_active = False
    disagreement_suppressed = False
    normalized_rescore: Optional[Dict[str, Any]] = None

    if gz and getattr(gz, "enabled", False):
        delta = float(getattr(gz, "delta", 0.03) or 0.0)
        gray_active = abs(fused - th) < delta

        if gray_active and getattr(gz, "suppress_on_disagreement", False):
            per_method_conflict: List[bool] = []
            for mid, s in scores_raw.items():
                if s is None:
                    continue
                me = cfg.methods.get(mid)
                t_mid = float(me.threshold) if me else th
                per_method_conflict.append(bool(s < t_mid))
            if len(per_method_conflict) >= 2 and min(per_method_conflict) != max(per_method_conflict):
                disagreement_suppressed = True
                conflict_hit = False

        if gray_active and getattr(gz, "rescore_normalized_text", False) and rows:
            ntxt = normalize_report_text_for_rescore(text)
            mid0, sc0, _w0 = rows[0]
            s_norm, _e = sc0.score_consistency(img, ntxt)
            normalized_rescore = {"method_id": mid0, "score_normalized_text": s_norm}
            if s_norm is not None and conflict_hit:
                if s_norm > fused + 0.1:
                    conflict_hit = False
                    normalized_rescore["suppressed_due_to_text_norm"] = True

    content = (
        f"fused={fused:.4f}, threshold={th}, fusion={mode}, "
        f"raw={scores_raw}, gray={gray_active}"
    )
    block: Dict[str, Any] = {
        "method_id": default_mid,
        "consistency_score": fused,
        "threshold": th,
        "conflict_hit": conflict_hit,
        "scores_raw": scores_raw,
        "scores_raw_errors": errors_raw,
        "fusion": {
            "mode": mode,
            "fused_before_calibration": fused_before_cal,
        },
        "calibration": cal_meta,
        "gray_zone": {
            "active": gray_active,
            "disagreement_suppressed": disagreement_suppressed,
            "normalized_rescore": normalized_rescore,
        },
        "evidence_chain": [
            {
                "source": "CrossModalScore",
                "content": content,
                "relevance": float(fused),
                "metadata": {
                    "method_id": default_mid,
                    "error_category": "none",
                },
            }
        ],
    }
    return block, None


def normalize_cross_modal_error(err: Optional[str]) -> str:
    """
    将细粒度 HTTP/解析错误归并为稳定类别，便于统计与论文汇总。
    """
    e = str(err or "").strip().lower()
    if not e:
        return "unknown"
    if "timeout" in e:
        return "timeout"
    if "unreachable" in e or "connection" in e:
        return "unreachable"
    if "http_error_" in e or e.startswith("http_error"):
        return "http_error"
    if "invalid_json_response" in e or "missing_score" in e or "invalid_score" in e:
        return "invalid_response"
    if "empty_image_ref" in e:
        return "empty_image_ref"
    if "empty_text" in e:
        return "empty_text"
    if "not_set" in e:
        return "not_configured"
    if "cache_miss" in e or e == "cache_miss":
        return "cache_miss"
    if "cache_file_missing" in e:
        return "cache_file_missing"
    return "other"
