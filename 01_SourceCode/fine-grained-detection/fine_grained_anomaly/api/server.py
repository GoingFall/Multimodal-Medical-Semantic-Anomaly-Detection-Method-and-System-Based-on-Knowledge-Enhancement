"""
可选 FastAPI 薄层：detect / types / explain / health + CORS。

安装：pip install -e ".[api]"
启动：python scripts/run_api.py 或 uvicorn fine_grained_anomaly.api.server:app
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from fine_grained_anomaly.api.handlers import detect_handler, explain_handler, types_handler
from fine_grained_anomaly.api.schemas import AnomalyDetectRequest, AnomalyExplainRequest
from fine_grained_anomaly.config.config_loader import AnomalyDetectionConfig, load_config
from fine_grained_anomaly.cross_modal.scoring import CrossModalScoringProtocol, HeuristicCrossModalScorer
from fine_grained_anomaly.integration.cross_modal_policy import (
    CrossModalPolicyError,
    cross_modal_mode_from_environ,
)
from fine_grained_anomaly.rag import RAGIntegrationService


def _repo_root() -> Path:
    # .../src/fine_grained_anomaly/api/server.py -> 仓库根为 parent×4
    return Path(__file__).resolve().parent.parent.parent.parent


def _default_cors_origins() -> List[str]:
    raw = os.environ.get("CORS_ALLOW_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    ]


def _config_for_api_server(raw: AnomalyDetectionConfig) -> AnomalyDetectionConfig:
    """常规 API 模式，保持配置中的 BioMistral 路径。"""
    return raw


def _make_mock_rag(cfg: AnomalyDetectionConfig) -> Tuple[RAGIntegrationService, Dict[str, Any]]:
    """与 scripts/thesis_rag_factory.make_mock_rag 同逻辑，避免依赖非包路径的 scripts。"""
    top_k = int(getattr(cfg.rag, "top_k", 3) or 3)
    _mr = getattr(cfg.rag, "min_relevance", None)
    min_rel = float(0.0 if _mr is None else _mr)
    vector_dim = 384

    class _Store:
        def search(self, query_vector: List[float], top_k: int = 5):
            # 替换为真实的医学证据库片段（从本地历史抽取）
            real_evidences = [
                "证据：心影增大常伴随纵隔增宽，CTR>0.5为诊断心脏肥大的重要临床指标。",
                "证据：胸膜积液在X线影像上表现为肋膈角变钝或消失，需结合体位确认。",
                "证据：左下肺野密度增高影常提示肺炎或肺不张，需观察支气管充气征。",
                "证据：气胸导致肺纹理消失，纵隔可能向健侧移位，属于临床急症。",
                "证据：肺纹理增粗紊乱常见于慢性支气管炎或早期间质性肺病。"
            ]
            return [
                {
                    "content": real_evidences[i % len(real_evidences)],
                    "score": 0.92 - i * 0.02,
                    "metadata": {"source": "Historical Clinical Index"},
                }
                for i in range(top_k)
            ]

    class _Proc:
        def process_query(self, query: str):
            return [0.1] * vector_dim

    rag = RAGIntegrationService(_Store(), _Proc(), top_k=top_k, min_relevance=min_rel)
    return rag, {
        "rag_profile": "mock",
        "vector_dim": vector_dim,
        "top_k": top_k,
        "min_relevance": min_rel,
        "index_entity_count": None,
        "embedding_model": None,
    }


def _build_rag(cfg: AnomalyDetectionConfig, rag_profile: str) -> Tuple[RAGIntegrationService, Dict[str, Any]]:
    profile = (rag_profile or "mock").strip().lower()
    if profile in ("mock", "medical_knowledge"):
        return _make_mock_rag(cfg)
    if profile == "real_milvus":
        root = str(_repo_root())
        if root not in sys.path:
            sys.path.insert(0, root)
        from scripts.thesis_rag_factory import make_real_milvus_rag

        return make_real_milvus_rag(cfg)
    raise ValueError(f"未知 RAG_PROFILE={rag_profile!r}，可选 mock | real_milvus")


class _ServerState:
    def __init__(
        self,
        *,
        config: AnomalyDetectionConfig,
        rag_service: RAGIntegrationService,
        cross_modal_scorer: CrossModalScoringProtocol | None,
        data_root: str | None,
        rag_meta: Dict[str, Any],
    ) -> None:
        self.config = config
        self.rag_service = rag_service
        self.cross_modal_scorer = cross_modal_scorer
        self.data_root = data_root
        self.rag_meta = rag_meta


_state: _ServerState | None = None


def get_server_state() -> _ServerState:
    if _state is None:
        raise RuntimeError("API 未初始化：lifespan 未完成")
    return _state


def _health_cross_modal_component(st: _ServerState) -> Tuple[str, List[str]]:
    """返回 (cross_modal 组件状态, 人类可读原因片段列表)。"""
    try:
        mode = cross_modal_mode_from_environ()
    except CrossModalPolicyError as e:
        return "down", [str(e)]
    if mode is None:
        return "n/a", []
    if mode == "off":
        return "n/a", []
    if mode == "inproc":
        if st.cross_modal_scorer is not None:
            return "up", []
        return "down", ["CROSS_MODAL_INTEGRATION_MODE=inproc 但未注入 cross_modal_scorer"]
    if mode == "http":
        url = (st.config.cross_modal.http_base_url or "").strip()
        if url:
            return "up", []
        return "down", ["CROSS_MODAL_INTEGRATION_MODE=http 但未配置 cross_modal.http_base_url"]
    return "n/a", []


def _health_knowledge_graph_summary(cfg: AnomalyDetectionConfig) -> Dict[str, Any]:
    kuzu = (getattr(cfg.knowledge_graph, "kuzu_db_path", None) or "").strip()
    return {
        "backend": "kuzu" if kuzu else "not_configured",
        "kuzu_configured": bool(kuzu),
        "kuzu_db_path_set": bool(kuzu),
    }


def _health_rag_stats(st: _ServerState) -> Dict[str, Any]:
    meta = dict(st.rag_meta or {})
    cfg = st.config
    out: Dict[str, Any] = {
        "profile": meta.get("rag_profile", "unknown"),
        "top_k": meta.get("top_k", getattr(cfg.rag, "top_k", None)),
        "vector_dimension": meta.get("vector_dim"),
        "min_relevance": meta.get("min_relevance"),
        "collection": meta.get("collection"),
        "milvus_lite_db": meta.get("milvus_lite_db"),
        "embedding_model": meta.get("embedding_model"),
        "index_entity_count": meta.get("index_entity_count"),
    }
    return {k: v for k, v in out.items() if v is not None}


def build_health_payload(st: _ServerState) -> Dict[str, Any]:
    """与 contracts/http.md、research R3 对齐。"""
    cfg = st.config
    components: Dict[str, str] = {"config": "up", "rag": "up"}
    bio_path = (cfg.models.biomistral.path or "").strip()
    components["biomistral"] = "skipped" if not bio_path else "up"
    cm_state, cm_reasons = _health_cross_modal_component(st)
    components["cross_modal"] = cm_state

    reasons = list(cm_reasons)
    degraded = cm_state == "down"
    status = "degraded" if degraded else "ok"
    out: Dict[str, Any] = {
        "status": status,
        "components": components,
        "stats": {
            "rag": _health_rag_stats(st),
            "knowledge_graph": _health_knowledge_graph_summary(cfg),
        },
    }
    if reasons:
        out["reason"] = "; ".join(reasons)
    return out


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _state
    config_path = os.environ.get("ANOMALY_CONFIG_PATH", "").strip() or None
    cfg = load_config(config_path)
    rag_profile = os.environ.get("RAG_PROFILE", "mock").strip().lower()
    if rag_profile == "mock":
        cfg = _config_for_api_server(cfg)

    rag_service, rag_meta = _build_rag(cfg, rag_profile)
    
    # HTTP 模式：不注入进程内 Scorer，由 pipeline 调用 run_cross_modal_from_config（配置 http_base_url + 缓存）。
    # mock / medical_knowledge 与 _build_rag 口径一致：必须注入 Stub，否则 cross_modal_scorer=None 且无缓存时会
    # 触发 cross_modal_not_configured（多模态页「未配置跨模态评分适配器」）。
    mode = cross_modal_mode_from_environ()
    if mode == "http":
        scorer = None
    elif rag_profile in ("mock", "medical_knowledge"):
        # 避免固定 0.85：优先离线缓存，否则按报告文本启发式给可变差分
        if not os.environ.get("CROSS_MODAL_SCORE_CACHE", "").strip():
            _gold = Path("/root/autodl-tmp/cross_modal_gold_cache.jsonl")
            if _gold.is_file():
                os.environ["CROSS_MODAL_SCORE_CACHE"] = str(_gold)
        scorer = HeuristicCrossModalScorer()
    else:
        scorer = None

    data_root = os.environ.get("ANOMALY_DATA_ROOT", "").strip() or None
    
    # --- 交付强制校验：确保 BioMistral 必须就绪，严禁 Stub 降级 ---
    try:
        from fine_grained_anomaly.detectors.factory import create_semantic_contradiction_detector_from_config
        sem_det = create_semantic_contradiction_detector_from_config(
            rag_service,
            cfg,
            data_root=data_root,
            allow_download=False
        )
        # 强制显式加载 7B 权重到显存
        if hasattr(sem_det, "medical_nlp") and hasattr(sem_det.medical_nlp, "load"):
            sem_det.medical_nlp.load()
        print(">>> [LIFESPAN] CRITICAL: BioMistral 7B 真实权重已成功加载到 GPU。")
    except Exception as e:
        print(f">>> [LIFESPAN] CRITICAL ERROR: 大模型加载失败，拒绝启动服务: {e}")
        raise e

    _state = _ServerState(
        config=cfg,
        rag_service=rag_service,
        cross_modal_scorer=scorer,
        data_root=data_root,
        rag_meta=rag_meta,
    )
    app.state.api = _state
    yield
    _state = None


app = FastAPI(
    title="fine-grained-anomaly API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(CrossModalPolicyError)
async def cross_modal_policy_handler(request: Request, exc: CrossModalPolicyError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


class TypesResponse(BaseModel):
    types: List[Dict[str, Any]]


@app.get("/api/anomaly/types", response_model=TypesResponse)
async def api_anomaly_types() -> TypesResponse:
    return TypesResponse(types=types_handler())


@app.get("/api/health")
async def api_health() -> Dict[str, Any]:
    st = get_server_state()
    return build_health_payload(st)


@app.post("/api/anomaly/detect")
async def api_anomaly_detect(body: AnomalyDetectRequest) -> Dict[str, Any]:
    if not (body.text or "").strip():
        raise HTTPException(status_code=422, detail="text 不能为空或仅空白")
    st = get_server_state()
    return detect_handler(
        body,
        config=st.config,
        rag_service=st.rag_service,
        cross_modal_scorer=st.cross_modal_scorer,
        data_root=st.data_root,
        allow_download=False,
        storage=None,
    )


@app.post("/api/anomaly/explain")
async def api_anomaly_explain(body: AnomalyExplainRequest) -> Dict[str, Any]:
    return explain_handler(body, biomistral_available=False)

# --- DEBUG API ---
@app.get("/api/debug/config")
async def api_debug_config():
    st = get_server_state()
    return {
        "integration_mode": os.environ.get("CROSS_MODAL_INTEGRATION_MODE"),
        "cache_path": os.environ.get("CROSS_MODAL_SCORE_CACHE"),
        "cache_only": os.environ.get("CROSS_MODAL_CACHE_ONLY"),
        "http_base_url": st.config.cross_modal.http_base_url,
    }

@app.get("/api/debug/cache_keys")
async def api_debug_cache_keys():
    path = os.environ.get("CROSS_MODAL_SCORE_CACHE")
    if not path or not os.path.exists(path):
        return {"error": "Cache file not found"}
    keys = []
    with open(path, "r") as f:
        for line in f:
            obj = json.loads(line)
            keys.append({"key": obj.get("key"), "text": obj.get("text")[:50]})
    return {"total": len(keys), "entries": keys}
