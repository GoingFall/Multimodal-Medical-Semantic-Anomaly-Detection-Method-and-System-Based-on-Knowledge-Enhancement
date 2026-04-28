"""
KnowledgeGraphService：Neo4j 或 Kùzu 连接、路径查询、诊断验证、GraphRAG、Agentic Traversal。
需求 4.1-4.9；kuzu_db_path 非空时使用 Kùzu 嵌入式图库（无 Docker），否则使用 Neo4j。
"""

from __future__ import annotations

import logging
from collections import defaultdict
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from fine_grained_anomaly.models.schemas import (
    AgenticTraversalResult,
    GraphRAGResult,
    LogicVerificationResult,
    Path,
)

if TYPE_CHECKING:
    from fine_grained_anomaly.rag import RAGIntegrationService

logger = logging.getLogger(__name__)

try:
    from fine_grained_anomaly.kg.kuzu_backend import (
        _kuzu_execute,
        create_kuzu_connection,
    )
except ImportError:
    create_kuzu_connection = None  # type: ignore
    _kuzu_execute = None  # type: ignore

# 默认图谱关系/标签（可配置，便于与主项目 schema 对齐）
DEFAULT_SYMPTOM_LABEL = "Symptom"
DEFAULT_DISEASE_LABEL = "Disease"
DEFAULT_TREATMENT_LABEL = "Treatment"
DEFAULT_REL_SYMPTOM_TO_DISEASE = "INDICATES"  # 症状 -> 疾病
DEFAULT_REL_DISEASE_TO_TREATMENT = "TREATS"


class KnowledgeGraphService:
    """知识图谱查询与推理；支持 Neo4j 或 Kùzu（kuzu_db_path 非空时，无 Docker）。"""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        max_nodes: int = 100,
        query_timeout_seconds: int = 5,
        rag_service: Optional["RAGIntegrationService"] = None,
        kuzu_db_path: Optional[str] = None,
    ):
        self._uri = neo4j_uri
        self._user = neo4j_user
        self._password = neo4j_password
        self._max_nodes = max_nodes
        self._timeout = query_timeout_seconds
        self._rag = rag_service
        self._driver = None
        self._kuzu_conn = None
        # 在 max_nodes 限制下发生截断时置 True（由编排层映射到 kg_truncated）。
        self._truncated = False
        if kuzu_db_path and (kuzu_db_path := (kuzu_db_path or "").strip()) and create_kuzu_connection:
            try:
                self._kuzu_conn = create_kuzu_connection(kuzu_db_path)
            except Exception as e:
                logger.warning("Kùzu 后端初始化失败，回退 Neo4j: %s", e)

    def _reset_truncated(self) -> None:
        self._truncated = False

    def _mark_truncated(self) -> None:
        self._truncated = True

    def _use_kuzu(self) -> bool:
        return self._kuzu_conn is not None

    def _get_driver(self):
        """懒加载 Neo4j 驱动（Kùzu 模式下不适用）。"""
        if self._driver is None:
            try:
                from neo4j import GraphDatabase

                self._driver = GraphDatabase.driver(
                    self._uri, auth=(self._user, self._password)
                )
            except Exception as e:
                logger.error("Neo4j 驱动创建失败: %s", e)
                raise
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None
        self._kuzu_conn = None

    def _run_with_timeout(self, fn, *args, **kwargs):
        """在 query_timeout_seconds 内执行 fn，超时则抛出 TimeoutError 或返回部分结果。"""
        # Kùzu Connection 非线程安全：不得在 ThreadPoolExecutor 工作线程中调用，否则易触发异常并被上层记为 kg_unavailable。
        if self._use_kuzu():
            return fn(*args, **kwargs)
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(fn, *args, **kwargs)
            try:
                return future.result(timeout=self._timeout)
            except FuturesTimeoutError:
                logger.warning("知识图谱查询超时（%d 秒）", self._timeout)
                raise

    def _path_from_neo4j_record(self, record: Any) -> Optional[Path]:
        """从 Neo4j 单条记录构造 Path（nodes 含 id 与 label）。兼容 Neo4j 4.x(id) 与 5.x(element_id)。"""
        path_obj = record.get("path") if hasattr(record, "get") else None
        if path_obj is None:
            return None
        try:
            nodes = list(path_obj.nodes)
            rels = list(path_obj.relationships)
            node_ids = [
                str(getattr(n, "element_id", None) or getattr(n, "id", n))
                for n in nodes
            ]
            node_labels = []
            for n in nodes:
                labels = list(n.labels) if hasattr(n, "labels") else []
                node_labels.append(labels[0] if labels else "Node")
            rel_types = [r.type for r in rels] if rels else []
            return Path(
                node_ids=node_ids,
                node_labels=node_labels,
                relationship_types=rel_types,
            )
        except Exception as e:
            logger.debug("构造 Path 失败: %s", e)
            return None

    def query_symptom_disease_path(
        self,
        symptoms: List[str],
        max_depth: int = 3,
    ) -> List[Path]:
        """查询症状→疾病→治疗的关系路径；节点总数 ≤ max_nodes，超时则返回已有结果。"""
        self._reset_truncated()
        if not symptoms:
            return []
        if self._use_kuzu() and _kuzu_execute:
            return self._query_symptom_disease_path_kuzu(symptoms)

        def _query() -> List[Path]:
            driver = self._get_driver()
            # 症状→疾病→治疗：Symptom -[:INDICATES]-> Disease -[:TREATS]-> Treatment
            # 支持主项目 schema：若为 (Disease)-[:HAS_SYMPTOM]->(Symptom) 则用 MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
            cypher = """
            MATCH path = (s:%s)-[:%s]->(d:%s)-[:%s]->(t:%s)
            WHERE s.name IN $symptoms OR s.id IN $symptoms
            WITH path LIMIT $limit
            RETURN path
            """ % (
                DEFAULT_SYMPTOM_LABEL,
                DEFAULT_REL_SYMPTOM_TO_DISEASE,
                DEFAULT_DISEASE_LABEL,
                DEFAULT_REL_DISEASE_TO_TREATMENT,
                DEFAULT_TREATMENT_LABEL,
            )
            limit_paths = max(1, self._max_nodes // 3)
            paths: List[Path] = []
            seen_nodes = 0
            with driver.session() as session:
                result = session.run(
                    cypher,
                    symptoms=symptoms,
                    limit=limit_paths,
                )
                for record in result:
                    if seen_nodes >= self._max_nodes:
                        self._mark_truncated()
                        break
                    p = self._path_from_neo4j_record(record)
                    if p:
                        paths.append(p)
                        seen_nodes += len(p.node_ids)
            return paths

        try:
            return self._run_with_timeout(_query)
        except (FuturesTimeoutError, Exception) as e:
            if "超时" in str(e) or isinstance(e, FuturesTimeoutError):
                return []
            logger.exception("query_symptom_disease_path 失败")
            return []

    def _query_symptom_disease_path_kuzu(self, symptoms: List[str]) -> List[Path]:
        """Kùzu：RETURN s.name, d.name, t.name 构造 Path。"""
        limit_paths = max(1, self._max_nodes // 3)
        cypher = (
            "MATCH (s:%s)-[:%s]->(d:%s)-[:%s]->(t:%s) "
            "WHERE s.name IN $symptoms RETURN s.name AS sname, d.name AS dname, t.name AS tname LIMIT $limit"
        ) % (
            DEFAULT_SYMPTOM_LABEL,
            DEFAULT_REL_SYMPTOM_TO_DISEASE,
            DEFAULT_DISEASE_LABEL,
            DEFAULT_REL_DISEASE_TO_TREATMENT,
            DEFAULT_TREATMENT_LABEL,
        )
        rows = _kuzu_execute(
            self._kuzu_conn,
            cypher,
            {"symptoms": symptoms, "limit": limit_paths},
        )
        paths: List[Path] = []
        for r in rows:
            sname = r.get("sname") or ""
            dname = r.get("dname") or ""
            tname = r.get("tname") or ""
            if sname and dname and tname:
                paths.append(
                    Path(
                        node_ids=[str(sname), str(dname), str(tname)],
                        node_labels=[
                            DEFAULT_SYMPTOM_LABEL,
                            DEFAULT_DISEASE_LABEL,
                            DEFAULT_TREATMENT_LABEL,
                        ],
                        relationship_types=[
                            DEFAULT_REL_SYMPTOM_TO_DISEASE,
                            DEFAULT_REL_DISEASE_TO_TREATMENT,
                        ],
                    )
                )
        if len(paths) > self._max_nodes:
            self._mark_truncated()
        return paths[: self._max_nodes]

    def verify_diagnosis_logic(
        self,
        symptoms: List[str],
        diagnosis: str,
    ) -> LogicVerificationResult:
        """验证诊断与症状在图谱上是否一致。"""
        self._reset_truncated()
        if not symptoms and not diagnosis:
            return LogicVerificationResult(
                is_reasonable=True, score=0.5, summary="无症状与诊断，无法验证"
            )
        if self._use_kuzu() and _kuzu_execute:
            return self._verify_diagnosis_logic_kuzu(symptoms, diagnosis)

        def _query() -> LogicVerificationResult:
            driver = self._get_driver()
            # 症状→疾病：Symptom -[:INDICATES]-> Disease，诊断对应疾病节点
            cypher = """
            MATCH (s:%s)-[:%s]->(d:%s)
            WHERE (s.name IN $symptoms OR s.id IN $symptoms)
              AND (d.name = $diagnosis OR d.id = $diagnosis)
            RETURN count(d) AS cnt
            """ % (
                DEFAULT_SYMPTOM_LABEL,
                DEFAULT_REL_SYMPTOM_TO_DISEASE,
                DEFAULT_DISEASE_LABEL,
            )
            with driver.session() as session:
                result = session.run(
                    cypher, symptoms=symptoms, diagnosis=diagnosis
                )
                rec = result.single()
                if rec and rec.get("cnt", 0) > 0:
                    return LogicVerificationResult(
                        is_reasonable=True,
                        score=0.9,
                        summary="图谱中存在症状与诊断的关联路径",
                    )
            return LogicVerificationResult(
                is_reasonable=False,
                score=0.3,
                summary="图谱中未找到症状与诊断的关联",
            )

        try:
            return self._run_with_timeout(_query)
        except (FuturesTimeoutError, Exception):
            return LogicVerificationResult(
                is_reasonable=False,
                score=0.0,
                summary="查询超时或失败，无法验证",
            )

    def _verify_diagnosis_logic_kuzu(
        self, symptoms: List[str], diagnosis: str
    ) -> LogicVerificationResult:
        # Kùzu 节点表仅 name 主键，无 Neo4j 式 id 属性，故只按 name 匹配诊断
        cypher = (
            "MATCH (s:%s)-[:%s]->(d:%s) "
            "WHERE s.name IN $symptoms AND d.name = $diagnosis "
            "RETURN count(d) AS cnt"
        ) % (
            DEFAULT_SYMPTOM_LABEL,
            DEFAULT_REL_SYMPTOM_TO_DISEASE,
            DEFAULT_DISEASE_LABEL,
        )
        rows = _kuzu_execute(
            self._kuzu_conn,
            cypher,
            {"symptoms": symptoms, "diagnosis": diagnosis},
        )
        if rows and (rows[0].get("cnt") or 0) > 0:
            return LogicVerificationResult(
                is_reasonable=True,
                score=0.9,
                summary="图谱中存在症状与诊断的关联路径",
            )
        return LogicVerificationResult(
            is_reasonable=False,
            score=0.3,
            summary="图谱中未找到症状与诊断的关联",
        )

    def _resolve_concepts_to_node_ids(self, concepts: List[str]) -> List[str]:
        """将概念名列表解析为节点 id 列表（通过 name 匹配）。Kùzu 下用 name 作为 id。"""
        if not concepts:
            return []
        if self._use_kuzu() and _kuzu_execute:
            return self._resolve_concepts_to_node_ids_kuzu(concepts)
        driver = self._get_driver()
        limit = min(len(concepts) * 2, self._max_nodes)
        concepts_lim = concepts[:50]
        for cypher in (
            "MATCH (n) WHERE n.name IN $concepts OR n.id IN $concepts "
            "RETURN elementId(n) AS id LIMIT $limit",
            "MATCH (n) WHERE n.name IN $concepts OR n.id IN $concepts "
            "RETURN id(n) AS id LIMIT $limit",
        ):
            try:
                with driver.session() as session:
                    result = session.run(
                        cypher, concepts=concepts_lim, limit=limit
                    )
                    ids = []
                    for r in result:
                        vid = r.get("id")
                        if vid is not None:
                            ids.append(str(vid))
                    if ids:
                        uniq = list(dict.fromkeys(ids))
                        if len(uniq) > self._max_nodes:
                            self._mark_truncated()
                        return uniq[: self._max_nodes]
            except Exception as e:
                logger.debug("解析节点 id 尝试失败: %s", e)
                continue
        return []

    def _resolve_concepts_to_node_ids_kuzu(self, concepts: List[str]) -> List[str]:
        """Kùzu：从 Symptom/Disease/Treatment 表按 name 匹配，返回 name 作为 id。"""
        limit = min(len(concepts) * 2, self._max_nodes)
        concepts_lim = concepts[:50]
        ids: List[str] = []
        for label in (
            DEFAULT_SYMPTOM_LABEL,
            DEFAULT_DISEASE_LABEL,
            DEFAULT_TREATMENT_LABEL,
        ):
            cypher = (
                "MATCH (n:%s) WHERE n.name IN $concepts RETURN n.name AS id LIMIT $limit"
            ) % label
            rows = _kuzu_execute(
                self._kuzu_conn,
                cypher,
                {"concepts": concepts_lim, "limit": limit},
            )
            for r in rows:
                vid = r.get("id")
                if vid is not None:
                    ids.append(str(vid))
        uniq = list(dict.fromkeys(ids))
        if len(uniq) > self._max_nodes:
            self._mark_truncated()
        return uniq[: self._max_nodes]

    def _bfs_subgraph(
        self, seed_ids: List[str], max_depth: int
    ) -> tuple[Dict[str, Dict], Dict[str, List[tuple[str, str]]]]:
        """从种子节点 BFS 收集子图：nodes 与 adj（邻接 node_id -> [(rel_type, neighbor_id)]）。"""
        if not seed_ids:
            return {}, defaultdict(list)
        if self._use_kuzu() and _kuzu_execute:
            return self._bfs_subgraph_kuzu(seed_ids, max_depth)
        driver = self._get_driver()
        nodes: Dict[str, Dict[str, Any]] = {}
        adj: Dict[str, List[tuple[str, str]]] = defaultdict(list)
        current = list(seed_ids)
        visited = set(current)
        for _ in range(max_depth + 1):
            if not current or len(nodes) >= self._max_nodes:
                if len(nodes) >= self._max_nodes and current:
                    self._mark_truncated()
                break
            # 获取当前层节点的属性与出边
            id_param = current[: self._max_nodes - len(nodes)]
            rows: List[Dict[str, Any]] = []
            # 兼容 Neo4j 4 (id) 与 5 (elementId)
            for cypher, param_ids in (
                (
                    "MATCH (a)-[r]->(b) WHERE elementId(a) IN $ids "
                    "RETURN elementId(a) AS aid, type(r) AS rel, elementId(b) AS bid, "
                    "labels(a)[0] AS alab, labels(b)[0] AS blab, a.name AS aname, b.name AS bname",
                    id_param,
                ),
                (
                    "MATCH (a)-[r]->(b) WHERE id(a) IN $ids "
                    "RETURN id(a) AS aid, type(r) AS rel, id(b) AS bid",
                    [int(x) for x in id_param if str(x).isdigit()][:50],
                ),
            ):
                try:
                    with driver.session() as session:
                        res = session.run(cypher, ids=param_ids)
                        rows = []
                        for r in res:
                            row = dict(r)
                            if "alab" not in row:
                                row["alab"] = "Node"
                                row["blab"] = "Node"
                                row["aname"] = None
                                row["bname"] = None
                            row["aid"] = str(row.get("aid", ""))
                            row["bid"] = str(row.get("bid", ""))
                            rows.append(row)
                    if rows:
                        break
                except Exception:
                    continue
            if not rows:
                break
            next_layer = []
            for row in rows:
                aid = str(row.get("aid", ""))
                bid = str(row.get("bid", ""))
                rel = row.get("rel", "")
                if aid and bid:
                    nodes[aid] = {
                        "id": aid,
                        "label": row.get("alab") or "Node",
                        "name": row.get("aname"),
                    }
                    nodes[bid] = {
                        "id": bid,
                        "label": row.get("blab") or "Node",
                        "name": row.get("bname"),
                    }
                    adj[aid].append((rel, bid))
                    if bid not in visited:
                        visited.add(bid)
                        next_layer.append(bid)
                if len(nodes) >= self._max_nodes:
                    self._mark_truncated()
                    break
            current = next_layer
        return nodes, dict(adj)

    def _bfs_subgraph_kuzu(
        self, seed_ids: List[str], max_depth: int
    ) -> tuple[Dict[str, Dict], Dict[str, List[tuple[str, str]]]]:
        """Kùzu：按 name 做 BFS，查询 INDICATES 与 TREATS 边。"""
        nodes: Dict[str, Dict[str, Any]] = {}
        adj: Dict[str, List[tuple[str, str]]] = defaultdict(list)
        current = list(seed_ids)
        visited = set(current)
        queries = [
            (
                "MATCH (a:Symptom)-[:INDICATES]->(b:Disease) WHERE a.name IN $ids "
                "RETURN a.name AS aid, 'INDICATES' AS rel, b.name AS bid, 'Symptom' AS alab, 'Disease' AS blab",
                "Symptom",
                "Disease",
            ),
            (
                "MATCH (a:Disease)-[:TREATS]->(b:Treatment) WHERE a.name IN $ids "
                "RETURN a.name AS aid, 'TREATS' AS rel, b.name AS bid, 'Disease' AS alab, 'Treatment' AS blab",
                "Disease",
                "Treatment",
            ),
        ]
        for _ in range(max_depth + 1):
            if not current or len(nodes) >= self._max_nodes:
                if len(nodes) >= self._max_nodes and current:
                    self._mark_truncated()
                break
            id_param = current[: self._max_nodes - len(nodes)]
            rows: List[Dict[str, Any]] = []
            for cypher, _al, _bl in queries:
                rows.extend(
                    _kuzu_execute(self._kuzu_conn, cypher, {"ids": id_param})
                )
            next_layer = []
            for row in rows:
                aid = str(row.get("aid", ""))
                bid = str(row.get("bid", ""))
                rel = row.get("rel", "")
                if aid and bid:
                    nodes[aid] = {
                        "id": aid,
                        "label": row.get("alab") or "Node",
                        "name": aid,
                    }
                    nodes[bid] = {
                        "id": bid,
                        "label": row.get("blab") or "Node",
                        "name": bid,
                    }
                    adj[aid].append((rel, bid))
                    if bid not in visited:
                        visited.add(bid)
                        next_layer.append(bid)
                if len(nodes) >= self._max_nodes:
                    self._mark_truncated()
                    break
            current = next_layer
        return nodes, dict(adj)

    def _score_nodes(
        self,
        nodes: Dict[str, Dict],
        adj: Dict[str, List[tuple[str, str]]],
        initial_scores: Dict[str, float],
    ) -> List[tuple[str, float]]:
        """节点综合评分：向量相关性 + 度中心性（简化版 PageRank/中心性）。"""
        max_degree = 1
        for neighbors in adj.values():
            max_degree = max(max_degree, len(neighbors))
        scored = []
        for nid, info in nodes.items():
            rag_score = initial_scores.get(nid, 0.5)
            degree = len(adj.get(nid, [])) + sum(
                1 for v in adj.values() for (_, bid) in v if bid == nid
            )
            centrality = degree / max_degree if max_degree else 0
            combined = 0.6 * rag_score + 0.4 * centrality
            scored.append((nid, combined))
        return sorted(scored, key=lambda x: -x[1])

    def graph_rag_retrieval(
        self,
        query: str,
        initial_nodes: Optional[List[str]] = None,
        max_depth: int = 2,
        top_k: int = 10,
    ) -> GraphRAGResult:
        """GraphRAG：向量检索初始节点 + BFS 子图 + 节点评分 + Top-K。若 initial_nodes 为 None 则通过 RAG 解析。"""
        self._reset_truncated()
        concepts: List[str] = []
        initial_scores: Dict[str, float] = {}

        concept_scores: List[float] = []
        if initial_nodes is not None:
            concepts = list(initial_nodes)
            concept_scores = [0.7] * len(concepts)
        elif self._rag is not None:
            try:
                ret = self._rag.retrieve_medical_knowledge(query, top_k=10)
                for c in ret.chunks:
                    concepts.append(c.content.strip()[:200])
                    concept_scores.append(c.score)
            except Exception as e:
                logger.warning("GraphRAG 调用 RAG 失败: %s", e)
        if not concepts:
            return GraphRAGResult(
                top_k_nodes=[],
                subgraph_context="",
                metadata={"reason": "无初始概念或 RAG 未配置"},
            )

        def _run() -> GraphRAGResult:
            node_ids = self._resolve_concepts_to_node_ids(concepts)
            if not node_ids:
                return GraphRAGResult(
                    top_k_nodes=[],
                    subgraph_context="",
                    metadata={"reason": "图谱中未解析到对应节点"},
                )
            for i, nid in enumerate(node_ids):
                initial_scores[nid] = (
                    concept_scores[i] if i < len(concept_scores) else 0.5
                )
            nodes, adj = self._bfs_subgraph(node_ids, max_depth)
            if not nodes:
                return GraphRAGResult(
                    top_k_nodes=[],
                    subgraph_context="",
                    metadata={"nodes_seen": 0},
                )
            for nid in nodes:
                if nid not in initial_scores:
                    initial_scores[nid] = 0.5
            scored = self._score_nodes(nodes, adj, initial_scores)
            top = scored[:top_k]
            top_k_nodes = [
                {**nodes[nid], "score": score} for nid, score in top
            ]
            parts = []
            for nid, score in top:
                info = nodes[nid]
                parts.append(
                    f"{info.get('label', 'Node')}({info.get('name', nid)}):{score:.2f}"
                )
            subgraph_context = "; ".join(parts) if parts else "无子图"
            return GraphRAGResult(
                top_k_nodes=top_k_nodes,
                subgraph_context=subgraph_context,
                metadata={"total_nodes": len(nodes), "iterations": max_depth},
            )

        try:
            return self._run_with_timeout(_run)
        except (FuturesTimeoutError, Exception) as e:
            logger.warning("graph_rag_retrieval 超时或失败: %s", e)
            return GraphRAGResult(
                top_k_nodes=[],
                subgraph_context="",
                metadata={"error": str(e)},
            )

    def _build_query_plan(self, query: str) -> List[Dict[str, Any]]:
        """根据 query 生成图查询计划（规则/模板：先症状再疾病再治疗）。"""
        plan = []
        q_lower = query.lower()
        if any(
            k in q_lower
            for k in ("症状", "症状", "symptom", "表现", "主诉")
        ):
            plan.append({"step": "symptom", "intent": "查症状节点"})
        if any(
            k in q_lower
            for k in ("疾病", "诊断", "disease", "diagnosis")
        ):
            plan.append({"step": "disease", "intent": "查疾病节点"})
        if any(
            k in q_lower
            for k in ("治疗", "treatment", "用药", "方案")
        ):
            plan.append({"step": "treatment", "intent": "查治疗节点"})
        if not plan:
            plan = [
                {"step": "symptom", "intent": "查症状"},
                {"step": "disease", "intent": "查疾病"},
                {"step": "treatment", "intent": "查治疗"},
            ]
        return plan[:3]

    def agentic_traversal(
        self,
        query: str,
        max_iterations: int = 3,
    ) -> AgenticTraversalResult:
        """Agentic Traversal：查询计划 + 多轮迭代 + 结果汇总。"""
        self._reset_truncated()
        max_iterations = min(max(1, max_iterations), 3)
        plan = self._build_query_plan(query)
        if self._use_kuzu() and _kuzu_execute:
            return self._agentic_traversal_kuzu(plan, max_iterations)

        def _run() -> AgenticTraversalResult:
            driver = self._get_driver()
            all_paths: List[Any] = []
            seen = 0
            for i, step_spec in enumerate(plan):
                if i >= max_iterations:
                    break
                step = step_spec.get("step", "symptom")
                cypher = ""
                if step == "symptom":
                    cypher = "MATCH (s:Symptom) RETURN elementId(s) AS id, s.name AS name LIMIT $limit"
                elif step == "disease":
                    cypher = "MATCH (d:Disease) RETURN elementId(d) AS id, d.name AS name LIMIT $limit"
                elif step == "treatment":
                    cypher = "MATCH (t:Treatment) RETURN elementId(t) AS id, t.name AS name LIMIT $limit"
                else:
                    continue
                limit = max(10, self._max_nodes - seen)
                rows = []
                for q in (cypher, cypher.replace("elementId(s)", "id(s)").replace("elementId(d)", "id(d)").replace("elementId(t)", "id(t)")):
                    try:
                        with driver.session() as session:
                            res = session.run(q, limit=limit)
                            rows = list(res)
                        if rows:
                            break
                    except Exception as e:
                        logger.debug("agentic 步骤 %s 查询失败: %s", step, e)
                if not rows:
                    continue
                for r in rows:
                    all_paths.append(
                        {
                            "step": step,
                            "id": str(r.get("id", "")),
                            "name": r.get("name"),
                        }
                    )
                    seen += 1
                if seen >= self._max_nodes:
                    self._mark_truncated()
                    break
            summary = "；".join(
                f"{p.get('step', '')}:{p.get('name', p.get('id', ''))}"
                for p in all_paths[:20]
            ) or "无结果"
            return AgenticTraversalResult(
                summary=summary,
                paths_or_conclusions=all_paths,
                iterations_used=len(plan),
                metadata={"plan_steps": [p.get("step") for p in plan]},
            )

        try:
            return self._run_with_timeout(_run)
        except (FuturesTimeoutError, Exception) as e:
            logger.warning("agentic_traversal 超时或失败: %s", e)
            return AgenticTraversalResult(
                summary="查询超时或失败",
                paths_or_conclusions=[],
                iterations_used=0,
                metadata={"error": str(e)},
            )

    def _agentic_traversal_kuzu(
        self, plan: List[Dict[str, Any]], max_iterations: int
    ) -> AgenticTraversalResult:
        """Kùzu：按计划查 Symptom/Disease/Treatment，用 name 作为 id。"""
        all_paths: List[Dict[str, Any]] = []
        seen = 0
        step_cypher = {
            "symptom": "MATCH (s:Symptom) RETURN s.name AS id, s.name AS name LIMIT $limit",
            "disease": "MATCH (d:Disease) RETURN d.name AS id, d.name AS name LIMIT $limit",
            "treatment": "MATCH (t:Treatment) RETURN t.name AS id, t.name AS name LIMIT $limit",
        }
        for i, step_spec in enumerate(plan):
            if i >= max_iterations or seen >= self._max_nodes:
                break
            step = step_spec.get("step", "symptom")
            cypher = step_cypher.get(step)
            if not cypher:
                continue
            limit = max(10, self._max_nodes - seen)
            rows = _kuzu_execute(self._kuzu_conn, cypher, {"limit": limit})
            for r in rows:
                all_paths.append(
                    {
                        "step": step,
                        "id": str(r.get("id", "")),
                        "name": r.get("name"),
                    }
                )
                seen += 1
        summary = "；".join(
            f"{p.get('step', '')}:{p.get('name', p.get('id', ''))}"
            for p in all_paths[:20]
        ) or "无结果"
        return AgenticTraversalResult(
            summary=summary,
            paths_or_conclusions=all_paths,
            iterations_used=len(plan),
            metadata={"plan_steps": [p.get("step") for p in plan]},
        )
