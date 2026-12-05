"""Local CodeArchGuard developer interface. Run with python src/codearchguard/ui-2.py."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from codearchguard.analysis.source import read_source, physical_lines
from codearchguard.models import CodeGraph, EdgeKind, INVOCATION_EDGES, NodeKind, SnapshotOptions
from codearchguard.rag.document import Chunk
from codearchguard.rag.graph_scoped_retriever import (
    compute_graph_blast_radius,
    filter_chunks_by_blast_radius,
)
from codearchguard.rag.evidence import check_snapshot
from codearchguard.rag.prepared import embedding_model_key, prepare_repository

from codearchguard import ui_support
from codearchguard.analysis.test_selection import targeted_tests, format_pytest_instruction

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "into", "is", "it", "of", "on", "or", "that", "the",
    "their", "this", "to", "what", "when", "where", "which", "who", "why", "with",
}


def _tokenize(text: str) -> list[str]:
    raw_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", text)
    expanded: list[str] = []
    for tok in raw_tokens:
        lower = tok.lower()
        if lower not in _STOPWORDS and len(lower) > 1:
            expanded.append(lower)
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tok).lower().split("_")
        if len(parts) > 1:
            for p in parts:
                if p and p not in _STOPWORDS and len(p) > 1 and p != lower:
                    expanded.append(p)
    return expanded


class FastBM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

        for chunk in chunks:
            tokens = _tokenize(f"{chunk.owner_symbol_id} {chunk.text}")
            freq = Counter(tokens)
            self.doc_freqs.append(freq)
            self.doc_lens.append(len(tokens))
            for term in freq:
                self.df[term] += 1

        self.n_docs = len(chunks)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - df_val + 0.5) / (df_val + 0.5))
            for term, df_val in self.df.items()
        }

    def score_subset(self, query_tokens: list[str], allowed_indices: list[int]) -> dict[int, float]:
        if not allowed_indices or not query_tokens:
            return {idx: 0.0 for idx in allowed_indices}
        scores: dict[int, float] = {}
        for idx in allowed_indices:
            freq = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-6)))
            s = 0.0
            for q in query_tokens:
                tf = freq.get(q, 0)
                if tf > 0:
                    s += self.idf.get(q, 0.0) * ((tf * (self.k1 + 1.0)) / (tf + denom_norm))
            scores[idx] = s
        return scores


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0
    return dot / (norm_a * norm_b)


def _render_static_png(graph: CodeGraph, blast_set: set[str], out_file: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import networkx as nx

    node_colors = {NodeKind.MODULE: "#4A90D9", NodeKind.CLASS: "#E8A838", NodeKind.FUNCTION: "#5BB85D",
                   NodeKind.VARIABLE: "#2DD4BF", NodeKind.DOC_CHUNK: "#A78BFA"}
    node_sizes = {NodeKind.MODULE: 3200, NodeKind.CLASS: 2200, NodeKind.FUNCTION: 1400,
                  NodeKind.VARIABLE: 1100, NodeKind.DOC_CHUNK: 900}
    edge_styles = {
        EdgeKind.DEFINES: dict(edge_color="#888888", style="dotted", width=1.2),
        EdgeKind.IMPORTS: dict(edge_color="#4A90D9", style="dashed", width=1.8),
        EdgeKind.CALLS: dict(edge_color="#E05252", style="solid", width=2.2),
        EdgeKind.INITIALIZES: dict(edge_color="#FB923C", style="solid", width=2),
        EdgeKind.REFERENCES: dict(edge_color="#2DD4BF", style="dashed", width=1.8),
        EdgeKind.USES_FIXTURE: dict(edge_color="#F472B6", style="dashed", width=1.8),
        EdgeKind.INHERITS: dict(edge_color="#9B59B6", style="solid", width=2.2),
    }

    G = nx.MultiDiGraph()
    for node in graph.nodes.values():
        G.add_node(node.id, kind=node.kind)
    for edge in graph.edges:
        if edge.kind in edge_styles:
            G.add_edge(edge.src, edge.dst, key=edge.kind, kind=edge.kind)

    fig, ax = plt.subplots(figsize=(18, 11))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    ax.set_title("CodeArchGuard — Architecture Knowledge Graph", color="white", fontsize=15, fontweight="bold", pad=16)

    num_nodes = len(G.nodes())
    pos = nx.spring_layout(G, k=3.2 / max(1, (num_nodes / 25) ** 0.3), seed=42, iterations=40 if num_nodes > 100 else 80)

    for kind in NodeKind:
        if blast_set:
            in_l = [n for n, d in G.nodes(data=True) if d.get("kind") == kind and n in blast_set]
            out_l = [n for n, d in G.nodes(data=True) if d.get("kind") == kind and n not in blast_set]
            if in_l:
                nx.draw_networkx_nodes(G, pos, nodelist=in_l, node_color=node_colors[kind], node_size=node_sizes[kind], alpha=1.0, ax=ax)
            if out_l:
                nx.draw_networkx_nodes(G, pos, nodelist=out_l, node_color=node_colors[kind], node_size=node_sizes[kind], alpha=0.18, ax=ax)
        else:
            nl = [n for n, d in G.nodes(data=True) if d.get("kind") == kind]
            if nl:
                nx.draw_networkx_nodes(G, pos, nodelist=nl, node_color=node_colors[kind], node_size=node_sizes[kind], alpha=0.95, ax=ax)

    if num_nodes <= 150:
        lbls = {n: ".".join(n.split(".")[-2:]) for n in (blast_set if blast_set else G.nodes()) if n in G.nodes()}
        if lbls:
            nx.draw_networkx_labels(G, pos, labels=lbls, font_size=8, font_color="white", font_weight="bold", ax=ax)

    for kind, style in edge_styles.items():
        edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == kind]
        if not edges:
            continue
        if blast_set:
            in_b = [(u, v) for u, v in edges if u in blast_set or v in blast_set]
            out_b = [(u, v) for u, v in edges if u not in blast_set and v not in blast_set]
            if in_b:
                nx.draw_networkx_edges(G, pos, edgelist=in_b, edge_color=style["edge_color"], style=style["style"], width=style["width"], arrows=True, arrowsize=15, alpha=0.9, ax=ax)
            if out_b:
                nx.draw_networkx_edges(G, pos, edgelist=out_b, edge_color=style["edge_color"], style=style["style"], width=style["width"], arrows=True, arrowsize=15, alpha=0.08, ax=ax)
        else:
            nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=style["edge_color"], style=style["style"], width=style["width"], arrows=True, arrowsize=15, alpha=0.85, ax=ax)

    handles = [mpatches.Patch(color=node_colors[k], label=k.value) for k in NodeKind] + [
        mpatches.Patch(color=style["edge_color"], label=kind.value) for kind, style in edge_styles.items()
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=9, facecolor="#1E293B", edgecolor="#475569", labelcolor="white")
    plt.tight_layout()
    plt.savefig(out_file, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


@dataclass
class RepoCacheEntry:
    repo_label: str
    repo_path: Path
    rel_or_display_path: str
    graph: CodeGraph
    chunks: list[Chunk]
    vector_model: str | None
    bm25: FastBM25Index
    chunk_id_to_idx: dict[str, int]
    has_dense_vectors: bool
    vector_source: str
    load_time_ms: float
    parent_container: dict[str, str] = field(default_factory=dict)
    callers_map: dict[str, list[str]] = field(default_factory=dict)
    callees_map: dict[str, list[str]] = field(default_factory=dict)
    subclasses_map: dict[str, list[str]] = field(default_factory=dict)
    bases_map: dict[str, list[str]] = field(default_factory=dict)
    defines_map: dict[str, list[str]] = field(default_factory=dict)


class DemoEngine:
    def __init__(self, snapshot_options=SnapshotOptions()):
        self.snapshot_options = snapshot_options
        self.readiness = ui_support.Readiness()
        self._lock = threading.RLock()
        self._vector_lock = threading.Lock()
        self.repos: dict[str, RepoCacheEntry] = {}
        self.current_repo_key: str | None = None
        self._bge_embedder: Any = None
        self._bge_status: str = "standby"
        self._query_vec_cache: dict[tuple[str, str], list[float]] = {}

    def try_get_bge_embedder(self):
        if self._bge_embedder is not None:
            return self._bge_embedder
        if self._bge_status == "unavailable":
            return None
        try:
            from codearchguard.rag.answer import load_ask_embedder
            self._bge_status = "loading"
            self._bge_embedder = load_ask_embedder()
            self._bge_status = "ready"
            return self._bge_embedder
        except Exception:
            self._bge_status = "unavailable"
            return None

    def load_repository(self, repo_path_str: str, force_reload: bool = False) -> RepoCacheEntry:
        with self._lock:
            t0 = time.perf_counter()
            raw_str = repo_path_str.strip() or "tests/fixtures/sample_repo"
            candidate = Path(raw_str)
            if not candidate.is_absolute():
                candidate = (PROJECT_ROOT / candidate).resolve()
            else:
                candidate = candidate.resolve()

            if not candidate.exists() or not candidate.is_dir():
                raise FileNotFoundError(f"Repository directory not found: {raw_str}")

            cache_key = str(candidate)
            cached = self.repos.get(cache_key)
            existing = (cached.graph, cached.chunks) if cached and not force_reload else None
            graph, chunks = prepare_repository(candidate, self.snapshot_options, existing=existing)
            if cached and graph is cached.graph:
                self.current_repo_key = cache_key
                self.readiness.warm_index(cached.chunks)
                return cached

            bm25 = FastBM25Index(chunks)
            chunk_id_to_idx = {c.id: idx for idx, c in enumerate(chunks)}

            parent_container: dict[str, str] = {}
            callers_map: dict[str, list[str]] = defaultdict(list)
            callees_map: dict[str, list[str]] = defaultdict(list)
            subclasses_map: dict[str, list[str]] = defaultdict(list)
            bases_map: dict[str, list[str]] = defaultdict(list)
            defines_map: dict[str, list[str]] = defaultdict(list)

            for edge in sorted(graph.edges, key=lambda e: (e.src, e.dst)):
                if edge.kind in INVOCATION_EDGES:
                    callers_map[edge.dst].append(edge.src)
                    callees_map[edge.src].append(edge.dst)
                elif edge.kind == EdgeKind.INHERITS:
                    subclasses_map[edge.dst].append(edge.src)
                    bases_map[edge.src].append(edge.dst)
                elif edge.kind == EdgeKind.DEFINES:
                    defines_map[edge.src].append(edge.dst)
                    parent_container[edge.dst] = edge.src

            try:
                rel_display = str(candidate.relative_to(PROJECT_ROOT)).replace("\\", "/") or "."
            except ValueError:
                rel_display = str(candidate)

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            entry = RepoCacheEntry(
                repo_label=candidate.name if rel_display != "." else "CodeArchGuard (DocHop)",
                repo_path=candidate,
                rel_or_display_path=rel_display,
                graph=graph,
                chunks=chunks,
                vector_model=None,
                bm25=bm25,
                chunk_id_to_idx=chunk_id_to_idx,
                has_dense_vectors=False,
                vector_source="BM25 (vectors on demand)",
                load_time_ms=elapsed_ms,
                parent_container=parent_container,
                callers_map={key: sorted(set(value)) for key, value in callers_map.items()},
                callees_map={key: sorted(set(value)) for key, value in callees_map.items()},
                subclasses_map=dict(subclasses_map),
                bases_map=dict(bases_map),
                defines_map=dict(defines_map),
            )

            self.repos[cache_key] = entry
            self.current_repo_key = cache_key
            self.readiness.warm_index(chunks)
            return entry

    def get_active_entry(self, *, refresh: bool = True) -> RepoCacheEntry:
        with self._lock:
            if self.current_repo_key and self.current_repo_key in self.repos:
                if refresh:
                    return self.load_repository(self.current_repo_key)
                return self.repos[self.current_repo_key]
            return self.load_repository("tests/fixtures/sample_repo")

    def serialize_repo_overview(self, entry: RepoCacheEntry) -> dict[str, Any]:
        g = entry.graph
        nc = Counter(n.kind.value for n in g.nodes.values())
        ec = Counter(e.kind.value for e in g.edges)
        cc = Counter(c.source_type for c in entry.chunks)

        defaults = ("shop.models.Item", "codearchguard.models.CodeGraph", "flask.app.Flask.wsgi_app", "flask.app.Flask")
        default_symbol = next((key for key in defaults if key in g.nodes), min(g.nodes, default=""))

        return {
            "snapshot": g.content_fingerprint,
            "skipped_files": g.skipped_files,
            "repo_label": entry.repo_label,
            "repo_path": entry.rel_or_display_path,
            "abs_path": str(entry.repo_path),
            "load_time_ms": entry.load_time_ms,
            "vector_source": entry.vector_source,
            "has_dense_vectors": entry.has_dense_vectors,
            "counts": {
                "total_nodes": len(g.nodes),
                "modules": nc.get("Module", 0),
                "classes": nc.get("Class", 0),
                "functions": nc.get("Function", 0),
                "total_edges": len(g.edges),
                "calls": ec.get("CALLS", 0),
                "inherits": ec.get("INHERITS", 0),
                "imports": ec.get("IMPORTS", 0),
                "defines": ec.get("DEFINES", 0),
                "total_documents": len({c.parent_document_id for c in entry.chunks}),
                "total_chunks": len(entry.chunks),
                "code_chunks": cc.get("code", 0),
                "docstring_chunks": cc.get("docstring", 0),
                "markdown_chunks": cc.get("markdown", 0),
            },
            "default_symbol": default_symbol,
            "commit": g.commit_hash,
            "dirty": g.is_dirty,
        }

    def get_symbol_details(self, symbol_id: str, snapshot=None) -> dict[str, Any]:
        entry = self.get_active_entry()
        if snapshot and snapshot != entry.graph.content_fingerprint:
            raise ValueError("Repository changed, re-run Analyze.")
        if symbol_id not in entry.graph.nodes:
            raise KeyError(f"Symbol '{symbol_id}' not found in active repository.")

        node = entry.graph.nodes[symbol_id]
        source_path = (entry.repo_path / Path(node.file.replace("\\", "/"))).resolve()
        code_snippet = ""
        if source_path.is_file() and node.start_line > 0:
            try:
                lines = physical_lines(read_source(source_path))
                start_idx = max(0, node.start_line - 1)
                end_idx = min(len(lines), node.end_line if node.end_line >= node.start_line else start_idx + 40)
                if node.kind == NodeKind.MODULE and (end_idx - start_idx) > 80:
                    end_idx = start_idx + 80
                code_snippet = "\n".join(
                    f"{line_no:4d} | {lines[line_no - 1]}"
                    for line_no in range(start_idx + 1, end_idx + 1)
                )
            except Exception:
                code_snippet = "# Unable to read source file from disk."

        check_snapshot(entry.repo_path, entry.graph)
        return {
            "id": node.id,
            "name": node.name,
            "kind": node.kind.value,
            "file": node.file.replace("\\", "/"),
            "start_line": node.start_line,
            "end_line": node.end_line,
            "docstring": node.docstring or "",
            "parent": entry.parent_container.get(symbol_id, ""),
            "callers": entry.callers_map.get(symbol_id, []),
            "callees": entry.callees_map.get(symbol_id, []),
            "subclasses": entry.subclasses_map.get(symbol_id, []),
            "bases": entry.bases_map.get(symbol_id, []),
            "defines": entry.defines_map.get(symbol_id, []),
            "code_snippet": code_snippet,
        }

    def _explain_blast_relationship(
        self,
        entry: RepoCacheEntry,
        target_symbol: str,
        sym: str,
        direct_callers: set[str],
        direct_subclasses: set[str],
        direct_defines: set[str],
    ) -> tuple[str, str]:
        if sym == target_symbol:
            return "Target Symbol", "Primary refactoring target selected by developer"
        if sym in direct_callers:
            return "Direct Caller", f"Invokes {target_symbol} at a recorded call or initialization site"
        if sym in direct_subclasses:
            return "Direct Subclass", f"Inherits from {target_symbol} (INHERITS edge reversed)"
        if sym in direct_defines:
            return "Defined Member", f"Defined inside {target_symbol} (DEFINES edge forward)"

        curr = entry.parent_container.get(target_symbol)
        while curr:
            if curr == sym:
                return "Enclosing Container", f"Parent module/class enclosing {target_symbol}"
            curr = entry.parent_container.get(curr)

        parent = entry.parent_container.get(sym, "")
        if parent in direct_subclasses:
            return "Subclass Method", f"Method defined on subclass {parent} of {target_symbol}"
        if parent == target_symbol:
            return "Defined Member", f"Member defined inside {target_symbol}"

        for callee in entry.callees_map.get(sym, []):
            if callee in direct_defines:
                return "Constructor / Method Caller", f"Calls member {callee} of {target_symbol}"

        return "Impact Scope", f"Dependency or enclosing context for {target_symbol}"

    def compute_blast_details(
        self,
        symbol_id: str,
        max_hops: int = 0,
        include_containers: bool = True,
        snapshot=None, hop_limit=None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        entry = self.get_active_entry()
        if symbol_id not in entry.graph.nodes:
            raise KeyError(f"Symbol '{symbol_id}' not found in CodeGraph.")

        if snapshot and snapshot != entry.graph.content_fingerprint:
            raise ValueError("Repository changed, re-run Analyze.")
        actual_hops = hop_limit if hop_limit is not None else (None if max_hops <= 0 else max_hops)
        blast_set = compute_graph_blast_radius(
            graph=entry.graph,
            start_symbol=symbol_id,
            max_hops=actual_hops,
            include_containers=include_containers,
        )

        direct_callers = set(entry.callers_map.get(symbol_id, []))
        direct_subclasses = set(entry.subclasses_map.get(symbol_id, []))
        direct_defines = set(entry.defines_map.get(symbol_id, []))

        impacted_rows = []
        for s in sorted(blast_set):
            node = entry.graph.nodes[s]
            cat, reason = self._explain_blast_relationship(
                entry, symbol_id, s, direct_callers, direct_subclasses, direct_defines
            )
            impacted_rows.append({
                "id": s,
                "kind": node.kind.value,
                "file": node.file.replace("\\", "/"),
                "lines": f"{node.start_line}-{node.end_line}",
                "category": cat,
                "reason": reason,
            })

        isolated_symbols = sorted(set(entry.graph.nodes.keys()) - blast_set)
        isolated_preview = [
            {
                "id": s,
                "kind": entry.graph.nodes[s].kind.value,
                "file": entry.graph.nodes[s].file.replace("\\", "/"),
            }
            for s in isolated_symbols[:40]
        ]

        _, scoped_chunks = filter_chunks_by_blast_radius(
            chunks=entry.chunks,
            graph=entry.graph,
            start_symbol=symbol_id,
            scope=blast_set,
        )

        total_nodes = max(1, len(entry.graph.nodes))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        groups = {"Callers": direct_callers, "Subclasses": direct_subclasses, "Members": direct_defines,
                  "Tests": {n for n in blast_set if entry.graph.nodes[n].test_selector},
                  "Docs": {e.dst for e in entry.graph.edges_of(EdgeKind.DOCUMENTED_BY)
                           if e.src in blast_set and entry.graph.nodes[e.dst].source_type != "code"}}
        return {
            "groups": {name: [dict(id=n, file=entry.graph.nodes[n].file, line=entry.graph.nodes[n].start_line)
                              for n in sorted(ids) if n in entry.graph.nodes] for name, ids in groups.items()},
            "pytest_instruction": format_pytest_instruction(targeted_tests(entry.graph, blast_set)),
            "target_symbol": symbol_id,
            "blast_symbols": sorted(blast_set),
            "impacted_count": len(blast_set),
            "total_nodes": len(entry.graph.nodes),
            "isolated_count": len(isolated_symbols),
            "impact_pct": round((len(blast_set) / total_nodes) * 100.0, 1),
            "scoped_chunk_count": len(scoped_chunks),
            "total_chunk_count": len(entry.chunks),
            "impacted_rows": impacted_rows,
            "isolated_preview": isolated_preview,
            "elapsed_ms": elapsed_ms,
        }

    def _prepare_preview_vectors(self, entry: RepoCacheEntry):
        with self._vector_lock:
            embedder = self.try_get_bge_embedder()
            if embedder is None or not entry.chunks:
                entry.vector_source = "BM25"
                return None
            if entry.vector_model is None:
                try:
                    from codearchguard.rag.llama_vector_index import hydrate_chunks

                    hydrate_chunks(entry.chunks, embedder)
                    entry.vector_model = embedding_model_key(embedder)
                    entry.has_dense_vectors = True
                    entry.vector_source = embedder.model_name
                except (OSError, RuntimeError, ValueError):
                    entry.vector_source = "BM25"
            return embedder if entry.has_dense_vectors else None

    def _get_query_vector(self, entry: RepoCacheEntry, query: str, query_tokens: list[str]) -> list[float] | None:
        embedder = self._prepare_preview_vectors(entry)
        cleaned = query.strip()
        key = (entry.vector_model, cleaned)
        if key in self._query_vec_cache:
            return self._query_vec_cache[key]

        if embedder is not None:
            try:
                vec = embedder.embed_query(cleaned)
                if entry.vector_model:
                    self._query_vec_cache[key] = vec
                return vec
            except Exception:
                pass

        if not entry.has_dense_vectors or not entry.chunks:
            return None

        dim = len(entry.chunks[0].embedding or [])
        if dim == 0:
            return None

        centroid = [0.0] * dim
        total_weight = 0.0
        for idx, chunk in enumerate(entry.chunks):
            if not chunk.embedding:
                continue
            freq = entry.bm25.doc_freqs[idx]
            w = sum(entry.bm25.idf.get(t, 0.5) * (1.0 + freq[t]) for t in query_tokens if t in freq)
            if w > 0:
                total_weight += w
                for d_i, val in enumerate(chunk.embedding):
                    centroid[d_i] += w * val

        if total_weight <= 0:
            return None
        norm = math.sqrt(sum(v * v for v in centroid))
        return [v / norm for v in centroid] if norm > 1e-9 else centroid

    def _run_hybrid_rrf_over_indices(
        self,
        entry: RepoCacheEntry,
        query_tokens: list[str],
        query_vec: list[float] | None,
        allowed_indices: list[int],
        top_k: int,
    ) -> list[dict[str, Any]]:
        if not allowed_indices:
            return []

        bm25_scores = entry.bm25.score_subset(query_tokens, allowed_indices)
        bm25_sorted = sorted(allowed_indices, key=lambda i: (bm25_scores.get(i, 0.0), -i), reverse=True)
        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_sorted, start=1)}

        vec_scores: dict[int, float] = {}
        if query_vec is not None and entry.has_dense_vectors:
            for idx in allowed_indices:
                emb = entry.chunks[idx].embedding
                vec_scores[idx] = _cosine_similarity(query_vec, emb) if emb else 0.0
        else:
            for idx in allowed_indices:
                vec_scores[idx] = bm25_scores.get(idx, 0.0)

        vec_sorted = sorted(allowed_indices, key=lambda i: (vec_scores.get(i, 0.0), -i), reverse=True)
        vec_rank_map = {idx: rank for rank, idx in enumerate(vec_sorted, start=1)}

        rrf_k = 60.0
        fused_items = []
        for idx in allowed_indices:
            r_vec = vec_rank_map[idx]
            r_bm25 = bm25_rank_map[idx]
            rrf_score = (1.0 / (rrf_k + r_vec)) + (1.0 / (rrf_k + r_bm25))
            tie = (vec_scores.get(idx, 0.0) * 1e-4) + (bm25_scores.get(idx, 0.0) * 1e-5)
            fused_items.append((rrf_score + tie, rrf_score, idx, r_vec, r_bm25))

        fused_items.sort(key=lambda item: item[0], reverse=True)

        results = []
        for rank, (_, rrf_score, idx, r_vec, r_bm25) in enumerate(fused_items[:top_k], start=1):
            chunk = entry.chunks[idx]
            results.append({
                "rank": rank,
                "chunk_id": chunk.id,
                "owner_symbol_id": chunk.owner_symbol_id,
                "source_type": chunk.source_type,
                "source_file": chunk.source_file.replace("\\", "/"),
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "text": chunk.text,
                "rrf_score": round(rrf_score, 5),
                "vector_rank": r_vec,
                "bm25_rank": r_bm25,
            })
        return results

    def compare_rag(self, query: str, target_symbol: str, top_k: int = 4, max_hops: int = 0) -> dict[str, Any]:
        t0 = time.perf_counter()
        entry = self.get_active_entry()
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if target_symbol not in entry.graph.nodes:
            raise KeyError(f"Target symbol '{target_symbol}' not found in CodeGraph.")

        actual_hops = None if max_hops <= 0 else max_hops
        blast_symbols, scoped_chunks = filter_chunks_by_blast_radius(
            chunks=entry.chunks,
            graph=entry.graph,
            start_symbol=target_symbol,
            max_hops=actual_hops,
        )

        query_tokens = _tokenize(query)
        query_vec = self._get_query_vector(entry, query, query_tokens)

        all_indices = list(range(len(entry.chunks)))
        scoped_indices = [entry.chunk_id_to_idx[c.id] for c in scoped_chunks if c.id in entry.chunk_id_to_idx]

        global_results = self._run_hybrid_rrf_over_indices(entry, query_tokens, query_vec, all_indices, top_k)
        scoped_results = self._run_hybrid_rrf_over_indices(entry, query_tokens, query_vec, scoped_indices, top_k)

        direct_callers = set(entry.callers_map.get(target_symbol, []))
        direct_subclasses = set(entry.subclasses_map.get(target_symbol, []))
        direct_defines = set(entry.defines_map.get(target_symbol, []))

        scoped_chunk_ids = {c.id for c in scoped_chunks}
        false_positive_count = 0

        for item in global_results:
            in_scope = item["chunk_id"] in scoped_chunk_ids
            item["in_blast_radius"] = in_scope
            if in_scope:
                cat, reason = self._explain_blast_relationship(
                    entry, target_symbol, item["owner_symbol_id"],
                    direct_callers, direct_subclasses, direct_defines
                )
                item["scope_badge"] = f"In Scope ({cat})"
                item["scope_reason"] = reason
            else:
                false_positive_count += 1
                item["scope_badge"] = "OUT-OF-SCOPE FALSE POSITIVE"
                item["scope_reason"] = (
                    f"Symbol '{item['owner_symbol_id']}' has zero call, inheritance, or containment links "
                    f"to '{target_symbol}'. Retrieved by naive RAG due to keyword/semantic overlap alone!"
                )

        for item in scoped_results:
            item["in_blast_radius"] = True
            cat, reason = self._explain_blast_relationship(
                entry, target_symbol, item["owner_symbol_id"],
                direct_callers, direct_subclasses, direct_defines
            )
            item["scope_badge"] = f"Verified: {cat}"
            item["scope_reason"] = reason

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total_chunks = len(entry.chunks)
        filtered_out = total_chunks - len(scoped_chunks)

        return {
            "query": query,
            "target_symbol": target_symbol,
            "top_k": top_k,
            "total_chunk_count": total_chunks,
            "scoped_chunk_count": len(scoped_chunks),
            "filtered_out_chunk_count": filtered_out,
            "reduction_pct": round((filtered_out / max(1, total_chunks)) * 100.0, 1),
            "blast_symbol_count": len(blast_symbols),
            "false_positive_count_in_global": false_positive_count,
            "vector_source": entry.vector_source,
            "elapsed_ms": elapsed_ms,
            "global_results": global_results,
            "scoped_results": scoped_results,
        }


ENGINE = DemoEngine()


STATIC = Path(__file__).with_name("static")

class CodeArchGuardHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_bytes(self, raw: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        self._send_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status=status)

    def parse_request(self):
        if not super().parse_request():
            return False
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if len(hosts) == 1 and ui_support.loopback(hosts[0]) and (
                not origins or origins == ["http://" + hosts[0]]):
            return True
        self.send_error(403, "Loopback requests only")
        return False

    def do_POST(self) -> None:
        if self.path not in {"/api/ask", "/api/compare"}:
            return self._send_json({"error": "Unknown endpoint"}, 404)
        if self.headers.get_content_type() != "application/json":
            return self._send_json({"error": "Expected JSON"}, 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ValueError("Invalid question size.")
            body = json.loads(self.rfile.read(length))
            started = time.perf_counter()
            warmup = ENGINE.readiness.state(ask=True) if self.path == "/api/ask" else None
            # Ask validates the selected snapshot inside its timed preparation.
            entry = ENGINE.get_active_entry(refresh=self.path != "/api/ask")
            if body.get("repo") != entry.rel_or_display_path:
                raise ValueError("Repository selection changed. Reload the repository.")
            if self.path == "/api/compare":
                from codearchguard.rag.comparison import compare_repository

                if body.get("snapshot", entry.graph.content_fingerprint) != entry.graph.content_fingerprint:
                    raise ValueError("Repository changed, re-run Analyze.")
                top_k = body.get("top_k")
                if type(top_k) is not int or not 1 <= top_k <= 10:
                    raise ValueError("Choose a top-k between 1 and 10.")
                return self._send_json(compare_repository(entry.repo_path, body["symbol"], body["question"], top_k,
                                                          snapshot_options=entry.graph.snapshot_options))
            result = ui_support.ask(entry, body, warmup, started)
            self._send_json(result, 400 if "error" in result else 200)
        except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception:
            self._send_json({"error": "Repository query failed."}, 500)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

        try:
            assets = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
                      "/ui.css": ("ui.css", "text/css"), "/ui.js": ("ui.js", "text/javascript")}
            if route in assets:
                name, mime = assets[route]
                self._send_bytes((STATIC / name).read_bytes(), mime + "; charset=utf-8")
                return
            if route == "/api/status":
                entry = ENGINE.repos.get(ENGINE.current_repo_key)
                self._send_json({"status": "ok", "active_repo": entry.rel_or_display_path if entry else None,
                                 "readiness": ENGINE.readiness.state()[0], "use_jedi": ENGINE.snapshot_options.use_jedi,
                                 "neo4j_configured": bool(os.getenv("CAG_NEO4J_URI")), **ui_support.provider_info()})
                return
            if route in {"/api/symbols", "/api/graph"}:
                entry = ENGINE.get_active_entry(refresh=False)
                if qs.get("snapshot", [entry.graph.content_fingerprint])[0] != entry.graph.content_fingerprint:
                    raise ValueError("Repository changed, re-run Analyze.")
                if route == "/api/graph":
                    data = ui_support.neighborhood(entry.graph, qs.get("symbol", [""])[0],
                        int(qs.get("hops", [1])[0]), int(qs.get("max_nodes", [150])[0]))
                else:
                    q = qs.get("q", [""])[0].casefold()
                    offset = max(0, int(qs.get("offset", [0])[0]))
                    limit = min(150, max(1, int(qs.get("limit", [30])[0])))
                    names = sorted(n for n, node in entry.graph.nodes.items()
                                   if node.kind != NodeKind.DOC_CHUNK and q in n.casefold())
                    data = {"symbols": names[offset:offset+limit], "total": len(names), "offset": offset}
                self._send_json(data)
                return

            if route == "/api/analyze":
                repo = qs.get("repo", ["tests/fixtures/sample_repo"])[0]
                force = qs.get("force", ["0"])[0] == "1"
                with ENGINE._lock:
                    prior = ENGINE.snapshot_options
                    ENGINE.snapshot_options = ui_support.snapshot_options(qs, prior)
                    try:
                        entry = ENGINE.load_repository(repo, force_reload=force)
                    except Exception:
                        ENGINE.snapshot_options = prior
                        raise
                self._send_json(ENGINE.serialize_repo_overview(entry))
                return


            if route == "/api/symbol":
                sym_id = qs.get("id", [""])[0]
                self._send_json(ENGINE.get_symbol_details(sym_id, qs.get("snapshot", [None])[0]))
                return

            if route == "/api/blast":
                sym_id = qs.get("symbol", [""])[0]
                max_hops = int(qs.get("max_hops", ["0"])[0] or 0)
                self._send_json(ENGINE.compute_blast_details(sym_id, max_hops=max_hops,
                    include_containers=qs.get("include_containers", ["true"])[0] == "true",
                    snapshot=qs.get("snapshot", [None])[0],
                    hop_limit=int(qs["hop_limit"][0]) if qs.get("hop_limit", [""])[0] else None))
                return

            if route == "/api/rag":
                query = qs.get("query", [""])[0]
                symbol = qs.get("symbol", [""])[0]
                top_k = int(qs.get("top_k", ["4"])[0] or 4)
                max_hops = int(qs.get("max_hops", ["0"])[0] or 0)
                self._send_json(ENGINE.compare_rag(query=query, target_symbol=symbol, top_k=top_k, max_hops=max_hops))
                return

            if route == "/api/export-png":
                entry = ENGINE.get_active_entry()
                blast_sym = qs.get("blast_symbol", [""])[0].strip()
                out_file = Path(tempfile.gettempdir()) / f"codearchguard_{os.getpid()}.png"
                blast_set = (
                    compute_graph_blast_radius(entry.graph, blast_sym, include_containers=True)
                    if blast_sym and blast_sym in entry.graph.nodes
                    else set()
                )
                _render_static_png(entry.graph, blast_set, out_file)
                self._send_bytes(
                    out_file.read_bytes(),
                    "image/png",
                    extra_headers={"Content-Disposition": f'inline; filename="codearchguard_{entry.repo_path.name}.png"'},
                )
                return

            self._send_json({"error": f"Unknown endpoint: {route}"}, status=404)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def find_available_port(start_port: int = 7860, max_attempts: int = 25) -> int:
    for p in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return start_port


def main(port: int = 7860, share: bool = False, open_browser: bool = True) -> None:
    actual_port = find_available_port(port)
    server = ThreadingHTTPServer(("127.0.0.1", actual_port), CodeArchGuardHTTPHandler)
    try:
        from dotenv import load_dotenv
        load_dotenv(Path.cwd() / ".env", override=False)
    except ImportError:
        pass
    ENGINE.readiness.start(ENGINE)
    url = f"http://127.0.0.1:{actual_port}"

    print("\n" + "=" * 68)
    print(f"  CodeArchGuard Interactive Web Demo is running at: {url}")
    if actual_port != port:
        print(f"  (Port {port} was busy; automatically switched to {actual_port})")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 68 + "\n")

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down CodeArchGuard Web Demo...")
        server.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Explore a repository and ask questions about its code.")
    parser.add_argument("--no-jedi", action="store_true", help="Use only AST name resolution")
    ENGINE.snapshot_options = SnapshotOptions(use_jedi=not parser.parse_args().no_jedi)
    main()
