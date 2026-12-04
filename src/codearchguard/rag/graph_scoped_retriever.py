from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

from codearchguard.analysis.dependencies import compute_graph_blast_radius
from codearchguard.models import CodeGraph
from codearchguard.rag.document import Chunk
if TYPE_CHECKING:
    from llama_index.core import VectorStoreIndex
    from llama_index.core.schema import NodeWithScore
    from codearchguard.rag.llama_embedder import LlamaBGEEmbedder

@dataclass
class GraphScopedRetrievalResult:
    """Result returned by Graph-Scoped Hybrid RAG (FR-07 + FR-09)."""

    target_symbol: str
    query: str
    blast_radius_symbols: set[str]
    scoped_chunk_count: int
    total_chunk_count: int
    results: list[NodeWithScore]


def _chunk_mentions_blast_symbol(text: str, blast_symbols: set[str]) -> bool:
    """Check if a Markdown chunk explicitly mentions any dotted symbol in the blast radius."""
    for sym in blast_symbols:
        if "." not in sym:
            continue
        if re.search(rf"(?<![\w.]){re.escape(sym)}(?![\w.])", text):
            return True
    return False


def filter_chunks_by_blast_radius(
    chunks: list[Chunk],
    graph: CodeGraph,
    start_symbol: str,
    max_hops: int | None = None,
    *,
    scope: set[str] | None = None,
) -> tuple[set[str], list[Chunk]]:
    """
    Keep only chunks whose owner_symbol_id is in `start_symbol`'s blast radius,
    or Markdown chunks whose text explicitly references a symbol in the blast radius.
    """
    blast_symbols = scope if scope is not None else compute_graph_blast_radius(
        graph=graph,
        start_symbol=start_symbol,
        max_hops=max_hops,
        include_containers=True,
    )

    scoped_chunks: list[Chunk] = []
    for chunk in chunks:
        if chunk.owner_symbol_id in blast_symbols:
            scoped_chunks.append(chunk)
        elif chunk.source_type == "markdown" and _chunk_mentions_blast_symbol(
            chunk.text, blast_symbols
        ):
            scoped_chunks.append(chunk)

    return blast_symbols, scoped_chunks


DEFAULT_TOP_K = 5


def _dense_retriever(chunks, embedder, top_k, cache_embeddings):
    from llama_index.core import VectorStoreIndex
    from codearchguard.rag.llama_vector_index import dense_nodes

    nodes = dense_nodes(chunks, embedder)
    if cache_embeddings:
        from codearchguard.rag.prepared import hydrate_scope_embeddings

        hydrate_scope_embeddings([n for n in nodes if n.embedding is None], embedder)

    index = VectorStoreIndex(
        nodes=nodes,
        embed_model=embedder.model,
        show_progress=False,
    )
    return index.as_retriever(
        similarity_top_k=top_k
    )


@dataclass
class GlobalRetrievalResult:
    query: str
    results: list[NodeWithScore]
    target_symbol: str | None = None


def retrieve_global(query: str, chunks: list[Chunk], embedder: LlamaBGEEmbedder,
                    similarity_top_k: int = DEFAULT_TOP_K) -> GlobalRetrievalResult:
    if not chunks:
        return GlobalRetrievalResult(query, [])
    retriever = _dense_retriever(chunks, embedder, min(similarity_top_k, len(chunks)), True)
    return GlobalRetrievalResult(query, retriever.retrieve(query))


def retrieve_graph_scoped(
    query: str,
    start_symbol: str,
    graph: CodeGraph,
    chunks: list[Chunk],
    embedder: LlamaBGEEmbedder,
    similarity_top_k: int = DEFAULT_TOP_K,
    max_hops: int | None = None,
    base_vector_index: VectorStoreIndex | None = None,
    *,
    cache_embeddings: bool = False,
    scope: set[str] | None = None,
) -> GraphScopedRetrievalResult:
    """
    Run Hybrid (BGE Vector + BM25 Reciprocal Rank Fusion) retrieval restricted
    over the supplied symbol scope, defaulting to upstream impact (FR-09).
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    blast_symbols, scoped_chunks = filter_chunks_by_blast_radius(
        chunks=chunks,
        graph=graph,
        start_symbol=start_symbol,
        max_hops=max_hops,
        scope=scope,
    )

    if not scoped_chunks:
        return GraphScopedRetrievalResult(
            target_symbol=start_symbol,
            query=query,
            blast_radius_symbols=blast_symbols,
            scoped_chunk_count=0,
            total_chunk_count=len(chunks),
            results=[],
        )

    effective_top_k = min(similarity_top_k, len(scoped_chunks))

    from codearchguard.rag.llama_bm25_retriever import build_bm25_retriever
    from codearchguard.rag.llama_hybrid_retriever import build_hybrid_retriever

    scoped_vector_retriever = _dense_retriever(scoped_chunks, embedder, effective_top_k,
                                               cache_embeddings or base_vector_index is not None)
    scoped_bm25_retriever = build_bm25_retriever(
        chunks=scoped_chunks,
        similarity_top_k=effective_top_k,
    )
    scoped_hybrid_retriever = build_hybrid_retriever(
        vector_retriever=scoped_vector_retriever,
        bm25_retriever=scoped_bm25_retriever,
        similarity_top_k=effective_top_k,
    )

    results = scoped_hybrid_retriever.retrieve(query)

    return GraphScopedRetrievalResult(
        target_symbol=start_symbol,
        query=query,
        blast_radius_symbols=blast_symbols,
        scoped_chunk_count=len(scoped_chunks),
        total_chunk_count=len(chunks),
        results=results,
    )
