from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from threading import Lock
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
    shared_state_chunk_id: str | None = None
    supplemental_chunk_ids: frozenset[str] = frozenset()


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
_STATE_TERMS = re.compile(r"\b(?:entr(?:y|ies)|keys?|state|fields?|settings?)\b", re.I)
_STATE_WRITES = re.compile(r"\b(?:writ(?:e|es|ten|ing)|set(?:s|ting)?|(?:stor|sav|updat)(?:e|es|ed|ing))\b", re.I)
_STATE_READS = re.compile(
    r"\b(?:read(?:s|ing)?|pop(?:s|ped|ping)?|(?:remov|delet|retriev|consum)(?:e|es|ed|ing)|"
    r"(?:load|fetch)(?:s|ed|ing)?)\b", re.I,
)


def _mapping_keys(text: str) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Find reads and writes of literal keys in retained Python source."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set(), set()

    reads, writes = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            receiver, key = node.value, node.slice
            keys = writes if isinstance(node.ctx, ast.Store) else reads
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in {"get", "pop", "setdefault"} and node.args):
            receiver, key = node.func.value, node.args[0]
            keys = writes if node.func.attr == "setdefault" else reads
        else:
            continue
        if (isinstance(receiver, (ast.Name, ast.Attribute)) and isinstance(key, ast.Constant)
                and isinstance(key.value, str)):
            keys.add((ast.dump(receiver), key.value))
    return reads, writes


def _shared_state_candidates(query: str, chunks: list[Chunk], target: str, scope: set[str]) -> list[Chunk]:
    """Find complementary key accesses in the target's source file on explicit read/write questions."""
    if not all(pattern.search(query) for pattern in (_STATE_TERMS, _STATE_WRITES, _STATE_READS)):
        return []

    target_code = next((chunk for chunk in chunks
                        if chunk.owner_symbol_id == target and chunk.source_type == "code"), None)
    if target_code is None:
        return []

    reads, writes = _mapping_keys(target_code.text)
    if not (writes or reads):
        return []
    candidates = []
    for chunk in chunks:
        if (chunk.source_type != "code" or chunk.source_file != target_code.source_file
                or chunk.owner_symbol_id in scope):
            continue
        other_reads, other_writes = _mapping_keys(chunk.text)
        if writes & other_reads or reads & other_writes:
            candidates.append(chunk)
    return candidates


def _dense_index(chunks, embedder, cache_embeddings):
    from llama_index.core import VectorStoreIndex
    from codearchguard.rag.llama_vector_index import dense_nodes

    nodes = dense_nodes(chunks, embedder)
    if cache_embeddings:
        from codearchguard.rag.prepared import hydrate_scope_embeddings

        hydrate_scope_embeddings([n for n in nodes if n.embedding is None], embedder)

    return VectorStoreIndex(
        nodes=nodes,
        embed_model=embedder.model,
        show_progress=False,
    )


def _dense_retriever(chunks, embedder, top_k, cache_embeddings):
    return _dense_index(chunks, embedder, cache_embeddings).as_retriever(similarity_top_k=top_k)


_global_index_lock = Lock()
_global_index_entry = None


def _global_index_for_snapshot(chunks, embedder):
    from codearchguard.rag.prepared import embedding_model_key

    global _global_index_entry
    model_key = embedding_model_key(embedder)
    if model_key is None:
        return _dense_index(chunks, embedder, cache_embeddings=True)

    model = embedder.model
    with _global_index_lock:
        if _global_index_entry is not None:
            cached_chunks, cached_model, cached_model_key, index = _global_index_entry
            if cached_chunks is chunks and cached_model is model and cached_model_key == model_key:
                return index
        index = _dense_index(chunks, embedder, cache_embeddings=True)
        _global_index_entry = (chunks, model, model_key, index)
        return index


@dataclass
class GlobalRetrievalResult:
    query: str
    results: list[NodeWithScore]
    target_symbol: str | None = None


def retrieve_global(query: str, chunks: list[Chunk], embedder: LlamaBGEEmbedder,
                    similarity_top_k: int = DEFAULT_TOP_K, *, reuse_index: bool = False) -> GlobalRetrievalResult:
    if not chunks:
        return GlobalRetrievalResult(query, [])
    top_k = min(similarity_top_k, len(chunks))
    if reuse_index:
        # The index is read-only here. The retriever and its query state are per request.
        index = _global_index_for_snapshot(chunks, embedder)
        retriever = index.as_retriever(similarity_top_k=top_k)
    else:
        retriever = _dense_retriever(chunks, embedder, top_k, True)
    return GlobalRetrievalResult(query, retriever.retrieve(query))


def _supplemental_hits(query: str | None, chunks: list[Chunk], excluded: set[str], limit: int):
    if not query or limit < 1:
        return []
    candidates = [chunk for chunk in chunks if chunk.id not in excluded]
    if not candidates:
        return []
    from codearchguard.rag.llama_bm25_retriever import build_bm25_retriever

    retriever = build_bm25_retriever(chunks=candidates, similarity_top_k=min(limit, len(candidates)))
    hits = [hit for hit in retriever.retrieve(query) if hit.score is not None and hit.score > 0]
    return _expand_markdown_headings(hits, candidates)[:limit]


_MARKDOWN_HEADING = re.compile(r"#{1,6}[ \t]+\S[^\r\n]*")


def _expand_markdown_headings(hits, candidates):
    """Use the adjacent paragraph when lexical search selects a section title."""
    headings = {chunk.id: chunk for chunk in candidates
                if chunk.source_type == "markdown" and _MARKDOWN_HEADING.fullmatch(chunk.text.strip())}
    if not any(hit.node.node_id in headings for hit in hits):
        return hits

    from llama_index.core.schema import NodeWithScore
    from codearchguard.rag.llama_vector_index import dense_nodes

    paragraphs = {(chunk.parent_document_id, chunk.chunk_index): chunk for chunk in candidates
                  if chunk.source_type == "markdown" and chunk.id not in headings}
    selected = {}
    for hit in hits:
        if heading := headings.get(hit.node.node_id):
            paragraph = paragraphs.get((heading.parent_document_id, heading.chunk_index + 1))
            if paragraph is not None:
                hit = NodeWithScore(node=dense_nodes([paragraph])[0], score=hit.score)
        selected.setdefault(hit.node.node_id, hit)
    return list(selected.values())


def _implementation_hits(chunks: list[Chunk], symbols: tuple[str, ...], ranked: list[NodeWithScore]):
    from llama_index.core.schema import NodeWithScore
    from codearchguard.rag.llama_vector_index import dense_nodes

    implementations = {}
    for chunk in chunks:
        if chunk.source_type == "code" and chunk.owner_symbol_id in symbols:
            implementations.setdefault(chunk.owner_symbol_id, chunk)
    best = [implementations[symbol] for symbol in symbols if symbol in implementations]
    existing = {hit.node.node_id: hit for hit in ranked}
    return [existing[node.node_id] if node.node_id in existing else NodeWithScore(node=node)
            for node in dense_nodes(best)]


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
    supplemental_query: str | None = None,
    implementation_symbols: tuple[str, ...] = (),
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

    # Use at most two existing slots and keep room for the main question.
    supplemental_budget = min(2, max(1, similarity_top_k // 3), similarity_top_k)
    if not scoped_chunks:
        supplemental = _supplemental_hits(supplemental_query, chunks, set(), supplemental_budget)
        return GraphScopedRetrievalResult(
            target_symbol=start_symbol,
            query=query,
            blast_radius_symbols=blast_symbols,
            scoped_chunk_count=0,
            total_chunk_count=len(chunks),
            results=supplemental,
            supplemental_chunk_ids=frozenset(hit.node.node_id for hit in supplemental),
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
    reserved = 0
    if implementation_symbols:
        implementations = _implementation_hits(scoped_chunks, implementation_symbols[:effective_top_k], results)
        implementation_ids = {hit.node.node_id for hit in implementations}
        results = implementations + [hit for hit in results if hit.node.node_id not in implementation_ids]
        results = results[:effective_top_k]
        reserved = len(implementations)

    shared_state_chunk_id = None
    if similarity_top_k > max(1, reserved):
        candidates = _shared_state_candidates(query, chunks, start_symbol, blast_symbols)
        if candidates:
            # Reserve one existing evidence slot for a complementary code access.
            extra = build_bm25_retriever(chunks=candidates, similarity_top_k=1).retrieve(query) if len(candidates) > 1 else []
            if not extra:
                from llama_index.core.schema import NodeWithScore
                from codearchguard.rag.llama_vector_index import dense_nodes

                # The literal access still matches if the question uses different terms.
                extra = [NodeWithScore(node=dense_nodes(candidates[:1])[0])]
            results = results[:similarity_top_k - 1] + extra
            shared_state_chunk_id = extra[0].node.node_id

    supplemental = []
    if supplemental_query:
        shared = [hit for hit in results if hit.node.node_id == shared_state_chunk_id]
        scoped_results = [hit for hit in results if hit.node.node_id != shared_state_chunk_id]
        excluded = {chunk.id for chunk in scoped_chunks}
        excluded.update(hit.node.node_id for hit in shared)
        available = similarity_top_k - len(shared) - max(reserved, bool(scoped_results))
        supplemental = _supplemental_hits(supplemental_query, chunks, excluded,
                                          min(supplemental_budget, available))
        scoped_limit = similarity_top_k - len(shared) - len(supplemental)
        results = scoped_results[:scoped_limit] + shared + supplemental

    return GraphScopedRetrievalResult(
        target_symbol=start_symbol,
        query=query,
        blast_radius_symbols=blast_symbols,
        scoped_chunk_count=len(scoped_chunks),
        total_chunk_count=len(chunks),
        results=results,
        shared_state_chunk_id=shared_state_chunk_id,
        supplemental_chunk_ids=frozenset(hit.node.node_id for hit in supplemental),
    )
