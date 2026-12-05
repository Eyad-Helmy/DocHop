from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from codearchguard.analysis.extractor import extract_graph
from codearchguard.models import CodeGraph

from codearchguard.rag.document import Document, Chunk
from codearchguard.rag.doc_graph import attach_doc_chunks
from codearchguard.rag.ingestion import extract_documents
from codearchguard.rag.code_ingestion import extract_code_documents
from codearchguard.rag.chunking import chunk_documents
if TYPE_CHECKING:
    from codearchguard.rag.llama_embedder import LlamaBGEEmbedder


@dataclass
class RAGIngestionResult:
    graph: CodeGraph
    documents: list[Document]
    chunks: list[Chunk]


def run_ingestion(
    repo_root: str | Path,
    max_chars: int = 1000,
    embedder: LlamaBGEEmbedder | None = None,
    *,
    use_jedi: bool = True,
    include_docs: bool = True,
    source_roots: tuple[str, ...] | None = None,
    exclude_dirs: tuple[str, ...] = (),
) -> RAGIngestionResult:

    repo_root = Path(repo_root).resolve()

    # 1. Extract code graph
    parsed_files = {}
    graph = extract_graph(repo_root, source_roots=source_roots, use_jedi=use_jedi,
                          exclude_dirs=exclude_dirs, parsed_files=parsed_files)
    graph.snapshot_options = replace(graph.snapshot_options, max_chars=max_chars, include_docs=include_docs)

    # 2. Extract code documents
    code_documents = extract_code_documents(graph, repo_root, parsed_files=parsed_files)
    del parsed_files

    # 3. Extract documentation documents
    documentation_documents = extract_documents(graph, repo_root) if include_docs else []

    # 4. Combine all documents
    documents = code_documents + documentation_documents

    # 5. Convert documents into chunks
    chunks = chunk_documents(documents, max_chars=max_chars)
    # Code evidence also requires a provenance record for source verification.
    attach_doc_chunks(graph, chunks)

    # 6. Generate embeddings if an embedder is provided
    if embedder is not None and chunks:

        from codearchguard.rag.llama_vector_index import hydrate_chunks

        hydrate_chunks(chunks, embedder)

    return RAGIngestionResult(
        graph=graph,
        documents=documents,
        chunks=chunks
    )
