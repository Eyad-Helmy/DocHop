"""Compare two retrieval methods using one checkout, question and generation policy."""
from pathlib import Path
from time import perf_counter
import os

from dotenv import load_dotenv
from codearchguard.analysis.dependencies import compute_explanation_scope
from codearchguard.models import SnapshotOptions

from codearchguard.rag.answer import (
    ABSTENTION, EXCERPT_LIMIT, InvalidAnswerError, _saved_graph_query, configured_model, generate_answer,
)
from codearchguard.rag.evidence import check_snapshot, selection_metadata, verify_hits
from codearchguard.rag.graph_scoped_retriever import DEFAULT_TOP_K, retrieve_global, retrieve_graph_scoped
from codearchguard.rag.llama_embedder import LlamaBGEEmbedder
from codearchguard.rag.llama_vector_index import hydrate_chunks
from codearchguard.rag.prepared import prepare_repository
from codearchguard.rag.router import is_explanation, resolve_symbol


def compare_repository(repo: Path, symbol: str, question: str, top_k: int = DEFAULT_TOP_K,
                       *, embedder=None, retrieval_only=False, snapshot_options=SnapshotOptions()):
    if not question.strip() or not symbol.strip() or not repo.is_dir():
        raise ValueError("Select an existing repository, a target symbol and a question.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Top-k must be a positive integer.")
    load_dotenv(Path.cwd() / ".env", override=False)
    model = None if retrieval_only else configured_model()
    repo = repo.resolve()
    graph, chunks = prepare_repository(repo, snapshot_options)
    target = resolve_symbol(symbol, graph)
    if embedder is None:
        embedder = LlamaBGEEmbedder()
    report = dict(question=question, target=target, snapshot=graph.content_fingerprint,
                  revision=graph.commit_hash, top_k=top_k, excerpt_chars=EXCERPT_LIMIT,
                  embedding_model=embedder.model_name, generation_model=model, arms={}, skipped_files=graph.skipped_files)
    # Warm both arms from the same corpus before timing either query.
    started = perf_counter()
    hydrate_chunks(chunks, embedder)
    report["embedding_preparation_ms"] = round((perf_counter() - started) * 1000, 2)
    for name in ("global_dense", "graph_hybrid"):
        start = perf_counter()
        if name == "global_dense":
            result = retrieve_global(question, chunks, embedder, top_k)
            result.target_symbol = target
        else:
            uri = os.getenv("CAG_NEO4J_URI")
            explain = is_explanation(question)
            if uri:
                scope = _saved_graph_query(uri, graph, target, "explain" if explain else "impact")
            else:
                scope = compute_explanation_scope(graph, target) if explain else None
            result = retrieve_graph_scoped(question, target, graph, chunks, embedder, top_k,
                                           cache_embeddings=True, scope=scope)
        retrieval_ms = round((perf_counter() - start) * 1000, 2)
        ranked = len(result.results)
        result.results = verify_hits(repo, graph, chunks, result)
        check_snapshot(repo, graph)
        sources = [
            dict(id=f"E{i}", chunk_id=hit.node.node_id, owner=hit.node.metadata["owner_symbol_id"],
                 file=hit.node.metadata["source_file"], start=hit.node.metadata["start_line"],
                 end=hit.node.metadata["end_line"], excerpt=hit.node.text[:EXCERPT_LIMIT],
                 **selection_metadata(result, hit))
            for i, hit in enumerate(result.results, 1)
        ]
        arm = dict(sources=sources, retrieval_ms=retrieval_ms, rejected_hits=ranked - len(sources),
                   status="retrieval_only", generation_ms=None, answer=None, claims=[])
        report["arms"][name] = arm
        if model is not None:
            if not sources:
                arm.update(status="abstained", answer=ABSTENTION)
                continue
            metrics = {}
            start = perf_counter()
            try:
                arm["answer"] = generate_answer(result, model, claims_out=arm["claims"], metrics=metrics, graph=graph)
                arm["status"] = metrics["status"]
            except InvalidAnswerError as exc:
                arm.update(status="invalid_answer", error=str(exc).partition("\n")[0])
            except RuntimeError as exc:
                arm.update(status="provider_error", error=str(exc).partition("\n")[0])
            arm["generation_ms"] = round((perf_counter() - start) * 1000, 2)
            arm["rejected_claims"] = metrics.get("rejected_claims", [])
            arm["claim_warnings"] = metrics.get("claim_warnings", [])
            arm["raw_model_output"] = metrics.get("raw_answer")
    check_snapshot(repo, graph)
    return report
