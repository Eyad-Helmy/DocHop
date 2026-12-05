from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

from codearchguard.analysis.dependencies import compute_graph_blast_radius
from codearchguard.analysis.extractor import _git_snapshot, extract_graph
from codearchguard.analysis.test_selection import DYNAMIC_COVERAGE_WARNING, format_pytest_instruction
from codearchguard.models import CodeGraph, EdgeKind, Node, SnapshotOptions


def _add_common_repo_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("repo", help="Path to the Python repository")
    parser.add_argument(
        "--source-root",
        action="append",
        help="Source directory relative to the repository; repeat for multiple roots",
    )
    parser.add_argument("--no-docs", action="store_true", help="Skip DocChunk and DOCUMENTED_BY extraction")
    parser.add_argument("--no-jedi", action="store_true", help="Use only AST name resolution")
    parser.add_argument("--neo4j-uri", help="Neo4j Bolt URI (e.g. bolt://localhost:7687)")
    parser.add_argument("--user", help="Neo4j user (defaults to NEO4J_USER)")
    parser.add_argument("--password", help="Neo4j password (defaults to NEO4J_PASSWORD)")


def _build_graph(repo: str, source_roots: list[str] | None, include_docs: bool, use_jedi: bool) -> CodeGraph:
    repo_root = Path(repo).resolve()
    if include_docs:
        from codearchguard.rag.pipeline import run_ingestion

        roots = tuple(source_roots) if source_roots else None
        return run_ingestion(repo_root, source_roots=roots, use_jedi=use_jedi).graph
    return extract_graph(repo_root, source_roots=source_roots, use_jedi=use_jedi)


def _build_snapshot_graph(args: argparse.Namespace) -> CodeGraph:
    if not args.neo4j_uri:
        return _build_graph(args.repo, args.source_root, include_docs=not args.no_docs,
                            use_jedi=not args.no_jedi)

    from codearchguard.rag.prepared import prepare_repository, repository_fingerprint

    root = Path(args.repo).resolve()
    options = SnapshotOptions(use_jedi=not args.no_jedi,
                              source_roots=tuple(args.source_root) if args.source_root else None)
    if not args.no_docs:
        graph, _ = prepare_repository(root, options)
        return graph

    fingerprint = repository_fingerprint(root, options)
    graph = extract_graph(root, source_roots=options.source_roots, use_jedi=options.use_jedi)
    if repository_fingerprint(root, options) != fingerprint or _git_snapshot(root)[0] != graph.commit_hash:
        raise ValueError("Repository changed during analysis. Retry the command.")
    graph.content_fingerprint = fingerprint
    return graph


def _format_node_tags(node: Node) -> str:
    tags = [role.value for role in sorted(node.roles, key=lambda r: r.value)]
    if node.has_dynamic_warning:
        tags.append("DynamicWarning")
    return f" [{', '.join(tags)}]" if tags else ""


def _run_analyze(args: argparse.Namespace) -> None:
    graph = _build_snapshot_graph(args)
    roles = Counter(role.value for node in graph.nodes.values() for role in node.roles)
    dynamic_count = sum(1 for node in graph.nodes.values() if node.has_dynamic_warning)

    print(f"Snapshot: commit={graph.commit_hash or 'none'} dirty={graph.is_dirty}")
    print("Nodes:", dict(Counter(n.kind.value for n in graph.nodes.values())))
    print("Roles:", dict(roles))
    print("Dynamic warnings:", dynamic_count)
    print("Edges:", dict(Counter(e.kind.value for e in graph.edges)))

    if args.neo4j_uri:
        from codearchguard.graph.neo4j_store import Neo4jStore
        from codearchguard.rag.evidence import check_snapshot

        store = Neo4jStore(args.neo4j_uri, args.user, args.password)
        try:
            store.init_schema()
            check_snapshot(Path(graph.repository_root), graph)
            store.save(graph)
        finally:
            store.close()
        print("Loaded into Neo4j.")


def _impact_from_memory(
    graph: CodeGraph,
    symbol: str,
    max_hops: int | None,
    include_containers: bool,
) -> tuple[list[Node], list[Node], list[Node]]:
    impacted_ids = compute_graph_blast_radius(
        graph, symbol, max_hops=max_hops, include_containers=include_containers
    )
    impacted = sorted((graph.nodes[nid] for nid in impacted_ids), key=lambda n: n.id)
    tests = [node for node in impacted if node.test_selector]
    doc_ids = {
        edge.dst
        for edge in graph.edges_of(EdgeKind.DOCUMENTED_BY)
        if edge.src in impacted_ids and edge.dst in graph.nodes
    }
    docs = sorted((graph.nodes[did] for did in doc_ids), key=lambda n: n.id)
    return impacted, tests, docs


def _run_impact(args: argparse.Namespace) -> None:
    include_containers = not args.no_containers
    graph = _build_snapshot_graph(args)

    if args.neo4j_uri:
        from codearchguard.graph.neo4j_store import Neo4jStore
        from codearchguard.rag.evidence import check_snapshot

        store = Neo4jStore(args.neo4j_uri, args.user, args.password)
        try:
            store.select_exact_snapshot(graph)
            impacted = store.blast_radius(
                graph,
                args.symbol,
                max_hops=args.max_hops,
                include_containers=include_containers,
                max_nodes=args.max_nodes,
            )
            tests = [node for node in impacted if node.test_selector]
            docs = store.related_doc_chunks(graph, args.symbol, max_hops=args.max_hops)
            coverage_warning = store.has_dynamic_warnings(graph)
        finally:
            store.close()
        check_snapshot(Path(graph.repository_root), graph)
        backend = "Neo4j"
    else:
        impacted, tests, docs = _impact_from_memory(
            graph, args.symbol, args.max_hops, include_containers
        )
        backend = "In-Memory"
        coverage_warning = any(node.has_dynamic_warning for node in graph.nodes.values())

    print(f"Impact for {args.symbol} ({backend}):")
    print(f"\nImpacted symbols ({len(impacted)}):")
    for node in impacted:
        print(f"  - [{node.kind.value}] {node.id}{_format_node_tags(node)}")

    print(f"\nImpacted tests ({len(tests)}):")
    for node in tests:
        print(f"  - {node.id} ({node.file}:{node.start_line})")

    print(format_pytest_instruction(sorted(node.test_selector for node in tests if node.test_selector)))
    if coverage_warning:
        print(DYNAMIC_COVERAGE_WARNING)
    print(f"\nRelated DocChunks ({len(docs)}):")
    for node in docs:
        print(f"  - {node.id} [{node.source_type}] ({node.file}:{node.start_line}-{node.end_line})")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    analyze_parser = sub.add_parser(
        "analyze",
        help="Analyze a repo, print graph/role/doc stats, and optionally load Neo4j",
    )
    _add_common_repo_args(analyze_parser)

    impact_parser = sub.add_parser(
        "impact",
        help="Show blast radius, impacted tests, and related DocChunks for a symbol",
    )
    _add_common_repo_args(impact_parser)
    impact_parser.add_argument("symbol", help="Fully qualified symbol ID (e.g. shop.models.Item)")
    impact_parser.add_argument("--max-hops", type=int, default=None, help="Optional hop limit (default: exhaustive)")
    impact_parser.add_argument("--max-nodes", type=int, default=None, help="Optional Neo4j node safety limit")
    impact_parser.add_argument("--no-containers", action="store_true", help="Exclude enclosing classes/modules")

    ask_parser = sub.add_parser("ask", help="Ask about a symbol or search the whole repository")
    ask_parser.add_argument("repo", type=Path)
    ask_parser.add_argument("symbol", nargs="?", help="Optional symbol ID or unique short name")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int, help="Number of ranked excerpts for LLM answers")

    ask_parser.add_argument("--neo4j-uri", help="Read the graph route or hybrid scope from this Neo4j store")
    ask_parser.add_argument("--show-route", action="store_true", help="Print the route and reason before execution")
    ask_parser.add_argument("--no-jedi", action="store_true", help="Use only AST name resolution")

    args = parser.parse_args(argv)
    if args.cmd in {"analyze", "impact"}:
        try:
            from dotenv import load_dotenv
        except ImportError:
            pass
        else:
            load_dotenv(Path.cwd() / ".env", override=False)
        args.neo4j_uri = args.neo4j_uri or os.getenv("CAG_NEO4J_URI")
        args.user = args.user if args.user is not None else os.getenv("NEO4J_USER", "neo4j")
        args.password = args.password if args.password is not None else os.getenv("NEO4J_PASSWORD", "password")
        try:
            (_run_analyze if args.cmd == "analyze" else _run_impact)(args)
        except (LookupError, ValueError) as error:
            parser.exit(1, f"cag {args.cmd}: {error}\n")
    elif args.cmd == "ask":
        from codearchguard.rag.answer import ask_repository

        try:
            def show_route(route):
                print(f"Route: {route.name}. {route.reason}", flush=True)

            details = {}
            print(ask_repository(args.repo, args.symbol, args.question, top_k=args.top_k, details=details,
                                 on_route=show_route if args.show_route else None, neo4j_uri=args.neo4j_uri,
                                 snapshot_options=SnapshotOptions(use_jedi=not args.no_jedi)))
            if {"provider_error", "verification_failed", "abstained"}.intersection(
                (details.get("status"), details.get("explanation_status"))
            ):
                excerpts = [source for source in details.get("sources", []) if source["id"].startswith("E")]
                if excerpts:
                    print("\nVerified excerpts")
                    for source in excerpts:
                        print(f"\n[{source['id']}] {source['file']}:{source['start']}-{source['end']}")
                        print(source["excerpt"])
            for path, reason in details.get("skipped_files", {}).items():
                print(f"Skipped {path}: {reason}", file=sys.stderr)
        except (ValueError, RuntimeError) as error:
            ask_parser.exit(1, f"cag ask: {error}\n")


if __name__ == "__main__":
    main()
