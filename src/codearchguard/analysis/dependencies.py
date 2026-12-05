"""Graph traversal rules shared by structural answers and evidence selection."""
from collections import defaultdict, deque

from codearchguard.models import CodeGraph, EdgeKind, IMPACT_EDGES, INVOCATION_EDGES, NodeKind


EXPLANATION_EDGES = (*INVOCATION_EDGES, EdgeKind.INHERITS, EdgeKind.REFERENCES)
EXPLANATION_HOPS = 2


def direct_callers(graph: CodeGraph, symbol: str) -> list[tuple[str, int]]:
    return sorted({(edge.src, edge.line) for edge in graph.edges
                   if edge.kind in INVOCATION_EDGES and edge.dst == symbol})


def direct_callees(graph: CodeGraph, symbol: str) -> list[tuple[str, int]]:
    return sorted({(edge.dst, edge.line) for edge in graph.edges
                   if edge.kind in INVOCATION_EDGES and edge.src == symbol})


def _can_fall_back_from_neo4j(error: Exception) -> bool:
    if isinstance(error, (LookupError, OSError, TimeoutError)):
        return True
    return error.__class__.__module__.startswith("neo4j.exceptions")


def compute_graph_blast_radius(graph, start_symbol, max_hops=None, include_containers=True, neo4j_store=None):
    if start_symbol not in graph.nodes:
        raise ValueError(f"Symbol '{start_symbol}' not found in CodeGraph.")
    if neo4j_store is not None:
        try:
            return {node.id for node in neo4j_store.blast_radius(
                graph, start_symbol, max_hops=max_hops, include_containers=include_containers,
            )}
        except Exception as error:
            if not _can_fall_back_from_neo4j(error):
                raise
    return _scope(graph, start_symbol, max_hops, include_containers, upstream=True)


def compute_explanation_scope(graph, start_symbol, max_hops=EXPLANATION_HOPS, include_containers=True):
    return _scope(graph, start_symbol, max_hops, include_containers, upstream=False)


def _scope(graph, start_symbol, max_hops, include_containers, *, upstream):
    if start_symbol not in graph.nodes:
        raise ValueError(f"Symbol '{start_symbol}' not found in CodeGraph.")
    if max_hops is not None:
        if type(max_hops) is not int:
            raise TypeError("max_hops must be an integer or None")
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")

    neighbors = defaultdict(set)
    parents = {}
    for edge in graph.edges:
        if edge.kind == EdgeKind.DEFINES:
            parents[edge.dst] = edge.src
            # A class change can affect its members. A module reached by a
            # dependency contributes context without expanding its siblings.
            if upstream and (edge.src == start_symbol or graph.nodes[edge.src].kind == NodeKind.CLASS):
                neighbors[edge.src].add(edge.dst)
            elif not upstream and edge.src == start_symbol and graph.nodes[edge.src].kind == NodeKind.MODULE:
                neighbors[edge.src].add(edge.dst)
        elif upstream and edge.kind in IMPACT_EDGES:
            neighbors[edge.dst].add(edge.src)
        elif not upstream and edge.kind in EXPLANATION_EDGES:
            neighbors[edge.src].add(edge.dst)

    visited = {start_symbol}
    queue = deque([(start_symbol, 0)])
    while queue:
        symbol, depth = queue.popleft()
        if max_hops is not None and depth >= max_hops:
            continue
        for neighbor in neighbors[symbol] - visited:
            visited.add(neighbor)
            queue.append((neighbor, depth + 1))
    if include_containers:
        for symbol in list(visited):
            while (parent := parents.get(symbol)) is not None and parent not in visited:
                visited.add(parent)
                symbol = parent
    return visited
