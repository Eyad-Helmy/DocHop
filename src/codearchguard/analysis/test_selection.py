"""Static pytest selection using the default file and test naming conventions."""
from pathlib import Path
import os
import shlex

from codearchguard.models import CodeGraph, EdgeKind, NodeKind


def pytest_selectors(graph: CodeGraph) -> dict[str, str]:
    parents = {edge.dst: graph.nodes[edge.src] for edge in graph.edges_of(EdgeKind.DEFINES)}
    selectors = {}
    for node in graph.nodes.values():
        path = Path(node.file)
        if node.kind != NodeKind.FUNCTION or not node.name.startswith("test"):
            continue
        if not (path.match("test_*.py") or path.match("*_test.py")):
            continue
        names = [node.name]
        parent = parents.get(node.id)
        while parent and parent.kind == NodeKind.CLASS and parent.name.startswith("Test"):
            names.insert(0, parent.name)
            parent = parents.get(parent.id)
        if parent and parent.kind == NodeKind.MODULE:
            selectors[node.id] = "::".join([path.as_posix(), *names])
    return selectors


def targeted_tests(graph, impacted):
    selectors = pytest_selectors(graph)
    matched = {edge.src for edge in graph.edges_of(EdgeKind.TESTS) if edge.dst in impacted}
    matched.update(set(impacted) & selectors.keys())
    return sorted(selectors[node] for node in matched if node in selectors)


def pytest_instruction(graph, impacted):
    selectors = targeted_tests(graph, impacted)
    if not selectors:
        return "No statically matched pytest tests."
    if os.name == "nt":
        # PowerShell escapes an apostrophe inside a quoted path by doubling it.
        args = ["'" + selector.replace("'", "''") + "'" for selector in selectors]
    else:
        args = [shlex.quote(selector) for selector in selectors]
    return "From the repository root: python -m pytest " + " ".join(args)
