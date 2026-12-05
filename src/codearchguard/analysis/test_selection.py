"""Collect statically identifiable pytest selectors and fixture dependencies."""
import ast
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
import os
import shlex

from codearchguard.models import Edge, EdgeKind, INVOCATION_EDGES, NodeKind, NodeRole


DYNAMIC_COVERAGE_WARNING = "Static coverage may be incomplete because some calls could not be resolved."


@dataclass(frozen=True)
class _Fixture:
    symbol: str
    name: str
    path: Path
    cls: str | None
    autouse: bool


def _fixture(symbol, path, cls, decorators):
    for name, decorator in decorators:
        if name != "pytest.fixture":
            continue
        options = {kw.arg: kw.value for kw in decorator.keywords} if isinstance(decorator, ast.Call) else {}
        fixture_name = options.get("name", ast.Constant(symbol.rsplit(".", 1)[-1]))
        autouse = options.get("autouse", ast.Constant(False))
        if isinstance(fixture_name, ast.Constant) and isinstance(fixture_name.value, str):
            return _Fixture(symbol, fixture_name.value, path, cls,
                            isinstance(autouse, ast.Constant) and autouse.value is True)
    return None


def _requested_fixtures(function, decorators, *, method, accepts_fixtures=True):
    args = function.args
    positional = args.args[:max(0, len(args.args) - len(args.defaults))]
    if method and not args.posonlyargs and not any(name == "staticmethod" for name, _ in decorators):
        positional = positional[1:]
    names = set()
    if accepts_fixtures:
        names.update(arg.arg for arg in positional)
        names.update(arg.arg for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is None)
    parametrized = set()
    for name, decorator in decorators:
        if not isinstance(decorator, ast.Call):
            continue
        if name == "pytest.mark.usefixtures":
            names.update(arg.value for arg in decorator.args
                         if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
        elif name == "pytest.mark.parametrize":
            indirect = next((arg.value for arg in decorator.keywords if arg.arg == "indirect"), None)
            if isinstance(indirect, ast.Constant) and indirect.value is True:
                continue
            indirect_names = {arg.value for arg in indirect.elts if isinstance(arg, ast.Constant)
                              and isinstance(arg.value, str)} if isinstance(indirect, (ast.List, ast.Tuple)) else set()
            argument = decorator.args[0] if decorator.args else next(
                (kw.value for kw in decorator.keywords if kw.arg == "argnames"), None
            )
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                parametrized.update({part.strip() for part in argument.value.split(",")} - indirect_names)
            elif isinstance(argument, (ast.List, ast.Tuple)):
                parametrized.update({arg.value for arg in argument.elts if isinstance(arg, ast.Constant)
                                     and isinstance(arg.value, str)} - indirect_names)
    return names - parametrized, parametrized


def connect_pytest(graph, functions, decorators, bases, method_order):
    parents = {edge.dst: graph.nodes[edge.src] for edge in graph.edges_of(EdgeKind.DEFINES)}
    by_path = defaultdict(list)
    fixtures = {}
    for symbol in functions:
        parent = parents[symbol]
        if parent.kind not in (NodeKind.MODULE, NodeKind.CLASS):
            continue
        path = Path(graph.nodes[symbol].file)
        fixture = _fixture(symbol, path, parent.id if parent.kind == NodeKind.CLASS else None,
                           decorators[symbol])
        if fixture:
            fixtures[symbol] = fixture
            by_path[path].append(fixture)

    unittest = {"unittest.TestCase", "unittest.case.TestCase",
                "unittest.IsolatedAsyncioTestCase", "unittest.async_case.IsolatedAsyncioTestCase"}
    test_cases = {symbol for symbol in bases if unittest.intersection(method_order(symbol) or ())}
    for cls in bases:
        if cls in test_cases or (
            graph.nodes[cls].name.startswith("Test")
            and not any(f"{base}.{constructor}" in functions for base in (method_order(cls) or (cls,))
                        for constructor in ("__init__", "__new__"))
        ):
            graph.add_role(cls, NodeRole.TEST)

    selectors = _collect_selectors(graph, parents)
    tests = (selectors.keys() & functions.keys()) - fixtures.keys()
    for symbol in tests:
        node = graph.nodes[symbol]
        graph.add_node(replace(node, test_selector=selectors[symbol], roles=node.roles | {NodeRole.TEST}))
    for edge in list(graph.edges):
        if edge.kind in INVOCATION_EDGES and edge.src in tests:
            graph.add_edge(Edge(edge.src, edge.dst, EdgeKind.TESTS, edge.line))

    requests = {
        symbol: _requested_fixtures(
            functions[symbol], decorators[symbol],
            method=parents[symbol].kind == NodeKind.CLASS,
            accepts_fixtures=symbol in fixtures or parents[symbol].id not in test_cases,
        )
        for symbol in tests | fixtures.keys()
    }
    for symbol in tests:
        node = graph.nodes[symbol]
        path = Path(node.file)
        parent = parents[symbol]
        cls = parent.id if parent.kind == NodeKind.CLASS else None
        order = (method_order(cls) or (cls,)) if cls else ()
        if cls in test_cases:
            for hook in ("setUp", "tearDown", "setUpClass", "tearDownClass", "asyncSetUp", "asyncTearDown"):
                for base in order:
                    target = f"{base}.{hook}"
                    if target in functions:
                        graph.add_edge(Edge(symbol, target, EdgeKind.TESTS, node.start_line))
                        break

        # Prefer class, module, then the nearest ancestor conftest. Keep an
        # outer fixture visible when an override requests the same name.
        visible = [fixture for base in order if base in graph.nodes
                   for fixture in by_path[Path(graph.nodes[base].file)] if fixture.cls == base]
        visible.extend(fixture for fixture in by_path[path] if fixture.cls is None)
        for directory in path.parents:
            conftest = directory / "conftest.py"
            if conftest != path:
                visible.extend(fixture for fixture in by_path[conftest] if fixture.cls is None)
        resolved = defaultdict(list)
        autouse = {fixture.name for fixture in visible if fixture.autouse}
        for fixture in visible:
            resolved[fixture.name].append(fixture.symbol)
        names, parametrized = requests[symbol]
        pending = [(name, ()) for name in names | autouse]
        seen = set()
        while pending:
            name, chain = pending.pop()
            if name in parametrized:
                continue
            options = resolved.get(name, ())
            depth = chain.count(name)
            if depth >= len(options):
                continue
            target = options[depth]
            if target in seen:
                continue
            seen.add(target)
            # Pytest resolves dependencies from the test's scope, including
            # narrower fixture overrides of a dependency defined in conftest.
            graph.add_edge(Edge(symbol, target, EdgeKind.USES_FIXTURE, node.start_line))
            pending.extend((dependency, (*chain, name)) for dependency in requests[target][0])


def _collect_selectors(graph, parents):
    selectors = {}
    for node in graph.nodes.values():
        path = Path(node.file)
        if node.kind != NodeKind.FUNCTION or not node.name.startswith("test"):
            continue
        if not (path.match("test_*.py") or path.match("*_test.py")):
            continue
        names = [node.name]
        parent = parents.get(node.id)
        while parent and parent.kind == NodeKind.CLASS and NodeRole.TEST in graph.nodes[parent.id].roles:
            names.insert(0, parent.name)
            parent = parents.get(parent.id)
        if parent and parent.kind == NodeKind.MODULE:
            selectors[node.id] = "::".join([path.as_posix(), *names])
    return selectors


def targeted_tests(graph, impacted):
    return sorted(graph.nodes[symbol].test_selector for symbol in set(impacted)
                  if graph.nodes[symbol].test_selector)


def pytest_instruction(graph, impacted):
    return format_pytest_instruction(targeted_tests(graph, impacted))


def format_pytest_instruction(selectors):
    if not selectors:
        return "No statically matched pytest tests."
    if os.name == "nt":
        # PowerShell escapes an apostrophe inside a quoted path by doubling it.
        args = ["'" + selector.replace("'", "''") + "'" for selector in selectors]
    else:
        args = [shlex.quote(selector) for selector in selectors]
    return "From the repository root: python -m pytest " + " ".join(args)
