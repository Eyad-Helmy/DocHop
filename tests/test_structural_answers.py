import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import pytest

from codearchguard.analysis.dependencies import compute_explanation_scope, compute_graph_blast_radius, direct_callers
from codearchguard.analysis.extractor import extract_graph
from codearchguard.analysis.test_selection import DYNAMIC_COVERAGE_WARNING, targeted_tests
from codearchguard.models import Edge, EdgeKind, SnapshotOptions
from codearchguard.rag.answer import ask_repository
from codearchguard.rag.code_ingestion import extract_code_documents


SAMPLE = Path(__file__).parent / "fixtures" / "sample_repo"


def write(root, path, source):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(dedent(source).lstrip("\n"), encoding="utf-8")


@pytest.fixture
def structural_graph(tmp_path):
    write(tmp_path, "pkg/services.py", """
        class Root:
            def __init__(self): pass
            def save(self): pass

        class Middle(Root):
            pass

        class Override(Root):
            def __init__(self):
                super().__init__()

        class Service(Middle, Override):
            pass
    """)
    write(tmp_path, "pkg/api.py", """
        from .services import Service as Service
    """)
    write(tmp_path, "pkg/__init__.py", """
        from .api import Service as PublicService
        Export = PublicService
    """)
    write(tmp_path, "pkg/config.py", "RATE: float = 0.9\n")
    write(tmp_path, "pkg/other.py", "def save(): pass\n")
    write(tmp_path, "pkg/checkout.py", """
        from . import config as settings
        from . import Export as Service

        def decorate(fn): return fn
        def factory(): return decorate
        def callback(value): return value * settings.RATE

        @decorate
        @factory()
        def checkout(service: "Service"):
            service.save()
            return list(map(callback, [1]))

        class Cart:
            def __init__(self, service: Service):
                self.service = service
            def run(self):
                self.service.save()

        def first():
            from .other import save as action
            action()

        def second():
            from .checkout import callback as action
            action(1)

        def shadow(action):
            action()

        def uncertain(pick):
            from .other import save as action
            if pick:
                action = callback
            action()

        def construct(): return Service()
        def unrelated(): pass

        if __name__ == "__main__":
            construct()
    """)
    return extract_graph(tmp_path, use_jedi=False)


def test_scoped_aliases_reexports_receivers_and_super(structural_graph):
    graph = structural_graph
    expected = {
        Edge("pkg.checkout.checkout", "pkg.services.Root.save", EdgeKind.CALLS, 11),
        Edge("pkg.checkout.Cart.run", "pkg.services.Root.save", EdgeKind.CALLS, 18),
        Edge("pkg.checkout.first", "pkg.other.save", EdgeKind.CALLS, 22),
        Edge("pkg.checkout.second", "pkg.checkout.callback", EdgeKind.CALLS, 26),
        Edge("pkg.checkout.construct", "pkg.services.Service", EdgeKind.CALLS, 37),
        Edge("pkg.checkout.construct", "pkg.services.Override.__init__", EdgeKind.INITIALIZES, 37),
        Edge("pkg.services.Override.__init__", "pkg.services.Root.__init__", EdgeKind.CALLS, 10),
        Edge("pkg.checkout", "pkg.checkout.construct", EdgeKind.CALLS, 41),
    }
    assert expected <= graph.edges
    assert not any(edge.src in {"pkg.checkout.shadow", "pkg.checkout.uncertain"}
                   for edge in graph.edges_of(EdgeKind.CALLS))
    assert graph.nodes["pkg.checkout.shadow"].has_dynamic_warning
    assert graph.nodes["pkg.checkout.uncertain"].has_dynamic_warning


def test_configuration_and_callable_references_have_their_own_evidence(structural_graph):
    graph = structural_graph
    assert {
        Edge("pkg.checkout.callback", "pkg.config.RATE", EdgeKind.REFERENCES, 6),
        Edge("pkg.checkout.checkout", "pkg.checkout.decorate", EdgeKind.REFERENCES, 8),
        Edge("pkg.checkout.checkout", "pkg.checkout.factory", EdgeKind.REFERENCES, 9),
        Edge("pkg.checkout.checkout", "pkg.checkout.callback", EdgeKind.REFERENCES, 12),
        Edge("pkg.checkout", "pkg.checkout.factory", EdgeKind.CALLS, 9),
    } <= graph.edges
    assert direct_callers(graph, "pkg.checkout.decorate") == []
    assert direct_callers(graph, "pkg.checkout.callback") == [("pkg.checkout.second", 26)]
    assert direct_callers(graph, "pkg.config.RATE") == []
    assert "pkg.checkout.checkout" in compute_graph_blast_radius(graph, "pkg.config.RATE")
    assignment = next(doc for doc in extract_code_documents(graph, graph.repository_root)
                      if doc.owner_symbol_id == "pkg.config.RATE")
    assert (assignment.source_file, assignment.start_line, assignment.text) == (
        "pkg/config.py", 1, "RATE: float = 0.9"
    )


def test_traversal_keeps_main_guard_module_without_its_siblings(structural_graph):
    graph = structural_graph
    start = "pkg.checkout.construct"
    assert compute_graph_blast_radius(graph, start, include_containers=False) == {start, "pkg.checkout"}
    assert "pkg.checkout.unrelated" in compute_graph_blast_radius(graph, "pkg.checkout")
    downstream = compute_explanation_scope(extract_graph(SAMPLE, use_jedi=False), "shop.billing.checkout")
    assert {"shop.billing.make_item", "shop.billing.helper", "shop.models.Item.__init__"} <= downstream
    assert "shop.billing.calculate_total" not in downstream


def test_module_explanation_follows_definitions_and_their_dependencies(structural_graph):
    graph = structural_graph
    module = "pkg.checkout"
    direct = compute_explanation_scope(graph, module, max_hops=1)
    assert {"pkg.checkout.unrelated", "pkg.checkout.first"} <= direct
    assert "pkg.other.save" not in direct
    downstream = compute_explanation_scope(graph, module)
    assert {"pkg.other.save", "pkg.config.RATE", "pkg.services.Root.save"} <= downstream
    assert "pkg.services.Root.__init__" not in downstream


def test_checkout_explanation_receives_both_callees(tmp_path, monkeypatch):
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag import answer, llama_embedder

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.delenv("CAG_NEO4J_URI", raising=False)
    monkeypatch.setattr(answer, "configured_model", lambda: "fixture")
    embedding = MockEmbedding(embed_dim=3)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: SimpleNamespace(
        model_name="fixture", model=embedding, embed_documents=embedding.get_text_embedding_batch,
    ))

    def inspect_excerpts(result, model, *, claims_out, metrics, graph):
        owners = {hit.node.metadata["owner_symbol_id"] for hit in result.results}
        assert {"shop.billing.checkout", "shop.billing.make_item", "shop.billing.helper"} <= owners
        assert "shop.billing.calculate_total" not in owners
        metrics["status"] = "answered"
        return "Fixture explanation"

    monkeypatch.setattr(answer, "generate_answer", inspect_excerpts)
    response = answer.ask_repository(SAMPLE.resolve(), "checkout", "How does checkout work?", top_k=20,
                                     snapshot_options=SnapshotOptions(use_jedi=False))
    assert response == "Fixture explanation"


@pytest.fixture
def test_graph(tmp_path):
    write(tmp_path, "app.py", """
        def shared(): return 1
        def local(): return 2
        def hook(): return 3
        def prepare(): pass
    """)
    write(tmp_path, "conftest.py", """
        import pytest
        from app import shared

        @pytest.fixture
        def source(): return shared()

        @pytest.fixture(name="value")
        def wrapper(source): return source
    """)
    write(tmp_path, "sub/test_fixture.py", """
        import pytest
        from app import local, prepare

        @pytest.fixture
        def source(): return local()

        def test_override(value): assert value == 2

        @pytest.mark.parametrize("source", [17])
        def test_parameter(source): assert source == 17

        class TestPreparation:
            @pytest.fixture(autouse=True)
            def prepare_test(self): prepare()
            def test_prepared(self): pass
    """)
    write(tmp_path, "test_outer.py", """
        from unittest import TestCase as Case
        import pytest
        from app import hook

        def test_value(value): assert value == 1

        @pytest.mark.usefixtures("value")
        def test_marker(): pass

        class Parent(Case):
            def setUp(self): self.result = hook()

        class CartChecks(Parent):
            def test_case(self): assert self.result == 3

        class TestWithConstructor:
            def __init__(self): pass
            def test_uncollected(self): hook()

        def test_unrelated(): pass
    """)
    return extract_graph(tmp_path, use_jedi=False)


def test_fixture_and_testcase_selectors_match_collected_tests(test_graph):
    expected = {
        "app.local": ["sub/test_fixture.py::test_override"],
        "app.shared": ["test_outer.py::test_marker", "test_outer.py::test_value"],
        "app.hook": ["test_outer.py::CartChecks::test_case"],
        "app.prepare": ["sub/test_fixture.py::TestPreparation::test_prepared"],
    }
    for symbol, selectors in expected.items():
        assert targeted_tests(test_graph, compute_graph_blast_radius(test_graph, symbol)) == selectors
    selectors = sorted({selector for ids in expected.values() for selector in ids})
    collected = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", *selectors],
                               cwd=test_graph.repository_root, capture_output=True, text=True, check=True)
    assert sorted(line for line in collected.stdout.splitlines() if "::" in line) == selectors


def test_unconnected_dynamic_dispatch_warns_about_test_coverage(tmp_path, monkeypatch):
    write(tmp_path, "app.py", "def price(): return 1")
    write(tmp_path, "test_app.py", """
        import app
        def test_indirect():
            name = "price"
            assert getattr(app, name)() == 1
    """)
    monkeypatch.chdir(tmp_path)
    details = {}
    response = ask_repository(tmp_path, None, "Show impact of price", details=details,
                              snapshot_options=SnapshotOptions(use_jedi=False))
    assert DYNAMIC_COVERAGE_WARNING in response
    assert details["dynamic_warning"] and details["test_selectors"] == []


@pytest.mark.parametrize("loop", [
    "    for _ in range(2):\n        action()\n        stable()\n        action = second\n",
    "    while action():\n        stable()\n        action = second\n",
], ids=["for-body", "while-condition"])
def test_loop_rebinding_warns_about_missing_callers(tmp_path, monkeypatch, loop):
    write(tmp_path, "repeat.py",
          "def first(): return True\n"
          "def second(): return False\n"
          "def stable(): pass\n\n"
          "def run():\n"
          "    action = first\n" + loop)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CAG_NEO4J_URI", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    options = SnapshotOptions(use_jedi=False)

    response = ask_repository(tmp_path, None, "Who calls second?", snapshot_options=options)
    assert DYNAMIC_COVERAGE_WARNING in response
    response = ask_repository(tmp_path, None, "Who calls stable?", snapshot_options=options)
    assert response.startswith("repeat.run (repeat.py:")


def test_live_cypher_and_memory_use_identical_graphs(structural_graph, test_graph, tmp_path):
    uri = os.environ.get("NEO4J_TEST_URI")
    if not uri:
        pytest.skip("Set NEO4J_TEST_URI to an isolated Neo4j 5 test database")
    from codearchguard.graph.neo4j_store import Neo4jStore

    store = Neo4jStore(uri, os.getenv("NEO4J_TEST_USER", "neo4j"), os.getenv("NEO4J_TEST_PASSWORD", "password"))
    try:
        store.init_schema()
        sample = extract_graph(SAMPLE, use_jedi=False)
        sample.repository_root = str(tmp_path / "sample-snapshot")
        cases = ((sample, "shop.models.DiscountedItem", "shop.billing.checkout"),
                 (structural_graph, "pkg.checkout.construct", "pkg.checkout.checkout"),
                 (structural_graph, "pkg.config.RATE", "pkg.checkout.checkout"),
                 (test_graph, "app.local", "app.local"),
                 (test_graph, "app.shared", "app.shared"),
                 (test_graph, "app.hook", "app.hook"))
        for graph, target, explanation in cases:
            store.save(graph)
            store.select_exact_snapshot(graph)
            assert store.direct_callers(graph, target) == direct_callers(graph, target)
            assert store.has_dynamic_warnings(graph) == any(node.has_dynamic_warning for node in graph.nodes.values())
            for hops in (0, 1, None):
                for containers in (False, True):
                    found = {node.id for node in store.blast_radius(graph, target, hops, containers)}
                    assert found == compute_graph_blast_radius(graph, target, hops, containers)
            assert {node.id for node in store.explanation_scope(graph, explanation)} == compute_explanation_scope(
                graph, explanation
            )
            expected_tests = targeted_tests(graph, compute_graph_blast_radius(graph, target))
            assert sorted(node.test_selector for node in store.impacted_tests(graph, target)) == expected_tests
    finally:
        store.close()
