import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from codearchguard.cli import main
from codearchguard.models import CodeGraph, Node, NodeKind
from codearchguard.rag.router import QueryClarification, plan_query


@pytest.fixture
def symbols():
    graph = CodeGraph()
    for name in ("shop.price", "shop.tax", "shop.checkout"):
        graph.add_node(Node(name, NodeKind.FUNCTION, name.split(".")[-1], "shop.py"))
    return graph


@pytest.mark.parametrize("symbol, question, expected", [
    (None, "What is the deployment policy?", ("vector", None, None)),
    (None, "Which ADR sets the limit?", ("vector", None, None)),
    ("shop.price", "Who directly calls price?", ("graph", "callers", "shop.price")),
    (None, "Who calls shop.price?", ("graph", "callers", "shop.price")),
    (None, "Where is `price()` called?", ("graph", "callers", "shop.price")),
    (None, "What does checkout call?", ("graph", "callees", "shop.checkout")),
    (None, "What breaks if I change price?", ("graph", "impact", "shop.price")),
    (None, "Which tests cover price?", ("graph", "tests", "shop.price")),
    ("shop.price", "Which tests cover it?", ("graph", "tests", "shop.price")),
    (None, "How does checkout work?", ("hybrid", "explain", "shop.checkout")),
    (None, "How does checkout compute its result?", ("hybrid", "explain", "shop.checkout")),
    ("shop.price", "Who calls this and why?", ("hybrid", None, "shop.price")),
    ("shop.price", "Explain the impact of changing the rounding rule.", ("hybrid", None, "shop.price")),
])
def test_route_selection(symbol, question, expected, symbols):
    route = plan_query(symbol, question, symbols)
    assert (route.name, route.operation, route.symbol) == expected


@pytest.mark.parametrize("symbol, question, options", [
    (None, "Who calls this?", ("repository symbol",)),
    ("shop.price", "Who calls tax?", ("shop.price", "tax")),
    (None, "What breaks if price changes, which tests cover tax?", ("shop.price", "tax")),
])
def test_conflicting_or_missing_target(symbol, question, options, symbols):
    with pytest.raises(QueryClarification) as error:
        plan_query(symbol, question, symbols)
    assert all(option in str(error.value) for option in options)


@pytest.mark.parametrize("question", [
    "What breaks if price changes and why?",
    "What breaks and why if I change price?",
])
def test_impact_and_why_requests_only_a_scoped_explanation(question, symbols):
    route = plan_query(None, question, symbols)
    assert (route.name, route.operation, route.symbol) == ("hybrid", "impact", "shop.price")
    assert route.explanation == "Why could changing shop.price affect its dependents?"


def test_cli_short_name_and_ambiguity(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    (tmp_path / "shop.py").write_text("def price(): return 2\ndef total(): return price()\n")
    main(["ask", str(tmp_path), "Who calls price?", "--show-route"])
    output = capsys.readouterr().out
    assert "Route: graph" in output and "shop.total (shop.py:2)" in output
    (tmp_path / "cart.py").write_text("def price(): return 3\n")
    with pytest.raises(SystemExit):
        main(["ask", str(tmp_path), "Who calls price?"])
    assert "cart.price, shop.price" in capsys.readouterr().err


def test_cli_global_vector_to_cited_answer(tmp_path, monkeypatch, capsys):
    import json
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag import answer, llama_embedder

    model = MockEmbedding(embed_dim=3)
    embedder = SimpleNamespace(model_name="test", model=model, embed_documents=model.get_text_embedding_batch)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: embedder)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("CAG_LLM_MODEL", "gemini/test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(answer, "find_spec", lambda _: True)
    content = json.dumps({"claims": [{"text": "Deploy on Friday.", "evidence_ids": ["E1"], "quotes": {"E1": "Deploy on Friday."}}]})
    completion = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))]))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    (tmp_path / "deployment.md").write_text("Deploy on Friday.")
    main(["ask", str(tmp_path), "When do we deploy?", "--show-route", "--top-k", "8"])
    output = capsys.readouterr().out
    assert "Route: vector" in output and "Deploy on Friday. [E1]" in output
    assert "[E1] deployment.md:1-1" in output
    assert len(json.loads(completion.call_args.kwargs["messages"][1]["content"])["excerpts"]) == 1

def test_cli_combines_short_and_qualified_targets(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    (tmp_path / "shop.py").write_text("def price(): return 2\ndef total(): return price()\n")
    (tmp_path / "cart.py").write_text("def price(): return 1\n")
    main(["ask", str(tmp_path), "price", "Who calls shop.price?"])
    assert "shop.total (shop.py:2)" in capsys.readouterr().out


def test_ask_resolves_cached_aliases_and_returns_callees_and_tests_without_a_provider(tmp_path, monkeypatch):
    from codearchguard.rag import answer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setitem(sys.modules, "dotenv", None)
    provider = Mock(side_effect=AssertionError("structural requests must not configure a provider"))
    monkeypatch.setattr(answer, "configured_model", provider)
    (tmp_path / "shop.py").write_text("def price(): return 2\n")
    (tmp_path / "billing.py").write_text("from shop import price as cost\n\ndef total(): return cost()\n")
    (tmp_path / "test_billing.py").write_text("from billing import total\n\ndef test_total(): assert total() == 2\n")
    details = {}
    first = answer.ask_repository(tmp_path, None, "Callers of billing.cost.", details=details)
    assert "billing.total (billing.py:3)" in first and details["target"] == "shop.price"
    assert answer.ask_repository(tmp_path, None, "Who calls cost?") == first
    assert "shop.price (billing.py:3)" in answer.ask_repository(tmp_path, None, "Callees of total")
    test_answer = answer.ask_repository(tmp_path, None, "Which tests cover cost?", details=details)
    assert "python -m pytest" in test_answer and "test_billing.py::test_total" in test_answer
    assert details["test_selectors"] == ["test_billing.py::test_total"]
    provider.assert_not_called()
