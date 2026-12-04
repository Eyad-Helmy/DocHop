from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from codearchguard.cli import main
from codearchguard.graph.neo4j_store import Neo4jStore
from codearchguard.rag.prepared import prepare_repository


def test_publish_then_query_requires_exact_checkout(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    source = tmp_path / "shop.py"
    source.write_text("def price(): return 1\ndef total():\n    price()\n    return price()\n")
    published = set()
    calls = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def run(self, query, **params):
            calls.append((query, params))
            if "SET latest.digest" in query:
                published.add(params["namespace"])
            if "RETURN s.key" in query:
                return [{"key": params["key"]}] if params["key"] in published else []
            if "OPTIONAL MATCH (caller" in query:
                if "callee" in query:
                    assert params["caller"].rsplit(":", 1)[0] in published
                    return [{"callee": "shop.price", "line": 3}, {"callee": "shop.price", "line": 4}]
                assert params["target"].rsplit(":", 1)[0] in published
                return [{"caller": "shop.total", "line": 3}, {"caller": "shop.total", "line": 4}]
            return []

    driver = SimpleNamespace(session=Session, close=Mock())
    monkeypatch.setattr(Neo4jStore, "__init__", lambda self, *_: setattr(self, "_driver", driver))
    uri = "bolt://fixture"
    main(["analyze", str(tmp_path), "--neo4j-uri", uri])
    assert len(published) == 1
    assert any("e:CALLS {line: r.line}" in q and len(params["rows"]) == 2 for q, params in calls)
    main(["ask", str(tmp_path), "Who calls price?", "--neo4j-uri", uri])
    assert "shop.total (shop.py:3)\nshop.total (shop.py:4)" in capsys.readouterr().out
    main(["ask", str(tmp_path), "What does total call?", "--neo4j-uri", uri])
    assert "shop.price (shop.py:3)\nshop.price (shop.py:4)" in capsys.readouterr().out
    source.write_text(source.read_text() + "# different working tree\n")
    with pytest.raises(SystemExit):
        main(["ask", str(tmp_path), "Who calls price?", "--neo4j-uri", uri])
    assert "No saved Neo4j graph matches" in capsys.readouterr().err
    assert driver.close.call_count == 4


def test_impact_uses_persisted_scope_without_provider(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("CAG_NEO4J_URI", "bolt://fixture")
    (tmp_path / "shop.py").write_text("def price(): return 1\ndef total(): return price()\n")
    graph, _ = prepare_repository(tmp_path)
    store = Mock()
    store.blast_radius.return_value = [graph.nodes["shop.price"]]
    monkeypatch.setattr("codearchguard.graph.neo4j_store.Neo4jStore", lambda *_: store)
    main(["ask", str(tmp_path), "What is the blast radius of price?"])
    assert "No other symbols were found in the static impact of shop.price." in capsys.readouterr().out
    store.select_exact_snapshot.assert_called_once()
    store.blast_radius.assert_called_once()
    store.close.assert_called_once()


def test_hybrid_uses_saved_scope_for_search_and_evidence(tmp_path, monkeypatch):
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag import answer, llama_embedder, graph_scoped_retriever as retrieval

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("CAG_NEO4J_URI", "bolt://fixture")
    monkeypatch.setenv("CAG_LLM_MODEL", "gemini/test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(answer, "find_spec", lambda _: True)
    (tmp_path / "shop.py").write_text("def price(): return 1\ndef total(): return price()\n")
    graph, _ = prepare_repository(tmp_path)
    store = Mock()
    store.explanation_scope.return_value = [graph.nodes["shop.price"]]
    monkeypatch.setattr("codearchguard.graph.neo4j_store.Neo4jStore", lambda *_: store)
    monkeypatch.setattr(retrieval, "compute_graph_blast_radius", Mock(side_effect=AssertionError("Duplicate traversal")))
    model = MockEmbedding(embed_dim=3)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: SimpleNamespace(
        model=model, model_name="fixture", embed_documents=model.get_text_embedding_batch))
    def check_result(result, _model):
        assert {hit.node.metadata["owner_symbol_id"] for hit in result.results} == {"shop.price"}
        assert result.blast_radius_symbols == {"shop.price"}
        return "fixture answer"
    monkeypatch.setattr(answer, "generate_answer", check_result)
    details = {}
    assert "fixture answer" in answer.ask_repository(tmp_path, "price", "How is price computed?", details=details)
    assert details["graph_backend"] == "Neo4j"
    store.explanation_scope.assert_called_once()
