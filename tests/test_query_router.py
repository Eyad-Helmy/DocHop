from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from codearchguard.cli import main
from codearchguard.rag.router import plan_query


@pytest.mark.parametrize("symbol, question, expected", [
    (None, "What is the deployment policy?", "vector"),
    ("shop.price", "Who directly calls price?", "graph"),
    (None, "Who calls shop.price?", "graph"),
    ("shop.price", "Who calls this and why?", "hybrid"),
    ("shop.price", "Explain the impact of changing the rounding rule.", "hybrid"),
])
def test_route_selection(symbol, question, expected):
    assert plan_query(symbol, question).name == expected


@pytest.mark.parametrize("symbol, question", [
    (None, "Who calls this?"), ("shop.price", "Who calls tax?"),
])
def test_conflicting_or_missing_target(symbol, question):
    with pytest.raises(ValueError):
        plan_query(symbol, question)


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
    import sys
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
