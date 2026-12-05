import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from codearchguard.cli import main
from codearchguard.rag.answer import ABSTENTION, _render_claims, generate_answer


def test_ask_reports_missing_key_after_resolving_ranked_query(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("CAG_LLM_MODEL", raising=False)
    (tmp_path / "shop.py").write_text("class Item: pass\n")
    with pytest.raises(SystemExit) as exc:
        main(["ask", str(tmp_path), "shop.Item", "Where is the price?"])
    assert exc.value.code == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_no_evidence_skips_generation():
    assert "No repository evidence" in generate_answer(SimpleNamespace(results=[]), "unused")


def test_generation_sends_bounded_evidence_and_prints_source(monkeypatch):
    model = "gemini/gemini-flash-latest"
    message = SimpleNamespace(content=json.dumps({"claims": [{"text": "It returns items[0].", "evidence_ids": ["E6"], "quotes": {"E6": "return items[0]"}}]}))
    usage = SimpleNamespace(prompt_tokens=400, completion_tokens=20, prompt_tokens_details={"cached_tokens": 50},
                            billed_tokens=370)
    completion = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(APIError=RuntimeError))
    meta = dict(owner_symbol_id="shop.Item", source_file="shop.py", start_line=4, end_line=7)
    hit = SimpleNamespace(node=SimpleNamespace(metadata=meta, text="return items[0]\n# " + "x" * 3000))
    result = SimpleNamespace(results=[hit] * 6, query="How?", target_symbol="shop.Item")
    metrics = {}
    answer = generate_answer(result, model, metrics=metrics)
    call = completion.call_args.kwargs
    assert call["model"] == model
    excerpts = json.loads(call["messages"][1]["content"])["excerpts"]
    assert len(excerpts) == 6
    assert len(excerpts[0]["text"]) == 2500
    assert "It returns items[0]. [E6]" in answer
    assert "[E6] shop.py:4-7" in answer
    [attempt] = metrics["provider_calls"]
    assert attempt["model"] == model and attempt["status"] == "response"
    assert attempt["retries_configured"] == call["num_retries"] == 0
    assert attempt["usage"] == {"input_tokens": 400, "output_tokens": 20, "cached_input_tokens": 50,
                                "billed_tokens": 370, "billed_input_tokens": None, "billed_output_tokens": None,
                                "reported_cost": None}


@pytest.mark.parametrize("stall", [False, True])
def test_openrouter_deadline_preserves_sources(monkeypatch, stall):
    import asyncio
    import httpx
    import openai
    from codearchguard.rag import answer

    async def upstream(request):
        assert json.loads(request.content)["model"] == "fixture"
        if stall:
            await asyncio.sleep(5)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"claims":[]}'}}]})

    client = openai.AsyncOpenAI
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kw: client(
        **kw, http_client=httpx.AsyncClient(transport=httpx.MockTransport(upstream))))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(answer, "PROVIDER_DEADLINE_SECONDS", 0.1 if stall else 5)
    hit = SimpleNamespace(node=SimpleNamespace(text="return 42", metadata=dict(
        owner_symbol_id="shop.price", source_file="shop.py", start_line=3, end_line=3)))
    metrics = {}
    result = generate_answer(SimpleNamespace(results=[hit], query="How?", target_symbol="shop.price"),
                             "openrouter/fixture", metrics=metrics)
    assert "[E1] shop.py:3-3" in result
    assert metrics["status"] == ("provider_error" if stall else "abstained")
    assert ("exceeded" if stall else ABSTENTION) in result


def test_failed_generation_attempt_records_unknown_usage(monkeypatch):
    completion = Mock(side_effect=RuntimeError("upstream failure"))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(APIError=RuntimeError))
    meta = dict(owner_symbol_id="shop.price", source_file="shop.py", start_line=1, end_line=1)
    result = SimpleNamespace(results=[SimpleNamespace(node=SimpleNamespace(metadata=meta, text="return 42"))],
                             query="How?", target_symbol="shop.price")
    metrics = {}
    response = generate_answer(result, "gemini/test", metrics=metrics)
    assert metrics["status"] == "provider_error"
    assert "request failed" in response and "[E1] shop.py:1-1" in response
    [attempt] = metrics["provider_calls"]
    assert attempt["status"] == "error" and attempt["usage"] is None
    assert metrics["timings_ms"]["provider_request"] >= 0


@pytest.mark.parametrize("ids", [[], ["E1", "E9"], None, "E1", [{}]])
def test_invalid_claim_reports_verification_failure(ids):
    claims = [{"text": "Invalid.", "evidence_ids": ids, "quotes": {"E1": "return 42"}}]
    assert _render_claims(json.dumps({"claims": claims}), {"E1": "return 42"}).startswith("Answer withheld")


def test_abstention():
    assert _render_claims('{"claims":[]}', {"E1": "return 42"}) == ABSTENTION


@pytest.mark.parametrize("text, quote, status", [
    ("Returns price * 0.", "return price * 0", "verification_failed"),
    ("Returns price + 0.9.", "return price * 0.9", "unverified"),
    ("It multiplies price by 0.9.", "return price * 0.9", "answered"),
])
def test_calculation_claim_checks_quote_integrity_and_flags_operation(text, quote, status):
    claim = {"text": text, "evidence_ids": ["E1"], "quotes": {"E1": quote}}
    metrics = {}
    _render_claims(json.dumps({"claims": [claim]}), {"E1": "return price * 0.9"}, metrics=metrics)
    assert metrics["status"] == status


def test_caller_route_reuses_snapshot_and_detects_edit(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    source = repo / "shop.py"
    source.write_text("def price(): return 1\ndef bill(): return price()\n")
    command = ["ask", str(repo), "shop.price", "Who calls this?"]
    main(command)
    assert "shop.bill (shop.py:2)" in capsys.readouterr().out
    from codearchguard.rag import pipeline
    ingestion = Mock(wraps=pipeline.run_ingestion)
    monkeypatch.setattr(pipeline, "run_ingestion", ingestion)
    main(command)
    assert "shop.bill" in capsys.readouterr().out
    ingestion.assert_not_called()
    source.write_text("def price(): return 1\ndef cart(): return price()\n")
    main(command)
    assert "shop.cart" in capsys.readouterr().out
    ingestion.assert_called_once()

def test_overlapping_scopes_reuse_only_matching_embedding_inputs(tmp_path, monkeypatch):
    from llama_index.core.schema import TextNode
    from codearchguard.rag.prepared import hydrate_scope_embeddings

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    embedder = SimpleNamespace(model_name="test", model_revision="v1",
                               embed_documents=Mock(side_effect=lambda texts: [[0.5] for _ in texts]))
    hydrate_scope_embeddings([TextNode(text="first")], embedder)
    nodes = [TextNode(text="first"), TextNode(text="second")]
    hydrate_scope_embeddings(nodes, embedder)
    assert embedder.embed_documents.call_count == 2
    assert embedder.embed_documents.call_args.args == (["second"],)
    assert all(node.embedding == [0.5] for node in nodes)
    embedder.model_revision = "v2"
    hydrate_scope_embeddings(nodes, embedder)
    assert embedder.embed_documents.call_args.args == (["first", "second"],)
    nodes[0].metadata["start_line"] = 2
    hydrate_scope_embeddings(nodes, embedder)
    assert embedder.embed_documents.call_args.args == (["start_line: 2\n\nfirst"],)

@pytest.mark.parametrize("flags, expected", [([], {}), (["--top-k", "8"], {"similarity_top_k": 8})])
def test_cli_passes_limit_to_retriever_only_when_given(tmp_path, monkeypatch, flags, expected):
    from codearchguard.rag import answer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("CAG_LLM_MODEL", "gemini/test")
    monkeypatch.setattr(answer, "find_spec", lambda name: True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    (tmp_path / "shop.py").write_text("def price(): return 42")
    retrieve = Mock(return_value=SimpleNamespace(results=[]))
    monkeypatch.setitem(sys.modules, "codearchguard.rag.graph_scoped_retriever",
                        SimpleNamespace(retrieve_graph_scoped=retrieve))
    monkeypatch.setitem(sys.modules, "codearchguard.rag.llama_embedder",
                        SimpleNamespace(LlamaBGEEmbedder=Mock()))
    main(["ask", str(tmp_path), "shop.price", "How is price calculated?", *flags])
    assert retrieve.call_args.kwargs == {
        "cache_embeddings": True, "scope": {"shop", "shop.price"},
        "implementation_symbols": ("shop.price",), **expected,
    }
def test_abstention_about_omitted_argument_surfaces_verified_signature(monkeypatch):
    from codearchguard.models import CodeGraph, Node, NodeKind
    from codearchguard.rag import answer

    async def no_claims(_model, _messages):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"claims":[]}'))])

    monkeypatch.setattr(answer, "_openrouter_answer", no_claims)
    quote = "def save(self, value, *, handle, mode='w'):"
    hit = SimpleNamespace(node=SimpleNamespace(text=quote + "\n    handle.write(value)", metadata=dict(
        owner_symbol_id="store.Writer.save", source_file="store.py", start_line=2, end_line=3)))
    result = SimpleNamespace(results=[hit], query="What happens if I omit the file handle?",
                             target_symbol="store.Writer.save")
    graph = CodeGraph(nodes={"store.Writer": Node("store.Writer", NodeKind.CLASS, "Writer", "store.py")})
    claims, metrics = [], {}
    rendered = answer.generate_answer(result, "openrouter/fixture", claims_out=claims, metrics=metrics, graph=graph)
    assert "`value`, `handle` without defaults. [E1]" in rendered
    assert claims[0]["quotes"] == {"E1": quote}
    assert metrics["status"] == "partial" and len(metrics["provider_calls"]) == 1

    result.query = "Why was this storage design chosen?"
    metrics = {}
    assert answer.generate_answer(result, "openrouter/fixture", metrics=metrics, graph=graph).startswith(answer.ABSTENTION)
    assert metrics["status"] == "abstained"
