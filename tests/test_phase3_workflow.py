import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import pytest

from codearchguard.analysis.test_selection import targeted_tests
from codearchguard.rag.answer import ABSTENTION, _render_claims
from codearchguard.rag.evidence import check_snapshot, verify_hits
from codearchguard.rag.graph_scoped_retriever import compute_graph_blast_radius
from codearchguard.rag.prepared import prepare_repository


def test_matching_selectors_collect_and_exclude_unrelated(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    (tmp_path / "billing.py").write_text("def price(): return 42\ndef checkout(): return price()\n")
    (tmp_path / "test_billing.py").write_text(
        "from billing import checkout\nclass TestCart:\n"
        "    def test_total(self): assert checkout() == 42\n"
        "def test_unrelated(): assert True\n"
    )
    graph, _ = prepare_repository(tmp_path)
    selectors = targeted_tests(graph, compute_graph_blast_radius(graph, "billing.price"))
    assert selectors == ["test_billing.py::TestCart::test_total"]
    check = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", *selectors],
                           cwd=tmp_path, capture_output=True, text=True, check=True)
    assert selectors[0] in check.stdout and "test_unrelated" not in check.stdout
    assert targeted_tests(graph, set()) == []


def test_evidence_validation_and_snapshot_change(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    source = tmp_path / "billing.py"
    source.write_text('def price():\n    """A price."""\n    return 42\n')
    graph, chunks = prepare_repository(tmp_path)
    code = next(c for c in chunks if c.source_type == "code")
    assert list(code.retained_lines) == [1, 3]
    meta = {k: getattr(code, k) for k in ("source_file", "source_type", "owner_symbol_id", "start_line", "end_line")}
    hit = SimpleNamespace(node=SimpleNamespace(node_id=code.id, text=code.text, metadata=meta))
    result = SimpleNamespace(results=[hit], blast_radius_symbols={"billing.price"})
    assert verify_hits(tmp_path, graph, chunks, result) == [hit]
    result.blast_radius_symbols.clear()
    assert not verify_hits(tmp_path, graph, chunks, result)
    result.blast_radius_symbols.add("billing.price")
    meta["start_line"] = 2
    assert not verify_hits(tmp_path, graph, chunks, result)
    meta["start_line"] = 1
    source.write_text(source.read_text().replace("42", "99"))
    assert not verify_hits(tmp_path, graph, chunks, result)
    with pytest.raises(ValueError, match="changed"):
        check_snapshot(tmp_path, graph)


def test_wrong_quote_fails_even_with_real_evidence_id():
    claim = {"text": "Returns 99.", "evidence_ids": ["E1"], "quotes": {"E1": "return 99"}}
    assert _render_claims(json.dumps({"claims": [claim]}), {"E1": "return 42"}).startswith("Answer withheld")


def test_selected_ask_keeps_complementary_shared_state_access(tmp_path, monkeypatch):
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag import answer, llama_embedder

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("CAG_NEO4J_URI", "")
    monkeypatch.setattr(answer, "configured_model", lambda: "fixture")
    def generate_explanation(*_, claims_out, metrics, graph):
        metrics["status"] = "answered"
        return "Fixture explanation"

    monkeypatch.setattr(answer, "generate_answer", generate_explanation)
    embedding = MockEmbedding(embed_dim=3)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: SimpleNamespace(
        model_name="fixture", model=embedding, embed_documents=embedding.get_text_embedding_batch,
    ))
    (tmp_path / "queueing.py").write_text(
        'pending = {}\nbackup = {}\n'
        'def publish(value):\n    pending["message"] = value\n'
        'def consume():\n    return pending.pop("message")\n'
        'def restore():\n    return backup.pop("message")\n',
        encoding="utf-8",
    )
    details = {}
    answer.ask_repository(tmp_path, "queueing.publish", "Which key is stored by publish and later removed?",
                          top_k=2, details=details)
    writer, reader = details["sources"]
    assert 'pending["message"] = value' in writer["excerpt"]
    assert 'pending.pop("message")' in reader["excerpt"]
    assert reader["selection"] == "shared_state"


def test_browser_question_uses_shared_router(tmp_path, monkeypatch, capsys):
    from codearchguard import cli
    path = Path(cli.__file__).with_name("ui-2.py")
    spec = importlib.util.spec_from_file_location("dochop_ui_test", path)
    ui = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, ui)
    spec.loader.exec_module(ui)
    (tmp_path / "shop.py").write_text("def price(): return 1\ndef total(): return price()\n")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.models import SnapshotOptions
    from codearchguard.rag import answer, comparison, prepared

    model = MockEmbedding(embed_dim=3)
    embedder = SimpleNamespace(model=model, model_name="fixture", model_revision="1",
                               embed_documents=model.get_text_embedding_batch)
    ui.ENGINE.snapshot_options = SnapshotOptions(use_jedi=False)
    preview_model = Mock(return_value=embedder)
    monkeypatch.setattr(ui.ENGINE, "try_get_bge_embedder", preview_model)
    monkeypatch.setattr(comparison, "LlamaBGEEmbedder", lambda: embedder)
    monkeypatch.setattr(comparison, "configured_model", lambda: "fixture")
    def generate_comparison(*_, claims_out, metrics, graph):
        metrics["status"] = "answered"
        return "fixture answer"

    monkeypatch.setattr(comparison, "generate_answer", generate_comparison)
    provider = Mock(side_effect=AssertionError("A graph question must not configure a provider"))
    monkeypatch.setattr(answer, "configured_model", provider)
    entry = ui.ENGINE.load_repository(str(tmp_path))
    with ThreadingHTTPServer(("127.0.0.1", 0), ui.CodeArchGuardHTTPHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/ask"
            body = json.dumps({"repo": entry.rel_or_display_path, "question": "Who calls price?"}).encode()
            request = Request(url, data=body, headers={"Content-Type": "application/json"})
            with monkeypatch.context() as guard:
                open_cache = Mock(side_effect=AssertionError("Warm browser Ask should reuse the active graph"))
                refresh = Mock(side_effect=AssertionError("Ask validates its own snapshot"))
                guard.setattr(prepared, "_database", open_cache)
                guard.setattr(ui.ENGINE, "load_repository", refresh)
                with urlopen(request, timeout=15) as response:
                    result = json.load(response)
                open_cache.assert_not_called()
                refresh.assert_not_called()
            assert result["route"] == "graph" and result["target"] == "shop.price"
            assert result["snapshot"] == entry.graph.content_fingerprint
            assert "shop.total (shop.py:2)" in result["answer"]

            source = tmp_path / "shop.py"
            original = source.read_bytes()
            original_stat = source.stat()
            source.write_bytes(original.replace(b"return 1", b"return 2").replace(b"total", b"order"))
            os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            assert source.stat().st_size == original_stat.st_size
            assert source.stat().st_mtime_ns == original_stat.st_mtime_ns
            with urlopen(request, timeout=15) as response:
                updated = json.load(response)
            assert updated["snapshot"] != result["snapshot"] and "shop.order (shop.py:2)" in updated["answer"]
            assert "shop.total" not in updated["answer"]
            assert [item["symbol"] for item in updated["sources"]] == ["shop.order"]
            assert ui.ENGINE.get_active_entry().graph.content_fingerprint == updated["snapshot"]
            assert "return 2" in ui.ENGINE.get_symbol_details("shop.price")["code_snippet"]
            payload = {"repo": entry.rel_or_display_path, "question": "How?", "symbol": "price", "top_k": 4}
            request = Request(url.replace("/api/ask", "/api/compare"), data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=15) as response:
                report = json.load(response)
            assert set(report["arms"]) == {"global_dense", "graph_hybrid"}
            assert report["snapshot"] == updated["snapshot"] and report["top_k"] == 4
            assert all("return 2" in str(arm["sources"]) for arm in report["arms"].values())

            sample = Path(__file__).parent / "fixtures" / "sample_repo"
            sample_entry = ui.ENGINE.load_repository(str(sample))
            expected = "shop.billing.make_item (shop/billing.py:5) constructs shop.models.DiscountedItem."
            for question in ("Who calls DiscountedItem?", "Callers of DiscountedItem",
                             "Who calls Discounted Item?", "Who directly calls `DiscountedItem`."):
                payload = {"repo": sample_entry.rel_or_display_path, "question": question}
                request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=15) as response:
                    constructor = json.load(response)
                assert constructor["route"] == "graph" and constructor["target"] == "shop.models.DiscountedItem"
                assert constructor["operation"] == "callers" and constructor["answer"] == expected
                assert constructor["sources"] == [
                    {"id": "G1", "symbol": "shop.billing.make_item", "file": "shop/billing.py",
                     "start": 5, "end": 5, "excerpt": "    return DiscountedItem(p)"}
                ]
                cli.main(["ask", str(sample), question, "--no-jedi"])
                assert capsys.readouterr().out.strip() == constructor["answer"]
            assert ui.ENGINE.get_symbol_details("shop.models.DiscountedItem")["callers"] == ["shop.billing.make_item"]
            provider.assert_not_called()
            preview_model.assert_not_called()

            with urlopen(url.replace("/api/ask", "/api/rag?query=checkout&symbol=shop.billing.checkout"),
                         timeout=15) as response:
                preview = json.load(response)
            assert preview["vector_source"] == "fixture"
            preview_model.assert_called_once()
        finally:
            server.shutdown()
            thread.join()


def test_mixed_impact_preserves_facts_and_only_asks_provider_for_adr(tmp_path, monkeypatch):
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag import answer, llama_embedder

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("CAG_NEO4J_URI", "")
    monkeypatch.setattr(answer, "configured_model", lambda: "gemini/test")
    model = MockEmbedding(embed_dim=3)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: SimpleNamespace(
        model=model, model_name="fixture", embed_documents=model.get_text_embedding_batch))
    details, metrics = {}, {}

    def complete(**kwargs):
        prompt = json.loads(kwargs["messages"][1]["content"])
        assert prompt["question"] == "what does the ADR require?"
        assert details["test_selectors"] == ["test_billing.py::TestCheckout::test_discount"]
        [adr] = [item for item in prompt["excerpts"] if "must finish within 200 ms" in item["text"]]
        ref = adr["id"]
        claim = {"text": "Checkout must finish within 200 ms.", "evidence_ids": [ref],
                 "quotes": {ref: "must finish within 200 ms"}}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"claims": [claim]})))])

    completion = Mock(side_effect=complete)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    fixture = Path(__file__).resolve().parents[1] / "evaluation" / "fixture"
    question = "What breaks if apply_discount changes, which tests cover it, and what does the ADR require?"
    result = answer.ask_repository(fixture, None, question, details=details, metrics=metrics, top_k=20)
    assert details["operation"] == "impact" and details["route"] == "hybrid"
    assert "billing.checkout (billing.py:6)" in result
    assert result.index("python -m pytest") < result.index("Checkout must finish within 200 ms.")
    assert any(source["id"].startswith("E") and source["file"] == "adr.md" for source in details["sources"])
    assert len(metrics["provider_calls"]) == 1

    unavailable = Mock(side_effect=ValueError("Set GEMINI_API_KEY."))
    monkeypatch.setattr(answer, "configured_model", unavailable)
    partial_metrics = {}
    partial = answer.ask_repository(fixture, None, question, metrics=partial_metrics)
    assert partial.startswith(result.partition("\n\nExplanation\n")[0])
    assert "Explanation unavailable" in partial and partial_metrics["status"] == "partial"
    completion.assert_called_once()

    async def timeout(*_):
        raise TimeoutError

    monkeypatch.setattr(answer, "configured_model", lambda: "openrouter/test")
    monkeypatch.setattr(answer, "_openrouter_answer", timeout)
    timeout_details, timeout_metrics = {}, {}
    timed_out = answer.ask_repository(fixture, None, question, details=timeout_details, metrics=timeout_metrics,
                                      top_k=20)
    assert timed_out.startswith(result.partition("\n\nExplanation\n")[0])
    assert "exceeded the request deadline" in timed_out
    assert "Checkout must finish within 200 ms." not in timed_out
    for payload in (timeout_details, timeout_metrics):
        assert payload["status"] == "partial" and payload["explanation_status"] == "provider_error"
        assert payload["claims"] == []
    assert {source["id"][0] for source in timeout_details["sources"]} == {"G", "E"}


def test_hybrid_answer_cites_adr_and_selects_only_relevant_test(tmp_path, monkeypatch):
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag import answer, llama_embedder

    (tmp_path / "billing.py").write_text("def price(): return 42\ndef checkout(): return price()\n")
    (tmp_path / "adr.md").write_text("billing.checkout must finish within 200ms.")
    (tmp_path / "test_billing.py").write_text(
        "from billing import checkout\ndef test_total(): assert checkout() == 42\n"
        "def test_other(): assert True\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("GEMINI_API_KEY", "fixture")
    monkeypatch.setenv("CAG_LLM_MODEL", "gemini/test")
    monkeypatch.setattr(answer, "find_spec", lambda name: True)
    model = MockEmbedding(embed_dim=3)
    embedder = SimpleNamespace(model_name="test", model=model, embed_documents=model.get_text_embedding_batch)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: embedder)

    def completion(**kwargs):
        evidence = json.loads(kwargs["messages"][1]["content"])["excerpts"]
        ref = next(item["id"] for item in evidence if "within 200ms" in item["text"])
        claim = {"text": "Checkout must finish within 200ms.", "evidence_ids": [ref],
                 "quotes": {ref: "within 200ms"}}
        message = SimpleNamespace(content=json.dumps({"claims": [claim]}))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    details = {}
    response = answer.ask_repository(tmp_path, "billing.price", "Which checkout constraint applies?",
                                     top_k=12, details=details)
    assert "adr.md:1-1" in response and "test_billing.py::test_total" in response
    assert "test_billing.py::test_other" not in response and details["route"] == "hybrid"

    def edit_during_generation(**kwargs):
        reply = completion(**kwargs)
        (tmp_path / "adr.md").write_text("billing.checkout must finish within 50ms.")
        return reply

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=edit_during_generation))
    with pytest.raises(ValueError, match="Repository changed during the question"):
        answer.ask_repository(tmp_path, "billing.price", "Which checkout constraint applies?", top_k=12)


def test_global_ask_reuses_index_across_questions_and_invalidates_edited_evidence(tmp_path, monkeypatch):
    import llama_index.core
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag import answer, llama_embedder

    repo = tmp_path / "shop"
    repo.mkdir()
    source = repo / "billing.py"
    source.write_bytes(b"def amount():\n    return 42\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("CAG_NEO4J_URI", "")
    monkeypatch.setattr(answer, "configured_model", lambda: "gemini/fixture")
    model = MockEmbedding(embed_dim=3)
    embedder = SimpleNamespace(model_name="fixture", model_revision="1", model=model,
                               embed_documents=model.get_text_embedding_batch)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: embedder)
    construct_index = Mock(wraps=llama_index.core.VectorStoreIndex)
    monkeypatch.setattr(llama_index.core, "VectorStoreIndex", construct_index)

    def complete(**kwargs):
        prompt = json.loads(kwargs["messages"][1]["content"])
        [excerpt] = prompt["excerpts"]
        quote = excerpt["text"].splitlines()[-1].strip()
        ref = excerpt["id"]
        claim = dict(text=quote, evidence_ids=[ref], quotes={ref: quote})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"claims": [claim]})))])

    completion = Mock(side_effect=complete)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))

    active_snapshot = prepare_repository(repo)

    def ask(question, expected_quote):
        details = {}
        response = answer.ask_repository(repo, None, question, details=details, prepared_snapshot=active_snapshot)
        assert details["route"] == "vector" and details["status"] == "answered"
        [evidence] = details["sources"]
        assert expected_quote in evidence["excerpt"]
        assert f"{expected_quote} [{evidence['id']}]" in response
        assert json.loads(completion.call_args.kwargs["messages"][1]["content"])["question"] == question
        return details

    initial = ask("How is pricing determined?", "return 42")
    warm = ask("What price is returned?", "return 42")
    assert warm["snapshot"] == initial["snapshot"] and warm["sources"] == initial["sources"]
    construct_index.assert_called_once()

    original = source.stat()
    source.write_bytes(b"def amount():\n    return 99\n")
    os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
    updated = ask("What price is returned?", "return 99")
    assert updated["snapshot"] != initial["snapshot"]
    assert "return 42" not in updated["sources"][0]["excerpt"]
    assert construct_index.call_count == 2
