import asyncio
from http.server import ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import Request, urlopen

import pytest

from codearchguard.rag import comparison
from codearchguard.rag.llama_vector_index import dense_nodes
from codearchguard.rag.answer import ABSTENTION, PARTIAL_ANSWER, InvalidAnswerError
from evaluation.run import ROOT, evaluate, evaluate_ask, evidence_scores, main


@pytest.fixture
def browser_ask(monkeypatch):
    from codearchguard import cli

    spec = importlib.util.spec_from_file_location("dochop_comparison_ui", Path(cli.__file__).with_name("ui-2.py"))
    ui = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, ui)
    spec.loader.exec_module(ui)
    with ThreadingHTTPServer(("127.0.0.1", 0), ui.CodeArchGuardHTTPHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def ask(repo, question, symbol=None, *, timeout=30):
            entry = ui.ENGINE.load_repository(str(repo))
            data = json.dumps(dict(repo=entry.rel_or_display_path, question=question, symbol=symbol)).encode()
            request = Request(f"http://127.0.0.1:{server.server_port}/api/ask", data=data,
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)

        try:
            yield ask
        finally:
            server.shutdown()
            thread.join()


def test_labeled_recall_uses_file_and_evidence_and_deduplicates():
    sources = [{"file": "other.py", "excerpt": "first"}, {"file": "src\\app.py", "excerpt": "first"},
               {"file": "src/app.py", "excerpt": "first"}]
    assert evidence_scores(sources, [["src/app.py", "first"], ["src/app.py", "second"]]) == {
        "recall": 0.5, "reciprocal_rank": 0.5}
    assert evidence_scores([], []) is None


def test_retrieval_evaluation_records_impact_graph_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    impact = next(case for case in cases if case["id"] == "impact")

    def retrieve_only(*args, **kwargs):
        return {"arms": {
            name: {"sources": [], "status": "retrieval_only", "rejected_hits": 0}
            for name in ("global_dense", "graph_hybrid")
        }}

    monkeypatch.setattr(comparison, "compare_repository", retrieve_only)
    report = evaluate(tmp_path, [impact], top_k=None, embedder=None, retrieval_only=True)

    assert report["cases"][0]["graph_checks"] == {
        "callers": [impact["caller"]],
        "tests": [impact["test"]],
        "callers_correct": True,
        "tests_correct": True,
        "caller_route": "graph",
    }


def test_question_only_sample_writes_observed_outcomes(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "present-but-disabled")
    output = tmp_path / "ask.json"
    main(["--ask", "--ask-suite", "sample", "--flask", str(tmp_path / "missing"), "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["provider_mode"] == "no_credentials" and report["fresh_ask_import_process_ms"] > 0
    assert len(report["cases"]) == 4
    constructor_question, paraphrase, explanation, clarification = report["cases"]
    assert constructor_question["question"] == "Who calls DiscountedItem?"
    assert constructor_question["resolved_symbol"] == "shop.models.DiscountedItem"
    assert constructor_question["snapshot"] == report["repositories"]["sample"]["snapshot"]
    assert "shop.billing.make_item (shop/billing.py:5)" in constructor_question["answer"]
    assert constructor_question["answer"] == paraphrase["answer"]
    assert constructor_question["operation"] == paraphrase["operation"] == "callers"
    assert constructor_question["evidence"] == [
        {"id": "G1", "symbol": "shop.billing.make_item", "file": "shop/billing.py", "start": 5, "end": 5,
         "excerpt": "    return DiscountedItem(p)"}
    ]
    assert constructor_question["error"] is None
    assert explanation["operation"] == "explain" and explanation["resolved_symbol"] == "shop.billing.checkout"
    assert explanation["status"] == "error" and "GEMINI_API_KEY" in explanation["error"]["message"]
    assert clarification["status"] == "clarification" and "discount" in clarification["answer"]
    for case in report["cases"]:
        assert case["selected_symbol"] is None and case["elapsed_ms"] >= 0
        assert case["provider_call_count"] == 0 and case["provider_calls"] == []


def test_question_only_keeps_usage_and_evidence_from_a_rejected_answer(tmp_path, monkeypatch):
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag import answer, llama_embedder

    monkeypatch.setenv("CAG_LLM_MODEL", "gemini/test")
    monkeypatch.setenv("GEMINI_API_KEY", "fixture")
    monkeypatch.setattr(answer, "find_spec", lambda _: True)
    model = MockEmbedding(embed_dim=3)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: SimpleNamespace(
        model=model, model_name="fixture", embed_documents=model.get_text_embedding_batch))

    def response(claims):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"claims": claims})))],
                               usage={"prompt_tokens": 100, "completion_tokens": 8})

    completion = Mock(side_effect=[response([{"text": "Unsupported claim", "evidence_ids": ["missing"]}]), response([])])
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    questions = [dict(id=f"question-{i}", repo="fixture", question=question) for i, question in enumerate(
        ["How does checkout work?", "Why was the discount chosen?"])]

    report = evaluate_ask(tmp_path, questions, live=True)
    rejected, abstained = report["cases"]
    assert rejected["status"] == "verification_failed" and "Answer withheld" in rejected["answer"]
    assert rejected["evidence"] and rejected["error"] is None and rejected["claims"] == []
    assert rejected["model_claim_count"] == 1 and rejected["rejected_claims"]
    assert rejected["verified_hits"] == len(rejected["evidence"]) <= rejected["retrieved_hits"]
    assert json.loads(rejected["raw_model_output"])["claims"][0]["text"] == "Unsupported claim"
    assert rejected["warm_retrieval_ms"] is None and abstained["warm_retrieval_ms"] >= 0
    assert abstained["status"] == "abstained" and abstained["model_claim_count"] == 0
    assert rejected["route"] == "hybrid" and rejected["resolved_symbol"] == "billing.checkout"
    assert abstained["route"] == "vector" and abstained["resolved_symbol"] is None
    for case in report["cases"]:
        assert case["provider_call_count"] == 1
        [call] = case["provider_calls"]
        assert call["usage"]["input_tokens"] == 100 and call["usage"]["billed_tokens"] is None


@pytest.mark.parametrize("status", ["answered", "partial", "abstained", "unverified", "verification_failed", "provider_error"])
def test_verified_ranked_outcomes_in_ask_compare_and_evaluation(tmp_path, monkeypatch, capsys, status, browser_ask):
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.cli import main as cli_main
    from codearchguard.rag import answer, llama_embedder

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("CAG_NEO4J_URI", "")
    monkeypatch.setenv("CAG_LLM_MODEL", "openrouter/fixture")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(answer, "find_spec", lambda _: True)
    embedding = MockEmbedding(embed_dim=3)
    embedder = SimpleNamespace(model=embedding, model_name="fixture", embed_documents=embedding.get_text_embedding_batch)
    monkeypatch.setattr(llama_embedder, "LlamaBGEEmbedder", lambda: embedder)
    quote = "return price * 0.9"
    supported_text = "Returns price * 0.9."
    rejected_text = "Applies a 50 percent discount."
    observed_refs = []

    async def provider(model, messages):
        assert model == "openrouter/fixture"
        excerpts = json.loads(messages[1]["content"])["excerpts"]
        source = next(excerpt for excerpt in excerpts if quote in excerpt["text"])
        ref = source["id"]
        observed_refs.append(ref)
        if status == "provider_error":
            raise asyncio.TimeoutError
        good = dict(text=supported_text, evidence_ids=[ref], quotes={ref: quote})
        bad = dict(text=rejected_text, evidence_ids=[ref], quotes={ref: "return price * 0.5"})
        uncertain = dict(text="Returns 90 percent of the price.", evidence_ids=[ref], quotes={ref: quote})
        claims = {"answered": [good], "partial": [bad, good], "abstained": [],
                  "unverified": [uncertain], "verification_failed": [bad]}[status]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"claims": claims})))])

    monkeypatch.setattr(answer, "_openrouter_answer", provider)
    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    case = next(case for case in cases if case["id"] == "discount")
    case["expect_abstention"] = status == "abstained"
    repo = ROOT / case["repo"]
    details, metrics = {}, {}
    text = answer.ask_repository(repo, case["symbol"], case["question"], details=details, metrics=metrics)
    assert details["status"] == metrics["status"] == status
    assert metrics["claims"] == details["claims"]
    ask_case = evaluate_ask(tmp_path, [case], top_k=20, live=True)["cases"][0]
    compare = evaluate(tmp_path, [case], top_k=20, embedder=embedder, retrieval_only=False)
    arms = compare["cases"][0]["arms"]
    outputs = [dict(answer=text, sources=details["sources"], status=details["status"], claims=details["claims"]),
               dict(ask_case, sources=ask_case["evidence"]), *arms.values()]
    assert len(observed_refs) == len(outputs)
    for index, (outcome, ref) in enumerate(zip(outputs, observed_refs, strict=True)):
        assert outcome["status"] == status
        assert any(source["id"] == ref and quote in source["excerpt"] for source in outcome["sources"])
        assert rejected_text not in outcome["answer"]
        if status in {"answered", "partial"}:
            [claim] = outcome["claims"]
            assert claim["text"] == supported_text and claim["evidence_ids"] == [ref]
            assert f"{supported_text} [{ref}]" in outcome["answer"]
        elif status == "unverified":
            [claim] = outcome["claims"]
            assert claim["warnings"] and "Unverified claim:" in outcome["answer"]
        else:
            assert outcome["claims"] == [] and supported_text not in outcome["answer"]
        if status == "partial":
            assert outcome["answer"].startswith(PARTIAL_ANSWER)
        elif status == "abstained":
            assert outcome["answer"].startswith(ABSTENTION)
        elif status == "verification_failed":
            assert "Answer withheld" in outcome["answer"]
        elif status == "provider_error":
            assert "exceeded the request deadline" in outcome["answer"]
        if index:
            assert outcome["abstention_correct"] == (True if status in {"answered", "abstained"} else None)
    for name in arms:
        assert compare["summary"][name]["statuses"] == {status: 1}

    browser = browser_ask(repo, case["question"], case["symbol"])
    cli_main(["ask", str(repo), case["symbol"], case["question"]])
    stdout = capsys.readouterr().out.strip()
    for key in ("status", "snapshot", "claims", "sources"):
        assert browser[key] == details[key]
    assert browser["answer"] == text
    if status in {"provider_error", "verification_failed", "abstained"}:
        assert stdout.startswith(browser["answer"] + "\n\nVerified excerpts")
        for item in browser["sources"]:
            assert f"[{item['id']}] {item['file']}:{item['start']}-{item['end']}" in stdout
            assert item["excerpt"] in stdout
    else:
        assert stdout == browser["answer"]


@pytest.mark.skipif(os.environ.get("DOCHOP_REPLAY_FLASK") != "1", reason="Opt-in local BGE and Flask replay")
def test_flask_callers_and_shared_state_agree_in_cli_and_browser(tmp_path, monkeypatch, capsys, browser_ask):
    from codearchguard.cli import main as cli_main
    from codearchguard.rag import answer

    flask = ROOT.parent / "tests" / "fixtures" / "flask"
    if not (flask / "src" / "flask" / "helpers.py").exists():
        pytest.skip("Flask fixture is unavailable")
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "cache"
    monkeypatch.setenv("LOCALAPPDATA", str(cache))
    if previous_cache := os.environ.get("DOCHOP_REPLAY_CACHE"):
        database = cache / "DocHop" / "ask-v1.sqlite"
        database.parent.mkdir(parents=True)
        shutil.copyfile(Path(previous_cache) / "DocHop" / database.name, database)
    monkeypatch.setenv("CAG_NEO4J_URI", "")
    monkeypatch.setattr(answer, "configured_model", lambda: "gemini/fixture")
    case = next(case for case in json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
                if case["id"] == "flash-storage")

    def complete(**kwargs):
        excerpts = json.loads(kwargs["messages"][1]["content"])["excerpts"]
        claims = []
        for _, quote in case["gold"]:
            source = next((item for item in excerpts if quote in item["text"]), None)
            if source is None:
                continue
            ref = source["id"]
            claims.append(dict(text=quote, evidence_ids=[ref], quotes={ref: quote}))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"claims": claims})))])

    completion = Mock(side_effect=complete)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))

    question = "Who calls flash?"
    callers = browser_ask(flask, question)
    cli_main(["ask", str(flask), question])
    assert capsys.readouterr().out.strip() == callers["answer"]
    assert callers["route"] == "graph" and callers["operation"] == "callers"
    assert callers["target"] == "flask.helpers.flash" and callers["status"] == "answered"
    assert any("flash(error)" in item["excerpt"] for item in callers["sources"])
    completion.assert_not_called()
    for symbol in (None, case["symbol"]):
        storage = browser_ask(flask, case["question"], symbol, timeout=600)
        cli_main(["ask", str(flask), *([symbol] if symbol else []), case["question"]])
        assert capsys.readouterr().out.strip() == storage["answer"]
        browser_call, cli_call = completion.call_args_list[-2:]
        assert browser_call.kwargs["messages"] == cli_call.kwargs["messages"]
        assert storage["snapshot"] == callers["snapshot"]
        assert storage["status"] == "answered"
        sources = {item["id"]: item for item in storage["sources"]}
        assert len(storage["claims"]) == len(case["gold"]), (symbol, storage)
        for claim, (path, quote) in zip(storage["claims"], case["gold"], strict=True):
            [ref] = claim["evidence_ids"]
            assert claim["quotes"] == {ref: quote}
            assert quote in sources[ref]["excerpt"] and sources[ref]["file"] == path
            assert f"{quote} [{ref}]" in storage["answer"]
    assert completion.call_count == 4


@pytest.mark.parametrize("retrieval_only", [True, False])
def test_matched_comparison(tmp_path, monkeypatch, retrieval_only):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.delenv("CAG_NEO4J_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shop.py").write_text("def price(): return 42\n")
    model = SimpleNamespace(model_name="test")
    monkeypatch.setattr(comparison, "configured_model", lambda: "test-provider")
    monkeypatch.setattr(comparison, "hydrate_chunks", lambda *_: None)
    selected = []
    def result(question, chunks):
        node = dense_nodes(chunks)[0]
        return SimpleNamespace(target_symbol=None, query=question, results=[SimpleNamespace(node=node)])
    def global_search(question, chunks, embedder, k):
        selected.append(("global", embedder, k, id(chunks)))
        return result(question, chunks)
    def scoped_search(question, target, graph, chunks, embedder, k, **kwargs):
        selected.append(("scoped", embedder, k, id(chunks)))
        assert target == "shop.price"
        r = result(question, chunks)
        r.target_symbol = target
        r.blast_radius_symbols = {target}
        return r
    def generate(r, provider, *, claims_out, metrics, graph):
        assert r.target_symbol == "shop.price" and provider == "test-provider"
        if hasattr(r, "blast_radius_symbols"):
            raise InvalidAnswerError("Answer withheld: invalid quote")
        claims_out.append({"text": "Returns 42", "evidence_ids": ["E1"], "quotes": {"E1": "return 42"}})
        metrics["status"] = "answered"
        return "Returns 42 [E1]"
    generation = Mock(side_effect=generate)
    monkeypatch.setattr(comparison, "generate_answer", generation)
    monkeypatch.setattr(comparison, "retrieve_global", global_search)
    monkeypatch.setattr(comparison, "retrieve_graph_scoped", scoped_search)
    report = comparison.compare_repository(tmp_path, "price", "How?", 3, embedder=model, retrieval_only=retrieval_only)
    a, b = report["arms"].values()
    assert selected[0][1:] == selected[1][1:] and selected[0][2] == 3
    assert a["sources"] == b["sources"] and a["sources"][0]["file"] == "shop.py"
    assert report["snapshot"] and report["target"] == "shop.price"
    if retrieval_only:
        generation.assert_not_called()
        assert a["status"] == b["status"] == "retrieval_only"
    else:
        assert a["status"] == "answered" and b["status"] == "invalid_answer"
        assert a["claims"][0]["quotes"]["E1"] == "return 42"
