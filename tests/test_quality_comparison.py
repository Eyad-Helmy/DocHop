import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from codearchguard.rag import comparison
from codearchguard.rag.llama_vector_index import dense_nodes
from codearchguard.rag.answer import InvalidAnswerError
from evaluation.run import ROOT, evaluate, evaluate_ask, evidence_scores, main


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
    assert rejected["status"] == "invalid_answer" and rejected["answer"] is None
    assert rejected["evidence"] and rejected["error"]["type"] == "InvalidAnswerError"
    assert rejected["warm_retrieval_ms"] is None and abstained["warm_retrieval_ms"] >= 0
    assert abstained["status"] == "abstained"
    assert rejected["route"] == "hybrid" and rejected["resolved_symbol"] == "billing.checkout"
    assert abstained["route"] == "vector" and abstained["resolved_symbol"] is None
    for case in report["cases"]:
        assert case["provider_call_count"] == 1
        [call] = case["provider_calls"]
        assert call["usage"]["input_tokens"] == 100 and call["usage"]["billed_tokens"] is None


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
    def generate(r, provider, *, claims_out):
        assert r.target_symbol == "shop.price" and provider == "test-provider"
        if hasattr(r, "blast_radius_symbols"):
            raise InvalidAnswerError("Answer withheld: invalid quote")
        claims_out.append({"text": "Returns 42", "evidence_ids": ["E1"], "quotes": {"E1": "return 42"}})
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
