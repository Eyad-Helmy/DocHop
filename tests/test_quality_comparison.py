from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from codearchguard.rag import comparison
from codearchguard.rag.answer import InvalidAnswerError
from evaluation.run import evidence_scores


def test_labeled_recall_uses_file_and_evidence_and_deduplicates():
    sources = [{"file": "other.py", "excerpt": "first"}, {"file": "src\\app.py", "excerpt": "first"},
               {"file": "src/app.py", "excerpt": "first"}]
    assert evidence_scores(sources, [["src/app.py", "first"], ["src/app.py", "second"]]) == {
        "recall": 0.5, "reciprocal_rank": 0.5}
    assert evidence_scores([], []) is None


@pytest.mark.parametrize("retrieval_only", [True, False])
def test_matched_comparison(tmp_path, monkeypatch, retrieval_only):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.delenv("CAG_NEO4J_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shop.py").write_text("def price(): return 42\n")
    model = SimpleNamespace(model_name="test")
    monkeypatch.setattr(comparison, "configured_model", lambda: "test-provider")
    monkeypatch.setattr(comparison, "hydrate_scope_embeddings", lambda *_: None)
    selected = []
    def result(question, chunks):
        node = comparison.dense_nodes(chunks)[0]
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
