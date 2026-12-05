import sys
from types import SimpleNamespace

from codearchguard.models import CodeGraph, Node, NodeKind
from codearchguard.rag import graph_scoped_retriever as retrieval
from codearchguard.rag.doc_graph import doc_chunk_node_id
from codearchguard.rag.evidence import selection_metadata, verify_hits


def test_follow_up_fills_one_slot_outside_the_scope(monkeypatch):
    graph = CodeGraph(nodes={"shop.checkout": Node("shop.checkout", NodeKind.FUNCTION, "checkout", "shop.py")})
    scoped = [SimpleNamespace(id=f"s{i}", owner_symbol_id="shop.checkout", source_type="code") for i in range(5)]
    unrelated = SimpleNamespace(id="other", owner_symbol_id="shop.other", source_type="code")
    extra = SimpleNamespace(id="adr", owner_symbol_id="docs", source_type="markdown", text="Checkout is limited.")

    def hit(chunk, score):
        return SimpleNamespace(node=SimpleNamespace(node_id=chunk.id), score=score)

    def bm25(chunks, similarity_top_k):
        if chunks == scoped:
            return None
        assert chunks == [unrelated, extra] and similarity_top_k == 1

        def search(query):
            assert query == "What is the ADR limit?"
            return [hit(extra, 1)]

        return SimpleNamespace(retrieve=search)

    monkeypatch.setitem(sys.modules, "codearchguard.rag.llama_bm25_retriever",
                        SimpleNamespace(build_bm25_retriever=bm25))
    monkeypatch.setitem(sys.modules, "codearchguard.rag.llama_hybrid_retriever", SimpleNamespace(
        build_hybrid_retriever=lambda **_: SimpleNamespace(retrieve=lambda _: [hit(c, 1) for c in scoped])))
    monkeypatch.setattr(retrieval, "_dense_retriever", lambda *_: None)
    result = retrieval.retrieve_graph_scoped(
        "How does checkout work and what is the ADR limit?", "shop.checkout", graph,
        [*scoped, unrelated, extra], None, similarity_top_k=5, scope={"shop.checkout"},
        supplemental_query="What is the ADR limit?",
    )
    assert result.blast_radius_symbols == {"shop.checkout"}
    assert [h.node.node_id for h in result.results] == ["s0", "s1", "s2", "s3", "adr"]
    assert selection_metadata(result, result.results[-1]) == {"selection": "supplemental"}

    strict = retrieval.retrieve_graph_scoped(
        "How does checkout work?", "shop.checkout", graph, [*scoped, unrelated, extra], None,
        similarity_top_k=5, scope={"shop.checkout"},
    )
    assert [h.node.node_id for h in strict.results] == [chunk.id for chunk in scoped]
    assert not strict.supplemental_chunk_ids


def test_supplemental_excerpt_still_needs_an_exact_source_span(tmp_path):
    text = "Checkout has a latency budget."
    source = tmp_path / "adr.md"
    source.write_text(text, encoding="utf-8")
    metadata = dict(owner_symbol_id="docs", source_type="markdown", source_file="adr.md",
                    start_line=1, end_line=1)
    chunk = SimpleNamespace(id="adr", text=text, **metadata)
    graph = CodeGraph(nodes={doc_chunk_node_id(chunk): SimpleNamespace(
        file="adr.md", content=text, owner_symbol_id="docs", source_type="markdown", start_line=1, end_line=1,
    )})
    hit = SimpleNamespace(node=SimpleNamespace(node_id="adr", metadata=metadata, text=text))
    result = retrieval.GraphScopedRetrievalResult(
        "shop.checkout", "What is the ADR?", {"shop.checkout"}, 0, 1, [hit],
        supplemental_chunk_ids=frozenset({"adr"}),
    )
    assert verify_hits(tmp_path, graph, [chunk], result) == [hit]
    source.write_text("The evidence changed.", encoding="utf-8")
    assert verify_hits(tmp_path, graph, [chunk], result) == []
