"""Regressions for the snapshot shared by Ask, comparison and the explorer."""
from types import SimpleNamespace

import pytest

from codearchguard.rag.answer import ask_repository
from codearchguard.rag.evidence import verify_hits
from codearchguard.rag.llama_vector_index import dense_nodes
from codearchguard.rag.prepared import prepare_repository
from codearchguard.models import SnapshotOptions


@pytest.mark.parametrize("newline", [b"\r\n", b"\n", b"\r"])
def test_physical_source_lines_survive_cache_and_verification(tmp_path, monkeypatch, newline):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    lines = ["# coding: latin-1", "\f", "def price():", '    """café"""',
             "    amount = 40", "    return amount + 2"]
    (tmp_path / "billing.py").write_bytes(newline.join(line.encode("latin-1") for line in lines))
    (tmp_path / "bad.py").write_bytes(b"def broken(")
    (tmp_path / "bad.md").write_bytes(b"\xff")
    for _ in range(2):
        graph, chunks = prepare_repository(tmp_path)
        assert graph.nodes["billing"].end_line == 6
        assert set(graph.skipped_files) == {"bad.py", "bad.md"}
        code = next(c for c in chunks if c.source_type == "code")
        assert code.retained_lines == (3, 5, 6)
        assert code.text == "def price():\n    amount = 40\n    return amount + 2"
        assert {c.text for c in chunks if c.source_type == "docstring"} == {"café"}
        hits = [SimpleNamespace(node=node) for node in dense_nodes(chunks)]
        assert verify_hits(tmp_path, graph, chunks, SimpleNamespace(results=hits)) == hits


def test_ask_switches_jedi_mode_and_reads_edit(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    path = tmp_path / "shop.py"
    path.write_text("class Base:\n    def price(self): return 1\n"
                    "class Child(Base):\n    def bill(self): return self.price()\n")
    def ask(use_jedi):
        details = {}
        answer = ask_repository(tmp_path, None, "Who calls price?", details=details,
                                snapshot_options=SnapshotOptions(use_jedi=use_jedi))
        return answer, details["snapshot"]

    disabled, off = ask(False)
    assert "No direct callers" in disabled
    enabled, on = ask(True)
    assert enabled == "shop.Child.bill (shop.py:4)" and on != off
    assert ask(False) == (disabled, off)
    path.write_text(path.read_text().replace("bill(self)", "cart(self)"))
    edited, latest = ask(True)
    assert edited == "shop.Child.cart (shop.py:4)" and latest != on


def test_root_exclusions_chunk_size_and_schema_invalidate_snapshot(tmp_path, monkeypatch):
    from codearchguard.rag import prepared

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    package = tmp_path / "backend"
    package.mkdir()
    (package / "shop.py").write_text("def price(): return 42")
    (tmp_path / "guide.md").write_text("First sentence. Second sentence.")
    graph, _ = prepare_repository(tmp_path)
    assert "backend.shop.price" in graph.nodes
    rooted, _ = prepare_repository(tmp_path, SnapshotOptions(source_roots=("backend",)))
    assert rooted.content_fingerprint != graph.content_fingerprint and "shop.price" in rooted.nodes
    excluded, _ = prepare_repository(tmp_path, SnapshotOptions(exclude_dirs=("backend",)))
    assert excluded.content_fingerprint != graph.content_fingerprint and "backend.shop.price" not in excluded.nodes
    options = SnapshotOptions(max_chars=16)
    short, chunks = prepare_repository(tmp_path, options)
    assert short.content_fingerprint != graph.content_fingerprint
    assert len([c for c in chunks if c.source_type == "markdown"]) == 2
    monkeypatch.setattr(prepared, "CHUNK_SCHEMA", prepared.CHUNK_SCHEMA + 1)
    upgraded, _ = prepare_repository(tmp_path, options)
    assert upgraded.content_fingerprint != short.content_fingerprint


def test_form_feed_and_inline_docstring_keep_executable_body(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    (tmp_path / "app.py").write_bytes(b'\f\ndef f():\n    return 42\n'
                                     b'def g(): "doc"; return f()\n')
    _, chunks = prepare_repository(tmp_path)
    functions = {c.owner_symbol_id: c for c in chunks if c.source_type == "code"}
    assert functions["app.f"].text == "def f():\n    return 42"
    assert functions["app.f"].retained_lines == (2, 3)
    assert functions["app.g"].text == 'def g(): "doc"; return f()'


def test_saved_index_and_in_memory_vectors_require_matching_revision_and_text(tmp_path, monkeypatch):
    from llama_index.core.embeddings import MockEmbedding
    from codearchguard.rag.llama_vector_index import build_vector_index, load_vector_index

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    (tmp_path / "app.py").write_text("def f(): return 42")
    _, chunks = prepare_repository(tmp_path)
    model = MockEmbedding(embed_dim=3)
    embedder = SimpleNamespace(model=model, model_name="fixture", model_revision="v1",
                               embed_documents=model.get_text_embedding_batch)
    directory = tmp_path / "index"
    build_vector_index(chunks, embedder, directory)
    assert dense_nodes(chunks, embedder)[0].embedding is not None
    load_vector_index(chunks, embedder, directory)
    embedder.model_revision = "v2"
    assert dense_nodes(chunks, embedder)[0].embedding is None
    with pytest.raises(ValueError, match="outdated"):
        load_vector_index(chunks, embedder, directory)
    embedder.model_revision = "v1"
    chunks[0].text = "def f(): return 99"
    assert dense_nodes(chunks, embedder)[0].embedding is None
    with pytest.raises(ValueError, match="outdated"):
        load_vector_index(chunks, embedder, directory)
