"""Persistent CLI preparation, keyed by repository inputs and exact embedding text."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from codearchguard.analysis.extractor import discover_source_roots, iter_python_files, _git_snapshot
from codearchguard.models import CodeGraph, Edge, EdgeKind, Node, NodeKind, NodeRole
from codearchguard.rag.document import Chunk
from codearchguard.rag.ingestion import _should_skip_markdown_path


def _database():
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    directory = Path(base) / "DocHop"
    directory.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(directory / "ask-v1.sqlite", timeout=30)


def repository_fingerprint(root):
    digest = hashlib.sha256(b"source-lines-tests-v3")
    digest.update(json.dumps([str(p) for p in discover_source_roots(root)]).encode())
    files = list(iter_python_files(root))
    files.extend(p for p in root.rglob("*.md") if not _should_skip_markdown_path(p.relative_to(root)))
    for path in sorted(files):
        digest.update(os.fsencode(path.relative_to(root)) + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_repository(repo):
    from contextlib import closing

    root = repo.resolve()
    fingerprint = repository_fingerprint(root)
    with closing(_database()) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS snapshots (root TEXT PRIMARY KEY, fingerprint TEXT, data TEXT)")
        row = db.execute("SELECT data FROM snapshots WHERE root=? AND fingerprint=?",
                         (str(root), fingerprint)).fetchone()
        if row:
            data = json.loads(row[0])
            commit, dirty = _git_snapshot(root)
            graph = CodeGraph(repository_root=str(root), commit_hash=commit, is_dirty=dirty)
            graph.content_fingerprint = fingerprint
            for item in data["nodes"]:
                item["kind"] = NodeKind(item["kind"])
                item["roles"] = frozenset(map(NodeRole, item["roles"]))
                graph.add_node(Node(**item))
            for item in data["edges"]:
                item["kind"] = EdgeKind(item["kind"])
                graph.add_edge(Edge(**item))
            return graph, [Chunk(**item) for item in data["chunks"]]

        from codearchguard.rag.pipeline import run_ingestion

        result = run_ingestion(root)
        graph = result.graph
        data = {"nodes": [dict(asdict(n), roles=list(n.roles)) for n in graph.nodes.values()],
                "edges": [asdict(e) for e in graph.edges],
                "chunks": [asdict(c) for c in result.chunks]}
        if repository_fingerprint(root) != fingerprint:
            raise ValueError("Repository changed during ingestion. Retry the question.")
        graph.content_fingerprint = fingerprint
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?)",
                   (str(root), fingerprint, json.dumps(data)))
        return graph, result.chunks


def hydrate_scope_embeddings(nodes, embedder):
    from contextlib import closing
    from llama_index.core.schema import MetadataMode

    pending = {}
    with closing(_database()) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS vectors (model TEXT, digest TEXT, data TEXT, PRIMARY KEY(model,digest))")
        for node in nodes:
            if node.embedding is not None:
                continue
            text = node.get_content(metadata_mode=MetadataMode.EMBED)
            digest = hashlib.sha256(text.encode()).hexdigest()
            row = db.execute("SELECT data FROM vectors WHERE model=? AND digest=?",
                             (embedder.model_name, digest)).fetchone()
            if row:
                node.embedding = json.loads(row[0])
            else:
                pending.setdefault((digest, text), []).append(node)
        if pending:
            vectors = embedder.embed_documents([text for _, text in pending])
            for ((digest, _), matches), vector in zip(pending.items(), vectors, strict=True):
                db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                           (embedder.model_name, digest, json.dumps(vector)))
                for node in matches:
                    node.embedding = vector
