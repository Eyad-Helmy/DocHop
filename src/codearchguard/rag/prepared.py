"""Persistent CLI preparation, keyed by repository inputs and exact embedding text."""
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from codearchguard.analysis.extractor import SKIP_DIRS, discover_source_roots, iter_python_files, jedi_resolver, _git_snapshot
from codearchguard.models import CodeGraph, Edge, EdgeKind, Node, NodeKind, NodeRole, SnapshotOptions
from codearchguard.rag.document import Chunk
from codearchguard.rag.ingestion import TOP_LEVEL_SKIP_DIRS, iter_markdown_files

EXTRACTION_SCHEMA = 5
CHUNK_SCHEMA = 3


def _database():
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    directory = Path(base) / "DocHop"
    directory.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(directory / "ask-v1.sqlite", timeout=30)


def repository_fingerprint(root, options=SnapshotOptions()):
    resolver = jedi_resolver(options.use_jedi)
    settings = {
        "extraction_schema": EXTRACTION_SCHEMA, "chunk_schema": CHUNK_SCHEMA,
        "jedi": resolver.__version__ if resolver else None,
        "source_roots": [p.relative_to(root).as_posix() for p in discover_source_roots(root, options.source_roots)],
        "python_excludes": sorted(SKIP_DIRS.union(options.exclude_dirs)),
        "markdown_top_level_excludes": sorted(TOP_LEVEL_SKIP_DIRS),
        "extra_excludes": sorted(set(options.exclude_dirs)), "max_chars": options.max_chars,
    }
    if not options.use_jedi:
        settings["use_jedi"] = False
    if options.source_roots is not None:
        settings["explicit_source_roots"] = options.source_roots
    if not options.include_docs:
        settings["include_docs"] = False
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    files = list(iter_python_files(root, options.exclude_dirs))
    if options.include_docs:
        files.extend(iter_markdown_files(root, options.exclude_dirs))
    for path in sorted(files):
        digest.update(os.fsencode(path.relative_to(root)) + b"\0")
        try:
            content = path.read_bytes()
        except OSError as error:
            digest.update(f"unreadable:{error.errno}".encode())
        else:
            digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def prepare_repository(repo, options=SnapshotOptions(), *, existing=None):
    root = repo.resolve()
    fingerprint = repository_fingerprint(root, options)
    if existing is not None:
        graph, _ = existing
        if (graph.repository_root == str(root) and graph.snapshot_options == options
                and graph.content_fingerprint == fingerprint
                and _git_snapshot(root) == (graph.commit_hash, graph.is_dirty)):
            return existing
    with closing(_database()) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS snapshots (root TEXT PRIMARY KEY, fingerprint TEXT, data TEXT)")
        row = db.execute("SELECT data FROM snapshots WHERE root=? AND fingerprint=?",
                         (str(root), fingerprint)).fetchone()
        if row:
            data = json.loads(row[0])
            commit, dirty = _git_snapshot(root)
            graph = CodeGraph(repository_root=str(root), commit_hash=commit, is_dirty=dirty,
                              snapshot_options=options, skipped_files=data["skipped_files"],
                              symbol_aliases=data["symbol_aliases"])
            graph.content_fingerprint = fingerprint
            for item in data["nodes"]:
                item["kind"] = NodeKind(item["kind"])
                item["roles"] = frozenset(map(NodeRole, item["roles"]))
                node = Node(**item)
                if not options.include_docs and node.kind == NodeKind.DOC_CHUNK:
                    graph.code_evidence[node.id] = node
                else:
                    graph.add_node(node)
            for item in data["edges"]:
                item["kind"] = EdgeKind(item["kind"])
                graph.add_edge(Edge(**item))
            for item in data["chunks"]:
                item["retained_lines"] = tuple(item["retained_lines"])
            return graph, [Chunk(**item) for item in data["chunks"]]

        from codearchguard.rag.pipeline import run_ingestion

        result = run_ingestion(root, **asdict(options))
        graph = result.graph
        data = {"nodes": [dict(asdict(n), roles=list(n.roles)) for records in (graph.nodes, graph.code_evidence) for n in records.values()],
                "edges": [asdict(e) for e in graph.edges],
                "chunks": [asdict(c) for c in result.chunks], "skipped_files": graph.skipped_files,
                "symbol_aliases": graph.symbol_aliases}
        if repository_fingerprint(root, options) != fingerprint or _git_snapshot(root)[0] != graph.commit_hash:
            raise ValueError("Repository changed during ingestion. Retry the question.")
        graph.content_fingerprint = fingerprint
        db.execute("INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?)",
                   (str(root), fingerprint, json.dumps(data)))
        return graph, result.chunks


def embedding_model_key(embedder):
    revision = getattr(embedder, "model_revision", None)
    return json.dumps([embedder.model_name, revision]) if revision else None


def hydrate_scope_embeddings(nodes, embedder):
    from llama_index.core.schema import MetadataMode

    if not nodes:
        return
    model = embedding_model_key(embedder)
    pending = {}
    with closing(_database()) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS vectors (model TEXT, digest TEXT, data TEXT, PRIMARY KEY(model,digest))")
        for node in nodes:
            text = node.get_content(metadata_mode=MetadataMode.EMBED)
            digest = hashlib.sha256(text.encode()).hexdigest()
            row = db.execute("SELECT data FROM vectors WHERE model=? AND digest=?",
                             (model, digest)).fetchone() if model else None
            if row:
                node.embedding = json.loads(row[0])
            else:
                pending.setdefault((digest, text), []).append(node)
        if pending:
            vectors = embedder.embed_documents([text for _, text in pending])
            for ((digest, _), matches), vector in zip(pending.items(), vectors, strict=True):
                if model:
                    db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                               (model, digest, json.dumps(vector)))
                for node in matches:
                    node.embedding = vector
