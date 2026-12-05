"""Small HTTP adapters for the local developer UI."""
from collections import defaultdict
from dataclasses import replace
from threading import Lock, Thread
from time import perf_counter
from urllib.parse import urlsplit
import os

from codearchguard.models import EdgeKind, INVOCATION_EDGES
from codearchguard.analysis.test_selection import format_pytest_instruction
from codearchguard.rag.router import QueryClarification


def loopback(authority):
    try:
        url = urlsplit("//" + authority)
        return (url.hostname in {"localhost", "127.0.0.1", "::1"} and url.username is None
                and not url.path and not url.query and not url.fragment and url.port != 0)
    except ValueError:
        return False


def provider_info():
    model = os.environ.get("CAG_LLM_MODEL", "gemini/gemini-flash-latest").strip()
    provider = model.partition("/")[0]
    key = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}.get(provider)
    return {"model": model, "provider": provider, "key_present": bool(key and os.getenv(key, "").strip())}


class Readiness:
    def __init__(self):
        self.lock = Lock()
        self.stages = {name: ("pending", 0, 0) for name in ("model", "provider", "snapshot", "index")}
        self.chunks = None
        self.index_lock = Lock()
        self.enabled = False
        self.first = True

    def state(self, ask=False):
        with self.lock:
            stages = {key: {"state": state, "elapsed_ms": round(
                (perf_counter() - started) * 1000 if state == "running" else elapsed, 2)}
                for key, (state, started, elapsed) in self.stages.items()}
            cold = ask and self.first and self.enabled and any(
                stage["state"] in {"pending", "running"} for stage in stages.values())
            if ask:
                self.first = False
            return stages, cold

    def launch(self, name, job, chunks=None):
        def worker():
            start = perf_counter()
            with self.lock:
                if chunks is not None and self.chunks is not chunks:
                    return
                self.stages[name] = ("running", start, 0)
            try:
                job()
                state = "done"
            except Exception:
                state = "failed"
            with self.lock:
                if chunks is None or self.chunks is chunks:
                    self.stages[name] = (state, start, (perf_counter() - start) * 1000)
        Thread(target=worker, daemon=True).start()

    def warm_index(self, chunks):
        with self.lock:
            if not self.enabled or self.chunks is chunks:
                return
            self.chunks = chunks
            self.stages["index"] = ("pending", 0, 0)

        def build():
            from codearchguard.rag.answer import load_ask_embedder
            from codearchguard.rag.graph_scoped_retriever import _global_index_for_snapshot
            with self.index_lock:
                if chunks and self.chunks is chunks:
                    _global_index_for_snapshot(chunks, load_ask_embedder())
        self.launch("index", build, chunks)

    def start(self, engine):
        from codearchguard.rag.answer import load_ask_embedder
        from importlib import import_module
        self.enabled = True
        self.launch("model", load_ask_embedder)
        self.launch("provider", lambda: import_module(
            "openai" if provider_info()["provider"] == "openrouter" else "litellm"))
        self.launch("snapshot", lambda: engine.get_active_entry(refresh=False))


def snapshot_options(query, current):
    changes = {}
    for key in ("include_docs", "use_jedi"):
        if key in query:
            if query[key][0] not in {"true", "false"}:
                raise ValueError(f"Invalid {key}.")
            changes[key] = query[key][0] == "true"
    for key in ("source_roots", "exclude_dirs"):
        if key in query:
            values = tuple(v for v in query[key] if v)
            changes[key] = values or (None if key == "source_roots" else ())
    if "max_chars" in query:
        changes["max_chars"] = int(query["max_chars"][0])
    return replace(current, **changes)


def ask_options(body):
    route = body.get("route", "auto")
    if route not in {"auto", "graph", "hybrid", "vector"}:
        raise ValueError("Unknown route.")
    options = dict(route_mode=route, expected_snapshot=body.get("snapshot"))
    for key, default in (("clarify", True), ("include_containers", True)):
        value = body.get(key, default)
        if type(value) is not bool:
            raise ValueError(f"{key} must be boolean.")
        options[key] = value
    for key, minimum, maximum in (("top_k", 1, 10), ("max_hops", 0, None)):
        if key in body and body[key] is not None:
            value = body[key]
            if type(value) is not int or value < minimum or (maximum and value > maximum):
                raise ValueError(f"Invalid {key}.")
            options[key] = value
    uri = body.get("neo4j_uri")
    if uri:
        parts = urlsplit(uri)
        if (parts.scheme not in {"bolt", "neo4j", "neo4j+s", "bolt+s", "bolt+ssc", "neo4j+ssc"}
                or parts.username is not None or parts.query or parts.fragment or not parts.hostname
                or (not loopback(parts.netloc) and uri != os.getenv("CAG_NEO4J_URI"))):
            raise ValueError("Use a loopback Neo4j URI or the server-configured URI.")
    return dict(options, neo4j_uri=uri, neo4j_user=body.get("neo4j_user"))


def ask(entry, body, warmup, started):
    from codearchguard.rag.answer import ask_repository, InvalidAnswerError
    stages, cold = warmup
    result = dict(clarification_skipped=False, clarification_message=None, candidates=[],
                  cold=cold, warmup=stages)
    metrics = {}
    try:
        result["answer"] = ask_repository(entry.repo_path, body.get("symbol") or None, body["question"],
            details=result, metrics=metrics, snapshot_options=entry.graph.snapshot_options,
            prepared_snapshot=(entry.graph, entry.chunks), **ask_options(body))
    except QueryClarification as exc:
        result.update(status="clarification", answer=str(exc), error=str(exc),
                      clarification_message=str(exc), candidates=exc.candidates)
    except InvalidAnswerError as exc:
        result.update(status="invalid_answer", answer=str(exc).splitlines()[0])
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        result.update(status="error", answer=str(exc), error=str(exc))
    for key in ("provider_calls", "rejected_claims", "claim_warnings"):
        result[key] = metrics.get(key, [])
    for key in ("raw_answer", "retrieved_hits", "verified_hits", "model_claim_count", "scoped_chunk_count"):
        result[key] = metrics.get(key)
    if result.get("route") == "vector":
        result["scoped_chunk_count"] = None
    if "test_selectors" in result:
        result["pytest_instruction"] = format_pytest_instruction(result["test_selectors"])
    result["timings_ms"] = metrics.get("timings_ms", {})
    result["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
    return result


def neighborhood(graph, symbol, hops, limit):
    if symbol not in graph.nodes or hops not in (1, 2) or not 1 <= limit <= 150:
        raise ValueError("Choose a known symbol, 1–2 hops and 1–150 nodes.")
    adjacent = defaultdict(set)
    edges = []
    for e in graph.edges:
        if e.kind in INVOCATION_EDGES or e.kind in {EdgeKind.IMPORTS, EdgeKind.INHERITS}:
            if e.src in graph.nodes and e.dst in graph.nodes:
                adjacent[e.src].add(e.dst)
                adjacent[e.dst].add(e.src)
                edges.append((e.src, e.dst, "Calls" if e.kind in INVOCATION_EDGES else e.kind.value.title()))
    selected = [symbol]
    frontier = {symbol}
    for _ in range(hops):
        neighbors = sorted({n for s in frontier for n in adjacent[s]} - set(selected))
        frontier = set(neighbors[:limit-len(selected)])
        selected.extend(sorted(frontier))
    visible = set(selected)
    return {"nodes": selected, "edges": sorted(set(e for e in edges if e[0] in visible and e[1] in visible))}

