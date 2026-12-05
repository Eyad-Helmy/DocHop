"""Replay the browser's HTTP Ask workload with local BGE and an offline completion."""

import argparse
from contextlib import nullcontext
from functools import wraps
import hashlib
from http.client import HTTPConnection
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import PathFinder
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory, gettempdir
from threading import Event, Thread, current_thread
from time import perf_counter
from urllib.parse import urlencode


PROJECT = Path(__file__).resolve().parents[1]
CASE = next(case for case in json.loads((PROJECT / "evaluation/cases.json").read_text())
            if case["id"] == "flash-storage")
START = perf_counter()
SPANS = []
COMPLETIONS = []
BLOCKED_NETWORK = []


def now():
    return round((perf_counter() - START) * 1000, 2)


def instrument(module, function, label=None):
    original = getattr(module, function)

    @wraps(original)
    def measured(*args, **kwargs):
        start = now()
        try:
            return original(*args, **kwargs)
        finally:
            SPANS.append({"stage": label or function, "thread": current_thread().name,
                          "start_ms": start, "end_ms": now()})

    setattr(module, function, measured)


def completion(*, model, messages, **kwargs):
    prompt = json.loads(messages[-1]["content"])
    claims = []
    if prompt["question"] == CASE["question"]:
        for _, fragment in CASE["gold"]:
            for excerpt in prompt["excerpts"]:
                if fragment in excerpt["text"]:
                    ref = excerpt["id"]
                    claims.append({"text": fragment, "evidence_ids": [ref], "quotes": {ref: fragment}})
                    break
    COMPLETIONS.append({"at_ms": now(), "claim_count": len(claims)})
    return {"model": model, "choices": [{"message": {"content": json.dumps({"claims": claims})}}]}


class CompletionLoader(Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        start = now()
        try:
            self.loader.exec_module(module)
            if module.__name__ == "litellm":
                module.completion = completion
            else:
                instrument(module.LlamaBGEEmbedder, "__init__", "model_initialization")
                instrument(module.LlamaBGEEmbedder, "embed_documents")
        finally:
            SPANS.append({"stage": f"import_{module.__name__}", "thread": current_thread().name,
                          "start_ms": start, "end_ms": now()})


class CompletionFinder(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in {"litellm", "codearchguard.rag.llama_embedder"}:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None:
            spec.loader = CompletionLoader(spec.loader)
        return spec


def block_external_network(event, args):
    if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex"}:
        host = args[0]
    elif event in {"socket.connect", "socket.sendto"}:
        host = args[1][0] if isinstance(args[1], tuple) else None
    else:
        return
    if host not in {"127.0.0.1", "::1", "localhost", None}:
        BLOCKED_NETWORK.append(event)
        raise PermissionError("Offline benchmark permits loopback only.")


def configure_offline(cache):
    from platformdirs import user_cache_dir

    os.environ.setdefault("LLAMA_INDEX_CACHE_DIR", user_cache_dir("llama_index"))
    os.environ.update(LOCALAPPDATA=cache, PYTHON_DOTENV_DISABLED="1", CAG_NEO4J_URI="",
                      CAG_LLM_MODEL="gemini/offline-flash-fixture", GEMINI_API_KEY="offline",
                      OPENROUTER_API_KEY="", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_TELEMETRY="False")
    if "litellm" in sys.modules:
        raise RuntimeError("Start the benchmark in a fresh process.")
    sys.meta_path.insert(0, CompletionFinder())
    sys.addaudithook(block_external_network)


def load_ui():
    spec = spec_from_file_location("benchmark_dochop_ui", PROJECT / "src/codearchguard/ui-2.py")
    ui = module_from_spec(spec)
    sys.modules[spec.name] = ui
    spec.loader.exec_module(ui)
    return ui


def trace_ui(ui):
    from codearchguard.rag import evidence, graph_scoped_retriever, prepared

    instrument(ui.ui_support.Readiness, "start", "startup_warmup")
    instrument(ui, "prepare_repository", "load_preparation")
    instrument(prepared, "prepare_repository", "ask_preparation")
    instrument(ui.DemoEngine, "load_repository")
    instrument(ui.DemoEngine, "get_active_entry")
    instrument(ui.DemoEngine, "serialize_repo_overview")
    instrument(prepared, "repository_fingerprint", "preparation_fingerprint")
    instrument(prepared, "_git_snapshot", "preparation_git")
    instrument(evidence, "repository_fingerprint", "verification_fingerprint")
    instrument(evidence, "_git_snapshot", "verification_git")
    instrument(evidence, "check_snapshot")
    instrument(evidence, "verify_hits")
    instrument(prepared, "hydrate_scope_embeddings")
    if hasattr(graph_scoped_retriever, "_global_index_for_snapshot"):
        instrument(graph_scoped_retriever, "_dense_index", "dense_index_build")
        instrument(graph_scoped_retriever, "_global_index_for_snapshot", "global_index_lookup")
    else:
        instrument(graph_scoped_retriever, "_dense_retriever", "dense_index_build")


def request(port, path, body=None, timeout=900):
    start = now()
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        first_byte = now()
        raw = response.read()
        read = now()
        data = json.loads(raw) if response.getheader("Content-Type").startswith("application/json") else {}
        end = now()
        return data, {"path": path, "status": response.status, "bytes": len(raw), "start_ms": start,
                      "headers_ms": first_byte, "body_read_ms": read, "end_ms": end,
                      "total_ms": round(end - start, 2)}
    finally:
        connection.close()


def quote_matches(response):
    return [
        {"file": filename, "quote": quote,
         "source_ids": [source["id"] for source in response.get("sources", [])
                        if source["file"].replace("\\", "/") == filename and quote in source["excerpt"]]}
        for filename, quote in CASE["gold"]
    ]


def replay(ui, flask):
    from evaluation.run import validate_flask

    validate_flask(flask)
    ready = Event()
    bound = {}
    server_class = ui.ThreadingHTTPServer

    def bind(address, handler):
        server = server_class(address, handler)
        bound.update(server=server, ready_ms=now())
        ready.set()
        return server

    ui.ThreadingHTTPServer = bind
    start_server = now()
    server_thread = Thread(target=ui.main, kwargs={"port": 0, "open_browser": False}, daemon=True)
    server_thread.start()
    if not ready.wait(10):
        raise RuntimeError("UI server did not bind to loopback.")
    server = bound["server"]
    port = server.server_port
    try:
        _, page = request(port, "/")
        loads = []

        def load(repo):
            data, analyze = request(port, "/api/analyze?" + urlencode({"repo": str(repo)}), timeout=300)
            record = {"http": analyze, "overview": {key: data.get(key) for key in
                      ("repo_path", "snapshot", "load_time_ms", "default_symbol", "counts")}}
            loads.append(record)
            if analyze["status"] != 200:
                raise RuntimeError(data.get("error"))
            if data["default_symbol"]:
                _, record["default_symbol_http"] = request(
                    port, "/api/symbol?" + urlencode({"id": data["default_symbol"]}))
            return data

        load("tests/fixtures/sample_repo")
        active = load(flask)
        input_end = now()
        asks = []
        for index, question in enumerate(["Who calls flash?"] * 6 + [CASE["question"]] * 2, 1):
            payload = {"question": question, "symbol": "", "repo": active["repo_path"]}
            response, http = request(port, "/api/ask", payload)
            if http["status"] == 200 and response.get("snapshot") != active["snapshot"]:
                active = load(active["repo_path"])
            asks.append({"number": index, "request": payload, "http": http, "response": response,
                         "exceeds_browser_deadline": http["body_read_ms"] - http["start_ms"] >= 90_000,
                         "gold_quotes": quote_matches(response) if question == CASE["question"] else None,
                         "browser_snapshot_matches": response.get("snapshot") == active["snapshot"],
                         "total_with_snapshot_refresh_ms": round(now() - http["start_ms"], 2)})
            print(f'Ask {index} {http["status"]} {http["total_ms"]} ms', flush=True)
        return {"server_start_ms": start_server, "server_socket_ready_ms": bound["ready_ms"], "page": page,
                "loads": loads, "ready_to_ask_ms": input_end, "asks": asks}
    finally:
        server.shutdown()
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flask", type=Path, default=Path("tests/fixtures/flask"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, help="Use this cache directory. A replay requires a new directory.")
    parser.add_argument("--serve", action="store_true", help="Keep the offline loopback UI open instead of replaying.")
    args = parser.parse_args()
    if not args.serve and args.output is None:
        parser.error("--output is required for a replay")
    if args.serve:
        cache = args.cache or Path(gettempdir()) / "dochop-offline-browser-demo"
        configure_offline(str(cache.resolve()))
        load_ui().main(open_browser=False)
        return
    cache_context = TemporaryDirectory(prefix="dochop-browser-evaluation-") if args.cache is None else nullcontext(
        str(args.cache.resolve()))
    if args.cache is not None:
        args.cache.mkdir()
    with cache_context as cache:
        configure_offline(cache)
        started_import = now()
        ui = load_ui()
        finished_import = now()
        trace_ui(ui)
        report = replay(ui, args.flask)
        report.update(python=sys.version.split()[0], platform=platform.platform(),
                      packages={name: version(name) for name in ("torch", "sentence-transformers", "litellm")},
                      source_digest={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in (PROJECT / "src/codearchguard/ui-2.py",
                                                  PROJECT / "src/codearchguard/rag/answer.py",
                                                  PROJECT / "src/codearchguard/rag/graph_scoped_retriever.py",
                                                  PROJECT / "src/codearchguard/rag/prepared.py")},
                      ui_import_ms=round(finished_import - started_import, 2),
                      stage_spans=sorted(SPANS, key=lambda span: span["start_ms"]),
                      local_completion_calls=COMPLETIONS, live_completion_calls=0,
                      blocked_network_events=BLOCKED_NETWORK)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
