"""Replay CLI and browser Ask and isolate the effects of scope and ranker."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from unittest.mock import patch
from urllib.parse import urlencode

from dotenv import load_dotenv

from evaluation.browser_latency import load_ui, request
from evaluation.run import ROOT, ask_workload, evidence_scores, validate_flask


def cli_ask(repo, question):
    from codearchguard.cli import main

    out, err = StringIO(), StringIO()
    started = perf_counter()
    with redirect_stdout(out), redirect_stderr(err):
        exit_code = 0
        try:
            main(["ask", str(repo), question, "--show-route"])
        except SystemExit as error:
            exit_code = error.code
    return dict(stdout=out.getvalue(), stderr=err.getvalue(), exit_code=exit_code,
                elapsed_ms=round((perf_counter() - started) * 1000, 2))


def surface_replay(repos, cases, ask_results):
    ui = load_ui()
    server = ui.ThreadingHTTPServer(("127.0.0.1", 0), ui.CodeArchGuardHTTPHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    results = []
    try:
        for name, repo in repos.items():
            overview, loaded = request(port, "/api/analyze?" + urlencode({"repo": str(repo)}))
            if loaded["status"] != 200:
                raise RuntimeError(overview)
            for case in (item for item in cases if item["repo"] == name):
                payload = {"repo": overview["repo_path"], "symbol": "", "question": case["question"]}
                baseline = ask_results[case["id"]]
                repeats = 5 if baseline["route"] == "graph" else 1
                browser = []
                for _ in range(repeats):
                    body, http = request(port, "/api/ask", payload)
                    browser.append(dict(body=body, http=http))
                cli = cli_ask(repo, case["question"])
                results.append(dict(case=case["id"], route=baseline["route"], cli=cli, browser=browser))
                print(case["id"], cli["exit_code"], browser[0]["http"]["status"], flush=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    return results


def retrieval_ablation(repos, cases, *, model=None):
    from codearchguard.analysis.dependencies import compute_explanation_scope
    from codearchguard.rag.answer import EXCERPT_LIMIT, InvalidAnswerError, generate_answer, load_ask_embedder
    from codearchguard.rag.evidence import check_snapshot, verify_hits
    from codearchguard.rag.graph_scoped_retriever import (
        DEFAULT_TOP_K, GlobalRetrievalResult, _dense_retriever, filter_chunks_by_blast_radius,
    )
    from codearchguard.rag.llama_bm25_retriever import build_bm25_retriever
    from codearchguard.rag.llama_hybrid_retriever import build_hybrid_retriever
    from codearchguard.rag.llama_vector_index import hydrate_chunks
    from codearchguard.rag.prepared import prepare_repository
    from codearchguard.rag.router import is_explanation

    embedder = load_ask_embedder()
    results = []
    for name in ("fixture", "flask"):
        graph, chunks = prepare_repository(repos[name])
        hydrate_chunks(chunks, embedder)
        for case in (item for item in cases if item["repo"] == name):
            question, target = case["question"], case["symbol"]
            scope = compute_explanation_scope(graph, target) if is_explanation(question) else None
            _, scoped = filter_chunks_by_blast_radius(chunks, graph, target, scope=scope)
            arms = {}
            for candidate_name, candidates in (("global", chunks), ("scoped", scoped)):
                k = min(DEFAULT_TOP_K, len(candidates))
                for hybrid in (False, True):
                    mode = candidate_name + ("_hybrid" if hybrid else "_dense")
                    timings = []
                    for _ in range(3):
                        started = perf_counter()
                        ranker = _dense_retriever(candidates, embedder, k, True)
                        if hybrid:
                            bm25 = build_bm25_retriever(chunks=candidates, similarity_top_k=k)
                            ranker = build_hybrid_retriever(vector_retriever=ranker, bm25_retriever=bm25,
                                                            similarity_top_k=k)
                        hits = ranker.retrieve(question)
                        timings.append(round((perf_counter() - started) * 1000, 2))
                    result = GlobalRetrievalResult(question, hits, target)
                    result.results = verify_hits(repos[name], graph, chunks, result)
                    sources = [dict(file=hit.node.metadata["source_file"], excerpt=hit.node.text[:EXCERPT_LIMIT],
                                    start=hit.node.metadata["start_line"], end=hit.node.metadata["end_line"])
                               for hit in result.results]
                    arms[mode] = dict(timings_ms=timings, scores=evidence_scores(sources, case["gold"]),
                                      rejected_hits=len(hits) - len(sources), candidate_count=len(candidates))
                    if model is not None:
                        metrics, claims = {}, []
                        started = perf_counter()
                        try:
                            answer = generate_answer(result, model, claims_out=claims, metrics=metrics, graph=graph)
                        except InvalidAnswerError as error:
                            answer = str(error)
                        arms[mode].update(answer=answer, claims=claims, sources=sources,
                                          status=metrics["status"], raw_model_output=metrics.get("raw_answer"),
                                          rejected_claims=metrics.get("rejected_claims", []),
                                          claim_warnings=metrics.get("claim_warnings", []),
                                          provider_calls=metrics.get("provider_calls", []),
                                          generation_ms=round((perf_counter() - started) * 1000, 2))
            check_snapshot(repos[name], graph)
            results.append(dict(case=case["id"], arms=arms))
            print("ablation", case["id"], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--live-ablation-only", action="store_true",
                        help="Generate each ablation answer live, reusing the configured application cache")
    args = parser.parse_args()
    ask = json.loads(args.ask.read_text(encoding="utf-8"))
    repos = {"sample": ROOT.parent / "tests/fixtures/sample_repo", "fixture": ROOT / "fixture",
             "flask": ROOT.parent / "tests/fixtures/flask"}
    validate_flask(repos["flask"])
    labeled = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    cases = ask_workload("baseline", labeled) + ask_workload("held-out", labeled)
    load_dotenv(ROOT.parent / ".env", override=False)
    os.environ.update(CAG_LLM_MODEL=ask["model"], CAG_NEO4J_URI="")
    if args.live_ablation_only:
        from codearchguard.rag.answer import configured_model

        model = configured_model()
        report = {"model": model, "retrieval_ablation": retrieval_ablation(repos, labeled, model=model)}
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    with TemporaryDirectory(prefix="dochop-release-") as cache, patch.dict(os.environ, LOCALAPPDATA=cache):
        started = perf_counter()
        fresh = subprocess.run([sys.executable, "-m", "codearchguard.cli", "ask", str(repos["sample"]),
                                cases[0]["question"]], capture_output=True, text=True)
        report = {"fresh_cli": {"elapsed_ms": round((perf_counter() - started) * 1000, 2),
                                "stdout": fresh.stdout, "stderr": fresh.stderr, "exit_code": fresh.returncode}}
        report["surfaces"] = surface_replay(repos, cases, {item["case"]: item for item in ask["cases"]})
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["retrieval_ablation"] = retrieval_ablation(repos, labeled)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
