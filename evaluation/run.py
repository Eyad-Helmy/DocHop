"""Measure Phase 3 question-only Ask or compare retrieval with a supplied symbol."""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from codearchguard.analysis.dependencies import direct_callers
from codearchguard.analysis.test_selection import targeted_tests
from codearchguard.rag.answer import EXCERPT_LIMIT, InvalidAnswerError, ask_repository
from codearchguard.rag.router import QueryClarification
from codearchguard.rag.prepared import prepare_repository
from codearchguard.rag.router import plan_query

ROOT = Path(__file__).resolve().parent
FLASK_REVISION = "49943b5a94413a530761350f04e896f76e8d620e"


def evidence_scores(sources, gold):
    if not gold:
        return None
    matches = [
        [i for i, (path, quote) in enumerate(gold)
         if src["file"].replace("\\", "/") == path and quote in src["excerpt"]]
        for src in sources
    ]
    first = next((rank for rank, labels in enumerate(matches, 1) if labels), None)
    return {"recall": len({i for labels in matches for i in labels}) / len(gold),
            "reciprocal_rank": 1 / first if first else 0.0}


def abstention_correct(status, expected):
    if expected is None or status not in {"answered", "abstained", "no_evidence"}:
        return None
    return (status in {"abstained", "no_evidence"}) == expected


def validate_flask(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    if (not path.is_dir() or Path(git("rev-parse", "--show-toplevel")).resolve() != path.resolve()
            or git("rev-parse", "HEAD") != FLASK_REVISION or git("status", "--porcelain")):
        raise ValueError("Use the clean Flask submodule at " + FLASK_REVISION)


def check_labels(flask, cases):
    checks = {}
    for name, repo in (("fixture", ROOT / "fixture"), ("flask", flask)):
        graph, chunks = prepare_repository(repo)
        repo_cases = [case for case in cases if case["repo"] == name]
        checks[name] = {"revision": graph.commit_hash, "snapshot": graph.content_fingerprint,
                        "questions": len(repo_cases), "verified_anchors": 0}
        for case in repo_cases:
            if case["symbol"] not in graph.nodes:
                raise ValueError(f"Unknown benchmark symbol in {case['id']}")
            for path, quote in case["gold"]:
                if not any(c.source_file.replace("\\", "/") == path and quote in c.text[:EXCERPT_LIMIT]
                           for c in chunks):
                    raise ValueError(f"Missing gold fragment in {case['id']}: {path}")
                checks[name]["verified_anchors"] += 1
    return checks


def evaluate(flask, cases, top_k, embedder, retrieval_only):
    from codearchguard.rag.comparison import compare_repository
    from codearchguard.rag.graph_scoped_retriever import DEFAULT_TOP_K, compute_graph_blast_radius

    top_k = DEFAULT_TOP_K if top_k is None else top_k
    results = []
    for case in cases:
        repo = ROOT / "fixture" if case["repo"] == "fixture" else flask
        item = compare_repository(repo, case["symbol"], case["question"], top_k,
                                  embedder=embedder, retrieval_only=retrieval_only)
        item.update(case=case["id"], repository=case["repo"], gold=case["gold"],
                    expected_abstention=case.get("expect_abstention", False))
        for arm in item["arms"].values():
            arm["scores"] = evidence_scores(arm["sources"], case["gold"])
            arm["abstention_correct"] = abstention_correct(arm["status"], item["expected_abstention"])
        if "caller" in case:
            graph, _ = prepare_repository(repo)
            callers = sorted({caller for caller, _ in direct_callers(graph, case["symbol"])})
            selected = targeted_tests(graph, compute_graph_blast_radius(graph, case["symbol"]))
            item["graph_checks"] = dict(callers=callers, tests=selected,
                                        callers_correct=callers == [case["caller"]],
                                        tests_correct=selected == [case["test"]],
                                        caller_route=plan_query(case["symbol"], "Who calls this?", graph).name)
        results.append(item)
    summary = {}
    for name in results[0]["arms"]:
        arms = [case["arms"][name] for case in results]
        scores = [arm["scores"] for arm in arms if arm["scores"] is not None]
        summary[name] = {metric: sum(s[metric] for s in scores) / len(scores) if scores else None
                         for metric in ("recall", "reciprocal_rank")}
        summary[name]["scored_questions"] = len(scores)
        decisions = [arm["abstention_correct"] for arm in arms if arm["abstention_correct"] is not None]
        summary[name]["abstention_decisions_scored"] = len(decisions)
        summary[name]["abstention_decisions_correct"] = sum(decisions)
        summary[name]["rejected_hits"] = sum(arm["rejected_hits"] for arm in arms)
        summary[name]["statuses"] = {s: sum(a["status"] == s for a in arms) for s in sorted({a["status"] for a in arms})}
    return {"summary": summary, "cases": results}


def ask_workload(suite, labeled):
    workload = json.loads((ROOT / "ask_cases.json").read_text(encoding="utf-8"))
    if suite == "held-out":
        return workload["held_out"]
    if suite == "sample":
        return workload["sample"]
    return workload["sample"] + labeled


def _elapsed_ms(start):
    return round((perf_counter() - start) * 1000, 2)


def _error(exc):
    return {"type": type(exc).__name__, "message": str(exc)}


def evaluate_ask(flask, cases, top_k=None, *, live=False):
    repos = {"sample": ROOT.parent / "tests/fixtures/sample_repo", "fixture": ROOT / "fixture", "flask": flask}
    report = {
        "schema_version": 1,
        "arm": "ask_repository",
        "provider_mode": "live" if live else "no_credentials",
        "top_k": top_k,
        "runtime": {"python": platform.python_version(), "platform": platform.system()},
        "repositories": {},
        "cases": [],
    }
    # Isolate the on-disk graph and vector cache without substituting the router,
    # model configuration checks, retrieval, or answer service.
    environment = {"CAG_NEO4J_URI": ""}
    if not live:
        environment.update(CAG_LLM_MODEL="gemini/gemini-flash-latest", GEMINI_API_KEY="", OPENROUTER_API_KEY="")
    with TemporaryDirectory(prefix="dochop-evaluation-") as cache, patch.dict(os.environ, LOCALAPPDATA=cache, **environment):
        started = perf_counter()
        subprocess.run([sys.executable, "-c", "from codearchguard.rag.answer import ask_repository"], check=True)
        report["fresh_ask_import_process_ms"] = _elapsed_ms(started)

        for name in dict.fromkeys(case["repo"] for case in cases):
            metadata = {"snapshot": None, "revision": None, "chunks": None, "error": None}
            started = perf_counter()
            try:
                graph, chunks = prepare_repository(repos[name])
            except Exception as exc:
                metadata["error"] = _error(exc)
            else:
                metadata.update(snapshot=graph.content_fingerprint, revision=graph.commit_hash, chunks=len(chunks))
            metadata["cold_index_ms"] = _elapsed_ms(started)
            report["repositories"][name] = metadata

        warmed_retrieval = set()
        for case in cases:
            name = case["repo"]
            details, metrics = {}, {}
            answer, error = None, None
            claims = []
            explanation_status = None
            started = perf_counter()
            try:
                answer = ask_repository(repos[name], None, case["question"], top_k=top_k,
                                        details=details, metrics=metrics)
            except QueryClarification as exc:
                status, answer = "clarification", str(exc)
            except Exception as exc:
                status = "invalid_answer" if isinstance(exc, InvalidAnswerError) else "error"
                error = _error(exc)
            else:
                status = metrics["status"]
                claims = metrics.get("claims", [])
                explanation_status = metrics.get("explanation_status")
            total_ms = _elapsed_ms(started)
            timings = metrics.get("timings_ms", {})
            calls = metrics.get("provider_calls", [])
            snapshot = details.get("snapshot")
            retrieval_key = (name, snapshot, metrics.get("embedding_model"))
            warm_retrieval_ms = timings.get("retrieval") if retrieval_key in warmed_retrieval else None
            if metrics.get("retrieval_completed"):
                warmed_retrieval.add(retrieval_key)
            expected = case["expected"] if "expected" in case else {
                key: case[key] for key in ("symbol", "gold", "expect_abstention", "caller", "test") if key in case
            }
            expected_abstention = expected.get("expect_abstention", False) if expected else None
            report["cases"].append({
                "case": case["id"],
                "repository": name,
                "question": case["question"],
                "selected_symbol": None,
                "route": details.get("route"),
                "route_reason": details.get("reason"),
                "operation": details.get("operation"),
                "resolved_symbol": details.get("target"),
                "snapshot": snapshot,
                "revision": details.get("commit"),
                "status": status,
                "explanation_status": explanation_status,
                "answer": answer,
                "error": error,
                "evidence": metrics.get("evidence", []),
                "abstention_correct": abstention_correct(status, expected_abstention),
                "claims": claims,
                "retrieved_hits": metrics.get("retrieved_hits"),
                "verified_hits": metrics.get("verified_hits"),
                "model_claim_count": metrics.get("model_claim_count"),
                "claim_warnings": metrics.get("claim_warnings", []),
                "rejected_claims": metrics.get("rejected_claims", []),
                "raw_model_output": metrics.get("raw_answer"),
                "test_selectors": details.get("test_selectors", []),
                "elapsed_ms": total_ms,
                "timings_ms": timings,
                "warm_retrieval_ms": warm_retrieval_ms,
                "embedding_model": metrics.get("embedding_model"),
                "provider_call_count": len(calls),
                "provider_calls": calls,
                "expected": expected,
            })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flask", type=Path, default=ROOT.parent / "tests/fixtures/flask")
    parser.add_argument("--top-k", type=int, help="Defaults to the retriever setting")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--check-labels", action="store_true", help="Check ground truth without loading a model")
    parser.add_argument("--ask", action="store_true", help="Run real Ask questions without selecting a symbol")
    parser.add_argument("--ask-suite", choices=("baseline", "sample", "held-out"),
                        help="Choose the question-only workload (defaults to baseline)")
    parser.add_argument("--ask-live", action="store_true", help="Allow Ask to contact the configured provider")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.ask_live or args.ask_suite) and not args.ask:
        parser.error("--ask-live and --ask-suite require --ask")
    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))
    if args.ask:
        if args.retrieval_only or args.check_labels:
            parser.error("--ask cannot be combined with --check-labels or --retrieval-only")
        if args.top_k is not None and args.top_k < 1:
            parser.error("--top-k must be positive")
        suite = args.ask_suite or "baseline"
        questions = ask_workload(suite, cases)
        if any(case["repo"] == "flask" for case in questions):
            validate_flask(args.flask)
        report = evaluate_ask(args.flask, questions, args.top_k, live=args.ask_live)
        report["suite"] = suite
        summary = [{key: case[key] for key in ("case", "route", "status", "provider_call_count")}
                   for case in report["cases"]]
    else:
        validate_flask(args.flask)
        report = {"label_checks": check_labels(args.flask, cases)}
        if not args.check_labels:
            from codearchguard.rag.llama_embedder import LlamaBGEEmbedder

            report.update(evaluate(args.flask, cases, args.top_k, LlamaBGEEmbedder(), args.retrieval_only))
        summary = report.get("summary", report["label_checks"])
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
