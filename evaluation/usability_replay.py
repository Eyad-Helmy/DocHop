"""Run novel, hand-labeled questions against the production browser Ask API."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.parse import urlencode

from dotenv import load_dotenv

from codearchguard.rag import answer
from evaluation.browser_latency import load_ui, request
from evaluation.release_surfaces import cli_ask
from evaluation.usability_direct import direct_answer


HERE = Path(__file__).resolve().parent
MODEL = "openrouter/google/gemma-4-26b-a4b-it"


def analyze(port, repo):
    result, http = request(port, "/api/analyze?" + urlencode({"repo": str(repo)}))
    if http["status"] != 200:
        raise RuntimeError(result)
    return {"overview": result, "http": http}


def browser_ask(port, active, question):
    body, http = request(port, "/api/ask", {"repo": active, "symbol": "", "question": question})
    return {"body": body, "http": http}


def freshness(port, repo, active):
    path = repo / "warehouse.py"
    original = path.read_bytes()
    mtime = path.stat()
    question = "Who calls units_left?"
    before = browser_ask(port, active, question)
    changed = original.replace(b"needs_restock", b"should_refill")
    if changed == original or len(changed) != len(original):
        raise ValueError("Freshness fixture needs a same-size edit")
    path.write_bytes(changed)
    os.utime(path, ns=(mtime.st_atime_ns, mtime.st_mtime_ns))
    return {"before": before, "after": browser_ask(port, active, question), "cli_after": cli_ask(repo, question)}


def selection_check(repo, selectors):
    source = repo / "src"
    python_path = [str(source if source.exists() else repo)]
    if inherited := os.environ.get("PYTHONPATH"):
        python_path.append(inherited)
    summary = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--collect-only", *sorted(selectors)], cwd=repo,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(python_path), PYTEST_ADDOPTS=""),
        capture_output=True, text=True,
    )
    return {"selectors": sorted(selectors), "exit_code": summary.returncode,
            "stdout": summary.stdout, "stderr": summary.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", required=True, type=Path, help="Parent of audit-blinker and audit-itsdangerous")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", type=Path, default=HERE / "usability_cases.json")
    parser.add_argument("--only", metavar="CASE_ID", action="append", help="Replay only the named cases")
    parser.add_argument("--paired-direct", action="store_true",
                        help="Also call the same model with selected full files and save both prompts")
    parser.add_argument("--time-warm", metavar="CASE_ID",
                        help="Ask this first on the first repository, then repeat it and a graph question ten times")
    args = parser.parse_args()
    workload = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = workload["cases"]
    if args.only:
        if set(args.only) - {case["id"] for case in cases}:
            parser.error("--only contains an unknown case")
        cases = [case for case in cases if case["id"] in args.only]
    timing_case = None
    if args.time_warm:
        timing_case = next((case for case in cases if case["id"] == args.time_warm), None)
        if timing_case is None or timing_case["repo"] != cases[0]["repo"]:
            parser.error("--time-warm must name a case on the first repository")
        cases = [timing_case, *(case for case in cases if case is not timing_case)]
    repos = {name: (args.repos / f"audit-{name}").resolve() for name in workload["revisions"]}
    for name, repo in repos.items():
        revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        if revision != workload["revisions"][name] or dirty:
            raise ValueError(f"Use a clean {name} checkout at {workload['revisions'][name]}")

    load_dotenv(HERE.parent / ".env", override=False)
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("This replay requires OPENROUTER_API_KEY for live generation")
    os.environ.update(CAG_LLM_MODEL=MODEL, CAG_NEO4J_URI="")
    report = {"model": MODEL, "max_output_tokens": answer.OUTPUT_TOKEN_LIMIT,
              "revisions": workload["revisions"], "repositories": {}, "cases": []}
    if args.cases.name == "phase4_holdout.json":
        report["workload_note"] = "The questions and expected facts were written before the latest fixes and replay."
    original_ask = answer.ask_repository
    original_complete = answer._openrouter_answer
    last_metrics = {}
    last_messages = []

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    def recorded_ask(*positional, **keywords):
        metrics = keywords.setdefault("metrics", {})
        last_messages.clear()
        try:
            return original_ask(*positional, **keywords)
        finally:
            last_metrics.clear()
            last_metrics.update(metrics)

    async def recorded_complete(model, messages):
        last_messages.append(messages)
        return await original_complete(model, messages)

    with TemporaryDirectory(prefix="dochop-usability-") as temp:
        warehouse = Path(temp) / "warehouse-fixture"
        shutil.copytree(HERE / "usability_fixture", warehouse)
        repos["warehouse"] = warehouse
        with (patch.dict(os.environ, LOCALAPPDATA=str(Path(temp) / "cache")),
              patch.object(answer, "ask_repository", recorded_ask),
              patch.object(answer, "_openrouter_answer", recorded_complete)):
            ui = load_ui()
            server = ui.ThreadingHTTPServer(("127.0.0.1", 0), ui.CodeArchGuardHTTPHandler)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_port
                for name in dict.fromkeys(case["repo"] for case in cases):
                    repo = repos[name]
                    loaded = analyze(port, repo)
                    overview = loaded["overview"]
                    active = overview["repo_path"]
                    report["repositories"][name] = {"snapshot": overview["snapshot"], "counts": overview["counts"],
                                                    "analyze_http_ms": loaded["http"]["total_ms"]}
                    selectors = set()
                    for case in (case for case in cases if case["repo"] == name):
                        result = browser_ask(port, active, case["question"])
                        body = result["body"]
                        selectors.update(body.get("test_selectors", []))
                        result.update(case)
                        result["diagnostics"] = {key: last_metrics[key] for key in (
                            "raw_answer", "rejected_claims", "model_claim_count", "provider_calls", "signature_fallback",
                        ) if key in last_metrics}
                        if args.paired_direct:
                            result["ask_request"] = {"repo": active, "question": case["question"], "symbol": ""}
                            result["ask_model_messages"] = list(last_messages)
                            result["direct"] = direct_answer(repo, case, MODEL, original_complete)
                        if body.get("route") == "graph" or case["kind"] == "clarification":
                            result["cli"] = cli_ask(repo, case["question"])
                        report["cases"].append(result)
                        print(case["id"], body.get("status", body.get("error")), result["http"]["total_ms"], flush=True)
                        save()
                    if selectors:
                        report["repositories"][name]["selector_collection"] = selection_check(repo, selectors)
                    if timing_case and name == timing_case["repo"]:
                        graph_case = next(row for row in report["cases"] if row["body"].get("route") == "graph")
                        report["timing_probes"] = {
                            case["id"]: [browser_ask(port, active, case["question"]) for _ in range(10)]
                            for case in (timing_case, graph_case)
                        }
                    if name == "warehouse":
                        report["freshness"] = freshness(port, repo, active)
                    save()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    main()
