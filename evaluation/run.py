"""Run the labeled Phase 3 comparison on the controlled fixture and pinned Flask."""
import argparse
import json
from pathlib import Path
import subprocess

from codearchguard.analysis.test_selection import targeted_tests
from codearchguard.models import EdgeKind
from codearchguard.rag.answer import EXCERPT_LIMIT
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
            arm["abstention_correct"] = (
                (arm["status"] == "abstained") == item["expected_abstention"]
                if arm["status"] in {"answered", "abstained"} else None
            )
        if "caller" in case:
            graph, _ = prepare_repository(repo)
            callers = sorted({e.src for e in graph.edges_of(EdgeKind.CALLS) if e.dst == case["symbol"]})
            selected = targeted_tests(graph, compute_graph_blast_radius(graph, case["symbol"]))
            item["graph_checks"] = dict(callers=callers, tests=selected,
                                        callers_correct=callers == [case["caller"]],
                                        tests_correct=selected == [case["test"]],
                                        caller_route=plan_query(case["symbol"], "Who calls this?").name)
        results.append(item)
    summary = {}
    for name in results[0]["arms"]:
        arms = [case["arms"][name] for case in results]
        scores = [arm["scores"] for arm in arms if arm["scores"] is not None]
        summary[name] = {metric: sum(s[metric] for s in scores) / len(scores)
                         for metric in ("recall", "reciprocal_rank")}
        summary[name]["scored_questions"] = len(scores)
        decisions = [arm["abstention_correct"] for arm in arms if arm["abstention_correct"] is not None]
        summary[name]["abstention_decisions_scored"] = len(decisions)
        summary[name]["abstention_decisions_correct"] = sum(decisions)
        summary[name]["rejected_hits"] = sum(arm["rejected_hits"] for arm in arms)
        summary[name]["statuses"] = {s: sum(a["status"] == s for a in arms) for s in sorted({a["status"] for a in arms})}
    return {"summary": summary, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flask", type=Path, default=ROOT.parent / "tests/fixtures/flask")
    parser.add_argument("--top-k", type=int, help="Defaults to the retriever setting")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--check-labels", action="store_true", help="Check ground truth without loading a model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_flask(args.flask)
    cases = json.loads((ROOT / "cases.json").read_text())
    report = {"label_checks": check_labels(args.flask, cases)}
    if not args.check_labels:
        from codearchguard.rag.llama_embedder import LlamaBGEEmbedder

        report.update(evaluate(args.flask, cases, args.top_k, LlamaBGEEmbedder(), args.retrieval_only))
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report.get("summary", report["label_checks"]), indent=2))


if __name__ == "__main__":
    main()
