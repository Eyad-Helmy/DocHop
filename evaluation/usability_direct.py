"""Developer-selected full-file baseline for the frozen usability workload."""

import asyncio
import json
from time import perf_counter

from codearchguard.rag.answer import ANSWER_SYSTEM_PROMPT, _provider_usage


BLINKER_EXTRAS = {
    "b01": ("tests/test_signals.py",),
    "b03": ("tests/test_signals.py",),
    "b04": ("tests/test_signals.py",),
    "b06": ("tests/test_context.py",),
    "b10": ("README.md",),
    "h11": ("tests/test_context.py",),
    "h20": ("README.md",),
}
ITSDANGEROUS_EXTRAS = {
    "i01": ("tests/test_itsdangerous/test_serializer.py", "src/itsdangerous/timed.py"),
    "i03": ("tests/test_itsdangerous/test_serializer.py",),
    "i04": ("src/itsdangerous/timed.py", "src/itsdangerous/_json.py"),
    "i07": ("src/itsdangerous/exc.py",),
    "i08": ("src/itsdangerous/timed.py",),
    "i09": ("src/itsdangerous/url_safe.py",),
    "h22": ("src/itsdangerous/url_safe.py",),
    "h23": ("src/itsdangerous/url_safe.py",),
    "h24": ("tests/test_itsdangerous/test_serializer.py",),
    "h25": ("src/itsdangerous/encoding.py",),
    "h28": ("src/itsdangerous/timed.py",),
    "h30": ("README.md",),
}


def direct_files(repo, case):
    if case["repo"] == "warehouse":
        return sorted(path for path in repo.iterdir() if path.is_file() and path.suffix in {".py", ".md"})
    if case["repo"] == "blinker":
        filenames = ("src/blinker/base.py", *BLINKER_EXTRAS.get(case["id"], ()))
    else:
        filenames = ("src/itsdangerous/serializer.py", *ITSDANGEROUS_EXTRAS.get(case["id"], ()))
    return [repo / filename for filename in filenames]


def direct_answer(repo, case, model, complete):
    started = perf_counter()
    excerpts = [{"id": f"E{i}", "file": path.relative_to(repo).as_posix(), "text": path.read_text(encoding="utf-8")}
                for i, path in enumerate(direct_files(repo, case), 1)]
    if sum(len(item["text"]) for item in excerpts) > 80_000:
        raise ValueError("The direct baseline has an 80,000-source-character limit")
    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({"question": case["question"], "excerpts": excerpts}, ensure_ascii=False)},
    ]
    prepared = perf_counter()
    result = {"messages": messages, "files": [item["file"] for item in excerpts], "model": model,
              "provider_call_count": 1, "usage": None}
    try:
        response = asyncio.run(complete(model, messages))
    except Exception as error:
        result.update(status="provider_error", error=type(error).__name__, http_status=getattr(error, "status_code", None))
    else:
        choice = response.choices[0] if response.choices else None
        result.update(status="response", answer=choice.message.content if choice else None,
                      finish_reason=choice.finish_reason if choice else None, reported_model=response.model,
                      request_id=response.id, usage=_provider_usage(response))
    finished = perf_counter()
    result.update(elapsed_ms=round((finished - started) * 1000, 2),
                  provider_request_ms=round((finished - prepared) * 1000, 2))
    return result
