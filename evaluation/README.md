# Phase 3 quality evaluation

## Question-only Ask baseline

The [saved baseline](ask-baseline.json) records ten questions through the same `ask_repository` service used by the CLI and browser. The first four use `tests/fixtures/sample_repo`. The other six reuse `cases.json` across the controlled fixture and pinned Flask. Every request starts without a selected symbol. The hand-labeled answers and source spans stay in the report alongside the observed responses so false negatives remain visible.

Run from the DocHop checkout with the project dependencies and the `llm` extra installed.

```powershell
git submodule update --init tests/fixtures/flask
python -m evaluation.run --ask --output "$env:TEMP/dochop-ask-rerun.json"
```

Use `--ask-suite sample` to run the four sample questions without Flask. Use `--ask-suite held-out` to run the questions with hand-labeled answers, required facts, source spans and pytest selectors frozen in [ask_cases.json](ask_cases.json). Keep those questions out of router tuning.

Use `--ask-live` to exercise local BGE retrieval and the configured provider. A live run can send the fixture's retrieved excerpts to that provider and uses its regular billing. The [live sample report](ask-live-sample.json) covers the four starter questions. Compare runs with the same provider mode and retrieval settings.

```powershell
python -m evaluation.run --ask --ask-suite sample --ask-live --output "$env:TEMP/dochop-ask-live-rerun.json"
```

The default baseline clears supported provider credentials for the evaluation process and uses the local graph backend. A ranked request that stops at credential validation records the original error and a zero call count. Check the top-level repository record for the fingerprint prepared before the questions. The per-question snapshot appears once Ask itself opens the snapshot.

Match reruns by case ID and inspect the route, operation, resolved symbol, status, evidence, pytest selectors and provider attempts. A clarification records the question shown to the user. A partial result preserves structural evidence when the explanation is unavailable. `elapsed_ms` covers the full Ask call. `cold_index_ms` measures offline corpus preparation from an empty SQLite cache. `fresh_ask_import_process_ms` measures a fresh interpreter importing the Ask entry point and exiting. `timings_ms` separates cached preparation, model import and initialization, ranking and generation when reached. `warm_retrieval_ms` is populated after a prior successful ranked retrieval on the same snapshot and embedding model in that run. It includes query-time index construction. Compare timing values as observations from the recorded runtime.

Each provider entry is one application-level completion invocation, with the configured retry count and any usage returned through the provider adapter. Input, output, cached input, explicit billing counters and reported cost are separate fields. `null` means the counter was unavailable. Graph-only requests and requests stopped before generation have an empty provider list. Adapter-internal network attempts are outside this count.

## Symbol-supplied comparison

Run from the DocHop checkout with the project dependencies installed. The default benchmark uses the production BGE embedder and the LiteLLM model selected by the existing environment. The full run makes up to twelve model calls. The browser runs one pair only when **Compare answers** is clicked.

```powershell
git submodule update --init tests/fixtures/flask
.\venv\Scripts\python.exe -m evaluation.run --output "$env:TEMP/dochop-quality.json"
```

Use `--flask PATH` for a separate clean checkout of Flask at `49943b5a94413a530761350f04e896f76e8d620e`. Use `--top-k N` to vary the retrieval budget for both arms. Use `--retrieval-only` to omit the generation calls and leave answer metrics unscored. Use `--check-labels` to validate target symbols and expected source fragments on both checkouts without running either model. The output file contains the summary and both results for every question.

## Cases

| Repository | Question focus | Evidence to look for |
| --- | --- | --- |
| Fixture | Discount implementation | The price multiplier in billing.py, with an unrelated archive function as a distractor |
| Fixture | Change impact | The checkout caller and its ADR latency constraint, plus a separate check of the selected pytest method |
| Fixture | Missing decision | The fixture specifies no ADR approving the discount rate. An abstention is expected |
| Flask | Flash storage and loading | Both the write and removal of the session entry |
| Flask | Category filtering | The category membership predicate in get_flashed_messages |
| Flask | View dispatch | The endpoint lookup and view invocation with route arguments |

## Reading the results

Both arms use the same resolved symbol in the generation prompt, repository fingerprint, embedding model, top-k, excerpt limit and model configuration. Only hybrid applies a graph scope and combines vector search with BM25. The report retains each arm's ranked, verified excerpts, answer, validated claims and verbatim quotes. Read the quotes to judge whether each claim actually follows from its source.

Gold labels in `cases.json` identify a file and a source fragment. Recall measures the fraction of required fragments present in the excerpts available to the model. Reciprocal rank is one divided by the rank of the first excerpt containing a required fragment, or zero on a miss. The summary averages these scores across the five answerable cases. The missing-decision question is scored on abstention. Provider errors and rejected answers have separate statuses. Neither counts as a correct abstention.

Embedding preparation happens once per pair before either retrieval timer starts. Retrieval timing includes query-time index construction and ranking. Generation timing measures the answer-service call. Treat single-run latency as observational. Inspect both columns for misses, unsupported interpretations and differences between global and scoped evidence. A cross-function Flask question can require a reader outside the writer's graph scope.
