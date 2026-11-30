# Phase 3 quality evaluation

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
