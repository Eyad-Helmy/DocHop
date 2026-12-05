# Phase 3 quality evaluation

## Independent usability replay

The [new workload](usability_cases.json) freezes 30 natural questions and answer criteria for a warehouse fixture, Blinker 1.9.0, and ItsDangerous 2.2.0. The replay opens the actual browser Ask endpoint, submits each question without a selected symbol, and checks graph answers and clarifications against the CLI. It records citations, selectors, HTTP latency, and whether a same-size edit with an unchanged modification time refreshes the browser result. It uses the same paid Gemma model as the Phase 4 entry run.

```powershell
$audit = Join-Path $env:TEMP 'dochop-usability'
New-Item -ItemType Directory -Force $audit | Out-Null
git clone --depth 1 --branch 1.9.0 https://github.com/pallets-eco/blinker.git "$audit/audit-blinker"
git clone --depth 1 --branch 2.2.0 https://github.com/pallets/itsdangerous.git "$audit/audit-itsdangerous"
python -m evaluation.usability_replay --repos "$audit" --output "$audit/replay.json"
```

Use the local BGE weights and the project's OpenRouter credential. Blinker test collection needs its pytest-asyncio plugin available to the Python you run. The replay verifies both upstream revisions and uses a temporary DocHop cache.

Use `--paired-direct` to replay the same questions against direct Gemma with the selected full files. This saves both exact prompts, raw model outputs, elapsed times and provider usage. Render the transcript as a standalone side-by-side report.

```powershell
python -m evaluation.usability_replay --paired-direct --repos "$audit" --output "$audit/paired.json"
python -m evaluation.usability_report "$audit/paired.json" "$audit/paired.html"
```

On `aa51100`, 22 answers met every frozen requirement, five met some requirements, and three missed. The warehouse fixture scored 9/10, Blinker 7/10, and ItsDangerous 6/10. The 14 recorded CLI/browser comparisons agreed. All four unique emitted selectors collected and passed, yielding five pytest test instances. The browser and CLI both reported the renamed caller after the same-size edit.

Three complete answers carried verification warnings, including the verbatim 75 ms warehouse policy. The browser missed a natural caller paraphrase, withheld Blinker temporary-connection cleanup after rejecting the model's citations, and abstained on the required file handle question despite the explicit method signature. Five answers omitted labeled implementation details. This replay supports file-and-line graph use with static-analysis limitations and shows that generated answers still need verification by the user.

An injected provider timeout preserved the warehouse caller and both pytest selectors while the browser marked the explanation unavailable. Blank input and a stale repository selection returned actionable errors. The ordinary DocHop suite finished with 151 passed, five failed, and three skipped. The failures cover answer-generation fixtures that lack a node ID and a retrieval-only comparison that reads generation metrics before initialization.

After the fixes, the same workload scored 25/30 complete and 5/30 partial. This is a regression replay of questions used to diagnose the changes. The caller paraphrase returned a graph answer with zero model calls, the 75 ms requirement passed verification without a warning, and both file-helper implementations appeared in the same answer. The remaining partial replies omitted implementation details, and two otherwise complete Blinker answers still triggered wording warnings. All four selectors collected. The full DocHop suite passed 163 tests with live Neo4j 5 and the opt-in Flask BGE replay enabled.

## Phase 4 holdout and follow-up

The [30 new questions](phase4_holdout.json) were written before the latest changes. The initial paired run scored 22/30 fully correct for DocHop and 19/30 for direct Gemma. DocHop matched the intent and target on 24/30 questions. On the 16 questions both answered fully, DocHop used 9,750 reported input and output tokens versus 68,406 for direct. Ten repetitions each on the warehouse fixture gave 89 ms warm graph p95 and 1.20 s warm generated p95. The initial ranked question took 32.14 s.

The follow-up reran the six routing misses separately. All six then matched the expected route. The compound warehouse question retained its test selector and cited the 75 ms deadline after supplemental retrieval selected the policy paragraph beside the heading. The separate reruns leave the initial holdout scores intact. The original h22 label placed the Serializer.dumps call at line 317. The source is line 316, which the report uses for grading. The final suite passed 174 tests with real Neo4j 5 and the Flask BGE replay enabled.

```powershell
python -m evaluation.usability_replay --paired-direct --cases evaluation/phase4_holdout.json --time-warm h06 --repos "$audit" --output "$audit/holdout.json"
python -m evaluation.usability_report "$audit/holdout.json" "$audit/holdout.html"
```

## Phase 4 entry run

The December 5, 2026 decision was **no-go**. The release replay covered the 10 baseline and 6 frozen held-out questions. DocHop answered 4 of 16 fully, including two correct abstentions, and direct Gemma answered 9 of 16 on the same factual rubric. The held-out split was 1 of 6 versus 3 of 6. Full credit required the labeled repository facts or the expected abstention. Citation support was checked separately. A quote can locate a fact even when the answer omits the physical line number.

| Scope | DocHop correct | Direct correct | DocHop median / p95 | Direct median / p95 | DocHop input + output | Direct input + output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3/10 | 6/10 | 1.467 s / 166.943 s | 0.648 s / 3.096 s | 5,181 | 36,093 |
| Held-out | 1/6 | 3/6 | 1.312 s / 3.131 s | 0.638 s / 1.202 s | 4,790 | 27,476 |
| Combined | 4/16 | 9/16 | 1.312 s / 166.943 s | 0.648 s / 3.096 s | 9,971 | 63,569 |
| Questions that triggered DocHop generation | 2/13 | 7/13 | 1.846 s / 166.943 s | 0.572 s / 3.096 s | 9,971 | 62,313 |

The paid OpenRouter model ID was `openrouter/google/gemma-4-26b-a4b-it` in both arms. OpenRouter reported $0.001098072 for DocHop and $0.0062205065 for direct prompting. The 13 and 16 application-level calls all returned responses and used zero retries. OpenRouter reported 8 and 108 cached input tokens respectively. Explicit billed-token counters were absent. The table uses the actual reported input and output counts from paid requests, including cached input. The 84.3% reduction across the full workload came with a 31 percentage point correctness drop. On the four questions both got right, the reduction was 55.0%.

Direct prompting had the full Python and Markdown files for the small fixtures. A frozen topic-to-module rule gave it the correct full Flask module, `src/flask/helpers.py` or `src/flask/app.py`, with an 80,000-source-character cap. Both arms used the same quote and abstention instructions. Direct prompting reused an HTTPS client and capped output at 512 tokens. Production Ask applied its repository evidence and claim checks with its existing provider settings, which lack an explicit output-token cap. The model ID matched, while upstream hosting was left to OpenRouter routing.

Both arms correctly abstained on the two missing-rationale questions. DocHop delivered no substantive answer in the 13 provider-backed requests, and its six held-out questions all lacked the labeled operation and target. Direct prompting earned full factual credit on the constructor questions, the discount calculation, the checkout caller and deadline, Flask dispatch, automatic OPTIONS, and the two abstentions. It missed both the sample discount-impact question and Flask flash storage. Five further direct answers were partial because they omitted required implementation facts, the runnable selector, or the exact behavior covered by the labels. Two of the 13 direct claims supplied a non-verbatim quote. The dispatch claim was factually correct and its quote failed the separate citation check.

The median paired difference was 705 ms slower for Ask, with an exploratory 95% question-bootstrap interval from 224 ms faster to 1,579 ms slower. The paired correctness difference was −31.25 percentage points with an exploratory interval of −56.25 to −12.5 points. The intervals resample the 16 fixed question pairs and describe uncertainty within this small workload.

```powershell
$model = 'openrouter/google/gemma-4-26b-a4b-it'
python -m evaluation.release_pair ask --model $model --output evaluation/release-ask.json
python -m evaluation.release_pair direct --model $model --output evaluation/release-direct.json
python -m evaluation.release_surfaces --ask evaluation/release-ask.json --output evaluation/release-surfaces.json
```

See the [DocHop responses and provider usage](release-ask.json) and [direct responses and context manifests](release-direct.json). The release runs use the pinned Flask fixture. The paired Ask run starts from an empty application cache, and the surface replay uses the production endpoints with the same paid provider.

### Speed and surface parity

Measurements are from a Windows laptop with an Intel Core i5-11400H and 8 GB RAM. Cold offline corpus preparation took 0.322 s for the 11-chunk sample, 0.198 s for the 9-chunk controlled fixture, and 6.957 s for 2,589 Flask chunks. The first ranked request spent 35.039 s importing the local embedding stack, and the first Flask retrieval spent 164.982 s preparing and searching its vectors. A fresh CLI sample query, including process startup, took 0.684 s.

The [surface replay](release-surfaces.json) used the actual CLI command handler and loopback browser API. On the two graph questions, five browser repetitions each gave 173 ms median and 192 ms p95. The CLI and browser returned the same constructor facts and clarified the same sample discount question. For the 11 warm generated browser requests, the median was 1.236 s and p95 was 3.255 s. Warm CLI handler p95 was 5.300 s across 13 provider-backed requests after their browser counterparts. The cold Flask browser call took 168.867 s over HTTP and would exceed the browser's 90-second deadline. One browser response kept a partial claim on category filtering while the CLI and paired Ask abstained. HTTP timings exclude rendering.

### Retrieval ablation

This run uses the six symbol-supplied regression questions, three ranking repetitions, BGE-small with the same pinned revision, top five, and the same 2,500-character excerpt allowance. The five answerable questions determine recall and reciprocal rank. The four arms vary only the candidate pool and ranker. The production shared-state evidence slot is outside this ablation.

| Candidate pool and ranker | Gold fragment recall | Mean reciprocal rank | Ranking median / p95 |
| --- | ---: | ---: | ---: |
| Global dense | 100% | 0.590 | 240 / 1,375 ms |
| Global hybrid | 70% | 0.467 | 365 / 903 ms |
| Graph-scoped dense | 90% | 0.690 | 31 / 186 ms |
| Graph-scoped hybrid | 90% | 0.640 | 34 / 38 ms |

All arms had zero rejected hits. Both scoped arms missed the reader in the Flask flash-storage case. Global dense retrieved every labeled fragment. In the [live four-way answer replay](release-ablation-live.json), each arm correctly abstained on missing rationale and gave zero fully correct answers on the five answerable questions. Global dense and scoped hybrid each returned one partial category-filter answer. Scoped hybrid correctly described which messages survive. The global dense claim said that the categories themselves are returned, which the default response does not do. The other two arms displayed no claims.

```powershell
python -m evaluation.release_surfaces --live-ablation-only --ask evaluation/release-ask.json --output evaluation/release-ablation-live.json
```

### Deployment checks

The full local suite against Neo4j Community 5.26.34 passed 125 tests, including publication, exact reads, rejection of unpublished dirty edits, caller/impact/test-selector parity, and interrupted publication. The opt-in Flask BGE CLI/browser regression passed separately. The label checker verified all seven regression anchors, and pytest collected the labeled checkout selector. The new [Neo4j integration workflow](../.github/workflows/neo4j-integration.yml) installs the package in CI and runs the real-database checks. The hosted clean-install job remains unverified from this checkout.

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

For generated answers, `answered` means all proposed claims passed the local checks. A
`partial` answer keeps the surviving claims and citations. `unverified` means all claims
have traceable citations and at least one triggered a wording warning. Each such claim is
marked inline. A missing or fabricated citation can withhold a claim. `verification_failed`
means claims were submitted and all were withheld. An empty model claims list yields
`abstained`. Retrieval that yields no verified excerpts in Ask produces `no_evidence`.
A provider timeout keeps any verified excerpts available with `provider_error`.

The local checks verify source spans and quotes and can reject a direct call claim whose
cited graph edge points the opposite way. Quantity, operator, negation and identifier
heuristics flag wording for review. A verifiable source location alone cannot establish
that a claim follows from its excerpt. Replay outputs include the model response,
rejected claims, and warnings so a missed retrieval and an unsuccessful generation
can be investigated independently.

Gold labels in `cases.json` identify a file and a source fragment. Recall measures the fraction of required fragments present in the excerpts available to the model. Reciprocal rank is one divided by the rank of the first excerpt containing a required fragment, or zero on a miss. The summary averages these scores across the five answerable cases. The evaluator scores definitive answer and abstention decisions against the case label. Partial results, malformed responses and provider failures have an unscored abstention decision.

Embedding preparation happens once per pair before either retrieval timer starts. Retrieval timing includes query-time index construction and ranking. Generation timing measures the answer-service call. Treat single-run latency as observational. Inspect both columns for misses, unsupported interpretations and differences between global and scoped evidence. A cross-function Flask question can require a reader outside the writer's graph scope.

**Step 7 handoff.** Replay the discount cases through CLI and browser Ask on the same snapshot. Compare the visible claims, citations, source excerpts and recorded statuses with the offline cases in [the comparison tests](../tests/test_quality_comparison.py).

## Flask browser rehearsal

From the DocHop checkout, start the presentation server with the project Python and the locally installed BGE weights.

```powershell
python -m evaluation.browser_latency --serve
```

Open the loopback URL printed by the server, select **Pallets Flask**, and open **3. Graph-Scoped vs. Global RAG**. Leave **Symbol (optional)** empty. In **Ask repository**, ask `Who calls flash?`, then `Which session entry does flash write, and which helper removes that entry when loading messages?`. The first uses the local graph. The second searches all Flask chunks with BGE. The offline completion double quotes the write and removal only when the retrieved excerpts contain them. Other generated questions receive an empty claims list. This mode makes zero live completion calls.

The presentation command reuses the DocHop SQLite database in `%TEMP%\dochop-offline-browser-demo` across launches. BGE weights are installed separately. To reproduce a cold application run, the command below starts a fresh process, creates its own empty temporary DocHop cache, replays the browser endpoints, and saves the detailed trace.

```powershell
python -m evaluation.browser_latency --output "$env:TEMP/dochop-browser-replay.json"
```

### Measured latency

Each run started with installed model weights and an empty DocHop database. The client fetched the real UI and issued its sample and Flask analyze/default-symbol requests in sequence, then posted six caller questions and two storage questions. HTTP timings include reading and decoding the full response. Browser click-to-display and live-provider generation latency were unmeasured. The server Ask timer begins after active repository selection. Background startup overlaps repository loading and early requests.

| Operation or stage | Before | Final |
| --- | ---: | ---: |
| Harness start to Flask ready, including default-symbol responses | 15.705 s | 8.445 s |
| Flask analyze HTTP / cold repository preparation | 13.727 s / 12.619 s | 7.364 s / 7.186 s |
| Caller first, HTTP / server | 1.388 s / 0.940 s | 0.229 s / 0.227 s |
| Caller repeat, median of five, HTTP / server | 1.485 s / 1.095 s | 0.236 s / 0.235 s |
| Caller repeat, median preparation / graph lookup | 740 ms / 1.38 ms | 114 ms / 1.17 ms |
| Storage first, HTTP / server | 325.710 s / 325.412 s | 172.877 s / 172.869 s |
| Storage repeat, HTTP / server | 1.608 s / 1.483 s | 0.345 s / 0.342 s |

The five caller repeats took 1,250, 1,468, 2,429, 3,314 and 1,485 ms before the change. The final repeats took 230, 236, 234, 237 and 258 ms. Caller requests used graph lookup throughout and skipped model startup, vector retrieval and generation.

| Storage request stage | Before first | Before repeat | Final first | Final repeat |
| --- | ---: | ---: | ---: | ---: |
| Request preparation | 523 ms | 302 ms | 122 ms | 84 ms |
| Model import wait + initialization on request | 93.007 s | 0.24 ms | 6.297 s | 0.02 ms |
| Retrieval, including any index build | 231.276 s | 970 ms | 166.243 s | 77 ms |
| Generation, including completion double and claim checks | 14.67 ms | 0.78 ms | 1.74 ms | 0.47 ms |

Across the entire startup, BGE import / initialization took 119.242 s / 1.172 s before and 15.581 s / 0.461 s after. Cold document embedding took 228.854 s before and 164.829 s after. These are individual observations on a Windows laptop with an i5-11400H and 8 GB RAM. Machine load differed. The change removes two directly observed operations. Active repository selection fell from hundreds of milliseconds to under 0.03 ms per Ask, and the warm vector search reused the validated index. In the intermediate run, rebuilding it took 1.735 s of a 2.156 s warm request. The final repeat performed zero builds and still ranked the question and verified the evidence. [Per-request timings, stage traces and evidence](browser-latency.json)

### Answer and freshness checks

The question-only run used Flask commit `49943b5a94413a530761350f04e896f76e8d620e`, default Jedi resolution, local graph reads and BGE-small-en-v1.5. The caller answer listed ten static call sites and included the coverage warning. The storage answer cited `session["_flashes"] = flashes` in `flash` (`src/flask/helpers.py:350`, E1) and `session.pop("_flashes")` in `get_flashed_messages` (line 393, E3). CLI and browser returned the same answer text and source locations.

The discount replay checked all four handoff outcomes. `answered` kept the supported claim and citation. `partial` kept that claim and withheld the unsupported one. `abstained` kept no claims. `provider_error` kept the verified excerpts after a simulated timeout. The browser exposes the status and expandable excerpts. The CLI prints the cited answer and adds full verified excerpts on provider failure.

Two different questions about the same prepared test repository reused one dense index. Changing a source file while preserving its byte length and modification time produced a new fingerprint and replaced the old evidence. The same kind of edit through the HTTP graph route refreshed the caller, source snippet and comparison excerpts. [CLI/browser parity tests](../tests/test_quality_comparison.py) · [Freshness tests](../tests/test_phase3_workflow.py)

The final offline suite passed 124 tests, including the opt-in real-BGE Flask replay. The live Neo4j integration test skipped because no test database was configured.

**Step 8 handoff.** Use the presentation command above with the populated demo cache. In a fresh process the page responded in 0.252 s, the first caller question took 0.245 s, the first storage question took 17.304 s and its repeat took 0.367 s over HTTP. The first storage request overlapped background model and provider-library imports. From an empty DocHop cache, embedding the corpus took the storage request past the UI's 90 s limit. To prepare another machine before presenting, replay once from a new demo cache path, then serve that same path.

```powershell
$demoCache = Join-Path $env:TEMP "dochop-flask-rehearsal"
python -m evaluation.browser_latency --cache "$demoCache" --output "$env:TEMP/dochop-rehearsal.json"
python -m evaluation.browser_latency --serve --cache "$demoCache"
```

Use the saved HTTP numbers for local processing claims. For a slide about click-to-display time, measure actual browser rendering. A live-provider timing needs a named model and call budget.

Browser Ask now allows up to five minutes for a cold request and shows a notice after five seconds. Prewarm the same cache directory for the rehearsal to avoid paying the initial embedding cost during the demo. The rehearsal uses an offline completion double.

For compound Ask questions, up to two slots within the requested top-k may hold source-verified keyword matches outside the graph scope. Replay the same questions with `--top-k 5` and `--top-k 8` to measure whether the larger budget adds useful evidence. The comparison arms keep their original retrieval policies.
