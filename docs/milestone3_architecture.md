# CodeArchGuard — Milestone 3: Snapshot Persistence, Neo4j Impact Queries, Deterministic Routing & Grounded GraphRAG

> **Branches & PRs:**
> * `feature/neo4j-impact-queries` — Merged into `main` via PR #3 ([`10a4674`](https://github.com/Eyad-Helmy/DocHop/commit/10a4674))
> * `pahse3` — Merged into `main` via PR #4 ([`ce2c8df`](https://github.com/Eyad-Helmy/DocHop/commit/ce2c8df))
> **Scope:** 18 commits (`+20,874 / -685` lines across 79 files from `866ffed` to `ce2c8df`, including evaluation harnesses, recorded baseline/release artifacts, and UI integration) completing Phase 3's persistent graph intelligence, natural-language query routing, grounded answer generation, and evaluation framework.  
> **Requirements Addressed:** **FR-03** (Node Roles `Test`/`EntryPoint`, `Variable`, `DocChunk`, `INITIALIZES`/`REFERENCES`/`USES_FIXTURE`/`TESTS`/`DOCUMENTED_BY` Schema), **FR-04** (Dynamic Construct Warnings), **FR-06 / FR-07** (Snapshot-Scoped Neo4j Persistence & Exhaustive Blast-Radius Impact Queries), **FR-08** (Impacted Test & Documentation Discovery via CLI, Graph DB, and Pytest Selectors), **FR-09** (Hybrid Dense/Sparse Retrieval, Shared-State & Supplemental Evidence), **NFR-02** (Zero-Token Structural Answers & Cached Local Embeddings).  
> **Audience:** Full-team reference guide (Static Analysis, Graph DB Engineers, RAG Pipeline, CLI/UI, Evaluation & QA Reviewers).

---

## 1. Executive Summary: Why Milestone 3 Exists

After **Milestone 2** delivered the in-memory GraphRAG pipeline (`rag/`) and interactive demo UI, **Milestone 3** bridged the gap between an in-memory prototype and a persistent, snapshot-verified, end-to-end question-answering system:

1. **Multi-Repo & Multi-Commit Collisions in Neo4j:** Previously, `Neo4jStore` enforced a global unique constraint on `CodeNode.id`. Analyzing two repositories with overlapping symbol names or two commits of the same repository silently overwrote existing nodes.
2. **Incomplete Python & Pytest Static Modeling:** Constructor calls to subclasses without their own `__init__` (`DiscountedItem`), `super()` calls, typed receivers, module-level configuration reads, decorators/callbacks, and `pytest` fixtures (`conftest.py`, `autouse`, `TestCase` hooks) needed explicit, distinguishable graph edges rather than conflating references with invocations.
3. **Disconnected RAG Chunks & Unverified Excerpts:** `DocChunk`s existed only as in-memory RAG `Chunk` objects and were not persisted in Neo4j or verified against exact physical source lines at query time.
4. **No Natural-Language Router or Grounded Answer Synthesis:** Users had to supply a target symbol manually, and there was no LLM synthesis layer with local claim/quote verification, abstention handling, or zero-token structural short-circuiting.
5. **No Quantitative Evaluation Harness:** Milestone 2 had unit tests and a sample distractor check, but no end-to-end question-only baseline, retrieval ablation, surface-parity check (CLI vs. browser), or paired comparison against direct prompting.

### Key Pillars Implemented in Milestone 3

1. **Snapshot Metadata, Physical-Line Alignment & Expanded Python/Pytest Relations (`models.py`, `analysis/extractor.py`, `analysis/relations.py`, `analysis/source.py`, `analysis/test_selection.py`):**
   * Attaches `repository_root`, `commit_hash`, `is_dirty`, `content_fingerprint`, `snapshot_options`, `skipped_files`, and `symbol_aliases` to `CodeGraph`.
   * Separates `EdgeKind.CALLS` from `EdgeKind.INITIALIZES` (resolved `__init__`), `EdgeKind.REFERENCES` (reads, decorators, callbacks), `EdgeKind.USES_FIXTURE`, and `EdgeKind.TESTS`, and adds `NodeKind.VARIABLE` and `NodeKind.DOC_CHUNK` alongside `NodeRole.TEST` and `NodeRole.ENTRY_POINT`.
   * Normalizes Python source reading (`read_source`, `physical_lines`) so AST line numbers, code-document slicing, and citation verification agree on physical lines.
2. **Snapshot-Scoped Neo4j Persistence & Exhaustive Impact Queries (`rag/doc_graph.py`, `graph/neo4j_store.py`, `analysis/dependencies.py`):**
   * Namespaces nodes in Neo4j by revision (`sha256(repository_root + commit_hash)`) and snapshot digest (`sha256(revision + content_fingerprint + commit_hash + is_dirty)`), with `select_exact_snapshot()` and `select_latest_snapshot()`.
   * Implements iterative **1-hop frontier expansion** (`blast_radius`, `explanation_scope`, `impacted_tests`, `related_doc_chunks`) while preventing modules reached upstream via `CALLS` from fanning out into unrelated sibling functions.
3. **Persistent SQLite Snapshot & Vector Cache (`rag/prepared.py`):**
   * Stores prepared `CodeGraph` + `Chunk` snapshots in `ask-v1.sqlite` keyed by `repository_fingerprint()` (covering `EXTRACTION_SCHEMA`, `CHUNK_SCHEMA`, Jedi version, source roots, excludes, `max_chars`, and SHA-256 of every Python and Markdown file).
   * Caches embeddings per `(embedding_model_key, sha256(embed_text))` in the `vectors` table so scoped and global indexes reuse vectors without re-embedding.
4. **Deterministic Query Router (`rag/router.py`):**
   * Classifies natural-language questions via `plan_query(symbol, question, graph)` into `graph` (zero-token structural answers for `callers`, `callees`, `impact`, `tests`), `hybrid` (graph-scoped RAG + LLM synthesis for `explain` or compound `"what breaks and why"`), or `vector` (repository-wide dense search), raising `QueryClarification` when a short name is ambiguous.
5. **Grounded Answer Generation, Claim Verification & Evaluation (`rag/answer.py`, `rag/evidence.py`, `rag/python_evidence.py`, `rag/comparison.py`, `evaluation/`):**
   * Synthesizes structured JSON claims with verbatim quotes via LiteLLM (`gemini/` or `openrouter/`), validates citations against physical source lines (`verify_hits`), checks quantities/units/negations/call-direction/guarded early exits, and falls back to `ABSTENTION` or `PARTIAL_ANSWER` when claims fail verification.
   * Ships `cag ask`, `cag analyze`, `cag impact`, Gradio/FastAPI `ui-2.py`, a CI workflow (`.github/workflows/neo4j-integration.yml`), and the `evaluation/` benchmark suite.

### Quantitative Impact: Milestone 2 vs. Milestone 3

| Metric / Dimension | Milestone 2 (`main` at `866ffed`) | Milestone 3 (`main` at `ce2c8df`) | Delta & Architectural Impact |
| :--- | :--- | :--- | :--- |
| **Node & Edge Types** | 3 `NodeKind`s, 4 `EdgeKind`s | **5 `NodeKind`s** (`+Variable`, `+DocChunk`), **2 `NodeRole`s** (`Test`, `EntryPoint`), **9 `EdgeKind`s** | Models constructors, references, fixtures, tests, and docs explicitly |
| **Graph Persistence** | Global `CodeNode.id` (overwrote multi-repo/commit) | **Snapshot-scoped Neo4j** (`snapshot_id` + digest selection) + **SQLite `ask-v1.sqlite`** | Safe multi-repo/commit storage & local snapshot/vector caching |
| **Query Capabilities** | Manual symbol + retrieval only | **Zero-token `graph` route + `hybrid` / `vector` routes + `cag ask`** | Natural-language routing with clarification & pytest selector output |
| **Answer Grounding** | Top-k chunks returned raw | **JSON claim/quote verification + snapshot freshness check** | Rejects stale snapshots, fabricated quotes, and mismatched units/negations |
| **Automated Tests** | 25 tests (`10 files`) | **171 passed, 3 skipped** *(in 97.80s on `main`; live Neo4j tests skip without `NEO4J_TEST_URI`)* | **+146 passing tests** covering routing, grounding, snapshots, CLI & Neo4j |
| **Evaluation Suite** | 1 sample distractor check | **`evaluation/` suite** (6 regression cases, 10 Ask baseline, 30 usability, 30 Phase 4 holdout, surface parity, retrieval ablation) | Quantitative latency, token, recall, MRR, and correctness tracking |

---

## 2. Commit-by-Commit Changelog on Milestone 3

Milestone 3 spans two pull requests merged into `main`: PR #3 (`feature/neo4j-impact-queries`) and PR #4 (`pahse3`).

| Order | Commit | Author | Message | Primary Area & Requirement Addressed |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `d5d3d19` | Eyad-Helmy | `demo ui` | Added `src/codearchguard/ui-2.py` and `docs/milestone2_architecture.md`. |
| **2** | `af97452` | Eyad-Helmy | `Updated Readme` | Updated `README.md` with Milestone 2/3 setup and usage. |
| **3** | `5f84eec` | Eyad-Helmy | `feat: add repository snapshot analysis metadata` | `models.py`, `extractor.py`: Git snapshot metadata (`commit_hash`, `is_dirty`), scoped `has_dynamic_warning`, `NodeRole.TEST` & `NodeRole.ENTRY_POINT`. |
| **4** | `2824449` | Eyad-Helmy | `DocChunks added and changes applied to Neo4j` | `rag/doc_graph.py`, `neo4j_store.py`, `rag/pipeline.py`: `NodeKind.DOC_CHUNK`, `EdgeKind.DOCUMENTED_BY`, legacy `code_id` migration, snapshot-scoped `save()`. |
| **5** | `bebb272` | Eyad-Helmy | `Neo4j blast radius query` | `neo4j_store.py`, `graph_scoped_retriever.py`, `cli.py`: Iterative 1-hop frontier Neo4j BFS, `impacted_tests()`, `related_doc_chunks()`, `cag analyze` / `cag impact`. |
| **6** | `10a4674` | Eyad-Helmy | `Merge pull request #3 from Eyad-Helmy/feature/neo4j-impact-queries` | Integrated snapshot metadata, `DocChunk` persistence, and Neo4j impact queries into `main`. |
| **7** | `56d74b8` | Tanahy05 | `Connect graph-scoped answers to Gemini through LiteLLM` | `rag/answer.py`, `cli.py`, `pyproject.toml`: Initial LiteLLM answer generation and `cag ask`. |
| **8** | `95f1862` | Tanahy05 | `Load local Gemini credentials and install project requirements` | `.env.example`, `rag/answer.py`, `requirements.txt`: `.env` loading for provider credentials. |
| **9** | `57ec692` | Tanahy05 | `Validate evidence references in generated answers` | `rag/answer.py`, `tests/test_answer.py`: Initial citation/evidence ID validation. |
| **10** | `f10efa2` | Tanahy05 | `another one` | `rag/router.py`, `rag/prepared.py`, `rag/answer.py`, `cli.py`: Added query router (`plan_query`) and persistent SQLite preparation (`prepare_repository`). |
| **11** | `e899401` | Tanahy05 | `Who knows atp, just put the ai in the bag bro` | `rag/evidence.py`, `test_neo4j_routing.py`, `test_phase3_workflow.py`, `ui-2.py`: Evidence verification against source files and UI integration. |
| **12** | `c5caf1d` | Tanahy05 | `it's time for phase 4 bro, why u still here?` | `rag/comparison.py`, `evaluation/`: Two-arm comparison service (`compare_repository`) and initial evaluation runner. |
| **13** | `554908e` | Eyad-Helmy | `phase-3-fixes/establish-baseline` | `evaluation/ask-baseline.json`, `evaluation/ask_cases.json`: Froze question-only `ask_repository` baseline. |
| **14** | `eee1811` | Eyad-Helmy | `phase-3-fixes/consistant line splitting and cache fingerprints` | `analysis/source.py`, `code_ingestion.py`, `prepared.py`: Unified `read_source` / `physical_lines` and schema-versioned fingerprints. |
| **15** | `3aabd95` | Eyad-Helmy | `Finalize structural query routing and evaluation baseline` | `analysis/relations.py`, `analysis/dependencies.py`, `analysis/test_selection.py`, `docs/phase3-readiness.md`: Separated `INITIALIZES`/`REFERENCES`/`USES_FIXTURE`/`TESTS`, fixed module sibling fan-out, added `phase3-readiness.md`. |
| **16** | `35e8b2a` | Eyad-Helmy | `Record Phase 3 release evaluation and verify deployment parity` | `.github/workflows/neo4j-integration.yml`, `evaluation/release_*.py`, `evaluation/browser_latency.py`: Recorded Phase 3 release run, retrieval ablation, surface parity, and CI Neo4j workflow. |
| **17** | `aa51100` | Tanahy05 | `idk man` | `rag/answer.py`, `rag/router.py`, `rag/graph_scoped_retriever.py`, `tests/test_supplemental_retrieval.py`: Supplemental retrieval and claim grounding refinements. |
| **18** | `05ac1f6` | Eyad-Helmy | `fix(rag): improve answer grounding and retrieval routing` | `rag/python_evidence.py`, `evaluation/usability_*.py`, `evaluation/phase4_holdout.json`, `docs/CodeArchGuard paired question audit.pdf`: Guarded early-exit/parameter checks, 30-case usability replay, 30-case Phase 4 holdout. |
| **19** | `ce2c8df` | Eyad-Helmy | `Merge pull request #4 from Eyad-Helmy/pahse3` | Integrated full Phase 3 routing, grounding, persistence, UI, and evaluation suite into `main`. |

---

## 3. End-to-End System Architecture & Data Flow

### Updated Data Model (`src/codearchguard/models.py`)

```mermaid
classDiagram
    class NodeKind {
        <<enum>>
        MODULE
        CLASS
        FUNCTION
        VARIABLE
        DOC_CHUNK
    }
    class NodeRole {
        <<enum>>
        TEST
        ENTRY_POINT
    }
    class EdgeKind {
        <<enum>>
        DEFINES
        IMPORTS
        TESTS
        CALLS
        INITIALIZES
        REFERENCES
        USES_FIXTURE
        INHERITS
        DOCUMENTED_BY
    }
    class SnapshotOptions {
        +bool use_jedi
        +tuple~str~? source_roots
        +tuple~str~ exclude_dirs
        +int max_chars
    }
    class Node {
        +str id
        +NodeKind kind
        +str name
        +str file
        +int start_line
        +int end_line
        +str docstring
        +bool has_dynamic_warning
        +frozenset~NodeRole~ roles
        +str content
        +str owner_symbol_id
        +str source_type
        +int docstring_first_line
        +int docstring_last_line
        +bool docstring_lines_aligned
        +str test_selector
    }
    class CodeGraph {
        +dict nodes
        +set edges
        +str repository_root
        +str? commit_hash
        +bool? is_dirty
        +str content_fingerprint
        +str persisted_digest
        +SnapshotOptions snapshot_options
        +dict skipped_files
        +dict symbol_aliases
        +add_role(node_id, role)
    }
    CodeGraph "1" --> "many" Node
    CodeGraph --> SnapshotOptions
    Node --> NodeKind
    Node --> NodeRole
    CodeGraph --> EdgeKind
```

### Persistence, Routing & Grounded Query Pipeline

```mermaid
flowchart TD
    subgraph PREP ["1. Offline Preparation & Snapshot Caching (prepared.py / pipeline.py)"]
        FP["repository_fingerprint(root, options)\nSHA-256 of schema versions + Jedi + roots + all .py/.md"]
        EXT["extract_graph(root)\n+ relations.py + test_selection.py + _git_snapshot()"]
        ING["extract_code_documents() + extract_documents()\n+ chunk_documents() + attach_doc_chunks()"]
        SQL[("ask-v1.sqlite\nsnapshots + vectors tables")]
        NEO[("Neo4j 5 (optional)\nsnapshot_id = sha256(rev):node.id")]
        FP --> EXT --> ING --> SQL
        ING -->|"cag analyze --neo4j-uri"| NEO
    end

    subgraph ROUTE ["2. Query Routing (router.py: plan_query)"]
        Q(["User Question + Optional Symbol\n(cag ask / Browser Ask)"])
        PR["plan_query(symbol, question, graph)"]
        CLARIFY["QueryClarification\n(ambiguous short name)"]
        R_GRAPH["Route: graph\n(callers, callees, impact, tests)"]
        R_HYBRID["Route: hybrid\n(explain or compound impact + why)"]
        R_VECTOR["Route: vector\n(repo-wide question, no symbol)"]
        Q --> PR
        PR -->|"ambiguous"| CLARIFY
        PR --> R_GRAPH & R_HYBRID & R_VECTOR
    end

    subgraph EXEC ["3. Execution, Evidence Verification & Grounding (answer.py / evidence.py)"]
        STRUCT["Zero-Token Structural Answer\n(Neo4j or dependencies.py + pytest selector + dynamic warning)"]
        SCOPED["Graph-Scoped Hybrid Retrieval\n(blast_radius / explanation_scope + shared_state + supplemental)"]
        GLOBAL["Global Dense Retrieval\n(retrieve_global)"]
        VERIFY["verify_hits(repo, graph, chunks, result)\n+ check_snapshot(repo, graph)"]
        LLM["LiteLLM JSON Synthesis (EXCERPT_LIMIT=2500, OUTPUT_TOKEN_LIMIT=512)\n+ Claim/Quote/Quantity/Unit/Python-Evidence Checks"]
        OUT(["Verified Answer / PARTIAL_ANSWER / ABSTENTION\n+ Pytest Selectors + Citations"])

        R_GRAPH --> STRUCT --> OUT
        R_HYBRID --> SCOPED --> VERIFY
        R_VECTOR --> GLOBAL --> VERIFY
        VERIFY --> LLM --> OUT
    end
```

---

## 4. Deep-Dive into Subsystems & Technical Decisions

### 4.1 Static Analysis Expansion, Physical Lines & Pytest Selection
* **Physical-Line Consistency (`analysis/source.py`):** `read_source()` normalizes `\r\n` and `\r` to `\n` before detecting the Python encoding cookie, and `physical_lines()` splits strictly on `\n` (rather than `splitlines()`, which treats form feeds `\f` as line breaks). Both `extractor.py`, `code_ingestion.py`, and `evidence.py` share this helper so AST line numbers always match citation verification.
* **Separated Relationship Semantics (`models.py`, `analysis/relations.py`):**
  * `EdgeKind.CALLS` records function/class calls, while `EdgeKind.INITIALIZES` links a constructor call site directly to the resolved `__init__` (preserving both facts instead of overwriting the class call).
  * `EdgeKind.REFERENCES` captures module constant/variable reads (`NodeKind.VARIABLE`), bare decorators, and callback arguments without claiming an invocation.
  * Lexical `_Scope` tracking handles scoped imports, explicit re-exports, simple aliases, typed parameters/annotations, `self.<attr>` fields assigned in `__init__`, and resolvable `super()` calls.
* **Scoped Dynamic Warnings & Roles (`analysis/relations.py`, `models.py`):** `NodeRole.TEST` and `NodeRole.ENTRY_POINT` are stored in `Node.roles` via `CodeGraph.add_role()`. `has_dynamic_warning` flags only the directly enclosing symbol using `eval`, `exec`, `__import__`, `importlib.import_module`, or non-literal `getattr()`.
* **Static Pytest Discovery (`analysis/test_selection.py`):** `connect_pytest()` resolves `@pytest.fixture` (including `name=`, `autouse=True`, `pytest.mark.usefixtures`, `pytest.mark.parametrize(..., indirect=...)`, and ancestor `conftest.py` files) and `unittest.TestCase` setup/teardown hooks, emitting `EdgeKind.USES_FIXTURE`, `EdgeKind.TESTS`, and runnable `node.test_selector` strings (formatted by `format_pytest_instruction()`).
* **Bounded Graph Traversal (`analysis/dependencies.py`):** `compute_graph_blast_radius()` traverses upstream `IMPACT_EDGES` (`CALLS`, `INITIALIZES`, `INHERITS`, `REFERENCES`, `USES_FIXTURE`, `TESTS`) and forward `DEFINES` **only** from `start_symbol` or `NodeKind.CLASS`—preventing a module reached via a `__main__` call from fanning out into unrelated sibling functions. `compute_explanation_scope()` follows downstream `EXPLANATION_EDGES` (`CALLS`, `INITIALIZES`, `INHERITS`, `REFERENCES`) up to `EXPLANATION_HOPS = 2`, adding enclosing containers afterward for display context.

### 4.2 `DocChunk` Graph Nodes & Snapshot-Scoped Neo4j Persistence
* **Graph-Linked Chunks (`rag/doc_graph.py`):** `doc_chunk_node_id(chunk)` namespaces chunks as `docchunk:{chunk.id}` and `attach_doc_chunks(graph, chunks)` links each chunk to its `owner_symbol_id` via `EdgeKind.DOCUMENTED_BY` (leaving repository-wide `"__repo__"` Markdown chunks unlinked).
* **Non-Destructive Migration & Snapshot Isolation (`graph/neo4j_store.py`):**
  * `init_schema()` drops the legacy `code_id` constraint, backfills older nodes with `legacy:<id>`, and creates a unique constraint on `n.snapshot_id` plus indexes on `n.kind` and `n.owner_symbol_id`.
  * `_revision_namespace()` hashes `repository_root + commit_hash`, `_snapshot_namespace()` incorporates `content_fingerprint` and `is_dirty`, and `save()` writes a snapshot digest marker so `select_exact_snapshot(graph)` verifies exact checkout parity while `select_latest_snapshot(graph)` supports revision-level CLI queries.
  * `Neo4jStore._scope()` mirrors `dependencies.py` in Cypher using iterative 1-hop frontier BFS (`blast_radius` upstream, `explanation_scope` downstream), and `Neo4jStore` exposes `direct_callers()`, `direct_callees()`, `has_dynamic_warnings()`, `impacted_tests()`, and `related_doc_chunks()`.

### 4.3 Persistent SQLite Snapshot & Vector Cache (`rag/prepared.py`)
* `repository_fingerprint(root, options)` hashes `EXTRACTION_SCHEMA = 5`, `CHUNK_SCHEMA = 3`, `jedi.__version__`, discovered source roots, Python/Markdown exclude directories, `max_chars`, and every source file's relative path + SHA-256 content digest.
* `prepare_repository(repo, options)` stores serialized `CodeGraph` + `Chunk` payloads in `ask-v1.sqlite` (`snapshots` table) and re-checks the fingerprint after ingestion to reject concurrent edits.
* `hydrate_scope_embeddings(nodes, embedder)` caches dense vectors in the `vectors` table keyed by `(embedding_model_key(embedder), sha256(MetadataMode.EMBED text))`, ensuring model revisions or metadata changes invalidate stale vectors.

### 4.4 Deterministic Query Router (`rag/router.py`)
* `plan_query(symbol, question, graph)` parses natural-language questions before touching any embedding index or LLM provider:
  * **`graph` route (0 LLM tokens):** Matches `callers`, `callees`, `impact`, and `tests` patterns (including `"what breaks if I change X"` and `"which tests cover X"`), resolving short names or dotted paths via `_target()` / `resolve_symbol()`.
  * **`hybrid` route:** Triggered for `"how does X work"`, `"explain X"`, two-function comparisons, or compound questions (`"what breaks if X changes and why"`), combining deterministic structural facts with scoped RAG synthesis.
  * **`vector` route:** Fallback for broad repository/ADR questions without a selected or resolved symbol.
  * **`QueryClarification`:** Raised when a short name matches multiple symbols in `graph`, prompting the user with candidate IDs rather than guessing.

### 4.5 Graph-Scoped Retrieval, Shared State & Supplemental Evidence (`rag/graph_scoped_retriever.py`, `rag/evidence.py`)
* `retrieve_graph_scoped()` supports custom `scope` sets (e.g., `compute_explanation_scope` for explanations or `Neo4jStore` scopes when `CAG_NEO4J_URI` is configured) and adds two targeted recall mechanisms:
  * **Shared-State Slot (`shared_state_chunk_id`):** Inspects AST subscript/method reads and writes (`_mapping_keys`) to surface a paired reader/writer chunk when a question asks about shared state (e.g., Flask session `flashes`).
  * **Supplemental Retrieval (`supplemental_chunk_ids`):** Adds bounded supplemental chunks when needed for compound or policy questions.
* `verify_hits(repo, graph, chunks, result)` and `check_snapshot(repo, graph)` verify every hit against `graph.nodes`, chunk metadata, scope membership, and exact `physical_lines` on disk before any excerpt reaches the LLM.

### 4.6 Grounded Answer Generation & Claim Verification (`rag/answer.py`, `rag/python_evidence.py`)
* `ask_repository()` orchestrates preparation, routing, optional Neo4j delegation, retrieval, and generation, returning deterministic structural answers immediately on `graph` routes (with `pytest` commands and `DYNAMIC_COVERAGE_WARNING` when applicable).
* On `hybrid` and `vector` routes, `generate_answer()` prompts the configured LiteLLM model (`CAG_LLM_MODEL`, default `gemini/gemini-flash-latest`, `EXCERPT_LIMIT = 2500`, `OUTPUT_TOKEN_LIMIT = 512`) to emit JSON `{"claims": [{"text", "evidence_ids", "quotes"}]}`.
* `_verify_claim()` and `_render_claims()` validate:
  1. Referenced `evidence_ids` exist and every quote is a verbatim substring of its cited excerpt (with whitespace/context checks).
  2. Quantities, units (`%`, `ms`, `s`, `KB`, `MB`, `GB`, etc.), arithmetic operators, and negation polarity align between claim and quote.
  3. Call direction (`_verify_call_direction`) and Python-specific facts (`python_evidence.py`: `supports_guarded_no_call`, `required_parameters`) match the source AST.
* Claims that fail verification are dropped: if all claims pass, status is `answered`; if some survive, `PARTIAL_ANSWER` is returned; if none survive, `VERIFICATION_FAILED` (or `ABSTENTION` when the model returns empty claims) is returned—and `cag ask` still prints the verified source excerpts on failure.

### 4.7 Unified `cag` CLI, Interactive Web UI (`ui-2.py`) & Comparison (`rag/comparison.py`)
* **`cli.py`:** Provides `cag analyze`, `cag impact`, and `cag ask` (with `--neo4j-uri`, `--show-route`, `--no-jedi`, `--top-k`, and `.env` credential loading).
* **`ui-2.py`:** Gradio/FastAPI web interface (`cag ui` / `python app.py`) exposing repository exploration, Blast Radius visualization, **Ask** (backed by `ask_repository`), and **Compare answers** (backed by `compare_repository` in `rag/comparison.py`, comparing `global_dense` vs. `graph_hybrid` under identical corpus, embedder, and generation rules).

### 4.8 Automated Evaluation Harness & CI (`evaluation/`, `.github/workflows/neo4j-integration.yml`)
* **`evaluation/run.py`:** Runs both the 6-case symbol-supplied comparison (`cases.json` on `evaluation/fixture/` + pinned Flask) and the 10-case question-only Ask baseline (`ask_cases.json`).
* **`evaluation/release_pair.py` & `evaluation/release_surfaces.py`:** Run paired DocHop vs. direct-prompting evaluations, 4-arm retrieval ablations (global/scoped × dense/hybrid), and CLI vs. browser HTTP parity checks.
* **`evaluation/usability_replay.py` & `evaluation/usability_report.py`:** Replay 30-case usability (`usability_cases.json`) and 30-case holdout (`phase4_holdout.json`) suites across a warehouse fixture, Blinker 1.9.0, and ItsDangerous 2.2.0, rendering HTML side-by-side reports.
* **`.github/workflows/neo4j-integration.yml`:** CI workflow spinning up `neo4j:5.26.34` to run `tests/test_neo4j_routing.py` and `tests/test_structural_answers.py` against a live database.

---

## 5. End-to-End Trace Walkthrough

1. **Ingest & Persist Snapshot to Neo4j:**
   ```powershell
   cag analyze tests/fixtures/sample_repo --neo4j-uri bolt://localhost:7687
   ```
   Computes `repository_fingerprint`, extracts `CodeGraph` (`Module`, `Class`, `Function`, `Variable`, `DocChunk`) with `NodeRole`s and `test_selector`s, caches the snapshot in `ask-v1.sqlite`, and writes snapshot-namespaced nodes and edges to Neo4j.
2. **Zero-Token Structural Query (`cag ask`):**
   ```powershell
   cag ask tests/fixtures/sample_repo "Who calls DiscountedItem?" --show-route
   ```
   `plan_query()` selects `Route: graph`. `ask_repository()` queries `direct_callers()` (returning `shop.billing.make_item` at `shop/billing.py:5` and its resolved initializer `shop.models.Item.__init__`) with **0 LLM tokens** and **0 embedding calls**.
3. **Grounded Hybrid Query (`cag ask`):**
   ```powershell
   cag ask evaluation/fixture "What breaks if apply_discount changes and why?" --show-route
   ```
   `plan_query()` selects `Route: hybrid`. Deterministic impact and runnable `pytest` selectors are gathered first; `retrieve_graph_scoped()` scopes chunks to the blast radius (including `adr.md`); `verify_hits()` checks physical lines; and `generate_answer()` synthesizes verified claims with verbatim quotes.

---

## 6. Automated Test Suite & Phase 3 Evaluation Summary

### Full Test Suite Verification (`main` at `ce2c8df`)

Running `python -m pytest -q` on `main` after PR #4 merged:
* **Result:** **`171 passed, 3 skipped in 97.80s (0:01:37)`**
* **Skipped (3):** Live Neo4j integration checks skip automatically when `NEO4J_TEST_URI` is unset (verified in CI via `.github/workflows/neo4j-integration.yml`).
* **Test Modules (`tests/`):** `test_answer.py`, `test_chunking.py`, `test_claim_grounding.py`, `test_cli.py`, `test_code_ingestion.py`, `test_doc_graph.py`, `test_extractor.py`, `test_full_ingestion.py`, `test_graph_scoped_retriever.py`, `test_ingestion.py`, `test_llama_embedder.py`, `test_neo4j_routing.py`, `test_neo4j_store.py`, `test_phase3_workflow.py`, `test_pipeline.py`, `test_quality_comparison.py`, `test_query_router.py`, `test_retriever.py`, `test_snapshot.py`, `test_structural_answers.py`, `test_supplemental_retrieval.py`, `test_visualize.py`.

### Recorded Phase 3 Evaluation Highlights (`evaluation/README.md`)
* **Usability & Holdout Replays:** After final grounding/routing fixes on `usability_cases.json`, DocHop scored **25/30 complete and 5/30 partial**; on the 30-question `phase4_holdout.json` initial run, DocHop scored **22/30** vs. **19/30** for direct Gemma (and **9,750** vs. **68,406** input+output tokens on the 16 questions both answered fully, with **89 ms** warm graph p95 and **1.20 s** warm generated p95 on the warehouse fixture).
* **Retrieval Ablation (6 regression cases, BGE-small, top-5):** Graph-scoped hybrid achieved **34 ms median / 38 ms p95** ranking time (vs. **240 ms / 1,375 ms** for global dense) and **0.640 MRR** (vs. **0.590** for global dense), with **90%** vs. **100%** gold-fragment recall (missing the reader in Flask flash-storage).
* **Phase 4 Entry Run (`evaluation/release-ask.json` vs. `evaluation/release-direct.json`, Dec 5, 2026):** On the 16-question release workload (10 baseline + 6 held-out) using `openrouter/google/gemma-4-26b-a4b-it`, DocHop used **84.3% fewer reported tokens** (9,971 vs. 63,569) but scored **4/16** fully correct vs. **9/16** for direct prompting—resulting in a **no-go** decision for Phase 4 until the remaining routing and generation gaps are closed.

---

## 7. Known Gaps & Roadmap: Moving into Phase 4

As documented in [phase3-readiness.md](file:///c:/Users/meyad/Desktop/depi0/technical/grad_project/CodeArchGuard/DocHop/docs/phase3-readiness.md) and [evaluation/README.md](file:///c:/Users/meyad/Desktop/depi0/technical/grad_project/CodeArchGuard/DocHop/evaluation/README.md), the following items gate the Phase 4 release & defense milestone:

1. **Close Natural-Language Routing & Target Resolution Gaps:** Ensure held-out paraphrases resolve the intended operation and target symbol before generation (avoiding premature fallback to unguided `vector` search).
2. **Improve Grounded Answer Completeness Without Relaxing Verification:** Recover from single-claim citation failures without withholding valid claims, and ensure compound questions retain both implementation details and policy/ADR constraints.
3. **Cold Flask Latency & Explorer Cache Alignment:** Cold Flask BGE preparation + first retrieval took **164.982 s** (exceeding the 90 s browser HTTP timeout); unify `ui-2.py` explorer caching with `ask-v1.sqlite` and make indexing progress visible.
4. **Live Neo4j & Clean-Install Verification:** Confirm the hosted GitHub Actions `.github/workflows/neo4j-integration.yml` run passes cleanly on `main`.
5. **Phase 4 Deliverables:** Demo polish, preset walkthroughs, presentation deck, and defense preparation once Phase 4 entry criteria (≥90% routing/structural accuracy, ≥95% claim support, warm graph p95 < 1 s, warm generated p95 ≤ 5 s, ≥70% token reduction at comparable quality) are met.
