from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

from codearchguard.models import CodeGraph
from codearchguard.analysis.source import physical_lines, read_source
from codearchguard.rag.document import Document

TOP_LEVEL_SKIP_DIRS = {"venv", "node_modules", "build", "dist", "storage"}


def _should_skip_markdown_path(rel_path: Path, exclude_dirs=()) -> bool:
    """Skip hidden dot-directories (.git, .venv, .pytest_cache), build/storage, and test fixtures."""
    parts = rel_path.parts
    if not parts:
        return True
    if any(part.startswith(".") or part == "__pycache__" for part in parts):
        return True
    if parts[0] in TOP_LEVEL_SKIP_DIRS or set(exclude_dirs).intersection(parts[:-1]):
        return True
    if len(parts) >= 2 and parts[0] == "tests" and parts[1] == "fixtures":
        return True
    return False


def _infer_markdown_owner_symbol(text: str, graph: CodeGraph | None) -> str:
    """Return the most-mentioned dotted CodeGraph symbol ID in text, or '__repo__'."""
    if graph is None or not graph.nodes:
        return "__repo__"

    hits: Counter[str] = Counter()
    for node in graph.nodes.values():
        if "." not in node.id:  # skip bare 1-word top-level module names
            continue
        pattern = rf"(?<![\w.]){re.escape(node.id)}(?![\w.])"
        count = len(re.findall(pattern, text))
        if count:
            hits[node.id] = count

    if not hits:
        return "__repo__"

    # Most-mentioned symbol wins; ties broken by longest (most specific) ID
    return max(hits, key=lambda sym_id: (hits[sym_id], len(sym_id)))


def iter_markdown_files(root: Path, exclude_dirs=()):
    for path in sorted(root.rglob("*.md")):
        if not _should_skip_markdown_path(path.relative_to(root), exclude_dirs):
            yield path


def extract_markdown_documents(
    repo_root: str | Path,
    graph: CodeGraph | None = None,
) -> list[Document]:
    """Read each repository Markdown (.md) file as a single Document (chunking.py splits it later)."""
    root = Path(repo_root).resolve()
    documents: list[Document] = []

    exclude_dirs = graph.snapshot_options.exclude_dirs if graph is not None else ()
    for md_path in iter_markdown_files(root, exclude_dirs):
        rel_path = md_path.relative_to(root)

        try:
            text = read_source(md_path)
        except (OSError, UnicodeError) as error:
            if graph is not None:
                graph.skipped_files[rel_path.as_posix()] = str(error)
            continue

        if not text.strip():
            continue

        rel_str = str(rel_path).replace("\\", "/")
        documents.append(
            Document(
                id=f"md:{rel_str}",
                owner_symbol_id=_infer_markdown_owner_symbol(text, graph),
                source_type="markdown",
                source_file=rel_str,
                start_line=1,
                end_line=len(physical_lines(text)),
                text=text,
            )
        )

    return documents


def extract_documents(
    graph: CodeGraph,
    repo_root: str | Path | None = None,
) -> list[Document]:
    """Extract docstring Documents (including modules) and optional Markdown Documents."""
    documents: list[Document] = []

    for node in graph.nodes.values():
        if not node.docstring.strip():
            continue

        documents.append(
            Document(
                id=f"doc_{node.id}",
                owner_symbol_id=node.id,
                source_type="docstring",
                source_file=node.file,
                start_line=node.docstring_first_line or node.start_line,
                end_line=node.docstring_last_line or node.end_line,
                lines_aligned=node.docstring_lines_aligned,
                text=node.docstring.strip(),
            )
        )

    if repo_root is not None:
        documents.extend(extract_markdown_documents(repo_root, graph))

    return documents
