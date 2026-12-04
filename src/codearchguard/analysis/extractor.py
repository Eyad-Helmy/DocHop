"""Static analysis: walk a Python repo with `ast` and build a CodeGraph.

Index definitions first, then resolve relationships across the repository.
"""
from __future__ import annotations
import ast
import configparser
from pathlib import Path
import subprocess
from typing import Iterable

from codearchguard.analysis.relations import FUNCTION, PythonRelations
from codearchguard.analysis.source import physical_lines, read_source
from codearchguard.models import CodeGraph, Edge, EdgeKind, Node, NodeKind, NodeRole, SnapshotOptions

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "build", "dist", ".tox"}


def _path_from_root(root: Path, value: str) -> Path:
    # Convert a configured relative path into an absolute repository path.
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _pyproject_source_roots(root: Path) -> list[str]:
    # Read source locations declared by modern Python packaging tools.
    path = root / "pyproject.toml"
    if not path.is_file():
        return []
    try:
        try:
            import tomllib
        except ModuleNotFoundError:  # Python versions < 3.11
            import tomli as tomllib
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    tool = data.get("tool", {})
    setuptools = tool.get("setuptools", {})
    # Support the two common Setuptools declarations.
    roots = list(setuptools.get("packages", {}).get("find", {}).get("where", []))
    package_dir = setuptools.get("package-dir", {})
    if isinstance(package_dir, dict) and isinstance(package_dir.get(""), str):
        roots.append(package_dir[""])
    # Poetry stores each package's source location in its ``from`` field.
    for package in tool.get("poetry", {}).get("packages", []):
        if isinstance(package, dict) and isinstance(package.get("from"), str):
            roots.append(package["from"])
    return roots


def _setup_cfg_source_roots(root: Path) -> list[str]:
    # Read source locations from legacy declarative Setuptools configuration.
    path = root / "setup.cfg"
    if not path.is_file():
        return []
    parser = configparser.ConfigParser()
    try:
        parser.read(path, encoding="utf-8")
    except (OSError, configparser.Error):
        return []

    roots: list[str] = []
    if parser.has_option("options.packages.find", "where"):
        roots.extend(parser.get("options.packages.find", "where").split())
    if parser.has_option("options", "package_dir"):
        for line in parser.get("options", "package_dir").splitlines():
            key, separator, value = line.partition("=")
            if separator and not key.strip() and value.strip():
                roots.append(value.strip())
    return roots


def _setup_py_source_roots(root: Path) -> list[str]:
    """Read literal setuptools source-root declarations without executing setup.py."""
    path = root / "setup.py"
    if not path.is_file():
        return []
    try:
        tree = ast.parse(read_source(path), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return []

    roots: list[str] = []
    # Inspect only literal arguments to not execute project setup code.
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        for keyword in call.keywords:
            if keyword.arg == "package_dir" and isinstance(keyword.value, ast.Dict):
                for key, value in zip(keyword.value.keys, keyword.value.values):
                    if (isinstance(key, ast.Constant) and key.value == "" and
                            isinstance(value, ast.Constant) and isinstance(value.value, str)):
                        roots.append(value.value)
            elif (keyword.arg == "where" and isinstance(keyword.value, ast.Constant) and
                  isinstance(keyword.value.value, str)):
                roots.append(keyword.value.value)
    return roots


def discover_source_roots(root: Path, source_roots: Iterable[str | Path] | None = None) -> list[Path]:
    """Return source roots in precedence order: explicit, config, convention."""
    # An explicit caller choice takes priority over project configuration.
    declared = list(source_roots) if source_roots is not None else (
        _pyproject_source_roots(root) or _setup_cfg_source_roots(root) or _setup_py_source_roots(root)
    )
    # ``src`` is the only naming convention used when no configuration exists.
    if not declared and (root / "src").is_dir():
        declared = ["src"]

    resolved: list[Path] = []
    for value in declared:
        candidate = _path_from_root(root, str(value))
        # Reject invalid or external roots before scanning files.
        if not candidate.is_dir():
            raise ValueError(f"Source root does not exist or is not a directory: {value}")
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise ValueError(f"Source root must be inside the repository: {value}") from error
        if candidate not in resolved:
            resolved.append(candidate)
    return resolved


def module_name(root: Path, file: Path, source_roots: Iterable[Path] = ()) -> str:
    # Use the deepest matching root; otherwise retain the full repository path.
    source_root = next(
        (candidate for candidate in sorted(source_roots, key=lambda p: len(p.parts), reverse=True)
         if file.is_relative_to(candidate)),
        root,
    )
    # Convert ``source_root/pkg/file.py`` into ``pkg.file``.
    rel = file.relative_to(source_root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def iter_python_files(root: Path, exclude_dirs=()):
    excluded = SKIP_DIRS.union(exclude_dirs)
    for p in sorted(root.rglob("*.py")):
        if not excluded.intersection(p.relative_to(root).parts[:-1]):
            yield p


class _FileInfo:
    def __init__(self, mod: str, rel: str, path: Path, source: str, tree: ast.Module, jedi):
        self.mod, self.rel, self.path, self.source, self.tree = mod, rel, path, source, tree
        self.jedi = jedi


def _git_snapshot(root: Path) -> tuple[str | None, bool | None]:
    """Return the checked-out commit and dirty state, or nulls outside Git."""
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    return head, bool(status.strip())


def _is_test_file(rel: str) -> bool:
    name = Path(rel).name
    return name.startswith("test_") or name.endswith("_test.py")


def _docstring_location(owner, source_lines):
    raw = ast.get_docstring(owner, clean=False)
    if not raw or not raw.strip():
        return {}
    literal = owner.body[0].value
    first, last = literal.lineno, literal.end_lineno
    # AST columns count UTF-8 bytes. Compare the exact literal body before
    # mapping decoded text lines to physical lines (escapes can change counts).
    lines = source_lines[first - 1:last]
    encoded = [line.encode("utf-8") for line in lines]
    encoded[-1] = encoded[-1][:literal.end_col_offset]
    encoded[0] = encoded[0][literal.col_offset:]
    token = b"\n".join(encoded).decode("utf-8")
    body = token.lstrip("rRuU")
    aligned = any(body == quote + raw + quote for quote in ('"""', "'" * 3, '"', "'"))
    if aligned:
        first += raw[:len(raw) - len(raw.lstrip())].count("\n")
    return dict(docstring_first_line=first, docstring_last_line=last,
                docstring_lines_aligned=aligned)


def jedi_resolver(enabled: bool):
    if enabled:
        try:
            import jedi
            return jedi
        except ImportError:
            pass
    return None


def extract_graph(root: str | Path, source_roots: Iterable[str | Path] | None = None,
                  *, use_jedi: bool = True, exclude_dirs=(), parsed_files=None) -> CodeGraph:
    root = Path(root).resolve()
    options = SnapshotOptions(use_jedi=use_jedi, exclude_dirs=tuple(exclude_dirs),
                              source_roots=tuple(map(str, source_roots)) if source_roots is not None else None)
    # Decide import roots once, then reuse them for every scanned file.
    resolved_source_roots = discover_source_roots(root, options.source_roots)
    commit_hash, is_dirty = _git_snapshot(root)
    graph = CodeGraph(
        repository_root=str(root),
        commit_hash=commit_hash,
        is_dirty=is_dirty,
        snapshot_options=options,
    )
    files: list[_FileInfo] = []

    # ---- Pass 1: definitions -------------------------------------------
    resolver = jedi_resolver(use_jedi)
    for path in iter_python_files(root, options.exclude_dirs):
        try:
            source = read_source(path)
            tree = ast.parse(source, filename=str(path))
        except (SyntaxError, UnicodeError, OSError) as error:
            graph.skipped_files[path.relative_to(root).as_posix()] = str(error)
            continue
        mod, rel = module_name(root, path, resolved_source_roots), path.relative_to(root).as_posix()
        info = _FileInfo(mod, rel, path, source, tree, resolver)
        source_lines = physical_lines(source)
        if parsed_files is not None:
            parsed_files[path] = (source_lines, tree)
        files.append(info)
        graph.add_node(Node(mod, NodeKind.MODULE, mod.split(".")[-1] or mod, rel,
                            1, len(source_lines), ast.get_docstring(tree) or "",
                            **_docstring_location(tree, source_lines)))
        if _is_test_file(rel):
            graph.add_role(mod, NodeRole.TEST)
        _collect_defs(graph, tree.body, mod, rel, source_lines)

    relations = PythonRelations(graph, files)
    relations.collect(files)
    from codearchguard.analysis.test_selection import connect_pytest

    connect_pytest(graph, relations.functions, relations.decorators, relations.bases, relations.mro)
    return graph


def _collect_defs(graph, body, parent, rel, source_lines):
    for stmt in body:
        if isinstance(stmt, (ast.ClassDef, *FUNCTION)):
            kind = NodeKind.CLASS if isinstance(stmt, ast.ClassDef) else NodeKind.FUNCTION
            symbol = f"{parent}.{stmt.name}"
            graph.add_node(Node(symbol, kind, stmt.name, rel, stmt.lineno,
                                stmt.end_lineno or stmt.lineno, ast.get_docstring(stmt) or "",
                                **_docstring_location(stmt, source_lines)))
            graph.add_edge(Edge(parent, symbol, EdgeKind.DEFINES, stmt.lineno))
            _collect_defs(graph, stmt.body, symbol, rel, source_lines)
        elif graph.nodes[parent].kind == NodeKind.MODULE and isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id.isupper() and stmt.value is not None:
                    symbol = f"{parent}.{target.id}"
                    graph.add_node(Node(symbol, NodeKind.VARIABLE, target.id, rel, stmt.lineno,
                                        stmt.end_lineno or stmt.lineno))
                    graph.add_edge(Edge(parent, symbol, EdgeKind.DEFINES, stmt.lineno))
