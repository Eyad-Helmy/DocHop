"""Build citable code excerpts from the same AST and physical lines as the graph."""
import ast
from pathlib import Path

from codearchguard.analysis.source import physical_lines, read_source
from codearchguard.models import CodeGraph, NodeKind
from codearchguard.rag.document import Document


def _excluded_lines(definition, lines):
    """Keep docstrings and class members in their own documents when separable."""
    excluded = set()
    body = definition.body
    for index, stmt in enumerate(body):
        is_docstring = (index == 0 and isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
        is_member = isinstance(definition, ast.ClassDef) and isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        )
        if not (is_docstring or is_member):
            continue
        start = min([stmt.lineno] + [d.lineno for d in getattr(stmt, "decorator_list", ())])
        end = stmt.end_lineno
        # Keep the entire literal if it shares a line with a header or a
        # following statement. Dropping that line would also drop code.
        if is_docstring:
            prefix = lines[start - 1].encode("utf-8")[:stmt.col_offset]
            if prefix.strip() or (len(body) > 1 and body[1].lineno == end):
                continue
        excluded.update(range(start, end + 1))
    return excluded


def extract_code_documents(
    graph: CodeGraph,
    repo_root: str | Path,
    *,
    parsed_files: dict[Path, tuple[list[str], ast.Module]] | None = None,
) -> list[Document]:
    root = Path(repo_root).resolve()
    documents = []
    file_cache = {}
    for node in graph.nodes.values():
        if node.kind not in (NodeKind.CLASS, NodeKind.FUNCTION, NodeKind.VARIABLE) or node.start_line <= 0:
            continue
        path = root / Path(node.file.replace("\\", "/"))
        if path not in file_cache:
            if parsed_files is None:
                source = read_source(path)
                lines, tree = physical_lines(source), ast.parse(source, filename=str(path))
            else:
                lines, tree = parsed_files[path]
            definitions = {(stmt.lineno, stmt.end_lineno): stmt for stmt in ast.walk(tree)
                           if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))}
            file_cache[path] = lines, definitions

        lines, definitions = file_cache[path]
        excluded = set()
        if node.kind != NodeKind.VARIABLE:
            definition = definitions.get((node.start_line, node.end_line))
            if definition is None:
                continue
            excluded = _excluded_lines(definition, lines)
        retained = tuple(n for n in range(node.start_line, node.end_line + 1) if n not in excluded)
        text = "\n".join(lines[n - 1] for n in retained).strip()
        if text:
            documents.append(Document(
                id=f"code_{node.id}", owner_symbol_id=node.id, source_type="code", source_file=node.file,
                start_line=node.start_line, end_line=node.end_line, retained_lines=retained, text=text,
            ))
    return documents
