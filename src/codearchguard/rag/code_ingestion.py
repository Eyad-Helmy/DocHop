
import ast
from pathlib import Path
import tokenize

from codearchguard.models import CodeGraph, NodeKind
from codearchguard.rag.document import Document



def _is_docstring(stmt):
    """Check whether a statement is a class docstring."""
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _extract_class_code(source_lines, class_node):
    """
    Extract class definition and attributes,
    excluding methods, nested classes, and class docstring.
    """

    excluded_lines = set()

    for stmt in class_node.body:

        # Exclude methods and nested classes
        should_exclude = isinstance(
            stmt,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        )

        # Exclude class docstring
        if should_exclude or _is_docstring(stmt):

            start_line = stmt.lineno

            # Include decorators in the excluded range
            if hasattr(stmt, "decorator_list") and stmt.decorator_list:
                start_line = min(
                    start_line,
                    *(decorator.lineno for decorator in stmt.decorator_list)
                )

            end_line = stmt.end_lineno or stmt.lineno

            excluded_lines.update(
                range(start_line, end_line + 1)
            )

    retained = []

    for line_number in range(
        class_node.lineno,
        (class_node.end_lineno or class_node.lineno) + 1
    ):
        if line_number not in excluded_lines:
            retained.append(line_number)

    return "".join(source_lines[i - 1] for i in retained).strip(), tuple(retained)


def _find_class_node(tree, start_line, end_line):

    for node in ast.walk(tree):

        if (
            isinstance(node, ast.ClassDef)
            and node.lineno == start_line
            and node.end_lineno == end_line
        ):
            return node

    return None


def _extract_function_code(source_lines, func_node):
    """
    Extract function definition and body while excluding its docstring
    so function docstrings are not duplicated across 'code' and 'docstring' chunks.
    """
    excluded_lines = set()

    if func_node.body and _is_docstring(func_node.body[0]):
        doc_stmt = func_node.body[0]
        start_line = doc_stmt.lineno
        end_line = doc_stmt.end_lineno or doc_stmt.lineno
        excluded_lines.update(range(start_line, end_line + 1))

    retained = []
    for line_number in range(
        func_node.lineno,
        (func_node.end_lineno or func_node.lineno) + 1
    ):
        if line_number not in excluded_lines:
            retained.append(line_number)

    return "".join(source_lines[i - 1] for i in retained).strip(), tuple(retained)

def _find_function_node(tree, start_line, end_line):
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.lineno == start_line
            and node.end_lineno == end_line
        ):
            return node
    return None



def extract_code_documents(
    graph: CodeGraph,
    repo_root: str | Path
) -> list[Document]:

    documents = []
    repo_root = Path(repo_root).resolve()
    file_cache: dict[Path, tuple[list[str], ast.Module]] = {}

    for node in graph.nodes.values():

        if node.kind not in (NodeKind.CLASS, NodeKind.FUNCTION):
            continue

        if node.start_line <= 0 or node.end_line < node.start_line:
            continue

        relative_path = Path(node.file.replace("\\", "/"))
        source_path = (repo_root / relative_path).resolve()

        if not source_path.is_file():
            raise FileNotFoundError(
                f"Source file not found for {node.id}: {source_path}"
            )

        if source_path not in file_cache:
            with tokenize.open(source_path) as file:
                source = file.read()
            file_cache[source_path] = (
                source.splitlines(keepends=True),
                ast.parse(source, filename=str(source_path)),
            )

        source_lines, tree = file_cache[source_path]

        if node.kind == NodeKind.CLASS:

            class_node = _find_class_node(
                tree,
                node.start_line,
                node.end_line
            )

            if class_node is None:
                continue

            code_text, retained = _extract_class_code(
                source_lines,
                class_node
            )

        else:

            func_node = _find_function_node(
                tree,
                node.start_line,
                node.end_line
            )

            if func_node is None:
                continue

            code_text, retained = _extract_function_code(
                source_lines,
                func_node
            )

        if not code_text:
            continue

        document = Document(
            id=f"code_{node.id}",
            owner_symbol_id=node.id,
            source_type="code",
            source_file=node.file,
            start_line=node.start_line,
            end_line=node.end_line,
            retained_lines=retained,
            text=code_text
        )

        documents.append(document)

    return documents
