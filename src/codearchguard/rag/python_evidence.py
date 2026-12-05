"""Small checks for facts established by a cited Python implementation."""

import ast
import re


_CONDITIONAL = re.compile(r"^(?:if|when)\s+([^,]+),", re.I)
_NO_CALL = re.compile(r"\b(?:does not|doesn't|never) (?:call|invoke) (?:any )?([A-Za-z_]\w*)\b", re.I)
_OMITS_ARGUMENT = re.compile(
    r"\b(?:omit(?:ting)?|leave (?:out|off)|without (?:passing|providing|supplying)|"
    r"if (?:i|we) (?:don't|do not) (?:pass|provide|supply|specify))\b",
    re.I,
)


def _function(source):
    try:
        nodes = ast.parse(source).body
    except SyntaxError:
        return None
    if len(nodes) == 1 and isinstance(nodes[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return nodes[0]
    return None


def supports_guarded_no_call(text, source, start, end):
    """Recognize an exact leading early exit that skips a later named call."""
    condition, call = _CONDITIONAL.match(text), _NO_CALL.search(text)
    if condition is None or call is None or call.start() < condition.end():
        return False
    if (re.search(r"\b(?:and|or|unless)\b", condition[1], re.I)
            or re.search(r"\b(?:no|not|never|without)\b", text[:call.start()] + text[call.end():], re.I)):
        return False
    function = _function(source)
    if function is None:
        return False
    body = function.body[1:] if ast.get_docstring(function) is not None else function.body
    if len(body) < 2 or not isinstance(body[0], ast.If):
        return False
    guard = body[0]
    if len(guard.body) != 1 or not isinstance(guard.body[0], ast.Return):
        return False
    returned = guard.body[0].value
    if re.search(r"\breturns?\b", text, re.I) and not (
        isinstance(returned, ast.List) and not returned.elts and re.search(r"\bempty list\b", text, re.I)
    ):
        return False
    if not (isinstance(guard.test, ast.Name)
            or isinstance(guard.test, ast.Attribute) and isinstance(guard.test.value, ast.Name)):
        return False
    name = guard.test.id if isinstance(guard.test, ast.Name) else guard.test.attr
    condition_text = condition[1].rstrip(" `").casefold()
    if not (condition_text == name.casefold() or condition_text.endswith(" " + name.casefold())
            or name.startswith("is_") and condition_text.endswith(" is " + name[3:].replace("_", " ").casefold())):
        return False
    if source.count("\n", 0, start) + 1 > guard.lineno or source.count("\n", 0, end - 1) + 1 < guard.body[0].end_lineno:
        return False
    # A call inside a return expression would execute before the function exits.
    if any(isinstance(node, ast.Call) for node in ast.walk(guard.body[0])):
        return False
    callee = call[1].casefold()
    return any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and callee in {node.func.id.casefold(), node.func.id.casefold() + "s"}
               for stmt in body[1:] for node in ast.walk(stmt))


def required_parameters(question, source, *, method):
    """Read required parameters for an explicit question about omitting one."""
    if not _OMITS_ARGUMENT.search(question) or (function := _function(source)) is None:
        return [], ""
    args = function.args
    positional = [*args.posonlyargs, *args.args]
    required = positional[:len(positional) - len(args.defaults)]
    if method and required and required[0].arg in {"self", "cls"}:
        required = required[1:]
    required.extend(arg for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True) if default is None)
    lines = source.splitlines(keepends=True)
    first_statement = function.body[0]
    # AST columns count UTF-8 bytes, including an inline body on the signature line.
    header = "".join(lines[function.lineno - 1:first_statement.lineno - 1])
    header += lines[first_statement.lineno - 1].encode("utf-8")[:first_statement.col_offset].decode("utf-8")
    return [arg.arg for arg in required], header.strip()
