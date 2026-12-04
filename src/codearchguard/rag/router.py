"""Choose a retrieval route before building an index or contacting a provider."""
from dataclasses import dataclass
import re

from codearchguard.models import CodeGraph, NodeKind


@dataclass(frozen=True)
class QueryRoute:
    name: str
    reason: str
    symbol: str | None
    operation: str | None = None
    explanation: str | None = None


class QueryClarification(ValueError):
    """The user needs to identify one repository symbol."""


_STRUCTURAL = (
    ("callers", r"(?:who|what) (?:directly )?calls (.+)"),
    ("callers", r"(?:show (?:me )?(?:the )?)?(?:direct )?callers (?:of|for) (.+)"),
    ("callers", r"where is (.+) called"),
    ("callees", r"(?:who|what) does (.+?) (?:directly )?call"),
    ("callees", r"(?:show (?:me )?(?:the )?)?(?:direct )?callees (?:of|for) (.+)"),
    ("impact", r"(?:what is the blast radius of|show (?:the )?impact of) (.+)"),
    ("impact", r"what (?:breaks|changes|is affected) if (?:i|we) (?:change|modify|edit) (.+)"),
    ("impact", r"what (?:breaks|changes|is affected) if (.+?) (?:changes|is changed)"),
    ("impact", r"what breaks()"),
    ("tests", r"(?:which|what) tests (?:cover|exercise|test) (.+)"),
    ("tests", r"(?:which|what) tests should (?:i|we) run(?: for (.+))?"),
    ("tests", r"(?:show (?:me )?(?:the )?)?tests for (.+)"),
)
_REASONS = {
    "callers": "Direct callers come from recorded call and initializer sites.",
    "callees": "Direct callees come from outgoing call and initializer sites.",
    "impact": "Impact follows upstream code and test dependencies.",
    "tests": "Matching pytest selectors come from upstream test dependencies.",
    "explain": "Explanation uses the symbol and its downstream dependencies.",
}
_CONTEXT = {"", "it", "this", "this function", "this method", "this symbol"}
_IMPACT_CLAUSE = re.compile(
    r"(?:[,?]\s*(?:and\s+)?|\s+and\s+)(?=why\b|which tests\b|what (?:does|do) (?:the )?adrs?\b)",
    re.IGNORECASE,
)


def is_explanation(question: str) -> bool:
    return bool(re.match(r"(?:how|explain)\b", question.strip(), re.IGNORECASE)
                and not re.search(r"\b(?:impact|breaks|affected)\b", question, re.IGNORECASE))


def plan_query(symbol: str | None, question: str, graph: CodeGraph) -> QueryRoute:
    text = question.strip().rstrip("?!.,").rstrip()
    text = re.sub(r"^what breaks and why (if .+)$", r"what breaks \1 and why", text, flags=re.IGNORECASE)
    clauses = _IMPACT_CLAUSE.split(text)
    for operation, pattern in _STRUCTURAL:
        match = re.fullmatch(pattern, clauses[0] if operation == "impact" else text, re.IGNORECASE)
        if not match:
            continue
        if operation in {"callers", "callees"} and re.search(r"\band why\b", match[1], re.IGNORECASE):
            break
        target = _target(match[1] or "", symbol, graph)
        explanation = []
        if operation == "impact":
            for clause in clauses[1:]:
                tests = next((match for kind, test_pattern in _STRUCTURAL if kind == "tests"
                              and (match := re.fullmatch(test_pattern, clause, re.IGNORECASE))), None)
                if tests:
                    _target(tests[1] or "", target, graph)
                else:
                    explanation.append(f"Why could changing {target} affect its dependents?"
                                       if clause.lower() == "why" else clause + "?")
        if explanation:
            return QueryRoute("hybrid", "The graph supplies impact and tests before a scoped explanation.",
                              target, operation, " ".join(explanation))
        return QueryRoute("graph", _REASONS[operation], target, operation)

    work = re.fullmatch(r"how does (.+?) work", text, re.IGNORECASE)
    action = re.match(r"""how does ([\w.`'"]+)(?:\(\))? \w+""", text, re.IGNORECASE)
    explain = re.fullmatch(r"""explain ([\w.`'"]+)(?:\(\))?""", text, re.IGNORECASE)
    match = work or explain or action
    if match:
        subject = _clean_name(match[1])
        candidates = _candidates(subject, graph)
        if match is action:
            # A broad question can start with a package or class name used as a subject.
            candidates = {name for name in candidates if graph.nodes[name].kind == NodeKind.FUNCTION}
        if candidates or (symbol and subject.lower() in _CONTEXT):
            return QueryRoute("hybrid", _REASONS["explain"], _target(subject, symbol, graph, candidates), "explain")
    if symbol:
        target = resolve_symbol(symbol, graph)
        if is_explanation(question):
            return QueryRoute("hybrid", _REASONS["explain"], target, "explain")
        return QueryRoute("hybrid", "The selected symbol defines the graph scope for ranked evidence.", target)
    return QueryRoute("vector", "A repository-wide question searches all indexed excerpts.", None)


def resolve_symbol(symbol: str, graph: CodeGraph) -> str:
    return _target(symbol, None, graph)


def _clean_name(name: str) -> str:
    name = name.strip()
    if name.lower().startswith("the "):
        name = name[4:].lstrip()
    return name.removesuffix("()").strip().strip("`'\"").removesuffix("()")


def _candidates(name: str, graph: CodeGraph) -> set[str]:
    if name in graph.nodes and graph.nodes[name].kind != NodeKind.DOC_CHUNK:
        return {name}
    if name in graph.symbol_aliases:
        return {graph.symbol_aliases[name]}

    words = name.split()
    if len(words) > 1 and all(word.isidentifier() for word in words):
        compact = "".join(words).casefold()
        return {target for key, target in _names(graph)
                if key.rsplit(".", 1)[-1].replace("_", "").casefold() == compact}
    suffix = "." + name
    return {target for key, target in _names(graph) if key.endswith(suffix)}


def _names(graph):
    yield from ((key, key) for key, node in graph.nodes.items() if node.kind != NodeKind.DOC_CHUNK)
    yield from graph.symbol_aliases.items()


def _target(subject, selected, graph, candidates=None) -> str:
    subject = _clean_name(subject)
    if subject.lower() in _CONTEXT:
        if selected:
            return resolve_symbol(selected, graph)
        raise QueryClarification("Which repository symbol should I use? Enter its Python name.")
    if candidates is None:
        candidates = _candidates(subject, graph)
    if not candidates:
        raise QueryClarification(f'Which repository symbol do you mean by "{subject}"? Enter its Python name.')
    if selected:
        common = candidates & _candidates(_clean_name(selected), graph)
        if not common:
            raise QueryClarification(f'Which symbol should I use, "{subject}" or the selected "{selected}"?')
        candidates = common
    if len(candidates) != 1:
        raise QueryClarification(f'Which "{subject}" do you mean? Choose {", ".join(sorted(candidates))}.')
    return next(iter(candidates))
