"""Choose a retrieval route before building an index or contacting a provider."""
from dataclasses import dataclass
import re

from codearchguard.models import CodeGraph, NodeKind, NodeRole


@dataclass(frozen=True)
class QueryRoute:
    name: str
    reason: str
    symbol: str | None
    operation: str | None = None
    explanation: str | None = None
    related_symbols: tuple[str, ...] = ()


class QueryClarification(ValueError):
    """The user needs to identify one repository symbol."""

    def __init__(self, message, candidates=()):
        super().__init__(message)
        self.candidates = sorted(candidates)


_STRUCTURAL = (
    ("callers", r"(?:who|what) (?:directly )?calls (.+)"),
    ("callers", r"which (?:functions|methods|parts of (?:the|this) (?:library|project|code|repo(?:sitory)?)) "
                r"(?:directly )?(?:call|invoke) (.+)"),
    ("callers", r"(?:show (?:me )?(?:the )?)?(?:direct )?callers (?:of|for) (.+)"),
    ("callers", r"where(?: in (?:the|this) (?:code|project|repo(?:sitory)?))? "
                r"is (.+) (?:called|invoked|instantiated|constructed)"),
    ("callers", r"where(?: in (?:the|this) (?:code|repo(?:sitory)?))? (?:do (?:i|we)|does the code) "
                r"(?:use|call) (`?[\w.]+(?:\(\))?`?)(?: to .+)?"),
    ("callers", r"where (?:do (?:i|we)|does the code) (?:instantiate|construct|call) (.+)"),
    ("callees", r"(?:who|what) does (.+?) (?:directly )?call(?: inside (?:the|this) (?:code|project|repo(?:sitory)?))?"),
    ("callees", r"what (?:functions|methods) does (.+?) (?:call|invoke|depend on) directly"),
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
_FOLLOW_UP = re.compile(
    r"(?:[.?!,]\s+(?:and\s+)?|\s+and\s+)(?=(?:why|what|which|how|where|who|when)\b)",
    re.IGNORECASE,
)
_CHANGE_CONTEXT = re.compile(r"(?:i(?:'m| am)|we(?:'re| are)) (?:editing|changing|modifying) (.+)", re.IGNORECASE)
_LEADING_CHANGE = re.compile(
    r"^if ((?:i|we) (?:change|modify|edit) [^,?!]+),\s+(what (?:breaks|changes|is affected))\b",
    re.IGNORECASE,
)
_EXPLICIT_NAME = re.compile(r"\?\s+(?:the )?(?:python (?:name|identifier)|symbol) is (`?[\w.]+`?)$", re.I)
_TEST_FOLLOW_UP = re.compile(r"(?:which|what)\b.*\btests?\b.*\b(?:run|rerun)\b", re.IGNORECASE)
_OVERVIEW = re.compile(
    r"(?:how (?:is|are) (?:this|the) (?:project|repo(?:sitory)?|codebase) (?:organized|structured|laid out)"
    r"|what is the (?:architecture|structure|layout|organization) of (?:this|the) (?:project|repo(?:sitory)?|codebase)"
    r"|(?:show|describe|summarize) (?:the )?(?:project|repo(?:sitory)?|codebase) (?:overview|structure|layout|architecture))",
    re.IGNORECASE,
)
_MENTION = re.compile(r"`?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?:\(\))?`?")
_GENERIC_NAMES = {"app", "code", "function", "method", "module", "test", "tests"}


def is_explanation(question: str) -> bool:
    return bool(re.match(r"(?:how|explain)\b", question.strip(), re.IGNORECASE)
                and not re.search(r"\b(?:impact|breaks|affected)\b", question, re.IGNORECASE))


def plan_query(symbol: str | None, question: str, graph: CodeGraph) -> QueryRoute:
    text = question.strip().rstrip("?!.,").rstrip()
    text = re.sub(r"^what breaks and why (if .+)$", r"what breaks \1 and why", text, flags=re.IGNORECASE)
    text = _LEADING_CHANGE.sub(r"\2 if \1", text)
    explicit_name = _EXPLICIT_NAME.search(text)
    structural_text = text[:explicit_name.start()] if explicit_name else text
    first, *follow_ups = _FOLLOW_UP.split(structural_text)
    structural = next(((kind, match) for kind, pattern in _STRUCTURAL
                       if (match := re.fullmatch(pattern, first, re.IGNORECASE))), None)
    if structural is None and follow_ups:
        change = _CHANGE_CONTEXT.fullmatch(first)
        if change and _candidates(_clean_name(change[1]), graph):
            structural = "impact", change
    if structural:
        operation, match = structural
        target = _target(explicit_name[1] if explicit_name else match[1] or "", symbol, graph)
        explanation = []
        for clause in follow_ups:
            tests = next((test for kind, pattern in _STRUCTURAL if kind == "tests"
                          and (test := re.fullmatch(pattern, clause, re.IGNORECASE))), None)
            if operation == "impact" and tests:
                _target(tests[1] or "", target, graph)
                continue
            if operation == "impact" and _TEST_FOLLOW_UP.fullmatch(clause):
                # Keep the qualifier if it names a different code symbol.
                mentioned = _mentioned_symbols(clause, graph)
                if mentioned <= {target}:
                    continue
            if clause.lower() == "why":
                clause = (f"Why could changing {target} affect its dependents" if operation == "impact"
                          else f"Why are these {operation} associated with {target}")
            explanation.append(clause.rstrip("?") + "?")
        if explanation:
            return QueryRoute("hybrid", "The graph answers the structural part before a scoped explanation.",
                              target, operation, " ".join(explanation))
        return QueryRoute("graph", _REASONS[operation], target, operation)

    if not symbol:
        qualified = _qualified_functions(text, graph)
        if len(qualified) == 2:
            target, related = qualified
            return QueryRoute("hybrid", "Explanation uses both explicitly named functions.", target, "explain",
                              related_symbols=(related,))

    work = re.fullmatch(r"how does (.+?) work", text, re.IGNORECASE)
    action = re.search(r"""\bdoes ([\w.`'"]+)(?:\(\))? \w+""", text, re.IGNORECASE)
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
    if not symbol and _OVERVIEW.fullmatch(text):
        return QueryRoute(
            "hybrid",
            "Repository overview combines analyzed module structure with documentation excerpts.",
            None,
            "overview",
            explanation=text,
        )
    if symbol:
        target = resolve_symbol(symbol, graph)
        if is_explanation(question):
            return QueryRoute("hybrid", _REASONS["explain"], target, "explain")
        return QueryRoute("hybrid", "The selected symbol defines the graph scope for ranked evidence.", target)
    mentioned = _mentioned_symbols(text, graph)
    if len(mentioned) == 1:
        return QueryRoute("hybrid", _REASONS["explain"], next(iter(mentioned)), "explain")
    return QueryRoute("vector", "A repository-wide question searches all indexed excerpts.", None)


def follow_up_question(question: str) -> str | None:
    _, *follow_ups = _FOLLOW_UP.split(question.strip())
    return " ".join(follow_ups) or None


def _qualified_functions(text: str, graph: CodeGraph) -> tuple[str, ...]:
    resolved = {}
    for mention in _MENTION.finditer(text):
        name = mention[1]
        if "." not in name:
            continue
        candidates = _candidates(name, graph)
        if len(candidates) == 1:
            target, = candidates
            if graph.nodes[target].kind == NodeKind.FUNCTION:
                resolved[target] = None
    return tuple(resolved)


def _mentioned_symbols(text: str, graph: CodeGraph) -> set[str]:
    """Prefer qualified and code-like identifiers over ordinary words."""
    explicit, identifiers, plain = set(), set(), set()
    for mention in _MENTION.finditer(text):
        name = mention[1]
        marked = "." in name or mention[0] != name
        if not marked and (len(name) < 2 or name.casefold() in _GENERIC_NAMES):
            continue
        candidates = _candidates(name, graph)
        if marked:
            explicit.update(candidates)
        elif "_" in name or re.search(r"[a-z][A-Z]", name):
            identifiers.update(candidates)
        else:
            plain.update(node for node in candidates if graph.nodes[node].kind in {NodeKind.FUNCTION, NodeKind.CLASS})
    if explicit or identifiers or not plain:
        return explicit or identifiers
    test_files = {node.file for node in graph.nodes.values() if NodeRole.TEST in node.roles}
    return {name for name in plain if graph.nodes[name].file not in test_files}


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
        raise QueryClarification(f'Which "{subject}" do you mean? Choose {", ".join(sorted(candidates))}.', candidates)
    return next(iter(candidates))
