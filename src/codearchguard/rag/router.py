"""Choose a retrieval route before building an index or contacting a provider."""
from dataclasses import dataclass
import re

from codearchguard.models import CodeGraph


@dataclass(frozen=True)
class QueryRoute:
    name: str
    reason: str
    symbol: str | None
    operation: str | None = None


def plan_query(symbol: str | None, question: str) -> QueryRoute:
    impact = re.fullmatch(r"(?:what is the blast radius of|show (?:the )?impact of) (.+?)\??",
                          question.strip(), re.IGNORECASE)
    match = impact or re.fullmatch(r"who (?:directly )?calls (.+?)\??", question.strip(), re.IGNORECASE)
    if match:
        operation = "impact" if impact else "callers"
        reason = ("Impact follows upstream calls and inheritance." if impact else
                  "Direct callers are recorded as incoming CALLS edges.")
        subject = match[1]
        if subject.lower() in {"it", "this", "this function", "this method", "this symbol"}:
            if not symbol:
                raise ValueError("Supply a symbol for this graph question.")
            return QueryRoute("graph", reason, symbol, operation)
        if all(part.isidentifier() for part in subject.split(".")):
            target = subject
            if symbol:
                if symbol == subject or symbol.endswith("." + subject):
                    target = symbol
                elif not subject.endswith("." + symbol):
                    raise ValueError(f"The question names {subject}, but the selected symbol is {symbol}.")
            return QueryRoute("graph", reason, target, operation)
    if symbol:
        return QueryRoute("hybrid", "The selected symbol defines the graph scope for ranked evidence.", symbol)
    return QueryRoute("vector", "A repository-wide question searches all indexed excerpts.", None)


def resolve_symbol(symbol: str, graph: CodeGraph) -> str:
    if symbol in graph.nodes:
        return symbol
    candidates = sorted(key for key in graph.nodes if key.endswith("." + symbol))
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise ValueError(f"Ambiguous symbol {symbol}. Choose one of: {', '.join(candidates)}")
    raise ValueError(f"Unknown symbol: {symbol}")
