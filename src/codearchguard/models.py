"""Core graph data model shared by analysis, storage and retrieval."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from enum import Enum


class NodeKind(str, Enum):
    MODULE = "Module"
    CLASS = "Class"
    FUNCTION = "Function"
    VARIABLE = "Variable"
    DOC_CHUNK = "DocChunk"


class NodeRole(str, Enum):
    """Non-exclusive behavioural roles assigned by static analysis."""

    TEST = "Test"
    ENTRY_POINT = "EntryPoint"


class EdgeKind(str, Enum):
    DEFINES = "DEFINES"      # Module/Class -> Class/Function
    IMPORTS = "IMPORTS"      # Module -> Module
    TESTS = "TESTS"
    CALLS = "CALLS"          # Call site -> function or constructed class
    INITIALIZES = "INITIALIZES"  # Constructor call site -> resolved __init__
    REFERENCES = "REFERENCES"    # Read, decorator or callback reference
    USES_FIXTURE = "USES_FIXTURE"  # Test or fixture -> pytest fixture
    INHERITS = "INHERITS"    # Class -> Class
    DOCUMENTED_BY = "DOCUMENTED_BY"  # Symbol -> documentation chunk


INVOCATION_EDGES = (EdgeKind.CALLS, EdgeKind.INITIALIZES)
IMPACT_EDGES = (*INVOCATION_EDGES, EdgeKind.INHERITS, EdgeKind.REFERENCES, EdgeKind.USES_FIXTURE, EdgeKind.TESTS)


@dataclass(frozen=True)
class Node:
    id: str                  # fully qualified name, e.g. pkg.mod.Class.method
    kind: NodeKind
    name: str
    file: str                # path relative to repo root
    start_line: int = 0
    end_line: int = 0
    docstring: str = ""
    has_dynamic_warning: bool = False
    roles: frozenset[NodeRole] = field(default_factory=frozenset)
    content: str = ""         # populated only for DocChunk nodes
    owner_symbol_id: str = ""
    source_type: str = ""
    docstring_first_line: int = 0
    docstring_last_line: int = 0
    docstring_lines_aligned: bool = False
    test_selector: str = ""


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kind: EdgeKind
    line: int = 0


@dataclass(frozen=True)
class SnapshotOptions:
    use_jedi: bool = True
    source_roots: tuple[str, ...] | None = None
    exclude_dirs: tuple[str, ...] = ()
    max_chars: int = 1000
    include_docs: bool = True

    def __post_init__(self):
        if self.max_chars < 1:
            raise ValueError("max_chars must be greater than zero")


@dataclass
class CodeGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: set[Edge] = field(default_factory=set)
    repository_root: str = ""
    commit_hash: str | None = None
    is_dirty: bool | None = None

    content_fingerprint: str = ""
    persisted_digest: str = ""
    snapshot_options: SnapshotOptions = field(default_factory=SnapshotOptions)
    skipped_files: dict[str, str] = field(default_factory=dict)
    symbol_aliases: dict[str, str] = field(default_factory=dict)

    code_evidence: dict[str, Node] = field(default_factory=dict, repr=False)

    def add_node(self, node: Node) -> None:
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        self.edges.add(edge)

    def add_role(self, node_id: str, role: NodeRole) -> None:
        """Add a role while retaining Node's immutable value semantics."""
        node = self.nodes[node_id]
        if role not in node.roles:
            self.nodes[node_id] = replace(node, roles=node.roles | {role})

    def edges_of(self, kind: EdgeKind) -> list[Edge]:
        return sorted((e for e in self.edges if e.kind == kind),
                      key=lambda e: (e.src, e.dst))
