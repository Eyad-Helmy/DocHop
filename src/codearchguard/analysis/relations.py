"""Resolve the supported Python relationships without importing analyzed code."""
from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field, replace

from codearchguard.models import Edge, EdgeKind, NodeKind, NodeRole


FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
_BUILTINS = set(dir(builtins))
_DYNAMIC = {"eval", "exec", "__import__", "importlib.import_module"}


@dataclass(frozen=True)
class _Receiver:
    classes: tuple[str, ...]
    attributes: bool = False


@dataclass
class _Scope:
    owner: str
    bindings: dict[str, str | _Receiver | None] = field(default_factory=dict)
    outer: _Scope | None = None
    cls: str | None = None
    receiver: str | None = None
    attributes: dict[str, str | _Receiver | None] = field(default_factory=dict)

    def get(self, name):
        if name in self.bindings:
            return self.bindings[name]
        if self.outer is not None:
            return self.outer.get(name)
        return name if name in _BUILTINS else None


def _arguments(args):
    return [*args.posonlyargs, *args.args, *args.kwonlyargs]


def _is_main_guard(node):
    return (
        isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.left, ast.Name) and node.left.id == "__name__"
        and isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value == "__main__"
    )


def _bound_names(node):
    """Find lexical bindings without entering a nested scope."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        yield node.id
    elif isinstance(node, (*FUNCTION, ast.ClassDef)):
        yield node.name
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        yield from (a.asname or a.name.split(".")[0] for a in node.names if a.name != "*")
    elif isinstance(node, ast.ExceptHandler):
        if node.name:
            yield node.name
        for statement in node.body:
            yield from _bound_names(statement)
    elif isinstance(node, (ast.MatchAs, ast.MatchStar, ast.MatchMapping)):
        name = node.rest if isinstance(node, ast.MatchMapping) else node.name
        if name:
            yield name
        for child in ast.iter_child_nodes(node):
            yield from _bound_names(child)
    elif not isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        for child in ast.iter_child_nodes(node):
            yield from _bound_names(child)


class PythonRelations:
    def __init__(self, graph, files):
        self.graph = graph
        self.modules = {info.mod for info in files}
        self.globals = {}
        self.bases = {}
        self.orders = {}
        self.attributes = {}
        self.initializers = {}
        self.functions = {}
        self.decorators = {}
        self.warnings = set()
        for info in files:
            scope = self.globals[info.mod] = _Scope(info.mod)
            for statement in info.tree.body:
                self._declare(info, statement, scope)

    def imports(self, info, node):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                yield alias.asname or root, alias.name if alias.asname else root, alias.name
            return
        base = node.module or ""
        if node.level:
            package = info.mod.split(".") if info.path.name == "__init__.py" else info.mod.split(".")[:-1]
            package = package[:len(package) - node.level + 1] if node.level <= len(package) else []
            base = ".".join([*package, *([base] if base else [])])
        for alias in node.names:
            if alias.name != "*":
                full = ".".join(part for part in (base, alias.name) if part)
                yield alias.asname or alias.name, full, full

    def _declare(self, info, statement, scope):
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            for name, target, _ in self.imports(info, statement):
                scope.bindings[name] = target
        elif isinstance(statement, (*FUNCTION, ast.ClassDef)):
            scope.bindings[statement.name] = f"{scope.owner}.{statement.name}"
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            value = self.resolve(statement.value, scope, canonical=False)
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    symbol = f"{scope.owner}.{target.id}"
                    if symbol in self.graph.nodes and self.graph.nodes[symbol].kind == NodeKind.VARIABLE:
                        value_for_name = symbol
                    else:
                        value_for_name = value if isinstance(value, str) else None
                    scope.bindings[target.id] = value_for_name
        else:
            scope.bindings.update(dict.fromkeys(_bound_names(statement)))

    def canonical(self, symbol):
        """Follow explicit exports, including an alias inside a dotted path."""
        expanded = set()
        while isinstance(symbol, str):
            if symbol in self.graph.nodes or symbol in self.modules:
                return symbol
            parts = symbol.split(".")
            for index in range(len(parts) - 1, 0, -1):
                module = self.globals.get(".".join(parts[:index]))
                if module is None or parts[index] not in module.bindings:
                    continue
                target = module.bindings[parts[index]]
                key = (module.owner, parts[index])
                if not isinstance(target, str) or key in expanded:
                    return None
                expanded.add(key)
                symbol = ".".join([target, *parts[index + 1:]])
                break
            else:
                return symbol

    def resolve(self, expr, scope, *, canonical=True):
        if isinstance(expr, ast.Name):
            value = scope.get(expr.id)
            return self.canonical(value) if canonical and isinstance(value, str) else value
        if isinstance(expr, ast.Attribute):
            value = self.resolve(expr.value, scope, canonical=canonical)
            if isinstance(value, _Receiver):
                if value.attributes and expr.attr in scope.attributes:
                    return scope.attributes[expr.attr]
                return self.member(value.classes, expr.attr)
            if isinstance(value, str):
                if self.is_class(value):
                    return self.member(self.mro(value) or (value,), expr.attr)
                symbol = f"{value}.{expr.attr}"
                return self.canonical(symbol) if canonical else symbol
        if isinstance(expr, ast.Call):
            target = self.resolve(expr.func, scope)
            if target == "super" and not expr.keywords:
                if not expr.args and scope.cls and scope.receiver:
                    order = self.mro(scope.cls)
                    return _Receiver(order[1:]) if order else None
                if len(expr.args) == 2:
                    cls = self.resolve(expr.args[0], scope)
                    receiver = self.resolve(expr.args[1], scope)
                    order = receiver.classes if isinstance(receiver, _Receiver) else ()
                    if cls in order:
                        return _Receiver(order[order.index(cls) + 1:])
            if self.is_class(target):
                return _Receiver(self.mro(target) or (target,))
        return None

    def is_class(self, symbol):
        return isinstance(symbol, str) and symbol in self.graph.nodes and self.graph.nodes[symbol].kind == NodeKind.CLASS

    def member(self, order, name):
        for cls in order:
            symbol = f"{cls}.{name}"
            if symbol in self.graph.nodes:
                return symbol
            if cls not in self.graph.nodes and cls != "object":
                # A base outside the graph can supply the member first.
                break
        return None

    def mro(self, cls, active=frozenset()):
        if cls in self.orders:
            return self.orders[cls]
        if cls in active:
            return None
        bases = self.bases.get(cls, ())
        sequences = [self.mro(base, active | {cls}) for base in bases]
        if None in sequences:
            return None
        pending = [list(seq) for seq in [*sequences, bases] if seq]
        order = [cls]
        while pending:
            head = next((seq[0] for seq in pending
                         if all(seq[0] not in other[1:] for other in pending)), None)
            if head is None:
                return None
            order.append(head)
            for seq in pending:
                if seq[0] == head:
                    seq.pop(0)
            pending = [seq for seq in pending if seq]
        self.orders[cls] = tuple(order)
        return self.orders[cls]

    def collect_bases(self, info, body, owner, outer=None):
        scope = _Scope(owner, outer=outer)
        for statement in body:
            if isinstance(statement, ast.ClassDef):
                cls = f"{owner}.{statement.name}"
                bases = [self.resolve(base.value if isinstance(base, ast.Subscript) else base, scope)
                         for base in statement.bases]
                self.bases[cls] = tuple(base if isinstance(base, str) else f"<unknown {cls}:{i}>"
                                        for i, base in enumerate(bases))
                for base in bases:
                    if self.is_class(base):
                        self.graph.add_edge(Edge(cls, base, EdgeKind.INHERITS, statement.lineno))
                for method in statement.body:
                    if isinstance(method, FUNCTION) and method.name == "__init__":
                        self.initializers[cls] = info, method
                self.collect_bases(info, statement.body, cls, scope)
            elif isinstance(statement, FUNCTION):
                closure = self.globals[info.mod] if outer is None else scope
                self.collect_bases(info, statement.body, f"{owner}.{statement.name}", closure)
            self._declare(info, statement, scope)

    def function_scope(self, owner, node, outer, cls, decorators, attributes):
        positional = [*node.args.posonlyargs, *node.args.args]
        args = _arguments(node.args)
        args.extend(arg for arg in (node.args.vararg, node.args.kwarg) if arg)
        local_names = {name for statement in node.body for name in _bound_names(statement)}
        scope = _Scope(owner, dict.fromkeys(local_names), outer, cls, attributes=dict(attributes))
        for arg in args:
            scope.bindings[arg.arg] = self.annotated_receiver(arg.annotation, outer)
        if cls and positional and "staticmethod" not in decorators:
            scope.receiver = positional[0].arg
            scope.bindings[scope.receiver] = _Receiver(self.mro(cls) or (cls,), "classmethod" not in decorators)
        return scope

    def annotated_receiver(self, annotation, scope):
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                return None
        cls = self.resolve(annotation, scope)
        return _Receiver(self.mro(cls) or (cls,)) if self.is_class(cls) else None

    def collect(self, files):
        for module, scope in self.globals.items():
            for name, binding in scope.bindings.items():
                alias = f"{module}.{name}"
                if alias not in self.graph.nodes and isinstance(binding, str):
                    target = self.canonical(binding)
                    if target in self.graph.nodes:
                        self.graph.symbol_aliases[alias] = target

        for info in files:
            self.collect_bases(info, info.tree.body, info.mod)
        # The inheritance index is complete only after every module is visited.
        self.orders.clear()
        # Seed fields before visiting callers, even if the base file sorts later.
        for cls, (info, method) in self.initializers.items():
            scope = self.function_scope(f"{cls}.__init__", method, self.globals[info.mod], cls, (), {})
            visitor = _Body(self, info, scope, record=False)
            visitor.visit_body(method.body)
            self.attributes[cls] = scope.attributes

        for info in files:
            _Body(self, info, _Scope(info.mod)).visit_body(info.tree.body)
        for owner in self.warnings:
            self.graph.nodes[owner] = replace(self.graph.nodes[owner], has_dynamic_warning=True)


class _Body(ast.NodeVisitor):
    def __init__(self, relations, info, scope, *, in_class=False, record=True):
        self.relations, self.info, self.scope = relations, info, scope
        self.in_class, self.record = in_class, record
        self.module_entry = False

    @property
    def graph(self):
        return self.relations.graph

    def visit_body(self, body):
        for statement in body:
            self.visit(statement)

    def edge(self, dst, kind, line, *, src=None):
        if self.record and isinstance(dst, str) and dst in self.graph.nodes:
            self.graph.add_edge(Edge(src or self.scope.owner, dst, kind, line))

    def visit_Import(self, node):
        for name, target, full in self.relations.imports(self.info, node):
            self.scope.bindings[name] = target
            module = full
            while module and module not in self.relations.modules:
                module = module.rpartition(".")[0]
            if module in self.relations.modules and module != self.info.mod:
                self.edge(module, EdgeKind.IMPORTS, node.lineno, src=self.info.mod)
    visit_ImportFrom = visit_Import

    def _decorated(self, node, owner):
        names = []
        for decorator in node.decorator_list:
            target = self.relations.resolve(decorator.func if isinstance(decorator, ast.Call) else decorator,
                                            self.scope)
            names.append(target)
            self.edge(target, EdgeKind.REFERENCES, decorator.lineno, src=owner)
            self.visit(decorator)
        return names

    def visit_ClassDef(self, node):
        owner = f"{self.scope.owner}.{node.name}"
        if not self.record or owner not in self.graph.nodes:
            self.scope.bindings[node.name] = None
            return
        self._decorated(node, owner)
        for expression in [*node.bases, *node.keywords]:
            self.visit(expression)
        _Body(self.relations, self.info, _Scope(owner, outer=self.scope),
              in_class=True).visit_body(node.body)
        self.scope.bindings[node.name] = owner

    def visit_FunctionDef(self, node):
        owner = f"{self.scope.owner}.{node.name}"
        if not self.record or owner not in self.graph.nodes:
            self.scope.bindings[node.name] = None
            return
        decorators = self._decorated(node, owner)
        self.relations.functions[owner] = node
        self.relations.decorators[owner] = list(zip(decorators, node.decorator_list))
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                self.visit(default)
        cls = self.scope.owner if self.in_class else None
        outer = self.scope.outer if self.in_class else self.scope
        if outer is not None and outer.owner == self.info.mod:
            outer = self.relations.globals[self.info.mod]
        attributes = {}
        if cls and node.name != "__init__":
            for base in reversed(self.relations.mro(cls) or (cls,)):
                attributes.update(self.relations.attributes.get(base, {}))
        scope = self.relations.function_scope(owner, node, outer, cls, decorators, attributes)
        self.scope.bindings[node.name] = owner
        _Body(self.relations, self.info, scope).visit_body(node.body)
    visit_AsyncFunctionDef = visit_FunctionDef

    def _bind(self, target, value):
        if isinstance(target, ast.Name):
            symbol = f"{self.scope.owner}.{target.id}"
            if not self.scope.outer and symbol in self.graph.nodes and self.graph.nodes[symbol].kind == NodeKind.VARIABLE:
                value = symbol
            self.scope.bindings[target.id] = value
        elif isinstance(target, ast.Attribute) and self._receiver_attribute(target):
            self.scope.attributes[target.attr] = value
        elif isinstance(target, (ast.List, ast.Tuple)):
            for item in target.elts:
                self._bind(item, None)
        elif isinstance(target, ast.Starred):
            self._bind(target.value, None)

    def _receiver_attribute(self, target):
        return (isinstance(target.value, ast.Name) and target.value.id == self.scope.receiver
                and isinstance(self.scope.get(target.value.id), _Receiver)
                and self.scope.get(target.value.id).attributes)

    def visit_Assign(self, node):
        self.visit(node.value)
        value = self.relations.resolve(node.value, self.scope)
        for target in node.targets:
            self.visit(target)
            self._bind(target, value)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit(node.value)
        value = self.relations.resolve(node.value, self.scope)
        if value is None:
            value = self.relations.annotated_receiver(node.annotation, self.scope)
        self._bind(node.target, value)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        self._bind(node.target, None)

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        self._bind(node.target, self.relations.resolve(node.value, self.scope))

    def visit_Delete(self, node):
        for target in node.targets:
            self._bind(target, None)

    def visit_If(self, node):
        self.visit(node.test)
        entry = self.scope.owner == self.info.mod and _is_main_guard(node.test)
        previous = self.module_entry
        if entry and self.record:
            self.graph.add_role(self.info.mod, NodeRole.ENTRY_POINT)
            self.module_entry = True
        body = self._branch(node.body)
        self.module_entry = previous
        alternate = self._branch(node.orelse)
        self._join(body, alternate)

    def _branch(self, body):
        saved = (self.scope.bindings.copy(), self.scope.attributes.copy())
        self.visit_body(body)
        updated = (self.scope.bindings, self.scope.attributes)
        self.scope.bindings, self.scope.attributes = saved
        return updated

    def _join(self, left, right):
        for output, a, b in zip((self.scope.bindings, self.scope.attributes), left, right):
            for name in a.keys() | b.keys():
                output[name] = a.get(name) if a.get(name) == b.get(name) else None

    def visit_For(self, node):
        self.visit(node.iter)
        self._visit_loop(node, target=node.target)
    visit_AsyncFor = visit_For

    def visit_While(self, node):
        self._visit_loop(node, condition=node.test)

    def _visit_loop(self, node, *, target=None, condition=None):
        saved = (self.scope.bindings.copy(), self.scope.attributes.copy())
        # A later iteration can start with any of the bindings written by the body.
        for statement in node.body:
            self.scope.bindings.update(dict.fromkeys(_bound_names(statement)))
        if target is not None:
            self._bind(target, None)
        if condition is not None:
            self.visit(condition)
        self._join(saved, self._branch(node.body))
        self._join(saved, self._branch(node.orelse))

    def visit_Try(self, node):
        before = (self.scope.bindings.copy(), self.scope.attributes.copy())
        body = self._branch(node.body)
        self.scope.bindings, self.scope.attributes = body
        self.visit_body(node.orelse)
        normal = (self.scope.bindings.copy(), self.scope.attributes.copy())
        self._join(before, body)
        for handler in node.handlers:
            self._join(normal, self._branch([handler]))
            normal = (self.scope.bindings.copy(), self.scope.attributes.copy())
        self.visit_body(node.finalbody)
    visit_TryStar = visit_Try

    def visit_ExceptHandler(self, node):
        if node.type:
            self.visit(node.type)
        if node.name:
            self.scope.bindings[node.name] = None
        self.visit_body(node.body)
        if node.name:
            self.scope.bindings[node.name] = None

    def visit_Match(self, node):
        self.visit(node.subject)
        before = (self.scope.bindings.copy(), self.scope.attributes.copy())
        combined = before
        for case in node.cases:
            self.scope.bindings, self.scope.attributes = before[0].copy(), before[1].copy()
            self.scope.bindings.update(dict.fromkeys(_bound_names(case.pattern)))
            branch = self._branch([*([case.guard] if case.guard else []), *case.body])
            self._join(combined, branch)
            combined = (self.scope.bindings.copy(), self.scope.attributes.copy())

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars:
                self._bind(item.optional_vars, None)
        self.visit_body(node.body)
    visit_AsyncWith = visit_With

    def visit_Lambda(self, node):
        args = _arguments(node.args)
        args.extend(arg for arg in (node.args.vararg, node.args.kwarg) if arg)
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                self.visit(default)
        child = _Body(self.relations, self.info,
                      _Scope(self.scope.owner, dict.fromkeys(arg.arg for arg in args), self.scope),
                      record=self.record)
        child.visit(node.body)

    def visit_ListComp(self, node):
        child = _Body(self.relations, self.info, _Scope(self.scope.owner, outer=self.scope), record=self.record)
        for generator in node.generators:
            child.visit(generator.iter)
            child._bind(generator.target, None)
            child.visit_body(generator.ifs)
        child.visit_body([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt])
    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp

    def _reference_read(self, node):
        if isinstance(node.ctx, ast.Load):
            target = self.relations.resolve(node, self.scope)
            if isinstance(target, str) and target in self.graph.nodes and self.graph.nodes[target].kind == NodeKind.VARIABLE:
                self.edge(target, EdgeKind.REFERENCES, node.lineno)

    def visit_Name(self, node):
        self._reference_read(node)

    def visit_Attribute(self, node):
        self._reference_read(node)
        self.generic_visit(node)

    def visit_Call(self, node):
        if not self.record:
            return
        target = self.relations.resolve(node.func, self.scope)
        if target is None and isinstance(node.func, ast.Attribute):
            target = self._jedi_target(node.func)
        if isinstance(target, str) and target in self.graph.nodes:
            kind = self.graph.nodes[target].kind
            if kind in (NodeKind.CLASS, NodeKind.FUNCTION):
                self.edge(target, EdgeKind.CALLS, node.lineno)
                if self.module_entry:
                    self.graph.add_role(target, NodeRole.ENTRY_POINT)
                if kind == NodeKind.CLASS:
                    initializer = self.relations.member(self.relations.mro(target) or (target,), "__init__")
                    self.edge(initializer, EdgeKind.INITIALIZES, node.lineno)
            elif kind == NodeKind.VARIABLE:
                self.relations.warnings.add(self.scope.owner)
        elif (target is None or isinstance(target, _Receiver) or target in _DYNAMIC
              or (target == "getattr" and (len(node.args) < 2 or not isinstance(node.args[1], ast.Constant)
                                          or not isinstance(node.args[1].value, str)))):
            self.relations.warnings.add(self.scope.owner)
        for arg in [*node.args, *(kw.value for kw in node.keywords)]:
            callback = self.relations.resolve(arg, self.scope) if isinstance(arg, (ast.Name, ast.Attribute)) else None
            if isinstance(callback, str) and callback in self.graph.nodes and self.graph.nodes[callback].kind in (
                NodeKind.FUNCTION, NodeKind.CLASS
            ):
                self.edge(callback, EdgeKind.REFERENCES, arg.lineno)
        self.generic_visit(node)

    def _jedi_target(self, node):
        # Keep Jedi as an optional fallback for recognizable receivers. Dynamic
        # computed callables stay uncertain even when Jedi suggests candidates.
        if self.info.jedi is None:
            return None
        root = node.value
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            return None
        binding = self.scope.get(root.id)
        if not isinstance(binding, _Receiver):
            return None
        try:
            if not hasattr(self.info, "_jedi_script"):
                self.info._jedi_script = self.info.jedi.Script(code=self.info.source, path=str(self.info.path))
            inferred = self.info._jedi_script.infer(line=node.end_lineno, column=node.end_col_offset)
            targets = {definition.full_name for definition in inferred}
        except Exception:
            return None
        if len(targets) == 1:
            target = targets.pop()
            return target if target in self.graph.nodes else None
