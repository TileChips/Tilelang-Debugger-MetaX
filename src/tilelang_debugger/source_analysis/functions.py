"""Lexically resolved local DSL functions, without evaluating user Python."""
import ast


def kernel_context(expression, kernels):
    """A frontend conditional selects one launch; do not evaluate its condition."""
    if isinstance(expression, ast.IfExp):
        return kernel_context(expression.body, kernels) and kernel_context(expression.orelse, kernels)
    return isinstance(expression, ast.Call) and ast.unparse(expression.func) in kernels


def body_nodes(function):
    pending = list(reversed(function.body))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        pending.extend(reversed(list(ast.iter_child_nodes(node))))


class Functions:
    def __init__(self, tree):
        self.parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        self.tree = tree
        self.functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        self.scopes = {}
        for function in self.functions:
            parent = self.parent[function]
            while parent is not tree and not isinstance(parent, ast.FunctionDef):
                parent = self.parent[parent]
            self.scopes[function] = parent

    def calls(self, function):
        for node in body_nodes(function):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            scope = function
            while True:
                matches = [f for f in self.functions if self.scopes[f] is scope and f.name == node.func.id]
                if matches:
                    if len(matches) == 1:
                        yield node, matches[0]
                    break
                if scope is self.tree:
                    break
                scope = self.scopes[scope]

    def reachable(self, function):
        seen, pending = set(), [function]
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            pending.extend(callee for _, callee in self.calls(node))
        return seen

    def root_functions(self, function, kernels):
        """Return reachable kernel owners and name-only argument aliases."""
        pending = [(function, {a.arg: a.arg for a in function.args.args}, set())]
        while pending:
            owner, aliases, ancestors = pending.pop()
            if owner in ancestors:
                continue
            roots = [n for n in body_nodes(owner) if isinstance(n, ast.With) and any(
                kernel_context(i.context_expr, kernels) for i in n.items)]
            for root in roots:
                yield owner, root, aliases
            for call, callee in self.calls(owner):
                parameters = [a.arg for a in callee.args.args]
                arguments = dict(zip(parameters, call.args))
                arguments.update({k.arg: k.value for k in call.keywords if k.arg is not None})
                mapped = {key: aliases[value.id] for key, value in arguments.items()
                          if isinstance(value, ast.Name) and value.id in aliases}
                pending.append((callee, mapped, ancestors | {owner}))
