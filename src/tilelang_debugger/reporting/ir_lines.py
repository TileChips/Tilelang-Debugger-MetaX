"""Locate existing provenance in printed IR without importing or executing TVM.

Source annotations and region attributes are exact markers. Final copy evidence
is matched by AST equality with explicit buffer view aliases resolved. Ambiguous
or unsupported statements stay unlocated; no fuzzy text matching is used.
"""
import ast
import copy
import hashlib
import io
import tokenize


def parse(text):
    # TVMScript prints annotation keys such as tl.pipeline_mbar_phase_expr
    # as keyword names. Mask only those dots, preserving every source offset.
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    lines = text.splitlines(keepends=True)
    for i, token in enumerate(tokens):
        if token.string != '=' or i < 3:
            continue
        j = i - 1
        dots = []
        while j >= 2 and tokens[j].type == tokenize.NAME and tokens[j - 1].string == '.' and tokens[j - 2].type == tokenize.NAME:
            dots.append(tokens[j - 1])
            j -= 2
        if dots and j > 0 and tokens[j - 1].string in {'(', ','}:
            for dot in dots:
                row, col = dot.start
                lines[row - 1] = lines[row - 1][:col] + '_' + lines[row - 1][col + 1:]
    return ast.parse(''.join(lines))


def name(node):
    return ast.unparse(node) if node is not None else ''


def leaves(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Subscript) for t in node.targets):
            yield node
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if name(node.value.func) not in {'T.func_attr', 'T.sblock_attr', 'T.block_attr'}:
                yield node


def buffers(tree):
    definitions = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        call = node.value
        if not isinstance(call, ast.Call) or name(call.func) not in {'T.Buffer', 'T.decl_buffer', 'T.alloc_buffer', 'T.sblock_alloc_buffer', 'T.match_buffer'} or not call.args:
            continue
        offset = 1 if name(call.func) == 'T.match_buffer' else 0
        # A match_buffer on a subregion introduces an alias/view, not a parameter
        # declaration. Do not infer its storage identity from its display name.
        if offset and (len(call.args) < 2 or not isinstance(call.args[0], ast.Name)):
            continue
        keywords = {k.arg: k.value for k in call.keywords}
        variable = node.targets[0].id
        data = keywords.get('data')
        storage = data.value.id if isinstance(data, ast.Attribute) and data.attr == 'data' and isinstance(data.value, ast.Name) else data.id if isinstance(data, ast.Name) else variable
        dtype = call.args[offset + 1] if len(call.args) > offset + 1 else keywords.get('dtype', ast.Constant('float32'))
        fields = [call.args[offset], dtype, keywords.get('scope', ast.Constant('global')),
                  keywords.get('strides', ast.Constant(None)), keywords.get('elem_offset', ast.Constant(0))]
        signature = tuple(ast.dump(v, include_attributes=False) for v in fields)
        definition = storage, signature
        if variable in definitions and definitions[variable] != definition:
            definitions[variable] = None
        else:
            definitions[variable] = definition
    result = {}
    for variable, definition in definitions.items():
        if definition is None:
            continue
        storage, signature = definition
        seen = {variable}
        while storage in definitions and definitions[storage] is not None and definitions[storage][0] != storage:
            if storage in seen:
                storage = None
                break
            seen.add(storage)
            storage = definitions[storage][0]
        if storage is not None:
            result[variable] = 'buffer_' + hashlib.sha256(repr((storage, signature)).encode()).hexdigest()
            result[variable + '.data'] = storage
    return result


def fingerprint(node, aliases):
    class Resolve(ast.NodeTransformer):
        def visit_Attribute(self, value):
            if isinstance(value.value, ast.Name) and value.attr == 'data' and value.value.id + '.data' in aliases:
                return ast.copy_location(ast.Name(id=aliases[value.value.id + '.data'], ctx=value.ctx), value)
            return self.generic_visit(value)
        def visit_Name(self, value):
            return ast.copy_location(ast.Name(id=aliases.get(value.id, value.id), ctx=value.ctx), value)
    return ast.dump(Resolve().visit(copy.deepcopy(node)), include_attributes=False)


class Index:
    def __init__(self, text):
        self.text = text
        self.tree = None
        self.metadata_lines = set()
        self.statements = []
        self.error = None
        try:
            self.tree = parse(text)
        except (SyntaxError, ValueError, tokenize.TokenError) as exc:
            self.error = str(exc)
            return
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'metadata' for t in node.targets):
                self.metadata_lines.update(range(node.lineno, node.end_lineno + 1))
        # Alias names are local to each function. Equal statements in different
        # functions remain separate candidates and will not be picked arbitrarily.
        functions = [n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)]
        for function in functions or [self.tree]:
            aliases = buffers(function)
            self.statements.extend((node, fingerprint(node, aliases)) for node in leaves(function))

    def document(self):
        return dict(text=self.text, metadata_lines=sorted(self.metadata_lines), location_error=self.error)

    def marked(self, source_id=None, region_ids=()):
        result = set()
        if self.tree is None:
            return result
        for node in ast.walk(self.tree):
            if source_id and isinstance(node, ast.Call) and any(k.arg == 'tldbg_source_id' and isinstance(k.value, ast.Constant) and k.value.value == source_id for k in node.keywords):
                result.update(range(node.lineno, node.end_lineno + 1))
            if region_ids and isinstance(node, ast.With):
                for item in node.items:
                    call = item.context_expr
                    if isinstance(call, ast.Call) and name(call.func) == 'T.attr' and len(call.args) >= 3:
                        key, value = call.args[1:3]
                        if isinstance(key, ast.Constant) and key.value == 'tldbg.source_op' and isinstance(value, ast.Constant) and value.value in region_ids:
                            result.update(range(node.lineno, node.end_lineno + 1))
            # TVMScript's concise AttrStmt scopes over the rest of its body.
            if region_ids:
                for _, body in ast.iter_fields(node):
                    if not isinstance(body, list) or not body or not all(isinstance(s, ast.stmt) for s in body):
                        continue
                    for statement in body:
                        call = statement.value if isinstance(statement, ast.Expr) else None
                        if isinstance(call, ast.Call) and name(call.func) == 'T.attr' and len(call.args) >= 3:
                            key, value = call.args[1:3]
                            if isinstance(key, ast.Constant) and key.value == 'tldbg.source_op' and isinstance(value, ast.Constant) and value.value in region_ids:
                                result.update(range(statement.lineno, body[-1].end_lineno + 1))
        return result

    def references(self, tokens):
        if self.tree is None:
            return set()
        return {node.lineno for node in ast.walk(self.tree) if isinstance(node, ast.Name) and any(node.id.startswith(t) for t in tokens)}

    def locate(self, fragment):
        try:
            tree = parse(fragment)
        except (SyntaxError, ValueError, tokenize.TokenError):
            return set()
        aliases, found = buffers(tree), set()
        for statement in leaves(tree):
            wanted = fingerprint(statement, aliases)
            matches = [node for node, key in self.statements if key == wanted]
            if len(matches) == 1:
                found.update(range(matches[0].lineno, matches[0].end_lineno + 1))
        return found
