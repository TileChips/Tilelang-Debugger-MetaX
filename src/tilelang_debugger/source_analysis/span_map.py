"""Map native staged-source coordinates to the original operation inventory."""
import ast
from pathlib import Path


def build(staged, path, sources):
    tree = ast.parse(staged)
    helpers = {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom)
               and n.module == 'tilelang_debugger.compiler_analysis.provenance.frontend'
               for a in n.names if a.name == 'source_operation'}
    known = {s['id'] for s in sources}
    anchors = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in helpers
                and len(node.args) == 2 and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in known):
            anchors.append(dict(line=node.lineno, end_line=node.end_lineno, source_id=node.args[1].value))
    return dict(file=str(Path(path).resolve()), anchors=anchors)


def resolve(mapping, span):
    # Evidence is also consumed on another OS/machine. Do not consult that
    # machine's working directory, symlinks, or case-insensitive filesystem.
    if (not span or not isinstance(span.get('file'), str)
            or span['file'].replace('\\', '/') != mapping['file'].replace('\\', '/')
            or type(span.get('line')) is not int or type(span.get('end_line')) is not int
            or not 0 < span['line'] <= span['end_line']):
        return []
    # Native spans can cover a whole statement. Multiple anchors are deliberately
    # ambiguous; never use the nearest line or a library macro's definition.
    return sorted({a['source_id'] for a in mapping['anchors']
                   if a['line'] <= span['end_line'] and span['line'] <= a['end_line']})
