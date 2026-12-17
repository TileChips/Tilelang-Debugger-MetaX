"""Name carriers using the tested TVM JSON graph schema.

Modify only Var/Buffer name references, preserving object reference edges.
Declared native Layout objects bypass this adapter. Unknown graph schemas or
binders are rejected; the capture layer retains direct checkpoint evidence.
"""
import json
import re
from collections import defaultdict
from tilelang import tvm

from .regions import KEY, strip

TOKEN = re.compile(r"__tldb_(?:b\d+|op\d+)_v\d+__")
NAME_KEYED_ATTRS = {"tl.smem_alignment_map"}


def graph(mod):
    result = json.loads(tvm.ir.save_json(mod))
    if "nodes" not in result or "root_index" not in result:
        raise ValueError("Unsupported TVM serialization schema")
    return result


def text(nodes, index):
    node = nodes[index]
    if node["type"] not in {"ffi.String", "tirx.StringImm", "tir.StringImm"}:
        raise ValueError("Expected string node")
    return node["data"] if node["type"] == "ffi.String" else text(nodes, node["data"]["value"])


def kind(node):
    return node["type"].split(".")[-1]


def rename_vars(document, targets):
    nodes = document["nodes"]
    original_count = len(nodes)
    inventory = []
    def rename(node, field, prefix):
        original = text(nodes, node["data"][field])
        if "__tldb_" in original:
            raise ValueError("Name marker collision")
        nodes.append(dict(type="ffi.String", data=prefix + original))
        node["data"][field] = len(nodes) - 1
        return original
    for ordinal, (var_index, owner) in enumerate(sorted(targets.items())):
        node = nodes[var_index]
        if kind(node) not in {"Var", "SizeVar"}:
            raise ValueError("Name target is not a Var")
        prefix = f"__tldb_{owner}_v{ordinal:03d}__"
        field = "name" if "name" in node["data"] else "name_hint"
        original = rename(node, field, prefix)
        buffers = []
        for other in nodes[:original_count]:
            if kind(other) == "Buffer" and other["data"]["data"] == var_index:
                buffers.append(rename(other, "name", prefix))
        inventory.append(dict(owner=owner, prefix=prefix, variable=original, buffers=buffers))
    return tvm.ir.load_json(json.dumps(document)), inventory


def tag_buffers(mod):
    document = graph(mod)
    storage_vars = sorted({n["data"]["data"] for n in document["nodes"] if kind(n) == "Buffer"})
    return rename_vars(document, {v: f"b{i:03d}" for i, v in enumerate(storage_vars)})


def tag_temporaries(marked_mod):
    """Find binders lexically inside each marked LowerTileOp output region.

    Outer parameters/storage are excluded. Do not guess ownership from names.
    Loop binders are included to measure their survival, not declared permanent.
    """
    document = graph(marked_mod)
    nodes = document["nodes"]
    owners = defaultdict(set)
    region_ids = set()

    def array(i):
        if not i:
            return []
        if nodes[i]["type"] != "ffi.Array":
            raise ValueError("Expected Array")
        return nodes[i]["data"]

    def bind(v, owner):
        if owner:
            owners[v].add(owner)

    def walk(i, owner=None):
        if not i:
            return
        node = nodes[i]
        k, d = kind(node), node["data"]
        if k == "PrimFunc":
            walk(d["body"], owner)
        elif k == "AttrStmt":
            if text(nodes, d["attr_key"]) == KEY:
                owner = text(nodes, d["value"])
                region_ids.add(owner)
            walk(d["body"], owner)
        elif k == "SeqStmt":
            for s in array(d["seq"]):
                walk(s, owner)
        elif k in {"SBlockRealize", "BlockRealize"}:
            walk(d["block"], owner)
        elif k in {"SBlock", "Block"}:
            for b in array(d["alloc_buffers"]):
                bind(nodes[b]["data"]["data"], owner)
            for it in array(d["iter_vars"]):
                bind(nodes[it]["data"]["var"], owner)
            walk(d["init"], owner)
            walk(d["body"], owner)
        elif k == "For":
            bind(d["loop_var"], owner)
            walk(d["body"], owner)
        elif k == "IfThenElse":
            walk(d["then_case"], owner)
            walk(d["else_case"], owner)
        elif k in {"Allocate", "LetStmt"}:
            bind(d["buffer_var"] if k == "Allocate" else d["var"], owner)
            walk(d["body"], owner)
        elif k == "Bind":
            bind(d["var"], owner)
        elif k in {"DeclBuffer", "BufferRealize", "AssertStmt", "While"}:
            walk(d["body"], owner)
        elif k not in {"Evaluate", "BufferStore"}:
            raise ValueError(f"Unsupported statement binder traversal: {k}")

    for i, node in enumerate(nodes):
        if kind(node) == "PrimFunc":
            walk(i)
    ambiguous = {str(v): sorted(os) for v, os in owners.items() if len(os) != 1}
    if ambiguous:
        raise ValueError(f"Shared binder cannot be assigned a single owner: {ambiguous}")
    renamed, inventory = rename_vars(document, {v: next(iter(os)) for v, os in owners.items()})
    return strip(renamed), inventory, sorted(region_ids)


def collect_names(mod):
    hits = []
    document = graph(mod)
    nodes = document["nodes"]
    for index, node in enumerate(nodes):
        if kind(node) not in {"Var", "SizeVar", "Buffer"}:
            continue
        field = "name" if "name" in node["data"] else "name_hint"
        name = text(nodes, node["data"][field])
        match = TOKEN.search(name)
        if match:
            hits.append(dict(node=index, kind=kind(node), name=name, prefix=match.group()))
    return hits


def erase_names(mod):
    document = graph(mod)
    nodes = document["nodes"]
    for node in nodes[:]:
        if kind(node) not in {"Var", "SizeVar", "Buffer"}:
            continue
        field = "name" if "name" in node["data"] else "name_hint"
        name = text(nodes, node["data"][field])
        clean = TOKEN.sub("", name)
        if clean != name:
            nodes.append(dict(type="ffi.String", data=clean))
            node["data"][field] = len(nodes) - 1
    # This compiler metadata explicitly indexes storage variables by name.
    # Restore only those keys, never alignment values or arbitrary string literals.
    for node in nodes[:]:
        if node["type"] != "ir.DictAttrs":
            continue
        attrs = nodes[node["data"]["__dict__"]]
        if attrs["type"] != "ffi.Map":
            raise ValueError("Unsupported DictAttrs schema")
        for key, value in zip(attrs["data"][::2], attrs["data"][1::2]):
            if text(nodes, key) not in NAME_KEYED_ATTRS:
                continue
            name_map = nodes[value]
            if name_map["type"] != "ffi.Map":
                raise ValueError("Expected name-keyed metadata Map")
            restored = set()
            for offset in range(0, len(name_map["data"]), 2):
                old = text(nodes, name_map["data"][offset])
                clean = TOKEN.sub("", old)
                if clean in restored:
                    raise ValueError("Name-keyed metadata collision after restoration")
                restored.add(clean)
                if clean != old:
                    nodes.append(dict(type="ffi.String", data=clean))
                    name_map["data"][offset] = len(nodes) - 1
    return tvm.ir.load_json(json.dumps(document))


def normalize_cuda(source):
    # Only remove our reserved prefixes from identifiers, preserving all other tokens.
    lexical = r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_][A-Za-z_0-9]*'
    def replace(match):
        token = match.group()
        return TOKEN.sub("", token) if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", token) else token
    return re.sub(lexical, replace, source)
