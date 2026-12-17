"""Family-aware key-anchor auto-instrumentation planner (schema 3).

Selects 1..6 representative anchors inside the primary compute T.Kernel:
  - Anchor A1 (6.4): Core input entry point for NaN/Inf origin tracking (1 point).
  - Anchor A2 (6.3): Core output/writeback point for numeric deviation & propagation (1 point).
  - Anchor B  (6.5): Explicit T.cast/T.Cast, cross-dtype T.copy, or implicit store pair (2 points; quant_out 1 point).
  - Anchor C  (6.6): Sensitive op (rsqrt/sqrt/log/log2/exp/exp2/div) operand or post-op result check (1 point).
  - Anchor D  (6.7/6.10): Global tensor T.copy or subscript access check (1 point).

Hard budget: at most 6 observation points per operator. Every optional anchor is
statically validated with control_flow.prepare() before committing.
"""
import ast
from pathlib import Path

from .control_flow import KERNELS, LOOPS, prepare as prepare_points
from .functions import Functions

MAX_POINTS = 6

PRINTABLE_DTYPES = {
    "float16", "bfloat16", "float32", "float64",
    "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "bool",
}
_FLOAT_DTYPES = {"float16", "bfloat16", "float32", "float64", "float8_e4m3fn", "float8_e5m2"}
_LOW_PRECISION_DTYPES = {"float16", "bfloat16", "float8_e4m3fn", "float8_e5m2", "int8", "uint8", "int4", "uint4"}
_DTYPE_WIDTHS = {
    "bool": 1, "int4": 4, "uint4": 4,
    "int8": 8, "uint8": 8, "float8_e4m3fn": 8, "float8_e5m2": 8,
    "int16": 16, "uint16": 16, "float16": 16, "bfloat16": 16,
    "int32": 32, "uint32": 32, "float32": 32,
    "int64": 64, "uint64": 64, "float64": 64,
}
_SENSITIVE_CALLS = {
    "T.rsqrt": "rsqrt",
    "T.sqrt": "sqrt",
    "T.log": "log",
    "T.log2": "log2",
    "T.exp": "exp",
    "T.exp2": "exp2",
}
_REDUCE_CALLS = {
    "T.reduce_sum", "T.reduce_max", "T.reduce_min",
    "T.reduce_absmax", "T.reduce_abssum", "T.reduce", "T.cumsum",
}
_INDIRECT_HINTS = (
    "table", "page", "block_table", "cu_seq", "seqlens", "offset",
    "idx", "index", "indices", "pos", "token_id", "expert", "slot",
    "sorted", "perm", "topk", "gather", "scatter", "mapping", "route",
    "cos_table", "sin_table",
)
_ALLOWED_EXPR_NODES = (
    ast.Name, ast.Subscript, ast.Tuple, ast.Constant, ast.BinOp, ast.UnaryOp,
    ast.Load, ast.Store,
    ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd,
)

# Per-family anchor priority & toggles aligned with guides/c500-family-instrumentation-plan.md.
# Budget is strictly <= 5 points: core(1) + conversion(2) + sensitive(1) + access(1) <= 5.
FAMILY_POLICIES = {
    "attention": {
        "order": ("6.7", "6.6", "6.5"),
        "prefer_indirect": True,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "gemm": {
        "order": ("6.5", "6.7"),
        "prefer_indirect": True,
        "allow_66_result_fallback": False,
        "skip_int_bool_65": True,
    },
    "convolution": {
        "order": ("6.5", "6.7"),
        "prefer_indirect": False,
        "allow_66_result_fallback": False,
        "skip_int_bool_65": True,
    },
    "norm": {
        "order": ("6.6", "6.5", "6.7"),
        "prefer_indirect": False,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "reduction": {
        "order": ("6.6", "6.5", "6.7"),
        "prefer_indirect": False,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "linear_attention": {
        "order": ("6.6", "6.5", "6.7"),
        "prefer_indirect": False,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "mamba": {
        "order": ("6.6", "6.5", "6.7"),
        "prefer_indirect": True,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "moe": {
        "order": ("6.7", "6.5", "6.6"),
        "prefer_indirect": True,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "quantization": {
        "order": ("6.5", "6.6", "6.7"),
        "prefer_indirect": False,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": False,
    },
    "sampling": {
        "order": ("6.6", "6.7", "6.5"),
        "prefer_indirect": True,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "sequence_modeling": {
        "order": ("6.6", "6.5", "6.7"),
        "prefer_indirect": True,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "pool": {
        "order": ("6.7", "6.6", "6.5"),
        "prefer_indirect": True,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
    "rope": {
        "order": ("6.5", "6.7"),
        "prefer_indirect": True,
        "allow_66_result_fallback": False,
        "skip_int_bool_65": True,
    },
    "elementwise": {
        "order": ("6.6", "6.7", "6.5"),
        "prefer_indirect": False,
        "allow_66_result_fallback": False,
        "skip_int_bool_65": True,
    },
    "fft": {
        "order": ("6.7",),
        "prefer_indirect": False,
        "allow_66_result_fallback": False,
        "skip_int_bool_65": True,
    },
    "default": {
        "order": ("6.5", "6.6", "6.7"),
        "prefer_indirect": False,
        "allow_66_result_fallback": True,
        "skip_int_bool_65": True,
    },
}


def infer_family(source_rel_or_path, family=None):
    """Infer operator family from explicit hint or TileOPs kernel path."""
    if family and family in FAMILY_POLICIES:
        return family
    p = str(source_rel_or_path or "").replace("\\", "/").lower()
    if "/_kernels/" in p:
        sub = p.split("/_kernels/", 1)[1]
        head = sub.split("/", 1)[0]
        if head in FAMILY_POLICIES:
            return head
        if head.startswith("gemm"):
            return "gemm"
        if head.startswith("rope"):
            return "rope"
        if head.startswith("fft"):
            return "fft"
    for known in FAMILY_POLICIES:
        if known != "default" and f"/{known}/" in p:
            return known
    return "default"


def _root_name(node):
    while isinstance(node, ast.Subscript):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _is_observable_expr(node):
    if not isinstance(node, (ast.Name, ast.Subscript)):
        return False
    if not all(isinstance(n, _ALLOWED_EXPR_NODES) for n in ast.walk(node)):
        return False
    if isinstance(node, ast.Subscript):
        if not isinstance(node.value, ast.Name):
            return False
        if any(isinstance(n, ast.Subscript) for n in ast.walk(node.slice)):
            return False
    return True


def _iter_kernel_stmts(kernel):
    """Yield statements inside kernel in source order without descending into nested defs."""
    stack = list(reversed(kernel.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.stmt):
            yield node
        for field in ("body", "orelse"):
            children = getattr(node, field, None)
            if isinstance(children, list):
                stack.extend(reversed(children))


def _enclosing_loops(stmt, kernel, parent_map, *, allow_vectorized=False):
    """Build schema-3 loop selection list for stmt inside kernel; return (loops, in_parallel)."""
    loops = []
    in_parallel = False
    cur = parent_map.get(stmt)
    while cur is not None and cur is not kernel:
        if isinstance(cur, ast.For):
            call_name = ast.unparse(cur.iter.func) if isinstance(cur.iter, ast.Call) else ""
            if not allow_vectorized and call_name in ("T.vectorized", "T.Vectorized"):
                return None, False
            kind = LOOPS.get(call_name)
            if kind is None:
                return None, False
            if kind == "parallel":
                in_parallel = True
                rank = len(cur.target.elts) if isinstance(cur.target, ast.Tuple) else 1
                loops.append({"line": cur.lineno, "coordinates": [0] * rank})
            else:
                loops.append({"line": cur.lineno, "iteration": 1})
        elif isinstance(cur, ast.While):
            loops.append({"line": cur.lineno, "iteration": 1})
        cur = parent_map.get(cur)
    loops.reverse()
    return loops, in_parallel


def _normalize_dtype(raw, default_in_dtype=None, default_out_dtype=None):
    """Resolve explicit or symbolic TileLang dtype expressions to canonical dtype names."""
    if raw is None:
        return None
    s = str(raw).strip().strip("'\"").lower()
    if s.startswith("t."):
        s = s[2:]
    if s in ("float", "float32", "fp32", "f32"):
        return "float32"
    if s in ("half", "float16", "fp16", "f16"):
        return "float16"
    if s in ("bfloat16", "bf16"):
        return "bfloat16"
    if s in ("double", "float64", "fp64"):
        return "float64"
    if s in _DTYPE_WIDTHS:
        return s
    if "accum" in s or "scale_dtype" in s or s in ("f32", "fp32"):
        return "float32"
    if s in ("out_dtype", "output_dtype"):
        return default_out_dtype or default_in_dtype
    if s in ("dtype", "in_dtype", "input_dtype", "data_dtype"):
        return default_in_dtype
    return None


def _collect_alloc_info(kernel, param_dtypes, default_in_dtype=None, default_out_dtype=None):
    """Collect statically known buffer/var scopes, ranks, and resolved dtypes inside kernel."""
    info = {}
    for name, (rank, dtype) in param_dtypes.items():
        info[name] = {
            "scope": "global",
            "rank": rank,
            "dtype": _normalize_dtype(dtype, default_in_dtype, default_out_dtype) or dtype,
        }

    for stmt in _iter_kernel_stmts(kernel):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        tgt = stmt.targets[0]
        if not isinstance(tgt, ast.Name):
            continue
        val = stmt.value
        if isinstance(val, ast.Call):
            fn = ast.unparse(val.func)
            if fn in ("T.alloc_shared", "T.alloc_fragment", "T.alloc_local"):
                scope = fn.split("_", 1)[1]
                rank = None
                if val.args:
                    s0 = val.args[0]
                    if isinstance(s0, (ast.Tuple, ast.List)):
                        rank = len(s0.elts)
                    elif isinstance(s0, ast.Constant) and isinstance(s0.value, int):
                        rank = 1
                raw_dtype = None
                if len(val.args) >= 2:
                    raw_dtype = val.args[1].value if isinstance(val.args[1], ast.Constant) else ast.unparse(val.args[1])
                info[tgt.id] = {
                    "scope": scope,
                    "rank": rank,
                    "dtype": _normalize_dtype(raw_dtype, default_in_dtype, default_out_dtype),
                    "raw_dtype": str(raw_dtype) if raw_dtype is not None else None,
                }
            elif fn == "T.alloc_var":
                raw_dtype = None
                if val.args:
                    raw_dtype = val.args[0].value if isinstance(val.args[0], ast.Constant) else ast.unparse(val.args[0])
                info[tgt.id] = {
                    "scope": "var",
                    "rank": 0,
                    "dtype": _normalize_dtype(raw_dtype, default_in_dtype, default_out_dtype),
                    "raw_dtype": str(raw_dtype) if raw_dtype is not None else None,
                }
            elif fn in ("T.cast", "T.Cast") and len(val.args) == 2:
                raw_dtype = val.args[1] if fn == "T.cast" else val.args[0]
                dt_str = raw_dtype.value if isinstance(raw_dtype, ast.Constant) else ast.unparse(raw_dtype)
                info.setdefault(tgt.id, {
                    "scope": "scalar",
                    "rank": 0,
                    "dtype": _normalize_dtype(dt_str, default_in_dtype, default_out_dtype),
                })
        else:
            info.setdefault(tgt.id, {"scope": "scalar", "rank": 0, "dtype": None})
    return info


def _value_point(pid, line, when, expr_node, loops, in_parallel, alloc_info):
    """Construct a schema-3 value point with safe compact region/thread settings."""
    pt = {
        "id": pid,
        "line": line,
        "when": when,
        "buffer": ast.unparse(expr_node),
        "block": [0, 0, 0],
        "loops": loops,
    }
    if isinstance(expr_node, ast.Name):
        meta = alloc_info.get(expr_node.id)
        if meta and meta["scope"] in ("fragment", "shared", "local", "global") and meta.get("rank"):
            pt["region"] = [[0, 1, 1]] * meta["rank"]
            if meta["scope"] in ("fragment", "shared", "global"):
                pt["collective"] = {"ready": True, "uniform": True}
                return pt
            if not in_parallel:
                pt["thread"] = 0
            return pt
    if not in_parallel:
        pt["thread"] = 0
    return pt


def _try_add(source_text, source_path, points, new_points):
    """Validate candidate point(s) with control_flow.prepare under the <=5 point budget."""
    if len(points) + len(new_points) > MAX_POINTS:
        return False
    trial = {"schema": 3, "source": str(source_path), "points": points + new_points}
    try:
        prepare_points(source_text, trial)
    except Exception:
        return False
    points.extend(new_points)
    return True


def _kernel_compute_score(kernel):
    """Score a T.Kernel body to prefer primary compute kernels over zero-init kernels."""
    has_gemm = 0
    has_reduce = 0
    has_sensitive = 0
    has_cast = 0
    has_copy = 0
    non_const_assign = 0
    stmt_count = 0
    for stmt in _iter_kernel_stmts(kernel):
        stmt_count += 1
        if isinstance(stmt, ast.Assign):
            if not isinstance(stmt.value, ast.Constant):
                non_const_assign += 1
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                fn = ast.unparse(node.func)
                if fn == "T.gemm":
                    has_gemm += 1
                elif fn in _REDUCE_CALLS:
                    has_reduce += 1
                elif fn in _SENSITIVE_CALLS:
                    has_sensitive += 1
                elif fn in ("T.cast", "T.Cast"):
                    has_cast += 1
                elif fn == "T.copy":
                    has_copy += 1
    if non_const_assign == 0 and (has_gemm + has_reduce + has_sensitive + has_cast + has_copy) == 0:
        return 0
    return (
        min(has_gemm, 3) * 20
        + min(has_sensitive, 3) * 8
        + min(has_reduce, 3) * 6
        + min(has_cast, 3) * 4
        + min(has_copy, 3) * 3
        + min(non_const_assign, 10)
        + min(stmt_count, 20) * 0.1
    )


def _select_primary_root(roots):
    """Pick the primary compute T.Kernel among multiple kernels in a PrimFunc."""
    if len(roots) == 1:
        return roots[0], 0
    scored = [(_kernel_compute_score(r[1]), idx, r) for idx, r in enumerate(roots)]
    best_score, best_idx, best_root = max(scored, key=lambda x: (x[0], -x[1]))
    if best_score > 0:
        return best_root, best_idx
    return roots[0], 0


def _select_primary_launch(root, execution):
    """Select the primary compute compile/kernel across launches (skipping pure zero-init kernels)."""
    compiled = {c["compile"]: c for c in execution.get("compiles", [])}
    launches = execution.get("launches", [])
    if not launches:
        raise ValueError("No TileLang kernel launch recorded")

    candidates = []
    seen = set()
    for l_idx, l in enumerate(launches):
        cid = l["compile"]
        if cid in seen:
            continue
        item = compiled.get(cid)
        if not (item and item.get("definition_location")):
            continue
        seen.add(cid)
        loc = item["definition_location"]
        source_path = (Path(root) / loc["file"]).resolve()
        if not source_path.is_file():
            continue
        source_text = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source_text)
        graph = Functions(tree)
        funcs = [
            n for n in graph.functions
            if n.name == loc["name"]
            and min([n.lineno] + [d.lineno for d in n.decorator_list]) == loc["decorator_line"]
        ]
        if len(funcs) != 1:
            continue
        roots = list(graph.root_functions(funcs[0], KERNELS))
        if not roots:
            continue
        chosen_root, root_idx = _select_primary_root(roots)
        score = _kernel_compute_score(chosen_root[1])
        candidates.append((score, l_idx, item, source_path, source_text, graph, chosen_root, root_idx))

    if not candidates:
        raise ValueError("No valid PrimFunc with T.Kernel found in recorded launches")

    # Keep the first launch unless a subsequent launch has substantially richer compute
    # (e.g., first launch is init/prep while a later launch runs T.gemm / scan / softmax).
    first = candidates[0]
    best = max(candidates, key=lambda c: (c[0], -c[1]))
    if best[1] != first[1] and (first[0] <= 12 or best[0] >= first[0] + 15):
        return best
    return first


def _last_reduce_or_gemm_line(kernel):
    """Return the last source line of T.gemm / T.reduce_* in kernel (0 if none)."""
    last = 0
    for stmt in _iter_kernel_stmts(kernel):
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                fn = ast.unparse(node.func)
                if fn == "T.gemm" or fn in _REDUCE_CALLS:
                    last = max(last, getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
    return last


def _polymorphic_rank_params(execution, chosen):
    """Return parameter names whose tensor rank varies across compiles of the same PrimFunc."""
    loc = chosen.get("definition_location") or {}
    key = (loc.get("file"), loc.get("name"), loc.get("decorator_line"))
    ranks = {}
    for c in execution.get("compiles", []):
        cloc = c.get("definition_location") or {}
        if (cloc.get("file"), cloc.get("name"), cloc.get("decorator_line")) != key:
            continue
        for gk in ("inputs", "returned"):
            for item in c.get(gk, []):
                if item.get("tensor") or gk == "returned":
                    nm = item.get("name")
                    rk = item.get("rank")
                    if nm is not None and rk is not None:
                        ranks.setdefault(nm, set()).add(rk)
    return {nm for nm, rks in ranks.items() if len(rks) > 1}


def _build_core_point(chosen, kernel, aliases, parent_map, poly_params=()):
    """Anchor A (6.3/6.4): core input or returned tensor observation point."""
    first = kernel.body[0]
    parameters = set(aliases.values())
    inputs = chosen.get("inputs", [])
    choices = [
        i for i in inputs
        if i.get("tensor") and i.get("dtype") in PRINTABLE_DTYPES and i.get("name") in parameters
        and i.get("name") not in poly_params
    ]
    if not choices:
        choices = [
            i for i in inputs
            if i.get("tensor") and i.get("dtype") in PRINTABLE_DTYPES and i.get("name") in parameters
        ]
    non_dst = [i for i in choices if i["name"].lower() not in {"dst", "out", "output", "y", "o"}]
    if non_dst:
        choices = non_dst

    ref_binding = None
    if choices:
        val = choices[0]
        local_name = next(k for k, v in aliases.items() if v == val["name"])
        idx_expr = ",".join(["0"] * val["rank"]) if val["rank"] else "()"
        core_point = {
            "id": f"in_{val['name']}"[:32],
            "line": first.lineno,
            "when": "before",
            "buffer": f"{local_name}[{idx_expr}]",
            "thread": 0,
            "block": [0, 0, 0],
            "loops": [],
        }
        input_index = next(idx for idx, i in enumerate(inputs) if i["name"] == val["name"])
        ref_binding = {
            "point_id": core_point["id"],
            "input_index": input_index,
            "rank": val["rank"],
            "dtype": val["dtype"],
        }
        return core_point, ref_binding

    returned = chosen.get("returned", [])
    rchoices = [i for i in returned if i.get("dtype") in PRINTABLE_DTYPES and i.get("name") in parameters]
    if not rchoices:
        raise ValueError("No printable input or returned tensor")
    val = rchoices[0]
    local_name = next(k for k, v in aliases.items() if v == val["name"])
    stores = [
        n for n in _iter_kernel_stmts(kernel)
        if isinstance(n, ast.Assign) and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Subscript)
        and isinstance(n.targets[0].value, ast.Name)
        and n.targets[0].value.id == local_name
    ]
    for allow_vec in (False, True):
        for stmt in stores:
            loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map, allow_vectorized=allow_vec)
            if loops is not None:
                pt = {
                    "id": f"out_{val['name']}"[:32],
                    "line": stmt.lineno,
                    "when": "after",
                    "buffer": ast.unparse(stmt.targets[0]),
                    "block": [0, 0, 0],
                    "loops": loops,
                }
                if not in_parallel:
                    pt["thread"] = 0
                return pt, None

    copies = [
        n for n in _iter_kernel_stmts(kernel)
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "T.copy" and len(n.value.args) >= 2
        and local_name in ast.unparse(n.value.args[1])
    ]
    if not copies:
        raise ValueError("No scalar store or T.copy found for returned tensor")
    stmt = copies[0]
    loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map, allow_vectorized=True)
    pt = {
        "id": f"out_{val['name']}"[:32],
        "line": stmt.lineno,
        "when": "before",
        "mode": "access",
        "buffer": local_name,
        "block": [0, 0, 0],
        "loops": loops or [],
    }
    if not in_parallel:
        pt["thread"] = 0
    return pt, None


def _slice_has_nonzero_const_offset(node):
    """Return True if a Subscript slice clearly adds/subtracts a non-zero constant offset."""
    if not isinstance(node, ast.Subscript):
        return False
    for sub in ast.walk(node.slice):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Add, ast.Sub)):
            for side in (sub.left, sub.right):
                if isinstance(side, ast.Constant) and isinstance(side.value, int) and side.value != 0:
                    return True
    return False


def _attach_conversion_anchor(
    source_text, source_path, kernel, parent_map, alloc_info, points,
    *, default_in_dtype=None, default_out_dtype=None, skip_int_bool=True,
    allow_quant_out_fallback=False, parallel_guard_line=0,
):
    """Anchor B (6.5): before/after pair on explicit T.cast/T.Cast or cross-dtype T.copy."""
    # Priority 1: explicit target = T.cast(src, dtype) or target = T.Cast(dtype, src)
    cast_candidates = []
    for stmt in _iter_kernel_stmts(kernel):
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            continue
        expr = stmt.value
        if not (isinstance(expr, ast.Call) and len(expr.args) == 2):
            continue
        fn_name = ast.unparse(expr.func)
        if fn_name not in ("T.cast", "T.Cast"):
            continue
        src, dtype_arg = expr.args if fn_name == "T.cast" else (expr.args[1], expr.args[0])
        target = stmt.targets[0]
        if not (_is_observable_expr(src) and _is_observable_expr(target)):
            continue
        src_root, tgt_root = _root_name(src), _root_name(target)
        if not src_root or src_root == "T" or not tgt_root:
            continue
        if src_root not in alloc_info:
            continue
        raw_dt = dtype_arg.value if isinstance(dtype_arg, ast.Constant) else ast.unparse(dtype_arg)
        dst_dt = _normalize_dtype(raw_dt, default_in_dtype, default_out_dtype)
        src_dt = (alloc_info.get(src_root) or {}).get("dtype")
        if src_dt and dst_dt and src_dt == dst_dt:
            continue
        if skip_int_bool and dst_dt in ("bool", "int32", "uint32", "int64", "uint64") and src_dt not in _FLOAT_DTYPES:
            continue
        src_w = _DTYPE_WIDTHS.get(src_dt)
        dst_w = _DTYPE_WIDTHS.get(dst_dt)
        # Prefer narrowing conversions (e.g. fp32 -> fp16/bf16/int8/fp8) over widening casts.
        if src_w and dst_w and dst_w < src_w:
            prio = 0
        elif dst_dt in _LOW_PRECISION_DTYPES:
            prio = 1
        else:
            prio = 2
        cast_candidates.append((prio, stmt.lineno, stmt, src, target, fn_name))

    cast_candidates.sort(key=lambda x: (x[0], x[1]))
    for _, _, stmt, src, target, fn_name in cast_candidates:
        loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map)
        if loops is None or (in_parallel and stmt.lineno < parallel_guard_line):
            continue
        p_in = _value_point("cast_in", stmt.lineno, "before", src, loops, in_parallel, alloc_info)
        p_out = _value_point("cast_out", stmt.lineno, "after", target, loops, in_parallel, alloc_info)
        if _try_add(source_text, source_path, points, [p_in, p_out]):
            tag = "6.5_cast" if fn_name == "T.cast" else "6.5_Cast"
            return {"anchor": tag, "line": stmt.lineno, "ids": ["cast_in", "cast_out"]}

    # Priority 2: cross-dtype T.copy(src, dst) — plain named buffers first, then equal-rank sliced global copy
    copy_candidates = []
    for stmt in _iter_kernel_stmts(kernel):
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            continue
        if ast.unparse(stmt.value.func) != "T.copy" or len(stmt.value.args) < 2:
            continue
        src, dst = stmt.value.args[0], stmt.value.args[1]
        sr, dr = _root_name(src), _root_name(dst)
        if not sr or not dr:
            continue
        ms, md = alloc_info.get(sr), alloc_info.get(dr)
        if not (ms and md and ms.get("dtype") and md.get("dtype") and ms["dtype"] != md["dtype"]):
            continue
        if not (ms.get("rank") and ms.get("rank") == md.get("rank")):
            continue
        plain = isinstance(src, ast.Name) and isinstance(dst, ast.Name)
        if not plain:
            # Allow one side Name (fragment/shared) + other side sliced global buffer without non-zero offset
            if not ((isinstance(src, ast.Name) and isinstance(dst, ast.Subscript))
                    or (isinstance(src, ast.Subscript) and isinstance(dst, ast.Name))):
                continue
            if _slice_has_nonzero_const_offset(src) or _slice_has_nonzero_const_offset(dst):
                continue
        src_w = _DTYPE_WIDTHS.get(ms["dtype"])
        dst_w = _DTYPE_WIDTHS.get(md["dtype"])
        narrow = 0 if (src_w and dst_w and dst_w < src_w) else 1
        prio = (0 if plain else 1, narrow, stmt.lineno)
        copy_candidates.append((prio, stmt, sr, dr, plain))

    copy_candidates.sort(key=lambda x: x[0])
    for _, stmt, sr, dr, plain in copy_candidates:
        loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map)
        if loops is None:
            continue
        src_name = ast.Name(id=sr, ctx=ast.Load())
        dst_name = ast.Name(id=dr, ctx=ast.Load())
        p_in = _value_point("copy_cast_in", stmt.lineno, "before", src_name, loops, in_parallel, alloc_info)
        p_out = _value_point("copy_cast_out", stmt.lineno, "after", dst_name, loops, in_parallel, alloc_info)
        if _try_add(source_text, source_path, points, [p_in, p_out]):
            tag = "6.5_copy_cast" if plain else "6.5_copy_slice_cast"
            return {"anchor": tag, "line": stmt.lineno, "ids": ["copy_cast_in", "copy_cast_out"]}

    # Priority 3: implicit cross-dtype element assignment (e.g. c[m, n] = c_local[i, j])
    store_candidates = []
    for stmt in _iter_kernel_stmts(kernel):
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            continue
        target, src = stmt.targets[0], stmt.value
        if not (_is_observable_expr(src) and _is_observable_expr(target)):
            continue
        sr, dr = _root_name(src), _root_name(target)
        if not sr or not dr or sr == dr:
            continue
        ms, md = alloc_info.get(sr), alloc_info.get(dr)
        if not (ms and md and ms.get("dtype") and md.get("dtype") and ms["dtype"] != md["dtype"]):
            continue
        if skip_int_bool and md["dtype"] in ("bool", "int32", "uint32", "int64", "uint64") and ms["dtype"] not in _FLOAT_DTYPES:
            continue
        src_w = _DTYPE_WIDTHS.get(ms["dtype"])
        dst_w = _DTYPE_WIDTHS.get(md["dtype"])
        narrow = 0 if (src_w and dst_w and dst_w < src_w) else 1
        store_candidates.append((narrow, stmt.lineno, stmt, src, target))

    store_candidates.sort(key=lambda x: (x[0], x[1]))
    for _, _, stmt, src, target in store_candidates:
        loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map)
        if loops is None or (in_parallel and stmt.lineno < parallel_guard_line):
            continue
        p_in = _value_point("cast_in", stmt.lineno, "before", src, loops, in_parallel, alloc_info)
        p_out = _value_point("cast_out", stmt.lineno, "after", target, loops, in_parallel, alloc_info)
        if _try_add(source_text, source_path, points, [p_in, p_out]):
            return {"anchor": "6.5_implicit_store_cast", "line": stmt.lineno, "ids": ["cast_in", "cast_out"]}

    # Priority 4 (quantization only): post-op output value point on compound quant/dequant writeback
    if allow_quant_out_fallback:
        for stmt in _iter_kernel_stmts(kernel):
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
                continue
            target = stmt.targets[0]
            if not _is_observable_expr(target):
                continue
            tr = _root_name(target)
            mt = alloc_info.get(tr) if tr else None
            has_q_call = any(
                isinstance(n, ast.Call) and ast.unparse(n.func) in ("T.cast", "T.Cast", "T.clamp", "T.round")
                for n in ast.walk(stmt.value)
            )
            if not has_q_call:
                continue
            if mt and mt.get("dtype") in ("uint32", "int64", "uint64", "bool"):
                continue
            loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map)
            if loops is None:
                continue
            pt = _value_point("quant_out", stmt.lineno, "after", target, loops, in_parallel, alloc_info)
            if _try_add(source_text, source_path, points, [pt]):
                return {"anchor": "6.5_quant_out", "line": stmt.lineno, "ids": ["quant_out"]}
    return None


def _attach_sensitive_anchor(
    source_text, source_path, kernel, parent_map, alloc_info, points,
    *, allow_result_fallback=True, parallel_guard_line=0,
):
    """Anchor C (6.6): operand check before sensitive call/div, or post-op result check for compound exprs."""
    operand_candidates = []
    result_candidates = []
    for stmt in _iter_kernel_stmts(kernel):
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)):
            continue
        target = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            target = stmt.target

        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and node.args:
                fn = ast.unparse(node.func)
                if fn in _SENSITIVE_CALLS:
                    kind = _SENSITIVE_CALLS[fn]
                    operand_candidates.append((0, stmt.lineno, kind, stmt, node.args[0]))
                    if target is not None:
                        result_candidates.append((0, stmt.lineno, kind, stmt, target))
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                operand_candidates.append((1, stmt.lineno, "div", stmt, node.right))
                if target is not None:
                    # Only track division result fallback when denominator uses a runtime buffer/var (not constant N)
                    denom_names = {n.id for n in ast.walk(node.right) if isinstance(n, ast.Name)}
                    if any(nm in alloc_info for nm in denom_names):
                        result_candidates.append((1, stmt.lineno, "div", stmt, target))

    operand_candidates.sort(key=lambda x: (x[0], x[1]))
    for _, _, kind, stmt, operand in operand_candidates:
        if not _is_observable_expr(operand):
            continue
        root = _root_name(operand)
        if not root or root == "T":
            continue
        if isinstance(operand, ast.Name) and root not in alloc_info:
            continue
        loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map)
        if loops is None or (in_parallel and stmt.lineno < parallel_guard_line):
            continue
        pid = f"sens_{kind}"[:32]
        pt = _value_point(pid, stmt.lineno, "before", operand, loops, in_parallel, alloc_info)
        if _try_add(source_text, source_path, points, [pt]):
            return {"anchor": f"6.6_{kind}", "line": stmt.lineno, "ids": [pid]}

    if not allow_result_fallback:
        return None

    # Safe fallback for compound sensitive expressions (e.g. T.rsqrt(sumsq[i] / N + eps),
    # T.exp(x[j] - shift[0])): observe the assignment destination AFTER the sensitive stmt
    # to catch NaN/Inf generation (6.4) and deviation (6.3) with zero false positives.
    result_candidates.sort(key=lambda x: (x[0], x[1]))
    for _, _, kind, stmt, target in result_candidates:
        if not _is_observable_expr(target):
            continue
        root = _root_name(target)
        if not root or root == "T":
            continue
        loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map)
        if loops is None or (in_parallel and stmt.lineno < parallel_guard_line):
            continue
        pid = f"sens_out_{kind}"[:32]
        pt = _value_point(pid, stmt.lineno, "after", target, loops, in_parallel, alloc_info)
        if _try_add(source_text, source_path, points, [pt]):
            return {"anchor": f"6.6_out_{kind}", "line": stmt.lineno, "ids": [pid]}
    return None


def _is_indirect_access_expr(node, alloc_info):
    """Heuristic for indirect/table/indexed global tensor accesses."""
    root = _root_name(node)
    if root and any(h in root.lower() for h in _INDIRECT_HINTS):
        return True
    if isinstance(node, ast.Subscript):
        if any(isinstance(sub, ast.Subscript) for sub in ast.walk(node.slice)):
            return True
        for sub in ast.walk(node.slice):
            if isinstance(sub, ast.Name):
                low = sub.id.lower()
                if any(h in low for h in _INDIRECT_HINTS):
                    return True
                meta = alloc_info.get(sub.id)
                if meta and meta["scope"] in ("global", "shared", "fragment", "local", "var"):
                    return True
    return False


def _attach_access_anchor(
    source_text, source_path, kernel, parent_map, global_names, alloc_info, points,
    *, prefer_indirect=False, parallel_guard_line=0,
):
    """Anchor D (6.7/6.10): global tensor T.copy or subscript access check."""
    if not global_names:
        return None

    copy_cands = []
    sub_cands = []
    for stmt in _iter_kernel_stmts(kernel):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if ast.unparse(stmt.value.func) == "T.copy" and len(stmt.value.args) >= 2:
                for arg in stmt.value.args[:2]:
                    root = _root_name(arg)
                    if root in global_names:
                        indirect = _is_indirect_access_expr(arg, alloc_info)
                        copy_cands.append((stmt, root, indirect))
                        break
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for node in ast.walk(stmt):
                if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in global_names:
                    indirect = _is_indirect_access_expr(node, alloc_info)
                    sub_cands.append((stmt, node.value.id, indirect))

    ordered = []
    if prefer_indirect:
        ordered.extend(("copy_indirect", s, r) for s, r, ind in copy_cands if ind)
        ordered.extend(("sub_indirect", s, r) for s, r, ind in sub_cands if ind)
    ordered.extend(("copy", s, r) for s, r, _ in copy_cands)
    ordered.extend(("sub", s, r) for s, r, _ in sub_cands)

    seen_sites = set()
    for kind, stmt, root in ordered:
        key = (stmt.lineno, root)
        if key in seen_sites:
            continue
        seen_sites.add(key)
        loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map)
        if loops is None or (in_parallel and stmt.lineno < parallel_guard_line):
            continue
        pid = f"acc_{root}"[:32]
        pt = {
            "id": pid,
            "line": stmt.lineno,
            "when": "before",
            "mode": "access",
            "buffer": root,
            "block": [0, 0, 0],
            "loops": loops,
        }
        if not in_parallel:
            pt["thread"] = 0
        if _try_add(source_text, source_path, points, [pt]):
            tag_map = {
                "copy_indirect": "6.7_indirect_copy_access",
                "sub_indirect": "6.7_indirect_subscript_access",
                "copy": "6.7_copy_access",
                "sub": "6.7_subscript_access",
            }
            return {"anchor": tag_map[kind], "line": stmt.lineno, "ids": [pid]}
    return None


def _attach_numeric_out_anchor(
    source_text, source_path, chosen, kernel, aliases, parent_map, alloc_info, points,
    *, poly_params=(), parallel_guard_line=0,
):
    """Anchor A2 (6.3): attach one validated output writeback value point."""
    if len(points) >= MAX_POINTS:
        return None

    returned = {
        item["name"] for item in chosen.get("returned", [])
        if item.get("name") and item.get("dtype") in PRINTABLE_DTYPES
        and item["name"] not in poly_params
    }
    if not returned:
        returned = {
            item["name"] for item in chosen.get("inputs", [])
            if item.get("tensor") and item.get("name")
            and item["name"].lower() in {"dst", "out", "output", "y", "o", "c", "out_tensor"}
            and item.get("dtype") in PRINTABLE_DTYPES
            and item["name"] not in poly_params
        }
    outputs = {local: param for local, param in aliases.items() if param in returned}
    if not outputs:
        return None

    used_ids = {pt["id"] for pt in points}
    used_sites = {(pt["line"], pt["when"], pt["buffer"]) for pt in points}

    def try_site(stmt, local_name, samples):
        loops, in_parallel = _enclosing_loops(stmt, kernel, parent_map, allow_vectorized=False)
        if loops is None or (in_parallel and stmt.lineno < parallel_guard_line):
            return None

        base = f"out_{outputs[local_name]}"[:32]
        pid = base
        if pid in used_ids:
            pid = base[:28] + "_num"
            index = 2
            while pid in used_ids:
                suffix = f"_{index}_num"
                pid = base[:32 - len(suffix)] + suffix
                index += 1

        for when, expr in samples:
            pt = _value_point(pid, stmt.lineno, when, expr, loops, in_parallel, alloc_info)
            if (pt["line"], pt["when"], pt["buffer"]) in used_sites:
                continue
            if _try_add(source_text, source_path, points, [pt]):
                return {"anchor": "6.3_numeric_out", "line": stmt.lineno, "ids": [pid]}
        return None

    stores = []
    for stmt in _iter_kernel_stmts(kernel):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                if target.value.id in outputs:
                    stores.append((stmt, target.value.id, target))
            continue

        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            continue
        call = stmt.value
        if ast.unparse(call.func) != "T.copy" or len(call.args) < 2:
            continue
        src, dst = call.args[:2]
        local_name = _root_name(dst)
        if local_name not in outputs:
            continue

        samples = [("after", ast.Name(id=local_name, ctx=ast.Load()))]
        if isinstance(src, ast.Name) and alloc_info.get(src.id, {}).get("rank"):
            samples.append(("before", src))
        res = try_site(stmt, local_name, samples)
        if res is not None:
            return res

    for stmt, local_name, target in stores:
        res = try_site(stmt, local_name, [("after", target)])
        if res is not None:
            return res
    return None


def plan_from_discovery(root, execution, strategy="anchored", family=None, op_name=None):
    """Build a schema-3 monitor config from discovery execution metadata.

    Returns (source_path, config, ref_binding, plan_meta).
    """
    launches = execution.get("launches", [])
    _, launch_idx, chosen, source_path, source_text, graph, chosen_root, root_idx = _select_primary_launch(
        root, execution
    )
    loc = chosen["definition_location"]
    _, kernel, aliases = chosen_root
    parent_map = graph.parent

    resolved_family = infer_family(loc["file"], family=family)
    policy = FAMILY_POLICIES.get(resolved_family, FAMILY_POLICIES["default"])

    poly_params = _polymorphic_rank_params(execution, chosen)
    parallel_guard_line = _last_reduce_or_gemm_line(kernel)

    core_point, ref_binding = _build_core_point(chosen, kernel, aliases, parent_map, poly_params=poly_params)
    if len(launches) != 1 or root_idx != 0:
        ref_binding = None
    points = [core_point]
    prepare_points(source_text, {"schema": 3, "source": str(source_path), "points": points})
    core_id = core_point["id"]
    anchors = [{
        "anchor": "6.4_nan_entry" if core_id.startswith("in_") else "6.3_numeric_out",
        "line": core_point["line"],
        "ids": [core_id],
    }]

    if strategy in ("anchored", "family"):
        param_dtypes = {}
        global_names = set()
        default_in_dtype = None
        default_out_dtype = None
        for group_key in ("inputs", "returned"):
            for item in chosen.get(group_key, []):
                if item.get("tensor") or group_key == "returned":
                    dt = item.get("dtype")
                    if group_key == "inputs" and default_in_dtype is None and dt in _FLOAT_DTYPES:
                        default_in_dtype = dt
                    if group_key == "returned" and default_out_dtype is None and dt:
                        default_out_dtype = dt
                    for local_name, param_name in aliases.items():
                        if param_name == item["name"]:
                            param_dtypes[local_name] = (item.get("rank"), dt)
                            global_names.add(local_name)
        if default_in_dtype is None:
            for item in chosen.get("inputs", []):
                if item.get("tensor") and item.get("dtype"):
                    default_in_dtype = item["dtype"]
                    break
        alloc_info = _collect_alloc_info(
            kernel, param_dtypes,
            default_in_dtype=default_in_dtype,
            default_out_dtype=default_out_dtype,
        )

        for slot in policy["order"]:
            if len(points) >= MAX_POINTS:
                break
            res = None
            if slot == "6.5":
                res = _attach_conversion_anchor(
                    source_text, source_path, kernel, parent_map, alloc_info, points,
                    default_in_dtype=default_in_dtype,
                    default_out_dtype=default_out_dtype,
                    skip_int_bool=policy["skip_int_bool_65"],
                    allow_quant_out_fallback=(resolved_family == "quantization"),
                    parallel_guard_line=parallel_guard_line,
                )
            elif slot == "6.6":
                res = _attach_sensitive_anchor(
                    source_text, source_path, kernel, parent_map, alloc_info, points,
                    allow_result_fallback=policy["allow_66_result_fallback"],
                    parallel_guard_line=parallel_guard_line,
                )
            elif slot == "6.7":
                res = _attach_access_anchor(
                    source_text, source_path, kernel, parent_map, global_names, alloc_info, points,
                    prefer_indirect=policy["prefer_indirect"],
                    parallel_guard_line=parallel_guard_line,
                )
            if res is not None:
                anchors.append(res)

        if not any(a["anchor"] == "6.3_numeric_out" for a in anchors):
            res = _attach_numeric_out_anchor(
                source_text, source_path, chosen, kernel, aliases, parent_map, alloc_info, points,
                poly_params=poly_params, parallel_guard_line=parallel_guard_line,
            )
            if res is not None:
                anchors.append(res)

    config = {"schema": 3, "source": str(source_path), "points": points}
    prepare_points(source_text, config)
    plan_meta = {
        "strategy": strategy,
        "family": resolved_family,
        "op": op_name,
        "kernel": loc["name"],
        "launch_index": launch_idx,
        "kernel_index": root_idx,
        "point_count": len(points),
        "anchors": anchors,
    }
    return source_path, config, ref_binding, plan_meta
