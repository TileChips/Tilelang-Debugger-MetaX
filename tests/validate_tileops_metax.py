"""Batch automatic source instrumentation & 6.1-6.11 diagnosis for all 206 TileOPs-Metax ops."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE / "tileops"))

PRINTABLE = {
    "float16", "bfloat16", "float32", "float64",
    "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "bool",
}
PREFERRED_DTYPES = ("float16", "bfloat16", "float32", "int32", "int64", "int8", "uint8", "bool")

# Compact debug shapes for ops whose smallest manifest benchmark workload exceeds
# C500 container disk capacity when saving baseline + instrumented + HTML snapshots.
DEBUG_WORKLOAD_OVERRIDES = {
    "IndexedExpertMLPFwdOp": {
        "T": 16, "E": 8, "K": 2, "H": 512, "F": 256,
        "dtype_cases": [{"D": "float16"}],
        "label": "c500-debug-small",
    },
    "MLAVarlenFwdOp": {
        "is_causal": True, "T_q": 512, "H": 16, "DN": 128, "PE": 64, "DV": 128,
        "seq_lens": "repeat(256, 2)",
        "dtype_cases": [{"T": "float16"}],
        "label": "c500-debug-small",
    },
    "MoEExpertMLPFwdOp": {
        "P": 256, "H": 512, "E": 8, "F": 256,
        "layout": {"contiguous": {"packing": "tight", "metadata_kind": "physical_psum", "alignment": 1}},
        "dtype_cases": [{"D": "float16"}],
        "label": "c500-debug-small",
    },
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def attach_tileops(root):
    root = Path(root).resolve()
    for p in (str(root / "src"), str(root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root


def kernel_inventory(root):
    root = Path(root).resolve()
    src_root = root / "src" / "tileops"
    return [
        {"path": p.relative_to(root).as_posix()}
        for p in sorted(src_root.rglob("*.py"))
    ]


def _dtype_rank(dtype_case):
    vals = list(dtype_case.values()) if isinstance(dtype_case, dict) else []
    if not vals:
        return (0, "")
    best = min((PREFERRED_DTYPES.index(v) if v in PREFERRED_DTYPES else 50) for v in vals)
    return (best, str(vals))


def select_smallest_workload(name, entry, adts, max_bytes=512 * 1024 * 1024):
    from tileops.manifest._plan import entry_plan
    from tileops.manifest._workload import instantiate
    from manifest_workloads import tensor_bytes

    plan = entry_plan(name, entry, adts)
    if name in DEBUG_WORKLOAD_OVERRIDES:
        row = DEBUG_WORKLOAD_OVERRIDES[name]
        dc = (row.get("dtype_cases") or [{}])[0]
        call = instantiate(plan, row, dc)
        return dict(
            row_index=None,
            label=row["label"],
            dtype_case=dc,
            call=call,
            row=row,
            row_override=row,
            bytes=tensor_bytes(call),
        )
    candidates = []
    for row_index, row in enumerate(entry["workloads"]):
        for dc in (row.get("dtype_cases") or [{}]):
            try:
                call = instantiate(plan, row, dc)
                nbytes = tensor_bytes(call)
                if nbytes <= max_bytes:
                    candidates.append((nbytes, _dtype_rank(dc), row_index, row["label"], dc, call, row))
            except Exception:
                continue
    if not candidates:
        # Fall back to smallest even if > max_bytes.
        for row_index, row in enumerate(entry["workloads"]):
            for dc in (row.get("dtype_cases") or [{}]):
                try:
                    call = instantiate(plan, row, dc)
                    nbytes = tensor_bytes(call)
                    candidates.append((nbytes, _dtype_rank(dc), row_index, row["label"], dc, call, row))
                except Exception:
                    continue
    if not candidates:
        raise ValueError(f"No instantiable workload for {name}")
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    nbytes, _, row_index, label, dc, call, row = candidates[0]
    return dict(row_index=row_index, label=label, dtype_case=dc, call=call, row=row, bytes=nbytes)


def _gen_workload_values(name, call, device):
    from contextlib import ExitStack
    from unittest.mock import patch
    import torch
    from benchmarks._cases import entry as benchmark_entry
    from workloads.calls import call_workload

    factory = benchmark_entry(name)
    workload = call_workload(name)(call)
    with ExitStack() as stack:
        if device == "cpu":
            orig_dev = torch.device
            stack.enter_context(patch.object(torch, "device", lambda *a, **k: orig_dev("cpu") if a == ("cuda",) else orig_dev(*a, **k)))
        values = factory.inputs(workload) if factory.inputs is not None else workload.gen_inputs()
    return workload, values


def prepare_case_fixture(root, work_dir, name, entry, selection, seed, inventory_list):
    import torch
    from manifest_workloads import align_inputs, constructor_tensors
    from serialization import encode

    call = selection["call"]
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True

    try:
        workload, values = _gen_workload_values(name, call, "cuda")
        tensors = align_inputs(call, values)
        tensors.update(constructor_tensors(call, workload))
    except Exception:
        tensors = call.materialize("cpu")

    work_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {n: None if t is None else t.detach().cpu().contiguous() for n, t in tensors.items()},
        work_dir / "inputs.pt",
    )
    write_json(work_dir / "inventory.json", inventory_list)
    spec = {
        "op": name,
        "workload": selection["label"],
        "dtype_case": selection["dtype_case"],
        "row_index": selection["row_index"],
        "seed": seed,
        "tileops": str(root),
        "entry": entry,
        "row": selection["row"],
        "row_override": selection.get("row_override"),
    }
    write_json(work_dir / "case.json", encode(spec))
    return spec


def plan_monitor_from_discovery(root, execution, strategy="anchored", family=None, op_name=None):
    """Build a schema 3 monitor.json + optional input-bit-match reference spec from discovery."""
    from tilelang_debugger.source_analysis.auto_plan import plan_from_discovery
    return plan_from_discovery(root, execution, strategy=strategy, family=family, op_name=op_name)


def write_auto_reference(ref_path, ref_binding):
    code = (
        "def reference(inputs, points):\n"
        f"    target_pid = {ref_binding['point_id']!r}\n"
        f"    inp = inputs[{ref_binding['input_index']}]\n"
        f"    rank = {ref_binding['rank']}\n"
        f"    dtype = {ref_binding['dtype']!r}\n"
        "    elem = inp[(0,) * rank].item() if rank else inp.item()\n"
        "    if dtype == 'bool':\n"
        "        val = bool(elem)\n"
        "    elif dtype.startswith(('int', 'uint')):\n"
        "        val = int(elem)\n"
        "    else:\n"
        "        val = float(elem)\n"
        "    pts = {}\n"
        "    for p in points:\n"
        "        if p['id'] == target_pid:\n"
        "            pts[p['id']] = dict(\n"
        "                schema=3, key='execution', dtype=dtype, atol=0, rtol=0,\n"
        "                samples=[dict(thread=0, visit=0, coordinates=[], ordinals=[], index=0, value=val)],\n"
        "            )\n"
        "    args_after = [dict(tensor=t, atol=0.0, rtol=0.0) if hasattr(t, 'shape') else t for t in inputs]\n"
        "    return dict(points=pts, arguments_after=args_after, outputs=[])\n"
    )
    ref_path.write_text(code, encoding="utf-8")


def run_single_op(root, output, name, entry, adts, inventory_list, *,
                  seed, timeout, html, backend, repo_info, strategy="anchored"):
    op_dir = output / name
    work_dir = op_dir / "_work"
    debug_dir = op_dir / "debug"
    log_dir = output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    started = time.monotonic()

    if op_dir.exists():
        shutil.rmtree(op_dir)
    op_dir.mkdir(parents=True)

    family = entry.get("family", "unknown")
    env = dict(os.environ, TILELANG_DISABLE_CACHE="1", PYTHONHASHSEED="0")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(root / "src"), str(root), env.get("PYTHONPATH", "")])

    meta = {
        "op": name,
        "family": family,
        "status": "failed",
        "phase": "prepare",
        "verdict": None,
        "detected_bugs": [],
        "outputs_bitwise_equal": None,
        "elapsed_s": 0.0,
        "error": None,
        "artifacts": {"log": log_path.relative_to(output).as_posix()},
    }
    validation = {"passed": False, "tile_reference": {}, "output_reference": {"passed": None}, "detected_bugs": []}

    try:
        selection = select_smallest_workload(name, entry, adts)
        meta["workload"] = selection["label"]
        meta["dtype_case"] = selection["dtype_case"]
        prepare_case_fixture(root, work_dir, name, entry, selection, seed, inventory_list)

        # Phase 1: Discovery
        meta["phase"] = "discover"
        disc_cmd = [sys.executable, str(HERE / "tileops_metax_driver.py"), "--case", str(work_dir / "case.json"), "--discover"]
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"=== DISCOVER: {' '.join(disc_cmd)} ===\n")
            disc = subprocess.run(disc_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
        if disc.returncode != 0:
            raise RuntimeError(f"discovery exited {disc.returncode}")
        execution = read_json(work_dir / "discovery" / "execution.json")
        disc_ref = read_json(work_dir / "discovery" / "reference.json")
        validation["output_reference"] = {"passed": disc_ref.get("passed"), "status": disc_ref.get("status")}

        # Phase 2: Auto-plan schema 3 monitor
        meta["phase"] = "plan"
        source_path, monitor_cfg, ref_binding, plan_meta = plan_monitor_from_discovery(
            root, execution, strategy=strategy, family=family, op_name=name
        )
        meta["plan"] = plan_meta
        monitor_path = work_dir / "monitor.json"
        write_json(monitor_path, monitor_cfg)

        # Phase 3: Run one-stop tilelang-debugger debug
        meta["phase"] = "debug"
        debug_cmd = [
            sys.executable, "-m", "tilelang_debugger", "debug",
            str(HERE / "tileops_metax_driver.py"),
            "--source", str(source_path),
            "--monitor", str(monitor_path),
            "--output", str(debug_dir),
            "--backend", backend,
            "--timeout", str(timeout),
            "--html" if html else "--no-html",
            "--", "--case", str(work_dir / "case.json"),
        ]
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== DEBUG: {' '.join(debug_cmd)} ===\n")
            proc = subprocess.run(debug_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout * 3 + 60, check=False)

        diag_path = debug_dir / "diagnosis.json"
        run_path = debug_dir / "capture" / "run.json"
        report_json_path = debug_dir / "report.json"
        md_path = debug_dir / "bug-report.md"
        html_path = debug_dir / "report" / "report.html"

        if not diag_path.is_file():
            raise RuntimeError(f"debug exited {proc.returncode} without diagnosis.json")

        diagnosis = read_json(diag_path)
        run_meta = read_json(run_path) if run_path.is_file() else {}
        report_model = read_json(report_json_path) if report_json_path.is_file() else {}

        # Optional: attach bit-exact intermediate point reference analysis if single-launch & no extra outputs mismatch.
        tile_ref = {}
        for p in report_model.get("points") or []:
            s = p.get("summary") or {}
            tile_ref[p["id"]] = {
                "samples": s.get("samples", 0),
                "finite": s.get("finite", 0),
                "nan": s.get("nan", 0),
                "posinf": s.get("posinf", 0),
                "neginf": s.get("neginf", 0),
                "max_abs_error": s.get("max_abs_error"),
            }

        detected = diagnosis.get("detected_bugs") or []
        verdict = diagnosis.get("verdict")
        # Move key user-facing artifacts to top of op_dir to avoid duplicate files under debug/.
        shutil.move(str(md_path), str(op_dir / "bug-report.md"))
        shutil.move(str(diag_path), str(op_dir / "diagnosis.json"))
        if html and html_path.is_file():
            if report_json_path.is_file() and (debug_dir / "report" / "report.json").is_file():
                report_json_path.unlink()
            meta["artifacts"]["report_html"] = html_path.relative_to(output).as_posix()
        meta["artifacts"]["bug_report_md"] = (op_dir / "bug-report.md").relative_to(output).as_posix()
        meta["artifacts"]["validation_json"] = (op_dir / "validation.json").relative_to(output).as_posix()
        meta["artifacts"]["diagnosis_json"] = (op_dir / "diagnosis.json").relative_to(output).as_posix()

        validation = {
            "passed": verdict == "passed",
            "tile_reference": tile_ref,
            "output_reference": {"passed": run_meta.get("numerical_status") == "passed", "status": disc_ref.get("status")},
            "detected_bugs": detected,
        }
        meta.update(
            status="passed" if verdict == "passed" else verdict or "failed",
            phase="done",
            verdict=verdict,
            detected_bugs=detected,
            outputs_bitwise_equal=run_meta.get("outputs_bitwise_equal"),
            source=source_path.relative_to(root).as_posix(),
        )
    except subprocess.TimeoutExpired:
        meta["status"] = "timeout"
        meta["error"] = f"timeout after {timeout}s in phase {meta['phase']}"
        validation["error"] = meta["error"]
    except Exception as exc:
        meta["status"] = f"{meta['phase']}_failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        validation["error"] = meta["error"]
    finally:
        meta["elapsed_s"] = round(time.monotonic() - started, 2)
        inputs_pt = work_dir / "inputs.pt"
        if inputs_pt.is_file():
            inputs_pt.unlink()
        for bin_root in (debug_dir / "capture", debug_dir / "report" / "evidence" / "capture"):
            if bin_root.is_dir():
                for bin_path in bin_root.rglob("*.bin"):
                    try:
                        bin_path.unlink()
                    except OSError:
                        pass
        write_json(op_dir / "validation.json", validation)
        write_json(op_dir / "meta.json", meta)
    return validation, meta


def render_summary_md(backend, repo_info, rows):
    total = len(rows)
    passed = sum(1 for r in rows if r["status"] == "passed")
    bug_failed = sum(1 for r in rows if r["verdict"] == "failed")
    incomplete = sum(1 for r in rows if r["verdict"] == "incomplete")
    infra_err = total - passed - bug_failed - incomplete

    repo_str = f"{repo_info['name']}@{repo_info['commit']} ({repo_info['branch']})" if repo_info else "TileOPs-Metax"
    lines = [
        "# C500 TileOPs-Metax 206 算子自动插桩与调试总汇总",
        "",
        f"- **版本**：TileLang-MetaX 0.1.15 / {repo_str}（适配沐曦 C500 算子库）",
        f"- **后端**：`{backend}`（`schema: 3` 通用自动源码插桩，无手写探针）",
        f"- **总进度**：已测 **{total}** 个算子 — 通过 **{passed}** · 检出异常 **{bug_failed}** · 不完整 **{incomplete}** · 执行/编译失败 **{infra_err}**",
        "",
        "## 按算子家族统计",
        "",
        "| 家族 | 已测 | 通过 | 检出异常 | 其他失败/不完整 |",
        "|---|---:|---:|---:|---:|",
    ]
    by_fam = {}
    for r in rows:
        f = r.get("family", "unknown")
        by_fam.setdefault(f, [0, 0, 0, 0])
        by_fam[f][0] += 1
        if r["status"] == "passed":
            by_fam[f][1] += 1
        elif r["verdict"] == "failed":
            by_fam[f][2] += 1
        else:
            by_fam[f][3] += 1
    for fam, (t, p, b, o) in sorted(by_fam.items()):
        lines.append(f"| `{fam}` | {t} | {p} | {b} | {o} |")

    lines.extend([
        "",
        "## 逐算子明细",
        "",
        "| 算子 | 家族 | 状态 | 逐位一致 | 检出的 Bug | 耗时(s) | 产物 / 错误 |",
        "|---|---|---|---|---|---:|---|",
    ])
    for r in rows:
        bugs = r.get("detected_bugs") or []
        bugs_str = "、".join(f"`{b['id']}` {b['name']}" for b in bugs) if bugs else "无"
        bw = "一致" if r.get("outputs_bitwise_equal") is True else "不一致" if r.get("outputs_bitwise_equal") is False else "—"
        art = r.get("artifacts") or {}
        links = []
        for key, label in (("validation_json", "validation.json"), ("bug_report_md", "bug-report.md"), ("report_html", "report.html"), ("log", "log")):
            if art.get(key):
                links.append(f"[{label}]({quote(art[key], safe='/')})")
        tail = " · ".join(links)
        if r.get("error"):
            err_short = str(r["error"]).replace("\n", " ").replace("|", "\\|")[:100]
            tail = f"{tail}（{err_short}）" if tail else err_short
        lines.append(
            f"| `{r['op']}` | `{r.get('family', 'unknown')}` | `{r['status']}` | {bw} | {bugs_str} | {r.get('elapsed_s', 0)} | {tail} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tileops", type=Path, default=Path("/debugger_yuan/TileOPs-Metax"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "maca"), default="maca")
    parser.add_argument("--strategy", choices=("anchored", "minimal"), default="anchored")
    parser.add_argument("--html", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ops", help="Comma-separated op names to run")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="0 means all remaining ops")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume", action="store_true", help="Skip operators that already have validation.json and meta.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = attach_tileops(args.tileops)
    from tilelang_debugger.debug_pipeline import operator_repo_info
    from tileops.manifest import load_adts, load_manifest

    repo_info = operator_repo_info(operator_repo=root)
    manifest = load_manifest()
    adts = load_adts()
    all_names = sorted(manifest.keys())

    if args.ops:
        wanted = [s.strip() for s in args.ops.split(",") if s.strip()]
        unknown = [n for n in wanted if n not in manifest]
        if unknown:
            parser.error(f"unknown ops: {unknown}")
        selected = wanted
    else:
        selected = all_names[args.offset: args.offset + args.limit] if args.limit > 0 else all_names[args.offset:]

    output = args.output.resolve()
    if output.exists() and not args.resume:
        if args.overwrite:
            shutil.rmtree(output)
        else:
            raise FileExistsError(f"output already exists: {output} (use --resume or --overwrite)")
    output.mkdir(parents=True, exist_ok=True)
    inv = kernel_inventory(root)

    cases = {}
    rows = []
    # Load already-completed ops when resuming.
    if args.resume:
        for name in all_names:
            vp = output / name / "validation.json"
            mp = output / name / "meta.json"
            if vp.is_file() and mp.is_file():
                cases[name] = read_json(vp)
                rows.append(read_json(mp))

    completed_set = set(cases.keys())
    force_ops = set(selected) if args.ops else set()
    for idx, name in enumerate(selected, 1):
        if args.resume and name in completed_set and name not in force_ops:
            continue
        print(f"[{idx}/{len(selected)}] Running {name} ({manifest[name].get('family')}) ...", flush=True)
        validation, meta = run_single_op(
            root, output, name, manifest[name], adts, inv,
            seed=args.seed, timeout=args.timeout, html=args.html,
            backend=args.backend, repo_info=repo_info, strategy=args.strategy,
        )
        cases[name] = validation
        rows = [r for r in rows if r["op"] != name]
        rows.append(meta)
        rows.sort(key=lambda r: r["op"])
        summary = {
            "status": "passed" if all(v.get("passed") for v in cases.values()) else "partial",
            "sanitizer": None,
            "backend": args.backend,
            "operator_repo": repo_info,
            "total_manifest_ops": len(all_names),
            "completed_ops": len(cases),
            "passed_ops": sum(1 for v in cases.values() if v.get("passed")),
            "cases": cases,
        }
        write_json(output / "summary.json", summary)
        (output / "summary.md").write_text(render_summary_md(args.backend, repo_info, rows), encoding="utf-8")
        print(f"  -> {name}: status={meta['status']} verdict={meta['verdict']} elapsed={meta['elapsed_s']}s", flush=True)

    print(json.dumps({
        "status": "completed",
        "completed_ops": len(cases),
        "passed_ops": sum(1 for v in cases.values() if v.get("passed")),
        "summary_json": str(output / "summary.json"),
        "summary_md": str(output / "summary.md"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
