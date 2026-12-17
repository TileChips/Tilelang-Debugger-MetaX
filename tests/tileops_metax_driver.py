"""Isolated single-operator driver for MetaX-MACA/TileOPs-Metax discovery and capture."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tileops"))

from discovery import launches
from inventory import save
from serialization import decode


def _attach_tileops(root):
    root = Path(root).resolve()
    for p in (str(root / "src"), str(root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root


def _resolve_call(name, label, dtype_case, row_index=None, row_override=None):
    from tileops.manifest import load_adts, load_manifest
    from tileops.manifest._plan import entry_plan
    from tileops.manifest._workload import instantiate

    entry = load_manifest()[name]
    if row_override is not None:
        return instantiate(entry_plan(name, entry, load_adts()), row_override, dtype_case), entry, row_override
    rows = [
        r for i, r in enumerate(entry["workloads"])
        if r["label"] == label
        and dtype_case in (r.get("dtype_cases") or [{}])
        and (row_index is None or i == row_index)
    ]
    if not rows:
        raise ValueError(f"Workload {label!r} / {dtype_case!r} not found for {name}")
    return instantiate(entry_plan(name, entry, load_adts()), rows[0], dtype_case), entry, rows[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--discover", action="store_true")
    args = parser.parse_args()

    case_path = Path(args.case).resolve()
    spec = decode(json.loads(case_path.read_text(encoding="utf-8")))
    root = _attach_tileops(spec["tileops"])

    import dataclasses
    from types import SimpleNamespace
    import tilelang
    import torch
    from benchmarks._cases import entry as benchmark_entry
    from tileops.backend import BUILTIN
    from tileops.manifest._registry import op_class
    from workloads.calls import call_workload
    from workloads.numerics import compare_outputs, describe

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True

    call, entry, _ = _resolve_call(
        spec["op"],
        spec["workload"],
        spec["dtype_case"],
        spec.get("row_index"),
        row_override=spec.get("row_override"),
    )
    cpu = torch.load(case_path.parent / "inputs.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(spec["seed"])
    torch.cuda.manual_seed_all(spec["seed"])
    def _move_tensor(t, to_cpu):
        if t is None:
            return None
        if to_cpu:
            return t.to("cpu")
        was_contig = t.is_contiguous()
        out = t.to("cuda", memory_format=torch.contiguous_format if was_contig else torch.preserve_format)
        if was_contig and not out.is_contiguous():
            out = out.contiguous()
        return out

    tensors = {
        n: None if t is None else _move_tensor(t, bool(call.specs[n] and call.specs[n].cpu))
        for n, t in cpu.items()
    }
    files = json.loads((case_path.parent / "inventory.json").read_text(encoding="utf-8"))

    factory = benchmark_entry(spec["op"])
    workload = call_workload(spec["op"])(call)
    constructor = {
        n: None if t is None else t.detach().clone()
        for n, t in tensors.items() if n not in call.signature.inputs
    }
    if constructor and isinstance(getattr(workload, "tensors", None), dict):
        workload.tensors.update(constructor)
    inputs_tuple = tuple(tensors[n] for n in call.signature.inputs)
    ref_inputs = tuple(None if x is None else x.detach().clone() for x in inputs_tuple)
    evidence = workload.verification(*ref_inputs)

    with launches(root, files) if args.discover else nullcontext() as discovery_evidence:
        op = op_class(spec["op"], entry)(**call.arguments(tensors), target=BUILTIN)
        case_obj = SimpleNamespace(_call=call, inputs=inputs_tuple)
        impl = factory.binder(op, case_obj)
        if impl.reset is not None:
            impl.reset()
        with torch.no_grad():
            output = impl.run(*(inputs_tuple if impl.args is None else impl.args))
        torch.cuda.synchronize()

    reference_fn = getattr(workload, "ref_program", None)
    result = dict(
        oracle="TileOPs-Metax workload",
        workload=type(workload).__name__,
        evidence_kind=evidence.kind,
        evidence_description=describe(evidence),
        device="cuda",
        passed=False,
    )
    if reference_fn is None or evidence.kind not in ("exact", "partial", "custom"):
        result["status"] = "reference_unavailable_or_partial"
        result["passed"] = None
    else:
        try:
            with torch.enable_grad():
                expected_inputs = tuple(None if x is None else x.detach().clone() for x in ref_inputs)
                expected = reference_fn(*expected_inputs)
                comparison = compare_outputs(output, expected, evidence)
            result["comparison"] = dataclasses.asdict(comparison)
            result["checked_outputs_passed"] = comparison.checked_outputs > 0
            result["passed"] = comparison.checked_outputs > 0 and comparison.unchecked_reason is None
            result["status"] = "passed" if result["passed"] else "reference_incomplete"
            if evidence.kind == "partial" and result["checked_outputs_passed"]:
                result["passed"] = True
        except Exception as exc:
            result["status"] = "failed"
            result["passed"] = False
            result["error"] = f"{type(exc).__name__}: {exc}"

    dest = case_path.parent / "discovery" if args.discover else Path(os.environ["TLDBG_OUTPUT"])
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "reference.json", result)
    if args.discover:
        save(dest / "execution.json", discovery_evidence)
        save(dest / "environment.json", dict(
            python=platform.python_version(),
            tilelang=getattr(tilelang, "__version__", "unknown"),
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(0),
            cuda=torch.version.cuda,
        ))


if __name__ == "__main__":
    main()
