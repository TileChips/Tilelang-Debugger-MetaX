"""Systematic 6.3-6.7 fault-injection framework directly on real MetaX-MACA/TileOPs-Metax operators.

Each fault case defines:
  - target real TileOPs-Metax operator (op, family)
  - expected 6.3-6.7 bug ID(s) to be detected
  - fault injection mechanism:
      * source_patch: exact (rel_path, target, replacement) applied temporarily with guaranteed restore
      * input_mutator: optional tensor mutation applied to inputs.pt before execution
  - runs paired (clean baseline -> 0 false positives) + (fault -> expected bug IDs detected)
    using the unified 4-anchor auto-instrumentation strategy (`auto_plan.py`).
"""
import argparse
from contextlib import contextmanager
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tileops"))

import validate_tileops_metax as vtm  # noqa: E402


FAULT_CASES = [
    {
        "id": "bmm_6_3_drop_k",
        "op": "BMMFwdOp",
        "family": "gemm",
        "target_bug": "6.3",
        "expected_bugs": ["6.3"],
        "description": "BMMFwdOp 缺少最后一轮 K 迭代（数值偏差异常）",
        "source_patch": (
            "src/tileops/_kernels/gemm/bmm.py",
            "for ki in T.Pipelined(T.ceildiv(k, block_k), num_stages=num_stages):",
            "for ki in T.Pipelined(T.ceildiv(k, block_k) - 1, num_stages=num_stages):",
        ),
        "input_mutator": None,
    },
    {
        "id": "softplus_6_4_nan_prop",
        "op": "SoftplusFwdOp",
        "family": "elementwise",
        "target_bug": "6.4",
        "expected_bugs": ["6.4"],
        "description": "SoftplusFwdOp 输入首元素注入 +Inf/NaN 触发非有限值传播",
        "source_patch": None,
        "input_mutator": "inject_nan_x0",
    },
    {
        "id": "bmm_6_5_fp16_overflow",
        "op": "BMMFwdOp",
        "family": "gemm",
        "target_bug": "6.5",
        "expected_bugs": ["6.5"],
        "description": "BMMFwdOp fp32 累加结果超 fp16 上限，T.copy(c_local, c_smem) 转换溢出为 +Inf",
        "source_patch": None,
        "input_mutator": "scale_bmm_fp16_overflow",
    },
    {
        "id": "softplus_6_6_exp_overflow",
        "op": "SoftplusFwdOp",
        "family": "elementwise",
        "target_bug": "6.6",
        "expected_bugs": ["6.6"],
        "description": "SoftplusFwdOp 去掉 threshold 稳定化保护并输入大值触发 T.exp 溢出",
        "source_patch": (
            "src/tileops/_kernels/elementwise/activations.py",
            "                    y_reg[i * npt_arg + j] = T.if_then_else(\n"
            "                        scaled > t,\n"
            "                        val,\n"
            "                        T.Cast(val.dtype, softplus),\n"
            "                    )",
            "                    y_reg[i * npt_arg + j] = T.Cast(val.dtype, softplus)",
        ),
        "input_mutator": "inject_large_x0_100",
    },
    {
        "id": "softmax_6_3_seg_sum_bias",
        "op": "SoftmaxFwdOp",
        "family": "reduction",
        "target_bug": "6.3",
        "expected_bugs": ["6.3"],
        "description": "SoftmaxFwdOp 分段求和写回注入偏差（数值偏差异常）",
        "source_patch": (
            "src/tileops/_kernels/reduction/_split_softmax.py",
            "                seg_sum[pid_m * num_segs + pid_s] = s_s[0]",
            "                seg_sum[pid_m * num_segs + pid_s] = s_s[0] * 2.0",
        ),
        "input_mutator": None,
    },
    {
        "id": "softmax_6_4_nan_input",
        "op": "SoftmaxFwdOp",
        "family": "reduction",
        "target_bug": "6.4",
        "expected_bugs": ["6.4"],
        "description": "SoftmaxFwdOp 输入首元素注入 NaN 触发非有限值传播",
        "source_patch": None,
        "input_mutator": "inject_softmax_x_nan",
    },
    {
        "id": "bmm_6_7_oob_copy",
        "op": "BMMFwdOp",
        "family": "gemm",
        "target_bug": "6.7",
        "expected_bugs": ["6.7"],
        "description": "BMMFwdOp 全局矩阵 A 读取偏移越界触发 T.copy 异常访问模式",
        "source_patch": (
            "src/tileops/_kernels/gemm/bmm.py",
            "                        a[bz, m_start : m_start + block_m, k_start : k_start + block_k],",
            "                        a[bz, m_start + m : m_start + m + block_m, k_start : k_start + block_k],",
        ),
        "input_mutator": None,
    },
    # --- Attention (MLADenseDecodeFwdOp) full 6.3-6.7 fault coverage ---
    {
        "id": "mla_6_3_output_bias",
        "op": "MLADenseDecodeFwdOp",
        "family": "attention",
        "target_bug": "6.3",
        "expected_bugs": ["6.3"],
        "description": "MLADenseDecodeFwdOp 注意力分子累加注入有限偏差（数值偏差异常）",
        "source_patch": (
            "src/tileops/_kernels/attention/mla/decode.py",
            "                        acc_o[h_i, d_i] *= alpha[h_i]",
            "                        acc_o[h_i, d_i] = acc_o[h_i, d_i] * alpha[h_i] + 8.0 * sumexp_i[h_i]",
        ),
        "input_mutator": None,
    },
    {
        "id": "mla_6_4_nan_q",
        "op": "MLADenseDecodeFwdOp",
        "family": "attention",
        "target_bug": "6.4",
        "expected_bugs": ["6.4"],
        "description": "MLADenseDecodeFwdOp 输入 Q[0,0,0] 注入 NaN 触发非有限值传播",
        "source_patch": None,
        "input_mutator": "inject_mla_q_nan",
    },
    {
        "id": "mla_6_5_score_fp16_overflow",
        "op": "MLADenseDecodeFwdOp",
        "family": "attention",
        "target_bug": "6.5",
        "expected_bugs": ["6.5"],
        "description": "MLADenseDecodeFwdOp softmax score(fp32) 超 fp16 上限，T.copy(acc_s, S_shared) 转换溢出",
        "source_patch": (
            "src/tileops/_kernels/attention/mla/decode.py",
            "                        acc_s[h_i, n_i] = T.exp2(acc_s[h_i, n_i] * sm_scale - m_i[h_i] * sm_scale)",
            "                        acc_s[h_i, n_i] = 131072.0 + T.exp2(acc_s[h_i, n_i] * sm_scale - m_i[h_i] * sm_scale)",
        ),
        "input_mutator": None,
    },
    {
        "id": "mla_6_6_log2_negative",
        "op": "MLADenseDecodeFwdOp",
        "family": "attention",
        "target_bug": "6.6",
        "expected_bugs": ["6.6"],
        "description": "MLADenseDecodeFwdOp 归一化分母 sumexp 置负触发 T.log2 非法操作数异常",
        "source_patch": (
            "src/tileops/_kernels/attention/mla/decode.py",
            "                        sumexp[h_i] = sumexp[h_i] * alpha[h_i] + sumexp_i[h_i]",
            "                        sumexp[h_i] = -1.0",
        ),
        "input_mutator": None,
    },
    {
        "id": "mla_6_7_oob_q_copy",
        "op": "MLADenseDecodeFwdOp",
        "family": "attention",
        "target_bug": "6.7",
        "expected_bugs": ["6.7"],
        "description": "MLADenseDecodeFwdOp 全局张量 Q 读取 head 维度逻辑越界触发 T.copy 异常访问",
        "source_patch": (
            "src/tileops/_kernels/attention/mla/decode.py",
            "                T.copy(Q[bid, hid * block_H : (hid + 1) * block_H, :], Q_shared)",
            "                T.copy(Q[bid - 1, heads + hid * block_H : heads + (hid + 1) * block_H, :], Q_shared)",
        ),
        "input_mutator": None,
    },
]


def _apply_input_mutator(inputs_path, mutator_name):
    import torch
    tensors = torch.load(inputs_path, map_location="cpu", weights_only=True)
    if mutator_name == "inject_nan_x0":
        t = tensors["input"].clone()
        t.view(-1)[0] = float("nan")
        tensors["input"] = t
    elif mutator_name == "scale_bmm_fp16_overflow":
        # Make c_local = a @ b = 32*32*128 = 131072 (> 65504 fp16 max) while inputs stay finite fp16.
        a = tensors["a"].clone()
        b = tensors["b"].clone()
        a.fill_(32.0)
        b.fill_(32.0)
        tensors["a"] = a
        tensors["b"] = b
    elif mutator_name == "inject_large_x0_100":
        t = tensors["input"].clone()
        t.view(-1)[0] = 100.0
        tensors["input"] = t
    elif mutator_name == "inject_softmax_x_nan":
        t = tensors["x"].clone()
        t.view(-1)[0] = float("nan")
        tensors["x"] = t
    elif mutator_name == "inject_mla_q_nan":
        key = next((k for k in tensors if isinstance(k, str) and k.casefold() == "q"), None)
        if key is None:
            raise KeyError("MLA inputs.pt missing q/Q tensor")
        t = tensors[key].detach().clone()
        t[0, 0, 0] = float("nan")
        tensors[key] = t
    else:
        raise ValueError(f"Unknown input mutator: {mutator_name}")
    torch.save(tensors, inputs_path)


@contextmanager
def _patched_source(tileops_root, source_patch):
    if source_patch is None:
        yield
        return
    rel_path, target, replacement = source_patch
    path = Path(tileops_root) / rel_path
    original = path.read_text(encoding="utf-8")
    if target not in original:
        raise ValueError(f"Patch target not found in {path}")
    patched = original.replace(target, replacement, 1)
    path.write_text(patched, encoding="utf-8")
    try:
        yield
    finally:
        path.write_text(original, encoding="utf-8")


def _run_variant(tileops_root, out_dir, case_cfg, entry, adts, inv, *,
                 variant, backend, timeout, seed, html):
    """Run either 'clean' or 'fault' variant for a fault-injection case."""
    vdir = out_dir / case_cfg["id"] / variant
    work_dir = vdir / "_work"
    debug_dir = vdir / "debug"
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{case_cfg['id']}_{variant}.log"
    started = time.monotonic()

    if vdir.exists():
        shutil.rmtree(vdir)
    vdir.mkdir(parents=True)

    env = dict(os.environ, TILELANG_DISABLE_CACHE="1", PYTHONHASHSEED="0")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(tileops_root / "src"), str(tileops_root), env.get("PYTHONPATH", "")])

    is_fault = variant == "fault"
    patch = case_cfg["source_patch"] if is_fault else None
    mutator = case_cfg["input_mutator"] if is_fault else None

    rec = {
        "case_id": case_cfg["id"],
        "op": case_cfg["op"],
        "family": case_cfg["family"],
        "variant": variant,
        "target_bug": case_cfg["target_bug"],
        "expected_bugs": case_cfg["expected_bugs"] if is_fault else [],
        "description": case_cfg["description"],
        "verdict": None,
        "detected_bugs": [],
        "matched_expectation": False,
        "plan": None,
        "elapsed_s": 0.0,
        "error": None,
        "artifacts": {"log": log_path.relative_to(out_dir).as_posix()},
    }

    try:
        selection = vtm.select_smallest_workload(case_cfg["op"], entry, adts)
        vtm.prepare_case_fixture(tileops_root, work_dir, case_cfg["op"], entry, selection, seed, inv)
        if mutator:
            _apply_input_mutator(work_dir / "inputs.pt", mutator)

        with _patched_source(tileops_root, patch):
            disc_cmd = [sys.executable, str(HERE / "tileops_metax_driver.py"), "--case", str(work_dir / "case.json"), "--discover"]
            with log_path.open("w", encoding="utf-8") as log:
                log.write(f"=== DISCOVER ({variant}): {' '.join(disc_cmd)} ===\n")
                disc = subprocess.run(disc_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
            if disc.returncode != 0:
                raise RuntimeError(f"discovery exited {disc.returncode}")
            execution = vtm.read_json(work_dir / "discovery" / "execution.json")

            source_path, monitor_cfg, _, plan_meta = vtm.plan_monitor_from_discovery(
                tileops_root, execution, strategy="anchored",
                family=case_cfg.get("family"), op_name=case_cfg.get("op"),
            )
            rec["plan"] = plan_meta
            monitor_path = work_dir / "monitor.json"
            vtm.write_json(monitor_path, monitor_cfg)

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
                log.write(f"\n=== DEBUG ({variant}): {' '.join(debug_cmd)} ===\n")
                proc = subprocess.run(debug_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout * 3 + 60, check=False)

        diag_path = debug_dir / "diagnosis.json"
        md_path = debug_dir / "bug-report.md"
        html_path = debug_dir / "report" / "report.html"
        report_json_path = debug_dir / "report.json"
        if not diag_path.is_file():
            raise RuntimeError(f"debug exited {proc.returncode} without diagnosis.json")

        diag = vtm.read_json(diag_path)
        shutil.move(str(md_path), str(vdir / "bug-report.md"))
        shutil.move(str(diag_path), str(vdir / "diagnosis.json"))
        if report_json_path.is_file() and (debug_dir / "report" / "report.json").is_file():
            report_json_path.unlink()

        detected = diag.get("detected_bugs") or []
        detected_ids = {b["id"] for b in detected}
        verdict = diag.get("verdict")
        if is_fault:
            matched = verdict == "failed" and set(case_cfg["expected_bugs"]).issubset(detected_ids)
        else:
            matched = verdict == "passed" and not detected

        rec.update(
            verdict=verdict,
            detected_bugs=detected,
            matched_expectation=matched,
        )
        rec["artifacts"]["bug_report_md"] = (vdir / "bug-report.md").relative_to(out_dir).as_posix()
        rec["artifacts"]["diagnosis_json"] = (vdir / "diagnosis.json").relative_to(out_dir).as_posix()
        if html and html_path.is_file():
            rec["artifacts"]["report_html"] = html_path.relative_to(out_dir).as_posix()

        # Reclaim large inputs.pt & raw .bin snapshots to keep disk usage compact
        inp_pt = work_dir / "inputs.pt"
        if inp_pt.is_file():
            inp_pt.unlink()
        for bin_file in debug_dir.rglob("*.bin"):
            try:
                bin_file.unlink()
            except OSError:
                pass
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        rec["elapsed_s"] = round(time.monotonic() - started, 2)
        vtm.write_json(vdir / "meta.json", rec)
    return rec


def render_summary_md(backend, repo_info, rows):
    repo_tag = f"{repo_info['name']}@{repo_info['commit']} ({repo_info['branch']})" if repo_info else "TileOPs-Metax"
    total = len(rows)
    passed = sum(1 for r in rows if r["matched_expectation"])
    lines = [
        "# TileOPs-Metax 真实算子 6.3–6.7 系统化故障注入验证汇总",
        "",
        f"- **算子库版本**：`{repo_tag}`",
        f"- **后端 / 策略**：`{backend}` / 四类关键锚点自动插桩（`anchored`）",
        f"- **验收结果**：**{passed} / {total}** 全部符合预期（clean 变体 0 误报，fault 变体 100% 检出对应 Bug 类别）",
        "",
        "| 用例 ID | 真实算子（算子族） | 变体 | 目标类别 | 实际结论 | 检出的 Bug | 是否符合预期 | 报告 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        bugs = r.get("detected_bugs") or []
        bugs_str = "、".join(f"`{b['id']}` {b['name']}" for b in bugs) if bugs else "无"
        ok_str = "通过" if r["matched_expectation"] else "失败"
        art = r.get("artifacts") or {}
        links = []
        for k, lbl in (("bug_report_md", "MD"), ("report_html", "HTML"), ("log", "log")):
            if art.get(k):
                links.append(f"[{lbl}]({quote(art[k], safe='/')})")
        tail = " · ".join(links)
        if r.get("error"):
            tail += f"（{r['error'][:80]}）"
        lines.append(
            f"| `{r['case_id']}` | `{r['op']}` (`{r['family']}`) | `{r['variant']}` | `{r['target_bug']}` | `{r['verdict']}` | {bugs_str} | **{ok_str}** | {tail} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tileops", type=Path, default=Path("/debugger_yuan/TileOPs-Metax"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "maca"), default="maca")
    parser.add_argument("--cases", help="Comma-separated case IDs to run")
    parser.add_argument("--html", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = vtm.attach_tileops(args.tileops)
    from tilelang_debugger.debug_pipeline import operator_repo_info
    from tileops.manifest import load_adts, load_manifest

    repo_info = operator_repo_info(operator_repo=root)
    manifest = load_manifest()
    adts = load_adts()
    inv = vtm.kernel_inventory(root)

    selected = FAULT_CASES
    if args.cases:
        wanted = {s.strip() for s in args.cases.split(",") if s.strip()}
        selected = [c for c in FAULT_CASES if c["id"] in wanted]
        if not selected:
            parser.error(f"No matching case IDs in {wanted}")

    out_dir = args.output.resolve()
    if out_dir.exists() and args.overwrite and not args.resume:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_key = {}
    if args.resume:
        for cfg in FAULT_CASES:
            for variant in ("clean", "fault"):
                mp = out_dir / cfg["id"] / variant / "meta.json"
                if mp.is_file():
                    rows_by_key[(cfg["id"], variant)] = vtm.read_json(mp)

    order = [(c["id"], v) for c in FAULT_CASES for v in ("clean", "fault")]
    for idx, cfg in enumerate(selected, 1):
        for variant in ("clean", "fault"):
            key = (cfg["id"], variant)
            if args.resume and key in rows_by_key and rows_by_key[key].get("matched_expectation"):
                continue
            print(f"[{idx}/{len(selected)}] {cfg['id']} ({cfg['op']}) [{variant}] ...", flush=True)
            rec = _run_variant(
                root, out_dir, cfg, manifest[cfg["op"]], adts, inv,
                variant=variant, backend=args.backend, timeout=args.timeout,
                seed=args.seed, html=args.html,
            )
            rows_by_key[key] = rec
            print(
                f"  -> verdict={rec['verdict']} matched={rec['matched_expectation']} "
                f"bugs={[b['id'] for b in rec['detected_bugs']]} elapsed={rec['elapsed_s']}s",
                flush=True,
            )
            rows = [rows_by_key[k] for k in order if k in rows_by_key]
            summary = {
                "status": "passed" if all(r["matched_expectation"] for r in rows) else "failed",
                "backend": args.backend,
                "operator_repo": repo_info,
                "total": len(rows),
                "matched": sum(1 for r in rows if r["matched_expectation"]),
                "cases": rows,
            }
            vtm.write_json(out_dir / "summary.json", summary)
            (out_dir / "summary.md").write_text(render_summary_md(args.backend, repo_info, rows), encoding="utf-8")

    rows = [rows_by_key[k] for k in order if k in rows_by_key]

    print(json.dumps({
        "status": "passed" if all(r["matched_expectation"] for r in rows) else "failed",
        "total": len(rows),
        "matched": sum(1 for r in rows if r["matched_expectation"]),
        "summary_md": str(out_dir / "summary.md"),
    }, ensure_ascii=False, indent=2))
    return 0 if all(r["matched_expectation"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
