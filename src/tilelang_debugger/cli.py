import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(description="TileLang source-selected capture and offline diagnostics")
    commands = parser.add_subparsers(dest="command", required=True,
                                    metavar="{run,analyze,locate,report,debug}")
    run = commands.add_parser("run", help="Capture source-selected runtime values and compiler evidence")
    run.add_argument("driver")
    run.add_argument("--backend", choices=("cuda", "maca"), default="cuda",
                     help="maca supports schema 3 source capture on C500 and pinned legacy example ports")
    run.add_argument("--engine", choices=("source", "reviewed"), default="source", help="source: Python source instrumentation; reviewed: legacy fixed contracts")
    run.add_argument("--source", help="Kernel source file (relative to cwd); defaults to config source relative to config directory")
    run.add_argument("--monitor", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--timeout", type=int, default=240)
    run.add_argument("--sanitizer", choices=("racecheck", "synccheck"))
    run.add_argument('--layout', action='store_true', help='Save inferred shared/fragment layouts and native plots (schema 3)')
    run.add_argument('--ir-provenance', action='store_true', help='Link source tile operations to three IR checkpoints (schema 3)')
    analyze = commands.add_parser("analyze", help="Compare saved capture with a CPU reference")
    analyze.add_argument("capture")
    analyze.add_argument("--reference", required=True)
    analyze.add_argument("--output", required=True)
    locate = commands.add_parser('locate', help='Locate anomalous elements in a saved global result tensor (schema 3)')
    locate.add_argument('capture')
    locate.add_argument('--launch', type=int, required=True)
    locate.add_argument('--target', help='output:N or parameter:N; indices are zero-based')
    locate.add_argument('--list-targets', action='store_true')
    locate.add_argument('--reference', help='Optional JSON tensor: shape, dtype, flat row-major values')
    locate.add_argument('--atol', type=float, default=0.0)
    locate.add_argument('--rtol', type=float, default=0.0)
    locate.add_argument('--output')
    report = commands.add_parser('report', help='Generate an offline HTML report from a schema 3 or MACA buffer capture')
    report.add_argument('capture')
    report.add_argument('--analysis', help='Optional saved reference analysis directory')
    report.add_argument('--location', action='append', default=[], help='Saved locate result directory; repeat for multiple matrices/launches')
    report.add_argument('--output', required=True)
    report.add_argument('--near-zero', type=float, default=1e-8, help='Sensitive-operation denominator threshold')
    debug = commands.add_parser('debug', help='Capture, diagnose (6.1-6.11), and generate JSON/MD/HTML reports in one step')
    debug.add_argument('driver')
    debug.add_argument('--backend', choices=('cuda', 'maca'), default='cuda')
    debug.add_argument('--engine', choices=('source', 'reviewed'), default='source')
    debug.add_argument('--source')
    debug.add_argument('--monitor', required=True)
    debug.add_argument('--output', required=True)
    debug.add_argument('--reference', help='Optional Python reference provider for offline analyze')
    debug.add_argument('--output-reference', help='Optional JSON tensor reference for locate')
    debug.add_argument('--locate-launch', type=int, default=0)
    debug.add_argument('--locate-target', help='Optional locate target, e.g. output:0')
    debug.add_argument('--locate-outputs', action='store_true', help='Locate all output:* targets on --locate-launch')
    debug.add_argument('--atol', type=float, default=0.0)
    debug.add_argument('--rtol', type=float, default=0.0)
    debug.add_argument('--layout', action=argparse.BooleanOptionalAction, default=True)
    debug.add_argument('--ir-provenance', action=argparse.BooleanOptionalAction, default=True)
    debug.add_argument('--html', action=argparse.BooleanOptionalAction, default=True)
    debug.add_argument('--near-zero', type=float, default=1e-8)
    debug.add_argument('--timeout', type=int, default=240)
    debug.add_argument('--sanitizer', choices=('racecheck', 'synccheck'))
    worker = commands.add_parser("_worker")
    worker.add_argument("folder")
    source_worker = commands.add_parser("_source_worker")
    source_worker.add_argument("folder")
    unified_worker = commands.add_parser('_unified_worker')
    unified_worker.add_argument('folder')
    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    driver_args = argv[separator + 1:]
    args = parser.parse_args(argv[:separator])
    if driver_args and not (args.command in ("run", "debug") and args.engine == "source"):
        parser.error("driver arguments after -- require run or debug with --engine source")
    if args.command == 'debug':
        from .debug_pipeline import run_debug
        try:
            summary = run_debug(
                args.driver, args.monitor, args.output,
                backend=args.backend, engine=args.engine, source_path=args.source,
                driver_args=driver_args, reference=args.reference,
                output_reference=args.output_reference, locate_launch=args.locate_launch,
                locate_target=args.locate_target, locate_all_outputs=args.locate_outputs,
                atol=args.atol, rtol=args.rtol, layout=args.layout,
                ir_provenance=args.ir_provenance, near_zero=args.near_zero,
                html=args.html, timeout=args.timeout, sanitizer=args.sanitizer,
            )
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary['verdict'] == 'failed':
            raise SystemExit(2)
        if summary['verdict'] == 'incomplete':
            raise SystemExit(3)
        return
    if args.command == 'run' and args.layout and args.engine != 'source':
        parser.error('--layout requires run --engine source')
    if args.command == 'run' and args.ir_provenance and args.engine != 'source':
        parser.error('--ir-provenance requires run --engine source')
    if args.command == "run" and args.backend == "maca":
        if args.sanitizer:
            parser.error("--sanitizer is not supported on MACA")
        from .source import load
        try:
            if args.engine == "reviewed" or load(args.monitor, args.source)[1].get("schema") != 3:
                if driver_args:
                    parser.error("MACA fixed fixtures do not accept extra driver arguments")
                from .runtime.maca_fixtures import run as maca_run
                result = maca_run(args.driver, args.monitor, args.source, args.output, args.timeout, args.engine)
                print(json.dumps(result, indent=2))
                if result["status"] != "passed":
                    raise SystemExit(2)
                return
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.command == "_source_worker":
        from .source_capture import worker as source_worker_run
        source_worker_run(args.folder)
        return
    if args.command == '_unified_worker':
        from .runtime.unified_capture import worker as unified_worker_run
        unified_worker_run(args.folder)
        return
    if args.command == "analyze":
        from .analysis import analyze as analyze_capture
        result = analyze_capture(args.capture, args.reference, args.output)
        print(json.dumps(dict(status=result["status"], matched=result["matched"], output=args.output)))
        if not result["matched"]:
            raise SystemExit(2)
        return
    if args.command == 'locate':
        from .output_analysis.run import locate as locate_output, list_targets
        if args.list_targets:
            if args.target or args.output or args.reference or args.atol or args.rtol:
                parser.error('--list-targets cannot be combined with diagnosis options')
            print(json.dumps(list_targets(args.capture, args.launch), ensure_ascii=False, indent=2))
            return
        if args.target is None or args.output is None:
            parser.error('locate requires --target and --output, or --list-targets')
        result = locate_output(args.capture, args.output, launch=args.launch, target=args.target,
                               reference=args.reference, atol=args.atol, rtol=args.rtol)
        print(json.dumps({k: result[k] for k in ('status', 'outcome', 'elements', 'anomalies')} | dict(output=args.output)))
        if result['anomalies']:
            raise SystemExit(2)
        return
    if args.command == 'report':
        from .reporting.render import generate
        result = generate(args.capture, args.output, args.analysis, args.near_zero, locations=args.location)
        print(json.dumps(result))
        return
    from . import capture
    if args.command == "_worker":
        capture.worker(args.folder)
    else:
        if args.engine == "source":
            from .source_capture import run as source_run
            result = source_run(args.driver, args.monitor, args.output, args.timeout, args.sanitizer,
                                source_path=args.source, driver_args=driver_args, layout=args.layout,
                                ir_provenance=args.ir_provenance, backend=args.backend)
        else:
            result = capture.run(args.driver, args.monitor, args.output, args.timeout, args.sanitizer, source_path=args.source)
        print(json.dumps(result, indent=2))
        if result.get('status') == 'partial':
            raise SystemExit(3)
        if result["numerical_status"] == "failed":
            raise SystemExit(2)
