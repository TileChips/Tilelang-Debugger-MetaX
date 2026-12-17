import json
import math
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch


SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from tilelang_debugger import cli, debug_pipeline


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _write_schema3_capture(root, *, buggy=False, status="passed"):
    """Write a minimal real schema 3 on-disk capture consumed by reporting.load/render."""
    root.mkdir(parents=True)
    (root / "baseline" / "source").mkdir(parents=True)
    (root / "instrumented").mkdir(parents=True)
    source_text = "y[i] = a[i] / denom[i]\n"
    (root / "baseline" / "source" / "original.py").write_text(source_text, encoding="utf-8")

    points = [
        {
            "id": "denom",
            "line": 1,
            "when": "before",
            "mode": "value",
            "buffer": "denom",
            "shape": [],
            "dtype": "float32",
            "scope": "fragment",
        },
        {
            "id": "out",
            "line": 1,
            "when": "after",
            "mode": "value",
            "buffer": "y",
            "shape": [],
            "dtype": "float32",
            "scope": "fragment",
        },
    ]
    contracts = [{"launch": 0, "compile": 0, "points": points}]
    run_meta = {
        "schema": "source-unified-v3",
        "run_id": "debug-pipeline-test",
        "backend": "maca",
        "status": status,
        "numerical_status": "failed" if buggy else "passed",
        "sanitizer": None,
        "source_path": "kernel.py",
        "layout": False,
        "ir_provenance": False,
        "configured_points": ["denom", "out"],
        "launched_points": ["denom", "out"],
        "unlaunched_points": [],
        "coverage": {
            "0": {
                "denom": {"capture_integrity": "complete" if status == "passed" else "partial"},
                "out": {"capture_integrity": "complete" if status == "passed" else "partial"},
            }
        },
    }
    records = [
        {
            "launch": 0, "compile": 0, "point": "denom", "block": [0, 0, 0],
            "thread": 0, "visit": 0, "coordinates": [], "ordinals": [], "index": 0,
            "dtype": "float32", "bits": _f32_bits(0.0 if buggy else 2.0),
        },
        {
            "launch": 0, "compile": 0, "point": "out", "block": [0, 0, 0],
            "thread": 0, "visit": 0, "coordinates": [], "ordinals": [], "index": 0,
            "dtype": "float32", "bits": _f32_bits(math.nan if buggy else 3.0),
        },
    ]
    (root / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")
    (root / "monitor.json").write_text(
        json.dumps({"schema": 3, "source": "kernel.py", "points": points}),
        encoding="utf-8",
    )
    (root / "records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records),
        encoding="utf-8",
    )
    (root / "instrumented" / "environment.json").write_text(
        json.dumps({"backend": "maca", "device": "MetaX C500"}),
        encoding="utf-8",
    )
    (root / "instrumented" / "execution.json").write_text(
        json.dumps({"compiles": []}),
        encoding="utf-8",
    )
    return run_meta, contracts


class DebugPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "debug"
        env = patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""})
        env.start()
        self.addCleanup(env.stop)

    def _run_fixture(self, *, buggy=False, status="passed", **kwargs):
        captured_contracts = []

        def fake_capture(driver, monitor, capture_dir, *args, **capture_kwargs):
            run_meta, contracts = _write_schema3_capture(
                Path(capture_dir), buggy=buggy, status=status
            )
            captured_contracts[:] = contracts
            return run_meta

        with (
            patch.object(debug_pipeline, "load", return_value=("", {"schema": 3}, {})),
            patch.object(debug_pipeline.source_capture, "run", side_effect=fake_capture),
            patch("tilelang_debugger.reporting.load.verify", side_effect=lambda *a, **kw: captured_contracts),
        ):
            return debug_pipeline.run_debug(
                "driver.py", "monitor.json", self.output, backend="maca", **kwargs
            )

    def test_clean_html_bundle_preserves_report_manifest(self):
        report_dir = self.output / "report"
        before = {}
        real_save = debug_pipeline.analysis.save

        def observe_save(path, value):
            if Path(path) == self.output / "report.json":
                before.update({
                    p.relative_to(report_dir): p.read_bytes()
                    for p in report_dir.rglob("*") if p.is_file()
                })
            return real_save(path, value)

        with patch.object(debug_pipeline.analysis, "save", side_effect=observe_save):
            summary = self._run_fixture(html=True)

        self.assertEqual(summary["verdict"], "passed")
        self.assertEqual(summary["detected_bugs"], [])
        self.assertEqual(summary["report_html"], str(report_dir / "report.html"))
        for path in (
            self.output / "diagnosis.json",
            self.output / "bug-report.md",
            self.output / "report.json",
            report_dir / "report.html",
            report_dir / "manifest.json",
        ):
            self.assertTrue(path.is_file(), path)
        self.assertIn(Path("manifest.json"), before)
        self.assertEqual(before, {
            p.relative_to(report_dir): p.read_bytes()
            for p in report_dir.rglob("*") if p.is_file()
        })
        self.assertEqual(_read_json(self.output / "diagnosis.json")["verdict"], "passed")
        self.assertIn("`passed`", (self.output / "bug-report.md").read_text(encoding="utf-8"))

    def test_failed_capture_still_generates_diagnosis_and_markdown_without_html(self):
        summary = self._run_fixture(buggy=True, html=False)

        self.assertEqual(summary["numerical_status"], "failed")
        self.assertEqual(summary["verdict"], "failed")
        self.assertEqual(summary["primary_bug"]["id"], "6.6")
        self.assertEqual(
            [bug["id"] for bug in summary["detected_bugs"]],
            ["6.6", "6.4", "6.3"],
        )
        self.assertIsNone(summary["report_html"])
        self.assertFalse((self.output / "report").exists())
        self.assertTrue((self.output / "report.json").is_file())
        md = (self.output / "bug-report.md").read_text(encoding="utf-8")
        self.assertIn("数值敏感操作异常", md)
        self.assertIn("| NaN/Inf 产生与传播 |", md)
        self.assertIn("| 数值偏差异常 |", md)
        diagnosis = _read_json(self.output / "diagnosis.json")
        self.assertEqual(diagnosis["primary_bug"]["id"], "6.6")
        self.assertEqual(diagnosis["backend"], "maca")

    def test_partial_capture_skips_reference_analysis_and_returns_incomplete(self):
        with patch.object(debug_pipeline.analysis, "analyze") as analyze:
            summary = self._run_fixture(
                status="partial", reference="reference.py", html=False
            )

        analyze.assert_not_called()
        self.assertEqual(summary["capture_status"], "partial")
        self.assertEqual(summary["verdict"], "incomplete")
        model = _read_json(self.output / "report.json")
        self.assertEqual(model["pipeline"]["analysis"]["status"], "skipped")
        self.assertIn("partial", model["pipeline"]["analysis"]["note"])
        self.assertTrue((self.output / "bug-report.md").is_file())

    def test_existing_output_and_maca_sanitizer_rejected(self):
        self.output.mkdir()
        with self.assertRaisesRegex(FileExistsError, "^debug output already exists$"):
            debug_pipeline.run_debug("driver.py", "monitor.json", self.output)

        fresh = self.root / "fresh"
        with self.assertRaisesRegex(ValueError, "^--sanitizer is not supported on MACA$"):
            debug_pipeline.run_debug(
                "driver.py", "monitor.json", fresh, backend="maca", sanitizer="racecheck"
            )
        self.assertFalse(fresh.exists())

    def test_cli_debug_exit_codes_and_driver_args(self):
        argv = [
            "tilelang-debugger", "debug", "driver.py",
            "--monitor", "monitor.json", "--output", str(self.output),
            "--backend", "maca", "--no-html", "--", "--case", "tiny",
        ]
        for verdict, expected_exit in (("passed", None), ("failed", 2), ("incomplete", 3)):
            with self.subTest(verdict=verdict):
                stdout = StringIO()
                summary = {"verdict": verdict}
                with (
                    patch.object(debug_pipeline, "run_debug", return_value=summary) as run,
                    patch.object(sys, "argv", argv),
                    redirect_stdout(stdout),
                ):
                    if expected_exit is None:
                        cli.main()
                    else:
                        with self.assertRaises(SystemExit) as exit_context:
                            cli.main()
                        self.assertEqual(exit_context.exception.code, expected_exit)

                self.assertEqual(json.loads(stdout.getvalue()), summary)
                self.assertEqual(run.call_args.args, ("driver.py", "monitor.json", str(self.output)))
                self.assertEqual(run.call_args.kwargs["backend"], "maca")
                self.assertFalse(run.call_args.kwargs["html"])
                self.assertEqual(list(run.call_args.kwargs["driver_args"]), ["--case", "tiny"])


if __name__ == "__main__":
    unittest.main()
