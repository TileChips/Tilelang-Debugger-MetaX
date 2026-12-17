import math
import re
import sys
import unittest
from pathlib import Path


SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from tilelang_debugger.diagnostics import operations, values
from tilelang_debugger.diagnostics.classify import classify, render_markdown


CHECKLIST_IDS = [f"6.{number}" for number in range(1, 12)]


def row(actual, expected=None, matched=None, abs_error=None, relative_error=None):
    return {
        "actual": actual,
        "expected": expected,
        "matched": matched,
        "abs_error": abs_error,
        "relative_error": relative_error,
    }


def point(point_id, line, buffer, actual, *, when="before", mode="value",
          dtype="float32", operation=None, rows=None, accesses=None,
          memory="fragment"):
    if rows is None:
        rows = [row(actual)]
    identity = {
        "launch": 0,
        "compile": 0,
        "point": point_id,
        "block": [0, 0, 0],
        "thread": 0,
        "visit": 0,
        "coordinates": [0],
        "ordinals": [0],
        "index": 0,
    }
    samples = [{**identity, **sample} for sample in rows]
    return {
        "id": point_id,
        "key": f"0:{point_id}",
        "launch": 0,
        "compile": 0,
        "line": line,
        "when": when,
        "mode": mode,
        "buffer": buffer,
        "dtype": dtype,
        "memory": memory,
        "operation": operation or {"statement": "", "calls": [], "sensitive": [], "conversion": None},
        "values": samples if mode == "value" else [],
        "accesses": list(accesses) if accesses is not None else [],
        "summary": values.summarize(samples if mode == "value" else []),
        "comparison": None,
    }


def describe(statement, line=1):
    return operations.describe("\n" * (line - 1) + statement, line)


def division_point(actual, *, line=1):
    operation = describe("out[i] = a[i] / denom[i]", line)
    return point("division", line, "denom", actual, when="before", operation=operation)


def conversion_points(statement, input_buffer, output_buffer, before, after,
                      input_dtype, output_dtype, *, line=1):
    operation = describe(statement, line)
    return [
        point("input", line, input_buffer, before, when="before",
              dtype=input_dtype, operation=operation),
        point("output", line, output_buffer, after, when="after",
              dtype=output_dtype, operation=operation),
    ]


def cast_points(before, after, dtype="float16", *, line=1):
    return conversion_points(
        f'y[i] = T.cast(x[i], "{dtype}")',
        "x", "y", before, after, "float32", dtype, line=line,
    )


def output_location(*, anomalies=0, special_values=None, preview=None,
                    wrapped=True):
    result = {
        "mode": "reference",
        "outcome": "mismatched" if anomalies else "matched",
        "anomalies": anomalies,
        "max_abs_error": 2.0 if anomalies else 0.0,
        "special_values": {} if special_values is None else special_values,
        "preview": [] if preview is None else preview,
        "writeback_coverage": {"points": [{"id": "wb0"}]},
        "cta_attribution": "analyzed",
    }
    return {"id": "0", "result": result, "evidence": {}} if wrapped else result


def report(*, points=(), locations=(), status="passed", numerical_status="passed",
           compiler=None, cross_run=None, matched=None):
    points = list(points)
    run = {"status": status, "numerical_status": numerical_status, "backend": "maca"}
    if cross_run is not None:
        run["cross_run"] = cross_run
    analysis_result = {} if matched is None else {"matched": matched}
    model = {
        "run": run,
        "environment": {"backend": "maca", "device": "MetaX C500"},
        "source": {
            "path": "kernel.py",
            "text": 'out[i] = a[i] / denom[i]\ny[i] = T.cast(x[i], "float16")',
        },
        "points": points,
        "compiler": [] if compiler is None else list(compiler),
        "locations": list(locations),
        "numeric_summary": values.summarize([
            sample for captured in points for sample in captured["values"]
        ]),
        "operations": operations.checks(points, near_zero=1e-6),
        "analysis": {"status": "linked" if matched is not None else "not_provided",
                     "result": analysis_result},
    }
    return model


class TestC500Classify(unittest.TestCase):
    def assert_bug(self, model, bug_id):
        diagnosis = classify(model)
        self.assertEqual(diagnosis["schema"], "tilelang-diagnosis-v1")
        self.assertEqual(diagnosis["verdict"], "failed")
        self.assertIsNotNone(diagnosis["primary_bug"])
        self.assertEqual(diagnosis["primary_bug"]["id"], bug_id)
        return diagnosis

    def assert_checklist(self, diagnosis):
        checklist = diagnosis["compliance_6_1_to_6_11"]
        self.assertEqual([item["id"] for item in checklist], CHECKLIST_IDS)
        self.assertEqual(checklist[-1]["name"], "动态数据与 IR 导出")
        for item in checklist:
            with self.subTest(item=item["id"]):
                self.assertIn(
                    item["status"], {"detected", "available", "not_collected"}
                )
        return checklist

    def test_summarize_mean_mse_and_overflow_safety(self):
        summary = values.summarize([
            row(2.0, 2.0, True, 0.0, 0.0),
            row(4.0, 2.0, False, 2.0, 1.0),
            row("NaN"),
            row("+Inf"),
            row("-Inf"),
        ])
        expected = {
            "samples": 5,
            "finite": 2,
            "nan": 1,
            "posinf": 1,
            "neginf": 1,
            "minimum": 2.0,
            "maximum": 4.0,
            "mean": 3.0,
            "compared": 2,
            "mismatches": 1,
            "max_abs_error": 2.0,
            "max_relative_error": 1.0,
            "mse": 2.0,
        }
        for key, value in expected.items():
            with self.subTest(metric=key):
                self.assertEqual(summary[key], value)

        huge = values.summarize([row(1e200, 1.0, False, 1e200, 1e200)])
        self.assertEqual(huge["finite"], 1)
        self.assertEqual(huge["mean"], 1e200)
        self.assertEqual(huge["max_abs_error"], 1e200)
        self.assertIn(huge["mse"], ("+Inf", None))

        large_finite = values.summarize([row(1e100, 0.0, False, 1e100, 1.0)])
        self.assertEqual(large_finite["mse"], 1e200)

        empty = values.summarize([])
        self.assertEqual(empty["samples"], 0)
        self.assertEqual(empty["compared"], 0)
        for metric in ("minimum", "maximum", "mean", "max_abs_error", "max_relative_error", "mse"):
            with self.subTest(empty_metric=metric):
                self.assertIsNone(empty[metric])

    def test_operations_sensitive_tile_and_exp_log(self):
        near_zero = 1e-6
        cases = [
            ("a[i] / denom[i]", "denom", "float32", 1.0, -near_zero),
            ("a[i, j] // denom[i, j]", "denom", "float32", 1.0, 0.0),
            ("a[i] % denom[i]", "denom", "float32", 1.0, 0.0),
            ("T.sqrt(x[i])", "x", "float32", 0.0, -1.0),
            ("T.rsqrt(x[i])", "x", "float32", 1.0, 0.0),
            ("T.log(x[i])", "x", "float32", 1.0, 0.0),
            ("T.log2(x[i])", "x", "float32", 1.0, 0.0),
            ("T.exp(x[i])", "x", "float16", 11.0, 11.5),
            ("T.exp(x[i])", "x", "float32", 88.0, 88.5),
            ("T.exp2(x[i])", "x", "float16", 15.0, 15.5),
            ("T.exp2(x[i])", "x", "float32", 127.0, 127.5),
            ("T.sqrt(x[i])", "x", "float32", 1.0, "+Inf"),
        ]
        for expression, buffer, dtype, clean, anomalous in cases:
            operation = describe(f"out[i] = {expression}")
            for actual, expect_signal in ((clean, False), (anomalous, True)):
                with self.subTest(expression=expression, dtype=dtype, actual=actual):
                    points = [
                        point("unrelated", 1, "unrelated", "NaN", operation=operation),
                        point("operand", 1, buffer, actual, when="before",
                              dtype=dtype, operation=operation),
                        point("after", 1, buffer, "NaN", when="after",
                              dtype=dtype, operation=operation),
                    ]
                    checks = operations.checks(points, near_zero)
                    self.assertEqual(len(checks), 1)
                    self.assertEqual(checks[0]["status"], "observed")
                    if expect_signal:
                        self.assertGreater(checks[0]["signals"], 0)
                    else:
                        self.assertEqual(checks[0]["signals"], 0)

    def test_operations_conversion_cast_and_implicit_copy(self):
        cases = [
            ("float16", 100000.0, "+Inf", 1, 1),
            ("float16", 1.5, 1.5, 0, 0),
            ("int8", 10.7, 10.0, 0, 1),
        ]
        for dtype, before, after, overflow, loss in cases:
            with self.subTest(dtype=dtype, before=before, after=after):
                points = cast_points(before, after, dtype)
                checks = operations.checks(points, 1e-6)
                self.assertEqual(len(checks), 1)
                self.assertEqual(checks[0]["overflow_to_inf"], overflow)
                self.assertEqual(checks[0]["precision_loss_signals"], loss)
                self.assertEqual(checks[0]["underflow_to_zero"], 0)
                if dtype == "int8":
                    self.assertAlmostEqual(checks[0]["max_abs_change"], 0.7)
                    self.assertAlmostEqual(checks[0]["max_rel_change"], 0.7 / 10.7)

        statement = "T.copy(a_f32, b_f16)"
        self.assertIs(describe(statement)["conversion"]["implicit_copy"], True)
        for input_dtype in ("float32", "float16"):
            with self.subTest(copy_input_dtype=input_dtype):
                points = conversion_points(
                    statement, "a_f32", "b_f16", 1.5, 1.5, input_dtype, "float16"
                )
                checks = operations.checks(points, 1e-6)
                if input_dtype == "float16":
                    self.assertEqual(checks, [])
                else:
                    self.assertEqual(len(checks), 1)
                    self.assertEqual(checks[0]["precision_loss_signals"], 0)

    def test_classify_clean_pass_zero_false_positives(self):
        denominator = division_point(2.0)
        denominator["accesses"] = [
            {"status": "in_bounds", "kind": "element", "origin": [0], "shape": [64]},
            {"status": "partial", "kind": "copy", "origin": [32], "shape": [49]},
        ]
        clean = point("reference", 3, "output", 3.0,
                      rows=[row(3.0, 3.0, True, 0.0, 0.0)])
        model = report(
            points=[denominator, *cast_points(1.5, 1.5, line=2), clean],
            locations=[output_location()],
            compiler=[{
                "frontend": "def main(): ...",
                "device": "def main(): ...",
                "cuda": "__global__ void main() {}",
                "provenance": {"status": "completed", "snapshots": {"00_tile.py": "...", "01_expanded.py": "..."}},
                "maca_layouts": [{
                    "buffer": "output",
                    "occupancy": {"all_coordinates_in_output_box": True},
                }],
            }],
            cross_run={"status": "identical"},
            matched=True,
        )
        diagnosis = classify(model)
        self.assertEqual(diagnosis["schema"], "tilelang-diagnosis-v1")
        self.assertEqual(diagnosis["verdict"], "passed")
        self.assertIsNone(diagnosis["primary_bug"])
        self.assertEqual(diagnosis["detected_bugs"], [])
        self.assertEqual(diagnosis["hierarchy"]["hardware_layer"]["backend"], "maca")
        self.assertEqual(
            diagnosis["hierarchy"]["semantic_layer"]["ir_stages"],
            ["frontend", "inferred", "expanded", "device", "cuda"],
        )
        self.assertEqual(diagnosis["access_metrics"]["partial_bounds"], 1)
        self.assertEqual(
            [item["status"] for item in self.assert_checklist(diagnosis)],
            ["available"] * 11,
        )

    def test_classify_6_3_numeric_deviation(self):
        mismatch = row(4.0, 2.0, False, 2.0, 1.0)
        captured = point("p1", 10, "output", 4.0, rows=[mismatch])
        with self.subTest(evidence="point summary"):
            self.assert_bug(report(points=[captured]), "6.3")
        with self.subTest(evidence="wrapped location"):
            model = report(
                locations=[output_location(anomalies=1, preview=[mismatch])],
                numerical_status="failed",
            )
            self.assert_bug(model, "6.3")
        with self.subTest(evidence="driver numerical_status failed"):
            self.assert_bug(report(numerical_status="failed"), "6.3")

    def test_classify_6_4_nan_inf_origin_and_propagation(self):
        model = report(
            points=[point("p1", 10, "x", "NaN"), point("p2", 20, "y", "+Inf")],
            locations=[output_location(special_values={"nan": 2})],
        )
        bug = self.assert_bug(model, "6.4")["primary_bug"]
        self.assertEqual(bug["origin"], "0:p1")
        self.assertEqual(bug["propagated"], ["0:p2", "output"])

    def test_classify_6_5_conversion_anomaly(self):
        model = report(points=cast_points(100000.0, "+Inf"))
        conversion, = model["operations"]
        self.assertEqual(conversion["overflow_to_inf"], 1)
        self.assert_bug(model, "6.5")

    def test_classify_6_6_sensitive_operation(self):
        model = report(points=[division_point(0.0)])
        check, = model["operations"]
        self.assertGreater(check["signals"], 0)
        self.assert_bug(model, "6.6")

    def test_classify_6_7_abnormal_access_modes(self):
        for status in ("out_of_bounds", "partial_bounds"):
            with self.subTest(access=status):
                captured = point(
                    "p1", 10, "output", 1.0,
                    accesses=[{"status": status, "origin": [64], "shape": [49]}],
                )
                self.assert_bug(report(points=[captured]), "6.7")

        with self.subTest(access="multiple_ctas"):
            location = output_location(
                anomalies=1,
                preview=[{
                    **row(4.0, 2.0, False, 2.0, 1.0),
                    "coordinates": [0, 0],
                    "attribution": {"status": "multiple_ctas", "ctas": [[0, 0, 0], [1, 0, 0]]},
                }],
            )
            self.assert_bug(report(locations=[location]), "6.7")

        with self.subTest(access="layout outside output box"):
            compiler = [{
                "maca_layouts": [{
                    "buffer": "output",
                    "occupancy": {"all_coordinates_in_output_box": False},
                }],
            }]
            self.assert_bug(report(compiler=compiler), "6.7")

    def test_classify_multi_bug_priority_causal_order(self):
        with self.subTest(priority="sensitive operation before propagation and deviation"):
            model = report(points=[
                division_point(0.0),
                point("p2", 10, "tmp", "NaN"),
                point("p3", 20, "output", 4.0,
                      rows=[row(4.0, 2.0, False, 2.0, 1.0)]),
            ])
            diagnosis = self.assert_bug(model, "6.6")
            self.assertEqual(
                [bug["id"] for bug in diagnosis["detected_bugs"]],
                ["6.6", "6.4", "6.3"],
            )

        with self.subTest(priority="access before conversion"):
            points = cast_points(10.7, 10.0, "int8")
            points[0]["accesses"] = [{"status": "out_of_bounds", "origin": [64], "shape": [49]}]
            diagnosis = self.assert_bug(report(points=points), "6.7")
            self.assertEqual(
                [bug["id"] for bug in diagnosis["detected_bugs"]],
                ["6.7", "6.5"],
            )

    def test_classify_partial_capture_is_incomplete(self):
        diagnosis = classify(report(status="partial", numerical_status="passed"))
        self.assertEqual(diagnosis["verdict"], "incomplete")
        self.assertIsNone(diagnosis["primary_bug"])
        self.assertEqual(diagnosis["detected_bugs"], [])

        diagnosis = classify(report(
            status="partial", numerical_status="passed", cross_run={"status": "different"}
        ))
        self.assertEqual(diagnosis["verdict"], "failed")
        self.assertIs(diagnosis["cross_run_divergence"], True)

        diagnosis = classify(report(numerical_status="not_collected"))
        self.assertEqual(diagnosis["verdict"], "incomplete")
        self.assertEqual(diagnosis["detected_bugs"], [])

    def test_render_markdown_contains_diagnosis_and_11_items(self):
        cases = [
            ("passed", report(locations=[output_location(wrapped=False)]), None),
            ("failed", report(points=[division_point(0.0)]), "数值敏感操作异常"),
        ]
        for verdict, model, bug_name in cases:
            with self.subTest(verdict=verdict):
                markdown = render_markdown(model)
                self.assertIn(f"`{verdict}`", markdown)
                self.assertIn("检出的 Bug", markdown)
                self.assertNotIn("首要 Bug", markdown)
                self.assertIn("适配沐曦 C500 算子库", markdown)
                self.assertIn("## 检出的 Bug", markdown)
                self.assertNotIn("6.3", markdown)
                self.assertNotIn("6.4", markdown)
                self.assertNotIn("正常/已采集", markdown)
                if bug_name is not None:
                    self.assertIn(bug_name, markdown)
                self.assertIn("数值偏差异常", markdown)
                self.assertIn("动态数据与 IR 导出", markdown)


if __name__ == "__main__":
    unittest.main()
