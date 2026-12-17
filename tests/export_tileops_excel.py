#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export TileOPs-Metax C500 test results to a formatted .xlsx workbook (stdlib only)."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile


XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT = "http://schemas.openxmlformats.org/package/2006/content-types"
MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml."
SHEETS_ALL = ("176算子测试明细", "按算子族汇总")
SHEETS_BUGS = ("检出Bug算子明细", "按算子族汇总")
DETAIL = (
    "序号", "算子名称", "算子家族",
    "输入信息（名称/精度/Shape）", "输出信息（名称/精度/Shape）",
    "测试结论", "逐位一致", "检出Bug详情", "锚点数", "自动命中锚点",
    "数值偏差异常", "NaN/Inf 产生与传播", "数据类型转换精度异常",
    "数值敏感操作异常", "异常访问模式", "源码路径", "备注/错误",
)
SUMMARY = (
    "家族名称", "算子总数", "通过数", "检出Bug数", "检出Bug算子",
)
CHECKS = ("6.3", "6.4", "6.5", "6.6", "6.7")
BUG_ID_TO_NAME = {
    "6.3": "数值偏差异常",
    "6.4": "NaN/Inf 产生与传播",
    "6.5": "数据类型转换精度异常",
    "6.6": "数值敏感操作异常",
    "6.7": "异常访问模式",
}
NAN_OPS = {"IsfiniteFwdOp", "IsinfFwdOp", "IsnanFwdOp"}
_ANCHOR_PREFIX_RE = re.compile(r"^(6\.\d+)_(.+)$")
_ANCHOR_BOTH_RE = re.compile(r"^6\.3_6\.4_(.+)$")


def _clean_anchor(name):
    s = (name or "").strip()
    if not s:
        return ""
    m_both = _ANCHOR_BOTH_RE.match(s)
    if m_both:
        return f"数值偏差异常 / NaN/Inf 产生与传播: {m_both.group(1)}"
    m = _ANCHOR_PREFIX_RE.match(s)
    if m:
        bug_name = BUG_ID_TO_NAME.get(m.group(1), "")
        return f"{bug_name}: {m.group(2)}" if bug_name else m.group(2)
    return s


def _resolve_dtype(raw, dtype_case):
    s = text(raw).strip()
    if not s:
        return "—"
    if s in dtype_case:
        return text(dtype_case[s])
    m = re.match(r"coalesce_dtype\([^,]+,\s*([A-Za-z_]\w*)\)", s)
    if m and m.group(1) in dtype_case:
        return text(dtype_case[m.group(1)])
    return s


def _resolve_shape(raw, env):
    s = text(raw).strip()
    if not s:
        return "[]"
    inner = s[1:-1].strip() if s.startswith("[") and s.endswith("]") else s
    if not inner:
        return "[]"
    dims = []
    for tok in [t.strip() for t in inner.split(",") if t.strip()]:
        if tok.startswith("*"):
            val = env.get(tok[1:].strip())
            if isinstance(val, list):
                dims.extend(str(x) for x in val)
            elif val is not None:
                dims.append(str(val))
            else:
                dims.append(tok)
        else:
            try:
                val = eval(tok, {"__builtins__": {}}, env)
                dims.append(str(val))
            except Exception:
                dims.append(tok)
    return "[" + ", ".join(dims) + "]"


def _extract_io_info(op_dir):
    case_path = op_dir / "_work" / "case.json"
    if not case_path.is_file():
        return "—", "—", "—", "—"
    case = read_object(case_path)
    entry = case.get("entry") or {}
    sig = entry.get("signature") or {}
    wls = entry.get("workloads") or []
    idx = case.get("row_index", 0)
    wl = wls[idx] if isinstance(idx, int) and 0 <= idx < len(wls) else (wls[0] if wls else {})
    dtype_case = case.get("dtype_case") or {}

    wl_label = text(case.get("workload") or wl.get("label") or "")
    dtype_str = ", ".join(f"{v}" for v in dtype_case.values()) if dtype_case else ""
    wl_summary = f"{wl_label} ({dtype_str})" if wl_label and dtype_str else (wl_label or dtype_str or "—")

    # Build shape evaluation environment
    env = {}
    for k, v in wl.items():
        if k not in ("label", "dtype_cases", "some"):
            env[k] = v
    if isinstance(wl.get("seq_lens"), list):
        env.setdefault("T_q", sum(wl["seq_lens"]))
        env.setdefault("N", len(wl["seq_lens"]))
    present_opt = set(wl.get("some") or [])

    def fmt_tensors(section, check_optional=False):
        lines = []
        for name, spec in (sig.get(section) or {}).items():
            if not isinstance(spec, dict):
                continue
            if check_optional and spec.get("optional") and present_opt and name not in present_opt:
                if spec.get("optional") is True:
                    continue
            dt = _resolve_dtype(spec.get("dtype"), dtype_case)
            sh = _resolve_shape(spec.get("shape"), env)
            lines.append(f"{name}: {dt} {sh}")
        return "\n".join(lines) or "—"

    inputs_str = fmt_tensors("inputs", check_optional=True)
    outputs_str = fmt_tensors("outputs", check_optional=False)

    sig_params = sig.get("params") or {}
    param_items = []
    for k, v in wl.items():
        if k in ("label", "dtype_cases", "some"):
            continue
        if k in sig_params or k in ("dim", "num_groups", "sm_scale", "block_size", "seq_lens", "training", "momentum", "eps"):
            val_str = f"{v:.4g}" if isinstance(v, float) else text(v)
            param_items.append(f"{k}={val_str}")
    for k, pspec in sig_params.items():
        if k not in wl and isinstance(pspec, dict) and "default" in pspec:
            param_items.append(f"{k}={pspec['default']}")
    params_str = ", ".join(param_items) or "—"
    return wl_summary, inputs_str, outputs_str, params_str


def read_object(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: 顶层必须是 JSON 对象")
    return obj


def text(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
    return str(value)


def unique(items):
    return list(dict.fromkeys(x for x in items if x))


def number(value):
    if value is None or isinstance(value, bool) or value == "":
        return None
    n = float(value)
    if not -float("inf") < n < float("inf"):
        return None
    return n


def load_record(path):
    meta = read_object(path)
    diag_path = path.with_name("diagnosis.json")
    diag = read_object(diag_path) if diag_path.is_file() else {}
    op = text(meta.get("op") or path.parent.name)
    family = text(meta.get("family") or "未分类")
    status = text(meta.get("status") or "未知")
    plan = meta.get("plan") or {}
    points = number(plan.get("point_count"))
    if points is not None:
        if not points.is_integer() or points < 0:
            raise ValueError(f"{path}: point_count 不是非负整数")
        points = int(points)
    elapsed = number(meta.get("elapsed_s"))
    anchors = [_clean_anchor(text(a.get("anchor"))) for a in plan.get("anchors") or []]

    bugs = (meta.get("detected_bugs") or []) + (diag.get("detected_bugs") or [])
    ids = unique(text(b.get("id")).strip() for b in bugs)
    bug_names = unique(
        text(b.get("name")).strip() or BUG_ID_TO_NAME.get(text(b.get("id")).strip(), "")
        for b in bugs
    )
    states = defaultdict(set)
    for c in diag.get("compliance_6_1_to_6_11") or []:
        states[text(c.get("id")).strip()].add(c.get("status"))
    for bug_id in ids:
        states[bug_id].add("detected")

    def check(keys, missing):
        combined = set().union(*(states[k] for k in keys))
        if "detected" in combined:
            return "检出异常"
        return "正常" if "available" in combined else missing

    checks = [
        check(["6.3"], "未配置"),
        check(["6.4"], "未配置"),
        *(check([key], "本次未配置") for key in CHECKS[2:]),
    ]
    notes = []
    if op in NAN_OPS and "6.4" in ids:
        notes.append("测试输入含预期NaN（无传播）")
    error = " ".join(text(meta.get("error")).split())
    if error:
        notes.append(error if len(error) <= 500 else error[:240] + " … " + error[-250:])

    clean_anchors = [a for a in anchors if a]
    anchor_count = len(clean_anchors)
    _, inputs_str, outputs_str, _ = _extract_io_info(path.parent)
    equal = meta.get("outputs_bitwise_equal")
    fields = (
        op,
        family,
        inputs_str,
        outputs_str,
        {"passed": "通过", "failed": "检出Bug"}.get(status, status),
        "一致" if equal is True else "不一致" if equal is False else "—",
        "\n".join(bug_names) or "无",
        anchor_count,
        "\n".join(clean_anchors) or "—",
        *checks,
        text(meta.get("source")),
        "\n".join(notes) or "—",
    )
    category = "bug" if bugs or status == "failed" else (
        "pass" if status == "passed" else "other"
    )
    return dict(
        op=op,
        family=family,
        bug_names=bug_names,
        fields=fields,
        category=category,
        collected=[bool(states[k] & {"available", "detected"}) for k in CHECKS[2:]],
        points=points,
        elapsed=elapsed,
    )


def meta_paths(root):
    if not root.is_dir():
        raise ValueError(f"目录不存在: {root}")
    return sorted(p for p in root.glob("*/meta.json") if p.is_file())


def records(root, baseline, allow_partial=False):
    paths = meta_paths(root)
    if baseline is not None:
        allowed = {
            p.parent.name for p in meta_paths(baseline)
            if read_object(p).get("status") in ("passed", "failed")
        }
        missing = allowed - {p.parent.name for p in paths}
        if missing and not allow_partial:
            raise ValueError("输入目录缺少基线算子的 meta.json: " + ", ".join(sorted(missing)))
        paths = [p for p in paths if p.parent.name in allowed]
    result = [load_record(p) for p in paths]
    return sorted(result, key=lambda r: (r["family"], r["op"]))


def summarize(group, *, is_total=False):
    bug_ops = []
    for r in group:
        if r["category"] != "pass":
            bnames = "、".join(r.get("bug_names") or [])
            bug_ops.append(f"{r['op']} ({bnames})" if bnames else r["op"])
    bug_count = sum(r["category"] != "pass" for r in group)
    bug_text = "—" if not bug_ops else (f"共 {len(bug_ops)} 个" if is_total else ", ".join(bug_ops))
    return (
        len(group),
        sum(r["category"] == "pass" for r in group),
        bug_count,
        bug_text,
    )


def xml_string(value):
    s = value.encode("utf-16-le", "replace")[:65534].decode("utf-16-le", "ignore")
    out = []
    for i, ch in enumerate(s):
        n = ord(ch)
        if (
            ch == "_" and i + 6 < len(s) and s[i + 1] in "xX"
            and s[i + 6] == "_" and all(c in "0123456789abcdefABCDEF" for c in s[i + 2:i + 6])
        ):
            out.append("_x005F_")
        elif ch == "\r" or (n < 32 and ch not in "\t\n") or n in (65534, 65535):
            out.append(f"_x{n:04X}_")
        else:
            out.append(ch)
    return escape("".join(out))


class Strings:
    def __init__(self):
        self.index = {}
        self.count = 0

    def add(self, s):
        self.count += 1
        return self.index.setdefault(s, len(self.index))

    def xml(self):
        body = "".join('<si><t xml:space="preserve">' + xml_string(s) + "</t></si>" for s in self.index)
        return f'{XML}<sst xmlns="{MAIN}" count="{self.count}" uniqueCount="{len(self.index)}">{body}</sst>'


def styles():
    fonts = []
    for color, bold in (
        ("000000", False),  # 0: normal black
        ("FFFFFF", True),   # 1: header white bold
        ("C00000", False),  # 2: bug/error red
        ("000000", True),   # 3: total black bold
        ("C00000", True),   # 4: total red bold
    ):
        fonts.append(
            "<font>" + ("<b/>" if bold else "")
            + f'<sz val="11"/><color rgb="FF{color}"/><name val="Calibri"/></font>'
        )
    fills = [
        '<fill><patternFill patternType="none"/></fill>',
        '<fill><patternFill patternType="gray125"/></fill>',
    ]
    for color in ("1F4E78", "FFF2F2"):
        fills.append(
            f'<fill><patternFill patternType="solid"><fgColor rgb="FF{color}"/>'
            '<bgColor indexed="64"/></patternFill></fill>'
        )
    border = "".join(f'<{side} style="thin"><color rgb="FFD9D9D9"/></{side}>' for side in ("left", "right", "top", "bottom"))
    base = '<xf numFmtId="0" fontId="0" fillId="0" borderId="0"'
    xfs = [base + ' xfId="0"/>']
    # 1 header; 2/3 normal/bug; 4/5 bold total; 6..9 decimal variants
    for i, (font, fill) in enumerate(
        ((1, 2), (0, 0), (2, 3), (3, 0), (4, 3), (0, 0), (2, 3), (3, 0), (4, 3)), 1
    ):
        center = ' horizontal="center"' if i == 1 else ""
        xfs.append(
            f'<xf numFmtId="{164 if i >= 6 else 0}" fontId="{font}" '
            f'fillId="{fill}" borderId="1" xfId="0" applyFont="1" applyFill="1" '
            'applyBorder="1" applyAlignment="1" applyNumberFormat="1">'
            f'<alignment vertical="center" wrapText="1"{center}/></xf>'
        )
    return (
        XML + f'<styleSheet xmlns="{MAIN}"><numFmts count="1">'
        '<numFmt numFmtId="164" formatCode="0.00"/></numFmts>'
        '<fonts count="5">' + "".join(fonts) + '</fonts><fills count="4">'
        + "".join(fills) + '</fills><borders count="2"><border/><border>'
        + border + '<diagonal/></border></borders><cellStyleXfs count="1">'
        + base + '/></cellStyleXfs><cellXfs count="10">' + "".join(xfs)
        + '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
    )


def worksheet(rows, widths, strings, autofilter):
    cols = "".join(f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths, 1))
    end = f"{chr(64 + len(widths))}{len(rows)}"
    parts = [
        XML,
        f'<worksheet xmlns="{MAIN}"><dimension ref="A1:{end}"/>',
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>'
        '</sheetView></sheetViews><sheetFormatPr defaultRowHeight="18"/>',
        f"<cols>{cols}</cols><sheetData>",
    ]
    for rownum, (values, formats) in enumerate(rows, 1):
        height = ' ht="28" customHeight="1"' if rownum == 1 else ""
        parts.append(f'<row r="{rownum}"{height}>')
        for i, (value, fmt) in enumerate(zip(values, formats)):
            cell = f'<c r="{chr(65 + i)}{rownum}" s="{fmt}"'
            if value is None:
                parts.append(cell + "/>")
            elif isinstance(value, (int, float)):
                parts.append(cell + f"><v>{value}</v></c>")
            else:
                parts.append(cell + f' t="s"><v>{strings.add(value)}</v></c>')
        parts.append("</row>")
    parts.append("</sheetData>")
    if autofilter:
        parts.append(f'<autoFilter ref="A1:{end}"/>')
    return "".join(parts) + "</worksheet>"


def relationships(entries):
    body = "".join(
        f'<Relationship Id="rId{i}" Type="{DOC_REL}/{kind}" Target={quoteattr(target)}/>'
        for i, (kind, target) in enumerate(entries, 1)
    )
    return XML + f'<Relationships xmlns="{PKG_REL}">{body}</Relationships>'


def export(data, output, *, bugs_only=False):
    sheet_names = ("检出Bug算子明细",) if bugs_only else SHEETS_ALL
    details = [(DETAIL, [1] * len(DETAIL))]
    summary = [(SUMMARY, [1] * len(SUMMARY))]
    groups = defaultdict(list)
    for i, r in enumerate(data, 1):
        groups[r["family"]].append(r)
        fmt = 2 if r["category"] == "pass" else 3
        details.append(((i, *r["fields"]), [fmt] * len(DETAIL)))
    if not bugs_only:
        for name, group, total in [
            *((name, group, False) for name, group in groups.items()),
            ("合计", data, True),
        ]:
            counts = summarize(group, is_total=total)
            base = 4 if total else 2
            fmt = base + int(bool(counts[2]))
            summary.append(((name, *counts), [fmt] * len(SUMMARY)))

    strings = Strings()
    parts = {
        "xl/worksheets/sheet1.xml": worksheet(
            details,
            (8, 30, 18, 42, 34, 12, 12, 24, 11, 44, 16, 20, 22, 18, 16, 52, 46),
            strings, True,
        ),
        "xl/styles.xml": styles(),
    }
    rels = [("worksheet", "worksheets/sheet1.xml")]
    overrides = [
        ("xl/workbook.xml", "sheet.main"),
        ("xl/styles.xml", "styles"),
        ("xl/sharedStrings.xml", "sharedStrings"),
        ("xl/worksheets/sheet1.xml", "worksheet"),
    ]
    if not bugs_only:
        parts["xl/worksheets/sheet2.xml"] = worksheet(
            summary, (24, 12, 12, 14, 78), strings, False,
        )
        rels.append(("worksheet", "worksheets/sheet2.xml"))
        overrides.append(("xl/worksheets/sheet2.xml", "worksheet"))
    parts["xl/sharedStrings.xml"] = strings.xml()
    rels.extend([("styles", "styles.xml"), ("sharedStrings", "sharedStrings.xml")])
    sheet_tags = "".join(
        f'<sheet name={quoteattr(name)} sheetId="{i}" r:id="rId{i}"/>'
        for i, name in enumerate(sheet_names, 1)
    )
    parts["xl/workbook.xml"] = (
        XML + f'<workbook xmlns="{MAIN}" xmlns:r="{DOC_REL}">'
        '<bookViews><workbookView activeTab="0"/></bookViews>'
        f'<sheets>{sheet_tags}</sheets></workbook>'
    )
    parts["_rels/.rels"] = relationships([("officeDocument", "xl/workbook.xml")])
    parts["xl/_rels/workbook.xml.rels"] = relationships(rels)
    parts["[Content_Types].xml"] = (
        XML + f'<Types xmlns="{CONTENT}">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(f'<Override PartName="/{p}" ContentType="{MIME}{t}+xml"/>' for p, t in overrides)
        + "</Types>"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for path, xml in parts.items():
            archive.writestr(path, xml.encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="导出 TileOPs-Metax 测试明细与算子族汇总 (.xlsx)")
    parser.add_argument("--input", required=True, type=Path, help="测试产物目录")
    parser.add_argument("--output", required=True, type=Path, help="输出 .xlsx 路径")
    parser.add_argument("--filter-ops-from", type=Path, metavar="BASELINE_DIR",
                        help="仅导出基线目录中 passed/failed 的算子")
    parser.add_argument("--allow-partial", action="store_true", help="允许导出尚未全部跑完的中间结果")
    parser.add_argument("--bugs-only", action="store_true", help="仅导出检出 Bug 的算子")
    args = parser.parse_args()
    try:
        data = records(args.input, args.filter_ops_from, allow_partial=args.allow_partial)
        if args.bugs_only:
            data = [r for r in data if r["category"] != "pass"]
        export(data, args.output, bugs_only=args.bugs_only)
        bugs = sum(1 for r in data if r["category"] != "pass")
        print(f"Exported {len(data)} operators ({bugs} red-highlighted) -> {args.output}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"导出失败: {exc}\n")


if __name__ == "__main__":
    main()
