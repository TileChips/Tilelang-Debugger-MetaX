"""Small standalone result-location report, without compiler or GPU dependencies."""
from html import escape
import json


def render(result):
    def cell(value):
        return escape('—' if value is None else json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value))
    target = result['target']
    outcome = {'matched': 'Matches reference', 'mismatch': 'Reference differences found', 'nonfinite_found': 'NaN/Inf found',
               'no_nonfinite_found': 'No NaN/Inf found (does not establish numeric correctness)', 'empty': 'Empty tensor; no elements to check'}[result['outcome']]
    fields = [('Run', result['run_id']), ('Launch / Compile', f"{target['launch']} / {target['compile']}"),
              ('Target', f"{target['id']} · {target['name']}"), ('Return selector', target['output_id']), ('Shape / dtype', f"{target['shape']} / {target['dtype']}"),
              ('Check mode', 'Reference comparison' if result['mode'] == 'reference' else 'NaN/Inf check'),
              ('Elements / anomalies', f"{result['elements']} / {result['anomalies']}"),
              ('atol / rtol', f"{result['atol']} / {result['rtol']}" if result['mode'] == 'reference' else None),
              ('Maximum absolute / relative error', f"{result['max_abs_error']} / {result['max_relative_error']}" if result['mode'] == 'reference' else None)]
    fields = ''.join(f'<dt>{cell(k)}</dt><dd>{cell(v)}</dd>' for k, v in fields)
    columns = [('coordinates', 'Tensor coordinates'), ('actual', 'Actual value'), ('expected', 'Reference'), ('abs_error', 'Absolute error'),
               ('relative_error', 'Relative error'), ('reason', 'Reason'), ('actual_bits', 'Raw bit pattern')]
    attribution_note = 'CTA attribution has not been performed.'
    if result.get('cta_attribution') == 'analyzed':
        columns.append(('attribution', 'Writeback CTA'))
        info = result['writeback_coverage']
        attribution_note = f"Writeback coverage:{cell(info['coverage'])}. {cell('; '.join(info['reasons']))} Associations describe source writeback requests. Multiple instances remain candidates; final write order and numeric root cause are not inferred."
    def value(row, key):
        if key != 'attribution': return cell(row[key])
        item = row[key]
        title = f"{item['status']} · CTA {item['ctas']} · {len(item['candidates'])} requests"
        return f'<details><summary>{cell(title)}</summary><pre>{escape(json.dumps(item, ensure_ascii=False, indent=2))}</pre></details>'
    head = ''.join(f'<th>{label}</th>' for _, label in columns)
    rows = ''.join('<tr>' + ''.join(f'<td>{value(row, key)}</td>' for key, _ in columns) + '</tr>' for row in result['preview'])
    if not rows:
        rows = f'<tr><td colspan="{len(columns)}">No anomalous positions were detected.</td></tr>'
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Output tensor anomaly locations</title><style>
body{{font:15px/1.6 system-ui,sans-serif;color:#183047;background:#f4f7fb;margin:0;padding:24px}}main{{max-width:1200px;margin:auto;background:white;padding:24px;border-radius:12px}}
h1{{font-size:26px}}h2{{font-size:18px;color:#265c8c}}dl{{display:grid;grid-template-columns:minmax(130px,200px) minmax(0,1fr);gap:8px}}dt{{color:#5b6e82}}dd{{margin:0;overflow-wrap:anywhere}}
.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #dce4ee}}th{{background:#edf3fa}}a{{color:#175fa4}}.note{{background:#edf3fa;padding:12px;border-left:3px solid #4e8fca}}
@media(max-width:600px){{body{{padding:8px}}main{{padding:14px}}dl{{grid-template-columns:1fr}}dd{{margin-bottom:8px}}}}
</style><main><h1>Output tensor anomaly locations</h1><h2>{cell(outcome)}</h2><dl>{fields}</dl>
<p class="note">Checks the full tensor snapshot after the selected launch, independently of print regions. Coordinates are zero-based logical tensor coordinates. Capture integrity:{cell(result['capture_integrity'])}; The target snapshot is complete.{attribution_note}</p>
<p>Showing {len(result['preview'])} of {result['anomalies']} anomalous elements. <a href="errors.jsonl" download>Download all anomaly coordinates (JSONL)</a> · <a href="location.json" download>Analysis summary</a></p>
<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div></main></html>'''
