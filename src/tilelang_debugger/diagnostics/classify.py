"""Classify saved observations against spec items 6.1-6.11 (stdlib only)."""
import math


_BUGS = {
    '6.7': ('abnormal_access', '异常访问模式'),
    '6.6': ('sensitive_operation', '数值敏感操作异常'),
    '6.5': ('dtype_conversion_precision', '数据类型转换精度异常'),
    '6.4': ('nan_inf_propagation', 'NaN/Inf 产生与传播'),
    '6.3': ('numeric_deviation', '数值偏差异常'),
}
_SPECIAL = ('nan', 'posinf', 'neginf')


def _count(value):
    if isinstance(value, (list, tuple, dict)):
        return len(value)
    return int(value or 0)


def _location_results(model):
    """Unwrap reporting/locations.py items ({id, result, evidence}) or raw location dicts."""
    out = []
    raw = model.get('locations') or []
    if isinstance(raw, dict):
        raw = [raw]
    for item in raw:
        if not isinstance(item, dict):
            continue
        inner = item.get('result') if isinstance(item.get('result'), dict) else item
        out.append(inner)
    return out


def _layouts(compiler):
    for c in compiler or ():
        if not isinstance(c, dict):
            continue
        lay = c.get('layouts')
        if isinstance(lay, dict) and isinstance(lay.get('layouts'), list):
            for entry in lay['layouts']:
                if isinstance(entry, dict):
                    yield entry
        elif isinstance(lay, list):
            for entry in lay:
                if isinstance(entry, dict):
                    yield entry
        mlay = c.get('maca_layouts')
        if isinstance(mlay, list):
            for entry in mlay:
                if isinstance(entry, dict):
                    yield entry


def _point_key(p):
    if p.get('key') is not None:
        return p['key']
    point = p.get('point', p.get('id'))
    if point is not None and p.get('launch') is not None:
        return f"{p['launch']}:{point}"
    return point


def _source_order(p):
    return tuple((p.get(k) is None, int(p.get(k) or 0)) for k in ('launch', 'line'))


def _rank_number(value):
    if value is None:
        return -math.inf
    if isinstance(value, str):
        if value == '+Inf':
            return math.inf
        if value == '-Inf':
            return -math.inf
        if value == 'NaN':
            return -math.inf
        try:
            return int(value)
        except ValueError:
            value = float(value)
    return -math.inf if isinstance(value, float) and math.isnan(value) else value


def _ranked_points(points):
    ranked = []
    for p in points:
        summary = p.get('summary') or {}
        comparison = p.get('comparison') or {}
        mismatches = max(_count(summary.get('mismatches')), _count(comparison.get('mismatches')))
        if not (mismatches or comparison or _count(summary.get('compared'))):
            continue
        ranked.append(dict(summary, key=_point_key(p), line=p.get('line'), launch=p.get('launch'),
                           mismatches=mismatches))
    ranked.sort(key=lambda r: (r['mismatches'], _rank_number(r.get('max_abs_error')),
                               _rank_number(r.get('max_relative_error'))), reverse=True)
    return ranked


def _access_metrics(points, locations, compiler):
    metrics = dict(access_count=0, out_of_bounds=0, partial_bounds=0, masked=0,
                   writeback_ctas=0, layouts_count=0, layout_anomalies=0)
    first = None
    for p in points:
        for access in p.get('accesses') or ():
            metrics['access_count'] += 1
            status = access.get('status')
            if status == 'out_of_bounds':
                metrics['out_of_bounds'] += 1
                if first is None:
                    origin = access.get('origin')
                    shape = access.get('shape')
                    first = p, f"{p.get('buffer', '?')}：访问状态 out_of_bounds（origin={origin}, shape={shape}）"
            elif status in ('partial', 'partial_bounds'):
                metrics['partial_bounds'] += 1
                if first is None and (status == 'partial_bounds' or access.get('kind') != 'copy'):
                    origin = access.get('origin')
                    shape = access.get('shape')
                    first = p, f"{p.get('buffer', '?')}：访问状态 {status}（origin={origin}, shape={shape}）"
            if status == 'masked' or access.get('masked') is True:
                metrics['masked'] += 1

    ctas = set()
    for loc in locations:
        rows = loc.get('preview') or loc.get('errors') or ()
        for error in rows:
            attribution = error.get('attribution') or {}
            for cta in attribution.get('ctas') or ():
                ctas.add(tuple(cta))
            if first is None and attribution.get('status') == 'multiple_ctas':
                first = error, f"输出坐标 {error.get('coordinates')} 关联到多个写回 CTA：{attribution.get('ctas')}"
        if not ctas and isinstance(loc.get('writeback_coverage'), dict):
            metrics['writeback_ctas'] += _count(loc['writeback_coverage'].get('points'))
    if ctas:
        metrics['writeback_ctas'] += len(ctas)

    for layout in _layouts(compiler):
        metrics['layouts_count'] += 1
        if (layout.get('occupancy') or {}).get('all_coordinates_in_output_box') is False:
            metrics['layout_anomalies'] += 1
            if first is None:
                first = layout, f"缓冲区 {layout.get('buffer', '?')} 的编译器布局存在越界坐标"
    return metrics, first


def _operation_site(op):
    examples = op.get('examples') or ()
    row = examples[0] if examples else {}
    row = row.get('after', row)
    return dict(launch=op.get('launch'), line=op.get('line'), point=row.get('point'))


def _ir_stages(compiler):
    stages = []
    for c in compiler or ():
        if not isinstance(c, dict):
            continue
        for key in ('frontend', 'inferred', 'expanded', 'device', 'cuda', 'code'):
            if c.get(key) and key not in stages:
                stages.append(key)
        prov = c.get('provenance')
        if isinstance(prov, dict) and (prov.get('status') in ('available', 'completed') or prov.get('snapshots')):
            for key in ('inferred', 'expanded', 'device'):
                if key not in stages:
                    stages.append(key)
    order = {'frontend': 0, 'inferred': 1, 'expanded': 2, 'device': 3, 'cuda': 4, 'code': 5}
    stages.sort(key=lambda s: order.get(s, 99))
    return stages


def classify(model):
    run = model.get('run') or {}
    analysis = (model.get('analysis') or {}).get('result') or {}
    compiler = model.get('compiler') or []
    points = sorted(model.get('points') or [], key=_source_order)
    locations = _location_results(model)
    overall = model.get('numeric_summary') or {}
    observed = [op for op in model.get('operations') or () if op.get('status') == 'observed']
    conversions = [op for op in observed if op['kind'] == 'conversion']
    sensitive = [op for op in observed if op['kind'] != 'conversion']
    bugs = []

    def add(code, site, evidence, **extra):
        kind, name = _BUGS[code]
        bugs.append(dict(id=code, kind=kind, name=name, line=site.get('line'),
                         point=_point_key(site), evidence=evidence, **extra))

    # 6.7 Abnormal access pattern
    access, first_access = _access_metrics(points, locations, compiler)
    acc_ref = model.get('access_reference') or {}
    idx_mismatches = _count(acc_ref.get('mismatches'))
    access['index_mismatches'] = idx_mismatches
    if first_access is not None:
        add('6.7', *first_access)
    elif idx_mismatches > 0:
        acc_pt = next((p for p in points if p.get('mode') == 'access' or p.get('accesses')), {})
        site = dict(
            launch=acc_ref.get('launch', acc_pt.get('launch')),
            line=acc_ref.get('line', acc_pt.get('line')),
            point=acc_ref.get('point') or acc_ref.get('id') or acc_pt.get('id'),
        )
        add('6.7', site, f"逻辑访存地址错位 {idx_mismatches} 条（与预期读地址不一致）")

    # 6.6 Numerically sensitive operation anomaly
    for op in sensitive:
        signals = _count(op.get('signals'))
        if signals > 0:
            add('6.6', _operation_site(op),
                f"{op['kind']} 操作数 {op.get('operand', '?')} 检出 {signals} 个风险样本")
            break

    # 6.5 Dtype conversion precision anomaly
    for op in conversions:
        overflow = _count(op.get('overflow_to_inf'))
        loss = _count(op.get('precision_loss_signals'))
        if overflow > 0 or loss > 0:
            max_chg = op.get('max_abs_change')
            detail_tail = (
                f"（最大有限值变动 {max_chg}）" if _rank_number(max_chg) > 0
                else "（含有限值溢出至 ±Inf）" if overflow > 0
                else ""
            )
            add('6.5', _operation_site(op),
                f"转换至 {op.get('target_dtype', '?')}：溢出为非有限值 {overflow} 个，精度异常信号 {loss} 个{detail_tail}")
            break

    # 6.4 NaN / Inf generation and propagation
    special = {k: 0 for k in _SPECIAL}
    nonfinite_points = []
    for p in points:
        summary = p.get('summary') or {}
        counts = {k: _count(summary.get(k)) for k in _SPECIAL}
        if any(counts.values()):
            nonfinite_points.append(p)
        for k in _SPECIAL:
            special[k] += counts[k]

    output_special = {k: sum(_count((loc.get('special_values') or {}).get(k))
                             for loc in locations) for k in _SPECIAL}
    for k in _SPECIAL:
        special[k] += output_special[k]
    if any(special.values()):
        sites = [_point_key(p) for p in nonfinite_points]
        if any(output_special.values()):
            sites.append('output')
        add('6.4', nonfinite_points[0] if nonfinite_points else {},
            f"首次非有限值观测位置：{sites[0]}；后续影响位置：{sites[1:] or '无'}（NaN={special['nan']}, +Inf={special['posinf']}, -Inf={special['neginf']}）",
            origin=sites[0], propagated=sites[1:])

    # 6.3 Numeric deviation anomaly
    ranked = _ranked_points(points)
    output_anomalies = sum(_count(loc.get('anomalies')) for loc in locations)
    numerical_status = run.get('numerical_status')
    if ranked and ranked[0]['mismatches'] > 0:
        add('6.3', ranked[0],
            f"观测点 {ranked[0]['key']} 有 {ranked[0]['mismatches']} 个超差样本（最大偏差 {ranked[0].get('max_abs_error')}）")
    elif analysis.get('matched') is False:
        add('6.3', {}, '离线参考分析结果不匹配')
    elif output_anomalies > 0:
        first_loc = next((loc for loc in locations if _count(loc.get('anomalies')) > 0), {})
        max_err = first_loc.get('max_abs_error')
        loc_special = sum(_count((first_loc.get('special_values') or {}).get(k)) for k in _SPECIAL)
        err_note = (
            f"最大偏差 {max_err}" if _rank_number(max_err) > 0
            else f"含非有限值异常 {loc_special} 个" if loc_special > 0
            else f"最大偏差 {max_err}"
        )
        add('6.3', {}, f"完整输出有 {output_anomalies} 个异常元素（{err_note}）")
    elif numerical_status == 'failed':
        add('6.3', {}, '驱动输出参考校验失败（numerical_status=failed）')
    elif (run.get('cross_run') or {}).get('status') == 'different':
        add('6.3', {}, '普通版与插桩版输出存在跨运行数值偏差（outputs_bitwise_equal=false）')

    cross_run = (run.get('cross_run') or {}).get('status') == 'different'
    capture_complete = run.get('status') == 'passed'
    locations_matched = bool(locations) and all(
        loc.get('mode') == 'reference' and loc.get('outcome') == 'matched' for loc in locations
    )
    if bugs or cross_run:
        verdict = 'failed'
    elif not capture_complete:
        verdict = 'incomplete'
    elif numerical_status == 'passed' or analysis.get('matched') is True or locations_matched:
        verdict = 'passed'
    else:
        verdict = 'incomplete'

    source_path = (model.get('source') or {}).get('path')
    linked = sum(bool((p.get('operation') or {}).get('statement')) for p in points)
    samples_count = sum(_count((p.get('summary') or {}).get('samples')) for p in points)
    blocks = sorted({tuple(r['block']) for p in points for r in (*(p.get('values') or ()), *(p.get('accesses') or ())) if r.get('block') is not None})
    threads = sorted({r['thread'] for p in points for r in (*(p.get('values') or ()), *(p.get('accesses') or ())) if r.get('thread') is not None})
    stages = _ir_stages(compiler)
    env = model.get('environment') or {}

    hierarchy = dict(
        semantic_layer=dict(source=source_path, points=len(points), linked_points=linked,
                            ir_stages=stages, observed_sensitive_checks=len(sensitive),
                            observed_conversion_checks=len(conversions)),
        hardware_layer=dict(backend=run.get('backend') or env.get('backend') or 'cuda',
                            device=env.get('device'), blocks=[list(b) for b in blocks],
                            threads_observed=len(threads),
                            memory_scopes=sorted({p['memory'] for p in points if p.get('memory')}),
                            access_count=access['access_count'], layouts_count=access['layouts_count']))
    precision = dict(overall=overall, output_anomalies=output_anomalies,
                     special_values=special, ranked_points=ranked)

    detected = {bug['id'] for bug in bugs}
    has_access = bool(access['access_count'] or access['layouts_count'] or access['writeback_ctas']
                      or any(loc.get('cta_attribution') == 'analyzed' for loc in locations))
    has_comparison = bool(ranked or locations or analysis.get('matched') is not None
                          or numerical_status in ('passed', 'failed'))

    def item(code, name, available, detail):
        status = 'detected' if code in detected else 'available' if available else 'not_collected'
        return dict(id=code, name=name, status=status, detail=detail)

    checklist = [
        item('6.1', '调试数据采集', bool(points), f"配置观测点 {len(points)} 个，采集样本 {samples_count} 个"),
        item('6.2', '调试报告生成', bool(linked or points), f"关联源码语句的观测点 {linked} 个，输出结构化 JSON/HTML"),
        item('6.3', _BUGS['6.3'][1], has_comparison,
             f"已比对观测点 {len(ranked)} 个，完整输出异常 {output_anomalies} 个"),
        item('6.4', _BUGS['6.4'][1],
             bool(samples_count or any('special_values' in loc for loc in locations)),
             f"观测点与输出共统计 NaN={special['nan']}、+Inf={special['posinf']}、-Inf={special['neginf']}"),
        item('6.5', _BUGS['6.5'][1], bool(conversions), f"已配对数据类型转换检查 {len(conversions)} 项"),
        item('6.6', _BUGS['6.6'][1], bool(sensitive), f"已观测数值敏感操作检查 {len(sensitive)} 项"),
        item('6.7', _BUGS['6.7'][1], has_access,
             f"越界 {access['out_of_bounds']} 次，部分越界 {access['partial_bounds']} 次，异常布局 {access['layout_anomalies']} 个"),
        item('6.8', '分层执行调试数据收集', bool(points or compiler),
             f"语义层（{len(points)} 点 / {len(stages)} IR 阶段）+ 硬件层（{len(blocks)} CTA / {len(threads)} 线程）"),
        item('6.9', '精度相关调试指标', bool(samples_count or has_comparison),
             f"最大绝对误差={overall.get('max_abs_error')}，均值={overall.get('mean')}，MSE={overall.get('mse')}"),
        item('6.10', '数据访问相关调试指标', has_access,
             f"访问记录 {access['access_count']} 条，布局 {access['layouts_count']} 个，写回 CTA {access['writeback_ctas']} 个"),
        item('6.11', '动态数据与 IR 导出', bool(compiler),
             f"已导出编译记录 {len(compiler)} 份，阶段：{', '.join(stages) if stages else '无'}"),
    ]
    return dict(schema='tilelang-diagnosis-v1', verdict=verdict,
                primary_bug=bugs[0] if bugs else None, detected_bugs=bugs,
                cross_run_divergence=cross_run, hierarchy=hierarchy,
                precision_metrics=precision, access_metrics=access,
                compliance_6_1_to_6_11=checklist)


def _cell(value):
    if value is None:
        return '—'
    return ' '.join(str(value).splitlines()).replace('|', r'\|')


def render_markdown(model):
    diagnosis = model.get('diagnosis') or classify(model)
    verdict = diagnosis['verdict']
    labels = {'passed': '通过', 'failed': '发现异常', 'incomplete': '采集不完整/未提供参考'}
    detected_bugs = diagnosis['detected_bugs']
    bug_summary = '、'.join(b['name'] for b in detected_bugs) if detected_bugs else '无'
    run = model.get('run') or {}
    env = model.get('environment') or {}
    backend = diagnosis['hierarchy']['hardware_layer'].get('backend')
    tl_ver = env.get('tilelang') or 'unknown'
    repo = env.get('operator_repo') or {}
    if isinstance(repo, dict) and repo.get('commit'):
        repo_tag = f"{repo.get('name', 'repo')}@{repo['commit']}"
        if repo.get('branch'):
            repo_tag += f" ({repo['branch']})"
        version_text = f"TileLang-MetaX {tl_ver} / {repo_tag}（适配沐曦 C500 算子库）" if backend == 'maca' else f"TileLang {tl_ver} / {repo_tag}"
    else:
        version_text = f"TileLang-MetaX {tl_ver}（适配沐曦 C500 算子库）" if backend == 'maca' else f"TileLang {tl_ver}"
    lines = [
        '# C500 算子调试诊断报告', '',
        f"- **结论**：{labels.get(verdict, verdict)}（`{verdict}`）",
        f"- **检出的 Bug**：{bug_summary}",
        f"- **版本**：{version_text}",
        f"- **后端 / 设备**：{backend} / {env.get('device') or 'unknown'}",
        f"- **算子源码**：`{(model.get('source') or {}).get('path') or run.get('source_path') or 'unknown'}`",
    ]
    if diagnosis.get('cross_run_divergence'):
        lines.append('- **跨运行核对**：普通版与插桩版输出不一致。')

    lines.extend(['', '## 检出的 Bug', '',
                  '| Bug 类型 |',
                  '|---|'])
    for bug in detected_bugs:
        lines.append('| ' + _cell(bug.get('name')) + ' |')
    if not detected_bugs:
        lines.append('| 无异常 |')

    lines.extend(['', '## 调试诊断指标覆盖清单', '',
                  '| 指标项 | 状态 |', '|---|---|'])
    bug_ids = {'6.3', '6.4', '6.5', '6.6', '6.7'}
    for entry in diagnosis['compliance_6_1_to_6_11']:
        st = entry['status']
        if entry['id'] in bug_ids:
            label = {'detected': '检出异常', 'available': '正常', 'not_collected': '本次未配置'}.get(st, st)
        else:
            label = {'available': '已采集', 'not_collected': '未采集'}.get(st, st)
        cells = (entry['name'], label)
        lines.append('| ' + ' | '.join(map(_cell, cells)) + ' |')
    return '\n'.join(lines) + '\n'
