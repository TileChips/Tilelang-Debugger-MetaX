"""Frontend target binding and deterministic writeback evidence derivation."""


def verify_static(points, planned):
    """Runtime fields may grow; source identity/selection fields may not change."""
    expected = {p['id']: p for p in planned if 'writeback' in p}
    for point in points:
        if point['id'] not in expected:
            if 'writeback' in point: raise ValueError('unplanned compiled writeback point')
            continue
        source = expected[point['id']]
        for key, value in source.items():
            actual = point.get(key)
            if key == 'writeback' and isinstance(actual, dict):
                actual = {k: v for k, v in actual.items() if k != 'binding'}
            if actual != value:
                raise ValueError(f'compiled writeback source field differs: {point["id"]}.{key}')


def bind(points, buffers, prim_func):
    import tvm
    from tvm import tirx
    def same(a, b):
        return (a.data.same_as(b.data) and a.dtype == b.dtype and a.scope() == b.scope()
                and all(tvm.ir.structural_equal(getattr(a, k), getattr(b, k)) for k in ('shape', 'strides', 'elem_offset')))
    for p in points:
        if 'writeback' not in p: continue
        target = p['writeback']
        buffer = buffers.get(p['id'])
        matches = [i for i, param in enumerate(prim_func.params)
                   if param in prim_func.buffer_map and isinstance(buffer, tirx.Buffer) and same(buffer, prim_func.buffer_map[param])]
        target['binding'] = dict(status='exact' if len(matches) == 1 and matches[0] == target['parameter_hint'] else 'unresolved',
                                 parameter=matches[0] if len(matches) == 1 else None)


def derive(records, contracts, coverage):
    from ..protocols.access import report
    _, accesses = report(records, contracts, coverage)
    points = {(c['launch'], p['id']): (c, p) for c in contracts for p in c['points'] if 'writeback' in p}
    summaries, events = [], []
    for (launch, pid), (contract, p) in sorted(points.items()):
        target = p['writeback']
        summaries.append(dict(launch=launch, compile=contract['compile'], point=pid, line=p['line'],
                              source=p['source_path'], target=target, bound=p['bound'],
                              access=p.get('access'), coverage=coverage[str(launch)][pid]))
    for row in accesses:
        key = row['launch'], row['point']
        if key not in points: continue
        p = points[key][1]
        events.append(dict(row, parameter=p['writeback']['binding']['parameter'],
                           writer_kind='atomic' if row['kind'] == 'atomic' else 'store'))
    return dict(schema='writeback-requests-v1', semantics='source_write_request_not_completion', points=summaries), events


def save_capture(folder, records, contracts, coverage):
    from ..capture import save_json
    from ..records import write_records
    summary, events = derive(records, contracts, coverage)
    save_json(folder / 'writebacks.json', summary)
    write_records(folder / 'writeback-events.jsonl', events)


def verify_capture(folder, records, contracts, coverage):
    import json
    summary, events = derive(records, contracts, coverage)
    saved = json.loads((folder / 'writebacks.json').read_text(encoding='utf-8'))
    rows = [json.loads(s) for s in (folder / 'writeback-events.jsonl').read_text(encoding='utf-8').splitlines()]
    if saved != summary or rows != events:
        raise ValueError('writeback evidence differs from validated access records')
