"""Whole-grid access validation by reusing the single-CTA packet validator."""
import copy
import itertools
import math


def blocks(point):
    if type(point['threads']) is not int or point['threads'] <= 0:
        raise ValueError('invalid frontend thread domain')
    if point['block'] != 'all':
        return [tuple(point['block'])]
    grid = point['grid']
    if len(grid) != 3 or any(type(n) is not int or n <= 0 for n in grid):
        raise ValueError('invalid whole-grid domain')
    if math.prod(grid) * point['threads'] > point['budget']:
        raise ValueError('budget cannot fit whole-grid end packets')
    return itertools.product(*(range(n) for n in grid))


def parse_domains(log, points, *, launch, compile_id, parse_single):
    specs = {p['id']: p for p in points}
    domains = {p['id']: set(blocks(p)) for p in points}
    logs = {}
    count = 0
    for line in log.splitlines():
        if 'TLDBG' not in line: continue
        count += 1
        if count > min(p['budget'] for p in points):
            raise ValueError('event budget exceeded across CTA domains')
        fields = line.split('|')
        if len(fields) < 14 or fields[0] != 'TLDBG3' or fields[1] not in specs:
            raise ValueError('unknown/malformed whole-grid packet')
        try: block = tuple(int(v) for v in fields[3:6])
        except ValueError as exc: raise ValueError('invalid CTA packet coordinate') from exc
        if block not in domains[fields[1]]:
            raise ValueError('event block outside root domain')
        logs.setdefault(block, []).append(line)
    records, states = [], {p['id']: [] for p in points}
    for block in sorted(set().union(*domains.values())):
        selected = [copy.deepcopy(p) for p in points if block in domains[p['id']]]
        for p in selected: p['block'] = list(block)
        rows, coverage = parse_single('\n'.join(logs.get(block, [])), selected, launch=launch, compile_id=compile_id)
        records.extend(rows)
        for pid, state in coverage.items(): states[pid].append(dict(block=list(block), **state))
    merged = {}
    for pid, parts in states.items():
        if specs[pid]['block'] != 'all':
            merged[pid] = {k: v for k, v in parts[0].items() if k != 'block'}
            continue
        status = 'incomplete' if any(p['capture_integrity'] == 'incomplete' for p in parts) else 'truncated' if any(p['capture_integrity'] == 'truncated' for p in parts) else 'complete'
        attempts = sum(p['attempted_visits'] for p in parts)
        merged[pid] = dict(capture_integrity=status, attempted_visits=attempts,
                           emitted_visits=sum(p['emitted_visits'] for p in parts),
                           counter_overflow=any(p['counter_overflow'] for p in parts),
                           point_execution='observed' if attempts else 'no_selected_visit',
                           build_status='active' if specs[pid]['bound'] else 'inactive_at_build',
                           execution_coverage='all_cta_source_requests' if status == 'complete' else status,
                           blocks=parts)
    return records, merged
