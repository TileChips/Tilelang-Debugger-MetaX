"""Match anomalous logical coordinates to observed source write requests."""
import json


def nonoverlapping(shape, strides):
    """Sufficient proof, allowing transposes and padding; never assume bijection."""
    span = 1
    for stride, extent in sorted((s, n) for n, s in zip(shape, strides) if n > 1):
        if stride < span: return False
        span += (extent - 1) * stride
    return True


class Matcher:
    def __init__(self, summary, events, target, catalog):
        self.target = target
        self.points = [p for p in summary.get('points', []) if p['launch'] == target['launch'] and p['compile'] == target['compile']
                       and p['target']['parameter_hint'] == target['parameter']]
        self.reasons = []
        ids = {p['point'] for p in self.points}
        self.events = [r for r in events if r['launch'] == target['launch'] and r['compile'] == target['compile'] and r['point'] in ids]
        for p in self.points:
            spec = p['target']
            if spec['discovery'] != 'complete':
                self.reasons.extend(f"line {g['line']}: {g['reason']}" for g in spec['gaps'])
            if not p['bound']: self.reasons.append('writeback point inactive at frontend construction')
            binding = spec.get('binding', {})
            if binding.get('status') != 'exact' or binding.get('parameter') != target['parameter']:
                self.reasons.append('target Buffer identity unresolved')
            if p['coverage']['capture_integrity'] != 'complete': self.reasons.append('writeback records ' + p['coverage']['capture_integrity'])
        if sum(t['alias_group'] == target['alias_group'] for t in catalog) != 1:
            self.reasons.append('runtime parameters share target storage')
        if 'stride' in target and not nonoverlapping(target['shape'], target['stride']):
            self.reasons.append('target internal storage non-overlap is not proven')
        valid = []
        for r in self.events:
            # elem_offset is relative to the parameter pointer, which already
            # includes the tensor's runtime storage_offset. Only zero is proven.
            if r['parameter'] != target['parameter'] or r['shape'] != target['shape'] or r['dtype'] != target['dtype'] or r['memory_scope'] != 'global' or ('stride' in target and r['stride'] != target['stride']) or r.get('elem_offset', 0) != 0:
                self.reasons.append('writeback coordinate space differs from selected output')
            else: valid.append(r)
        self.events = valid
        self.reasons = sorted(set(self.reasons))

    def match(self, coordinates):
        candidates = []
        for row in self.events:
            if not row['active']: continue
            region = row['in_bounds_region'] if row['kind'] == 'copy' else list(zip(row['origin'], row['stop']))
            if len(region) != len(coordinates) or not all(a <= x < b and 0 <= x < n for x, (a, b), n in zip(coordinates, region, row['shape'])):
                continue
            candidates.append({k: row[k] for k in ('point', 'source', 'line', 'block', 'thread', 'visit', 'coordinates', 'ordinals', 'origin', 'extent', 'writer_kind')})
        ctas = sorted({tuple(r['block']) for r in candidates})
        kind = 'no_observed_writer' if not candidates else 'atomic_contributors' if any(r['writer_kind'] == 'atomic' for r in candidates) else 'unique_cta' if len(ctas) == 1 else 'multiple_ctas'
        coverage = 'not_collected' if not self.points else 'incomplete' if self.reasons else 'complete'
        return dict(status=kind if coverage == 'complete' else coverage, coverage=coverage,
                    reasons=self.reasons, writer_kind=kind, ctas=[list(c) for c in ctas], candidates=candidates,
                    semantics='source_write_requests; no final-writer or numerical-root-cause claim')

    def summary(self):
        return dict(coverage='not_collected' if not self.points else 'incomplete' if self.reasons else 'complete',
                    points=len(self.points), requests=len(self.events), reasons=self.reasons)


def load(capture, target, catalog, *, collected=False):
    # Only the verified run manifest can opt in; an extra sidecar is not evidence.
    if not collected: return None
    path = capture / 'writebacks.json'
    if not path.exists(): return None
    summary = json.loads(path.read_text(encoding='utf-8'))
    events = [json.loads(s) for s in (capture / 'writeback-events.jsonl').read_text(encoding='utf-8').splitlines()]
    return Matcher(summary, events, target, catalog)
