"""Cross-run observations, separate from per-run capture evidence."""
import json


def compare_samples(baseline, instrumented):
    """Compare aligned launch snapshots without declaring numerical correctness."""
    if len(baseline) != len(instrumented):
        raise ValueError('snapshot launch counts differ')
    differences = []
    for launch, (left, right) in enumerate(zip(baseline, instrumented)):
        for phase, xs, ys in zip(('before', 'after'), left, right):
            if len(xs) != len(ys):
                raise ValueError('cross-run snapshot cardinality differs')
            for slot, (x, y) in enumerate(zip(xs, ys)):
                content = {'sha256', 'value', 'bits'}
                if {k: v for k, v in x.items() if k not in content} != {k: v for k, v in y.items() if k not in content}:
                    raise ValueError('cross-run tensor structure or alias relationships differ')
                if x != y:
                    differences.append(dict(launch=launch, phase=phase, slot=slot,
                        baseline={k: v for k, v in x.items() if k in content},
                        instrumented={k: v for k, v in y.items() if k in content}))
    inputs_equal = not any(d['phase'] == 'before' for d in differences)
    after_equal = not any(d['phase'] == 'after' for d in differences)
    return dict(schema=1, status='different' if differences else 'identical',
                inputs_equal=inputs_equal, post_launch_equal=after_equal,
                insertion_effect='unresolved' if differences else 'no_difference_observed',
                differences=differences)


def snapshot_mode(capture):
    """Legacy captures required equality; new analyses use the printed execution."""
    path = capture / 'run.json'
    run = json.loads(path.read_text()) if path.exists() else {}
    return 'instrumented' if 'cross_run' in run else 'baseline'


def validate_summary(run, comparison):
    if 'cross_run' in run:
        if run['cross_run'] != comparison:
            raise ValueError('saved cross-run comparison differs from snapshots')
    elif comparison['status'] != 'identical':
        raise ValueError('legacy capture requires equal snapshots')
    if run.get('inputs_equal') != comparison['inputs_equal'] or run.get('outputs_bitwise_equal') != comparison['post_launch_equal']:
        raise ValueError('cross-run equality flags differ from snapshots')
