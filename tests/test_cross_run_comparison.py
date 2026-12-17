"""Cross-run variability must not become forged capture or reference evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from tilelang_debugger.runtime.comparison import compare_samples, validate_summary, snapshot_mode


class CrossRunTests(unittest.TestCase):
    def pair(self):
        value = dict(kind='tensor', dtype='float32', shape=[1], stride=[1], alias_group=0,
                     storage_offset=0, storage_bytes=4, bytes=4, file='before-0.bin', sha256='a')
        left = [[[value], [dict(value, file='after-0.bin')]]]
        return left, copy.deepcopy(left)

    def test_data_difference_is_explicit_and_not_a_numerical_verdict(self):
        a, b = self.pair()
        b[0][0][0]['sha256'] = 'b'
        comparison = compare_samples(a, b)
        self.assertEqual(comparison['status'], 'different')
        self.assertFalse(comparison['inputs_equal'])
        self.assertTrue(comparison['post_launch_equal'])
        self.assertEqual(comparison['insertion_effect'], 'unresolved')
        self.assertNotIn('numerical_status', comparison)
        run = dict(cross_run=comparison, inputs_equal=False, outputs_bitwise_equal=True)
        validate_summary(run, comparison)
        with self.assertRaisesRegex(ValueError, 'equality flags'):
            validate_summary(dict(run, inputs_equal=True), comparison)
        changed = copy.deepcopy(run)
        changed['cross_run']['differences'] = []
        with self.assertRaisesRegex(ValueError, 'saved cross-run'):
            validate_summary(changed, comparison)

    def test_legacy_equality_and_alias_integrity_are_preserved(self):
        a, b = self.pair()
        equal = compare_samples(a, b)
        validate_summary(dict(inputs_equal=True, outputs_bitwise_equal=True), equal)
        b[0][1][0]['sha256'] = 'c'
        with self.assertRaisesRegex(ValueError, 'legacy'):
            validate_summary(dict(inputs_equal=True, outputs_bitwise_equal=True), compare_samples(a, b))
        b[0][0][0]['alias_group'] = 1
        with self.assertRaisesRegex(ValueError, 'alias'):
            compare_samples(a, b)

    def test_new_analysis_uses_actual_printed_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'run.json').write_text('{}')
            self.assertEqual(snapshot_mode(root), 'baseline')
            (root / 'run.json').write_text(json.dumps(dict(cross_run=dict(schema=1))))
            self.assertEqual(snapshot_mode(root), 'instrumented')


if __name__ == '__main__':
    unittest.main()
