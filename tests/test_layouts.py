import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import tempfile

from tilelang_debugger.compiler_analysis.capture import capture

from tilelang_debugger.compiler_analysis.expressions import evaluate
from tilelang_debugger.reporting.layouts import project, load


def axis(i): return dict(op='axis', axis=i, dtype='int32')
def constant(i): return dict(op='constant', value=i, dtype='int32')
def binary(op, a, b): return dict(op=op, args=[a, b], dtype='int32')


class LayoutTests(unittest.TestCase):
    def test_integer_semantics_and_swizzle(self):
        mapping = binary('bitwise_xor', axis(1), binary('FloorMod', axis(0), constant(4)))
        for i in range(8):
            for j in range(16): self.assertEqual(evaluate(mapping, [i, j]), j ^ (i % 4))
        self.assertEqual(evaluate(binary('FloorDiv', constant(-7), constant(3)), []), -3)
        self.assertEqual(evaluate(binary('Div', constant(-7), constant(3)), []), -2)
        self.assertEqual(evaluate(binary('Mod', constant(-7), constant(3)), []), -1)
        self.assertEqual(evaluate(binary('Add', constant(2**31-1), constant(1)), []), -2**31)

    def test_masks_bounds_and_budget(self):
        entry = dict(kind='shared', mapping_status='available', input_shape=[4, 4], mapping=[axis(0), axis(1)])
        request = dict(active=True, origin=[2, 2], extent=[4, 4], shape=[4, 4])
        before = copy.deepcopy(request)
        result = project(entry, request, limit=2)
        self.assertEqual((result['status'], result['in_bounds_elements'], result['excluded_elements'], result['omitted_elements']), ('partial', 4, 12, 2))
        self.assertEqual(request, before)
        self.assertEqual(project(entry, dict(request, active=False))['status'], 'masked')
        self.assertEqual(project(entry, dict(request, shape=[5, 4]))['status'], 'unavailable')
        self.assertEqual(project(entry, dict(request, extent=[0, 4]))['cells'], [])

    def test_unsupported_never_guessed(self):
        with self.assertRaises(ValueError): evaluate(dict(op='call', args=[constant(1)], dtype='int32'), [])
        select = dict(op='Select', args=[constant(1), constant(7), binary('FloorDiv', constant(0), constant(0))], dtype='int32')
        self.assertEqual(evaluate(select, []), 7)

    def test_unrequested_layout_files_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / 'layout').mkdir()
            (directory / 'layout/manifest.json').write_text('not trusted layout evidence')
            self.assertEqual(load(directory, enabled=False)['status'], 'not_collected')

    def test_pass_is_called_once_and_restored_even_on_failure(self):
        original_module, lowered_module = object(), object()
        calls = []
        def factory():
            def transform(mod):
                calls.append(mod)
                return lowered_module
            return transform
        fake = SimpleNamespace(transform=SimpleNamespace(LayoutInference=factory))
        with tempfile.TemporaryDirectory() as temp, patch.dict('sys.modules', tilelang=fake):
            with patch('tilelang_debugger.compiler_analysis.capture.snapshot', return_value=[]):
                with capture(Path(temp) / 'ok', {}, True):
                    self.assertIs(fake.transform.LayoutInference()(original_module), lowered_module)
            self.assertEqual(calls, [original_module])
            self.assertIs(fake.transform.LayoutInference, factory)
            with patch('tilelang_debugger.compiler_analysis.capture.snapshot', side_effect=ValueError('failed')):
                with self.assertRaises(ValueError):
                    with capture(Path(temp) / 'failed', {}, True): fake.transform.LayoutInference()(original_module)
            self.assertIs(fake.transform.LayoutInference, factory)


if __name__ == '__main__': unittest.main()
