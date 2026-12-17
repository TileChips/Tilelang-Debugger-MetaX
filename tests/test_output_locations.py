import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import shutil
import unittest
from unittest.mock import patch
import hashlib

from tilelang_debugger.output_analysis.compare import scan
from tilelang_debugger.output_analysis.tensors import reference, snapshot
from tilelang_debugger.output_analysis.targets import catalog, select
from tilelang_debugger.output_analysis.run import locate, list_targets
from tilelang_debugger.reporting.output import render


def tensor(values, shape=None, dtype='float32'):
    formats = {'float16': 'e', 'float32': 'f', 'float64': 'd', 'int64': 'q', 'uint64': 'Q', 'bool': '?'}
    return dict(shape=shape if shape is not None else [len(values)], dtype=dtype,
                raw=b''.join(struct.pack('<' + formats[dtype], value) for value in values))


def compare(actual, expected=None, **kwargs):
    rows = []
    result = scan(actual, expected, atol=kwargs.get('atol', 0), rtol=kwargs.get('rtol', 0), emit=rows.append)
    return result, rows


class OutputLocationTests(unittest.TestCase):
    def test_nonfinite_coordinates_and_bits(self):
        summary, rows = compare(tensor([0, math.nan, math.inf, -math.inf, 5, 6], [2, 3]))
        self.assertEqual(summary['outcome'], 'nonfinite_found')
        self.assertEqual([r['coordinates'] for r in rows], [[0, 1], [0, 2], [1, 0]])
        self.assertEqual([r['reason'] for r in rows], ['nan', 'posinf', 'neginf'])
        self.assertEqual(rows[1]['actual_bits'], '0x7f800000')
        self.assertIsNone(rows[0]['expected'])

    def test_reference_tolerance_and_special_values(self):
        actual = tensor([1.125, 1.25, math.nan, math.inf, -math.inf], dtype='float64')
        expected = reference(json.dumps(dict(shape=[5], dtype='float64', values=[1, 1, 'NaN', '+Inf', '+Inf'])))
        summary, rows = compare(actual, expected, atol=.125)
        self.assertEqual([r['index'] for r in rows], [1, 2, 4])
        self.assertEqual(summary['outcome'], 'mismatch')
        self.assertEqual(rows[0]['abs_error'], .25)
        self.assertIsNone(rows[1]['abs_error'])

    def test_integer_precision_bool_and_validation(self):
        actual = tensor([2**63 - 1], dtype='int64')
        expected = reference(json.dumps(dict(shape=[1], dtype='int64', values=[2**63 - 2])))
        summary, rows = compare(actual, expected)
        self.assertEqual(rows[0]['abs_error'], 1)
        self.assertEqual(rows[0]['actual'], 2**63 - 1)
        with self.assertRaises(ValueError): compare(actual, expected, atol=1)
        unsigned = tensor([2**64 - 1], dtype='uint64')
        self.assertEqual(compare(unsigned)[0]['outcome'], 'no_nonfinite_found')
        self.assertEqual(compare(tensor([True], dtype='bool'), dict(shape=[1], dtype='bool', values=[False]))[1][0]['abs_error'], 1)

    def test_bfloat16_and_float16(self):
        actual = dict(shape=[3], dtype='bfloat16', raw=bytes.fromhex('803f807fc07f'))
        self.assertEqual([r['index'] for r in compare(actual)[1]], [1, 2])
        self.assertEqual(compare(tensor([math.inf], dtype='float16'))[1][0]['actual'], '+Inf')

    def test_empty_scalar_and_finite_outcomes(self):
        self.assertEqual(compare(tensor([], [0, 3]))[0]['outcome'], 'empty')
        self.assertEqual(compare(tensor([math.nan], []))[1][0]['coordinates'], [])
        result, rows = compare(tensor([1, 2]))
        self.assertEqual(result['outcome'], 'no_nonfinite_found')
        self.assertNotIn('matched', result)
        self.assertEqual(rows, [])

    def test_exact_shape_and_reference_format(self):
        for data in [dict(shape=[2], dtype='float32', values=[1]), dict(shape=[1], dtype='int64', values=[True]),
                     dict(shape=[1], dtype='uint64', values=[2**64]), dict(shape=[1], dtype='float32', values=['wrong'])]:
            with self.assertRaises(ValueError): reference(json.dumps(data))
        with self.assertRaises(ValueError): reference('{"shape":[1],"dtype":"float32","values":[NaN]}')
        with self.assertRaises(ValueError): compare(tensor([1], [1, 1]), dict(shape=[1], dtype='float32', values=[1]))
        with self.assertRaises(ValueError): compare(tensor([1]), atol=1)
        with self.assertRaises(ValueError): compare(tensor([1]), rtol=math.nan)

    def test_float64_overflow_does_not_match_inf_to_inf_threshold(self):
        expected = dict(shape=[1], dtype='float64', values=[-1.7e308])
        result, rows = compare(tensor([1.7e308], dtype='float64'), expected, rtol=1.5)
        self.assertEqual(result['anomalies'], 1)
        self.assertEqual(rows[0]['abs_error'], '+Inf')
        self.assertEqual(rows[0]['relative_error'], 2.0)

    def test_preview_cap_does_not_drop_errors(self):
        summary, rows = compare(tensor([math.nan] * 105))
        self.assertEqual((summary['anomalies'], len(rows), len(summary['preview'])), (105, 105, 100))

    def fixture(self, root):
        def save(file, data):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(data), encoding='utf-8')
        save(root/'run.json', dict(schema='source-unified-v3', status='partial', sanitizer=None, run_id='example'))
        parameters = [dict(name='out', kind='tensor'), dict(name='size', kind='scalar'), dict(name='inplace', kind='tensor')]
        # Nontrivial roles: output parameter 0 is stored last, scalar parameter 1 first.
        save(root/'baseline/execution.json', dict(compiles=[dict(compile=0,parameters=parameters,outputs=[0])],
                                                launches=[dict(launch=0,compile=0)]))
        folder=root/'baseline/launches/0';folder.mkdir(parents=True)
        items=[dict(kind='scalar',dtype='int',value=2)]
        for slot, values in ((1,[1,math.nan,3,4]), (2,[1,2,3,math.inf])):
            raw=tensor(values)['raw'];(folder/f'after-{slot}.bin').write_bytes(raw)
            items.append(dict(kind='tensor',shape=[2,2],stride=[3,1],storage_offset=2,dtype='float32',alias_group=slot-1,
                              file=f'after-{slot}.bin',sha256=hashlib.sha256(raw).hexdigest()))
        save(folder/'after.json',items)

    def test_target_roles_strided_snapshot_and_inplace(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.fixture(root)
            targets=catalog(root,0)
            self.assertEqual(select(targets,'output:0')['parameter'],0)
            self.assertEqual(select(targets,'parameter:2')['snapshot'],1)
            actual=snapshot(root,select(targets,'parameter:2'))
            self.assertEqual(compare(actual)[1][0]['coordinates'],[0,1])
            with self.assertRaises(ValueError):select(targets,'parameter:1')
            with self.assertRaises(ValueError):catalog(root,1)
            (root/'baseline/launches/0/after-1.bin').write_bytes(b'bad')
            with self.assertRaises(ValueError):snapshot(root,select(targets,'parameter:2'))

    def test_new_capture_locates_instrumented_output_not_baseline(self):
        with tempfile.TemporaryDirectory() as directory, patch('tilelang_debugger.output_analysis.run.verify'):
            root = Path(directory); capture = root / 'capture'; self.fixture(capture)
            shutil.copytree(capture / 'baseline', capture / 'instrumented')
            state = json.loads((capture / 'run.json').read_text()); state['cross_run'] = {'schema': 1}
            (capture / 'run.json').write_text(json.dumps(state))
            folder = capture / 'instrumented/launches/0'
            raw = tensor([math.nan, 2, 3, 4])['raw']
            (folder / 'after-2.bin').write_bytes(raw)
            metadata = json.loads((folder / 'after.json').read_text())
            metadata[2]['sha256'] = hashlib.sha256(raw).hexdigest()
            (folder / 'after.json').write_text(json.dumps(metadata))
            result = locate(capture, root / 'result', launch=0, target='output:0')
            self.assertEqual(result['preview'][0]['coordinates'], [0, 0])

    def test_orchestration_and_failures(self):
        with tempfile.TemporaryDirectory() as directory, patch('tilelang_debugger.output_analysis.run.verify') as verify:
            root=Path(directory);capture=root/'capture';self.fixture(capture)
            listed=list_targets(capture,0)
            self.assertEqual(len(listed['targets']),2)
            result=locate(capture,root/'result',launch=0,target='output:0')
            verify.assert_called_with(capture,None)
            self.assertEqual(result['capture_integrity'],'partial')
            self.assertTrue(result['snapshot_complete'])
            self.assertEqual(result['cta_attribution'],'not_analyzed')
            rows=[json.loads(line) for line in (root/'result/errors.jsonl').read_text().splitlines()]
            self.assertEqual((rows[0]['coordinates'],rows[0]['parameter'],rows[0]['launch']),([1,1],0,0))
            self.assertNotIn('block',rows[0])
            self.assertTrue((root/'result/report.html').exists())
            with self.assertRaises(FileExistsError):locate(capture,root/'result',launch=0,target='output:0')
            with self.assertRaises(ValueError):locate(capture,capture/'result',launch=0,target='output:0')
            ref=root/'ref.json';ref.write_text(json.dumps(dict(shape=[2,2],dtype='float64',values=[1,2,3,'+Inf'])))
            matched=locate(capture,root/'matched',launch=0,target='output:0',reference=ref)
            self.assertEqual(matched['outcome'],'matched')
            with self.assertRaises(ValueError):locate(capture,root/'failed',launch=0,target='output:0',atol=-1)
            self.assertEqual(json.loads((root/'failed/location.json').read_text())['status'],'failed')
            verify.side_effect=ValueError('corrupt evidence')
            with self.assertRaisesRegex(ValueError,'corrupt'):locate(capture,root/'corrupt',launch=0,target='output:0')
            self.assertFalse((root/'corrupt').exists())

    def test_launch_selection_keeps_same_parameter_separate(self):
        with tempfile.TemporaryDirectory() as directory, patch('tilelang_debugger.output_analysis.run.verify'):
            root=Path(directory);capture=root/'capture';self.fixture(capture)
            execution=capture/'baseline/execution.json'
            data=json.loads(execution.read_text());data['launches'].append(dict(launch=1,compile=0))
            execution.write_text(json.dumps(data))
            source=capture/'baseline/launches/0';second=capture/'baseline/launches/1'
            shutil.copytree(source,second)
            raw=tensor([math.nan,2,3,4])['raw'];(second/'after-2.bin').write_bytes(raw)
            metadata=json.loads((second/'after.json').read_text())
            metadata[2]['sha256']=hashlib.sha256(raw).hexdigest()
            (second/'after.json').write_text(json.dumps(metadata))
            result=locate(capture,root/'result',launch=1,target='output:0')
            self.assertEqual(result['target']['launch'],1)
            self.assertEqual(result['preview'][0]['coordinates'],[0,0])
            row=json.loads((root/'result/errors.jsonl').read_text())
            self.assertEqual(row['launch'],1)

    def test_html_escape_exact_integer_and_no_gpu_import(self):
        result,_=compare(tensor([2**63-1],dtype='int64'),dict(shape=[1],dtype='int64',values=[0]))
        result.update(target=dict(id='parameter:0',name='<script>alert(1)</script>',launch=0,compile=0,output_id=None,shape=[1],dtype='int64'),run_id='r',capture_integrity='passed')
        document=render(result)
        self.assertNotIn('<script>',document)
        self.assertIn(str(2**63-1),document)
        subprocess.run([sys.executable,'-c',"from tilelang_debugger.output_analysis.run import locate; import sys; assert not {'torch','tilelang','tvm'} & sys.modules.keys()"],check=True)


if __name__=='__main__':unittest.main()
