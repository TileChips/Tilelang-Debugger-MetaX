"""Printed-IR locations must be explicit and unambiguous."""
import unittest
from tilelang_debugger.reporting.ir_lines import Index


class IRLinesTest(unittest.TestCase):
    def test_native_parameter_and_block_buffer_declarations(self):
        index = Index('''def kernel(a_handle):
    a = T.match_buffer(a_handle, (8, 16), strides=(16, 1))
    x = T.sblock_alloc_buffer((8, 16), scope="shared.dyn")
    T.copy(a[0, 0], x[0, 0])
''')
        fragment = ('a = T.Buffer((8, 16), strides=(16, 1))\n'
                    'x = T.Buffer((8, 16), scope="shared.dyn")\nT.copy(a[0, 0], x[0, 0])')
        self.assertEqual(index.locate(fragment), {4})
        self.assertEqual(index.locate(fragment.replace('strides=(16, 1)', 'strides=(17, 1)')), set())
        self.assertEqual(index.locate(fragment.replace('(8, 16)', '(4, 16)')), set())
        repeated = Index(index.text + '    T.copy(a[0, 0], x[0, 0])\n')
        self.assertEqual(repeated.locate(fragment), set())

    def test_annotations_and_dotted_pipeline_keywords(self):
        index = Index('''# tldbg_source_id="s1"
def kernel():
    T.copy(a, b, tldbg_source_id="s1", tl.pipeline_mbar_phase_expr=k // 3)
    T.copy(b, c, tldbg_source_id="s2")
''')
        self.assertIsNone(index.error)
        self.assertEqual(index.marked(source_id='s1'), {3})
        self.assertIn('tl.pipeline_mbar_phase_expr', index.document()['text'])

    def test_explicit_and_concise_regions(self):
        index = Index('''def kernel():
    with T.attr("op0", "tldbg.source_op", "op0"):
        a[i] = b[i]
    if active:
        T.attr("op1", "tldbg.source_op", "op1")
        c[i] = a[i]
        d[i] = c[i]
    T.print(d)
''')
        self.assertEqual(index.marked(region_ids={'op0'}), {2, 3})
        self.assertEqual(index.marked(region_ids={'op1'}), {5, 6, 7})

    def test_aliases_preserve_view_shape_and_offset(self):
        index = Index('''def kernel():
    a = T.alloc_buffer((128,), scope="shared.dyn")
    a_1 = T.decl_buffer((128,), data=a.data, scope="shared.dyn")
    b = T.decl_buffer((128,), data=ptr)
    a_1[i] = b[i]
''')
        fragment = 'a = T.Buffer((128,), scope="shared.dyn")\nb = T.Buffer((128,), data=ptr)\na[i] = b[i]'
        self.assertEqual(index.locate(fragment), {5})
        self.assertEqual(index.locate(fragment.replace('(128,)', '(64,)')), set())
        self.assertEqual(index.locate(fragment.replace('data=ptr', 'data=ptr, elem_offset=1')), set())

    def test_tma_handle_and_data_attribute(self):
        index = Index('''def kernel():
    x = T.alloc_buffer((128,), scope="shared.dyn")
    T.tma_load(T.tvm_access_ptr(T.type_annotation("float32"), x.data, 0, 128, 2), a)
''')
        fragment = 'x = T.handle("float32", "shared.dyn")\nT.tma_load(T.tvm_access_ptr(T.type_annotation("float32"), x, 0, 128, 2), a)'
        self.assertEqual(index.locate(fragment), {3})

    def test_ambiguous_and_similar_names_stay_unlocated(self):
        self.assertEqual(Index('a[i] = b[i]\na[i] = b[i]').locate('a[i] = b[i]'), set())
        self.assertEqual(Index('a_1[i] = b[i]').locate('a[i] = b[i]'), set())

    def test_metadata_and_reference_identity(self):
        index = Index('metadata = tvm.ir.load_json("""{\n}\n""")\n# __tldb_op000001_v\na = "__tldb_op000001_v"\n__tldb_op000001_v0 = 0\n')
        self.assertEqual(index.metadata_lines, {1, 2, 3})
        self.assertEqual(index.references({'__tldb_op000001_'}), {6})

    def test_unsupported_text_still_available(self):
        index = Index('not python @@@')
        self.assertTrue(index.error)
        self.assertEqual(index.document()['text'], 'not python @@@')
        self.assertEqual(index.marked(source_id='s1'), set())


if __name__ == '__main__':
    unittest.main()
