import math
import unittest
from tilelang_debugger.protocols.unified import value


class FP8Tests(unittest.TestCase):
    def test_specials_and_extremes(self):
        self.assertEqual(value(0x7e, 'float8_e4m3fn'), 448.0)
        self.assertTrue(math.isnan(value(0x7f, 'float8_e4m3fn')))
        self.assertEqual(value(0x7b, 'float8_e5m2'), 57344.0)
        self.assertEqual(value(0x7c, 'float8_e5m2'), math.inf)
        self.assertEqual(value(0xfc, 'float8_e5m2'), -math.inf)
        self.assertEqual(value(1, 'float8_e4m3fn'), 2 ** -9)
        self.assertEqual(value(1, 'float8_e5m2'), 2 ** -16)
        for dtype in ('float8_e4m3fn', 'float8_e5m2'):
            self.assertEqual(math.copysign(1, value(128, dtype)), -1)
            with self.assertRaises(ValueError):
                value(256, dtype)

    def test_every_byte_against_torch(self):
        import torch
        raw = torch.arange(256, dtype=torch.uint8)
        for dtype in ('float8_e4m3fn', 'float8_e5m2'):
            expected = raw.view(getattr(torch, dtype)).float().tolist()
            for bits, reference in enumerate(expected):
                actual = value(bits, dtype)
                if math.isnan(reference):
                    self.assertTrue(math.isnan(actual), (dtype, bits))
                else:
                    self.assertEqual(actual, reference, (dtype, bits))
                    self.assertEqual(math.copysign(1, actual), math.copysign(1, reference))


if __name__ == '__main__':
    unittest.main()
