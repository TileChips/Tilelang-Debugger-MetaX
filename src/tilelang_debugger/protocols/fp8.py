"""Decode NVIDIA FP8 byte formats while preserving signed zero and specials."""
import math


def decode(bits, dtype):
    if dtype == 'float8_e4m3fn':
        mantissa_bits, bias, exponent_mask = 3, 7, 15
    elif dtype == 'float8_e5m2':
        mantissa_bits, bias, exponent_mask = 2, 15, 31
    else:
        raise ValueError('Unsupported FP8 format')
    exponent = (bits >> mantissa_bits) & exponent_mask
    fraction = bits & ((1 << mantissa_bits) - 1)
    if exponent == exponent_mask:
        if dtype == 'float8_e5m2':
            result = math.nan if fraction else math.inf
            return math.copysign(result, -1 if bits & 128 else 1)
        if fraction == 7:
            return math.nan
    magnitude = math.ldexp(fraction / (1 << mantissa_bits), 1 - bias) if exponent == 0 else math.ldexp(
        1 + fraction / (1 << mantissa_bits), exponent - bias)
    return math.copysign(magnitude, -1 if bits & 128 else 1)
