"""Protocol bit widths; safe to import without a GPU runtime."""

def canonical_dtype(dtype):
    """Name an equivalent encoding; never cast data or merge distinct FP8 formats.

    TileLang's NVIDIA e4m3 spelling and Torch's finite-only spelling use the
    same encoding. Keep frontend metadata and actual buffer types unchanged;
    normalize only at runtime/protocol comparison boundaries.
    """
    name = str(dtype)
    return {'float8_e4m3': 'float8_e4m3fn'}.get(name, name)


SAMPLE_WIDTH = {"bool": 1, "int32": 32, "int64": 64, "float16": 16, "bfloat16": 16, "float32": 32}
UNIFIED_WIDTH = {'bool': 1, 'int8': 8, 'uint8': 8, 'int16': 16, 'uint16': 16,
                 'int32': 32, 'uint32': 32, 'int64': 64, 'uint64': 64,
                 'float16': 16, 'bfloat16': 16, 'float32': 32, 'float64': 64,
                 'float8_e4m3fn': 8, 'float8_e5m2': 8}

# Raw host snapshots do not decode values or imply a device-print implementation.
SNAPSHOT_WIDTH = {**UNIFIED_WIDTH, 'float8_e4m3fn': 8, 'float8_e5m2': 8,
                  'float8_e4m3fnuz': 8, 'float8_e5m2fnuz': 8}
