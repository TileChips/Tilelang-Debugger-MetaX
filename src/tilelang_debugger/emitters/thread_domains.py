"""Keep the source-thread recording domain explicit through specialization.

The external predicate is intentionally opaque to TIR simplification. A plain
``threadIdx.x < source_threads`` can disappear before warp specialization adds
producer threads. CUDA sees this ordinary inline predicate after specialization.
It has no memory effects, barriers, or new lowering instructions.
"""

PRELUDE = r'''
#ifndef TILELYNX_SOURCE_THREAD_DOMAIN_V1
#define TILELYNX_SOURCE_THREAD_DOMAIN_V1
__device__ __forceinline__ bool tilelynx_source_thread_domain_v1(
    int x, int y, int z, int nx, int ny, int nz) {
  return x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz;
}
#endif
'''


def with_prelude(original=None):
    """Compose with a user's prelude without replacing it or evaluating twice."""
    return (original or '') + '\n' + PRELUDE


def predicate(coordinates, extents):
    from tvm import tirx
    return tirx.call_pure_extern('bool', 'tilelynx_source_thread_domain_v1',
                                *coordinates, *extents)
