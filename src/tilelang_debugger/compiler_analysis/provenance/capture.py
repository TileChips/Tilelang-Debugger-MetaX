"""Select upstream observation where available, with isolated legacy fallback."""
from contextlib import contextmanager
from ..observation import native_provenance


@contextmanager
def capture(directory, function, sources, points, enabled=False, bindings=None, source_map=None):
    if not enabled:
        yield None
        return
    if native_provenance():
        from .native import capture as implementation
        if source_map is None:
            source_map = dict(file='', anchors=[])
        with implementation(directory, function, sources, points, source_map) as state:
            yield state
    else:
        from .legacy import capture as implementation
        with implementation(directory, function, sources, points, True, bindings) as state:
            state.result['backend'] = 'legacy_markers'
            yield state
