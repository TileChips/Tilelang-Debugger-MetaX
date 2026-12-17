"""One official compile instrumentation session shared by read-only consumers."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_observers = ContextVar('tilelang_debugger_pass_observers', default=())


def available():
    try:
        from tilelang.instrumentation import PassInstrumentationTool, compile_pass_instrumentation
        from tilelang.ir import get_stmt_span
    except ImportError:
        return False
    return all(callable(v) for v in (PassInstrumentationTool, compile_pass_instrumentation, get_stmt_span))


def native_provenance():
    # Respect an explicitly disabled upstream source-span feature.
    return available() and os.environ.get('TILELANG_ENABLE_IR_SPAN', '1') == '1'


@contextmanager
def subscribe(callback):
    token = _observers.set((*_observers.get(), callback))
    try:
        yield
    finally:
        _observers.reset(token)


@contextmanager
def compilation():
    callbacks = _observers.get()
    if not callbacks:
        yield
        return
    from tilelang.instrumentation import PassInstrumentationTool, compile_pass_instrumentation
    from tvm.ir.instrument import pass_instrument

    class Tool(PassInstrumentationTool):
        def create_pass_instrument(self):
            @pass_instrument
            class Observer:
                def run_after_pass(self, mod, info):
                    for callback in callbacks:
                        callback(mod, str(info.name))
            return Observer()

    # An isolated session has deterministic ownership and preserves the enclosing
    # session on exit; upstream's default tools remain enabled.
    with compile_pass_instrumentation('tilelang-debugger', tools=[Tool()], reuse_existing=False):
        yield
