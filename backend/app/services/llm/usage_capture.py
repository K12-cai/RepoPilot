"""Request-local structured-model accounting; inactive during ordinary requests."""

from contextlib import contextmanager
from contextvars import ContextVar

_calls: ContextVar[list | None] = ContextVar("repopilot_structured_model_calls", default=None)


@contextmanager
def capture_structured_calls():
    calls = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def start_call(model):
    calls = _calls.get()
    if calls is None:
        return None
    record = {"model": model, "source": "unavailable", "status": "started"}
    calls.append(record)
    return record
