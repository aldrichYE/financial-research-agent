"""Request-local correlation and cooperative cancellation for provider calls."""

from contextlib import contextmanager
from contextvars import ContextVar
import re


_REQUEST_ID = ContextVar("financial_rag_request_id", default=None)
_DISCONNECTED = ContextVar("financial_rag_disconnect", default=None)
REQUEST_ID_PATTERN = re.compile(r"[a-zA-Z0-9_.-]{1,80}")


class RequestDisconnected(Exception):
    """A disconnected client no longer needs work or an answer."""


@contextmanager
def request_scope(request_id=None, *, disconnected=None):
    tokens = []
    if request_id is not None:
        tokens.append((_REQUEST_ID, _REQUEST_ID.set(request_id)))
    if disconnected is not None:
        tokens.append((_DISCONNECTED, _DISCONNECTED.set(disconnected)))
    try:
        yield
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


def request_id_headers(request_id=None):
    value = request_id if request_id is not None else _REQUEST_ID.get()
    return {"X-Request-ID": value} if isinstance(value, str) and REQUEST_ID_PATTERN.fullmatch(value) else {}


def check_request_connected():
    if (disconnected := _DISCONNECTED.get()) is not None and disconnected.is_set():
        raise RequestDisconnected()


def wait_before_retry(delay, sleep):
    """Stop an abandoned request's backoff without changing non-HTTP callers."""
    disconnected = _DISCONNECTED.get()
    if disconnected is None:
        sleep(delay)
    elif disconnected.wait(delay):
        raise RequestDisconnected()
