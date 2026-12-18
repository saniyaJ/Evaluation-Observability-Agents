"""
Observability
-------------
The ONLY file that knows about Langfuse. Every other file calls the small functions
below and never imports Langfuse itself, so tracing can be switched off (or removed)
in one place.

  init_tracing()      start the Langfuse client once (call at API start-up)
  get_handler()       a fresh LangChain callback handler for ONE request, or None
  get_callbacks()     the same thing as a list, ready for config={"callbacks": ...}
  flush_tracing()     send anything still waiting (call at API shutdown)
  tracing_enabled()   True only when tracing is switched on AND both keys are present
  trace_request()     context manager: one customer message = one trace (root of everything)
  observed()          decorator: shows a plain function (not a LangChain tool) as its own step

Tracing is OFF (and does nothing, silently) when:
  - LANGFUSE_TRACING_ENABLED is 0 / false / no / off  (the tests set this), or
  - LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is missing, or
  - Langfuse failed to start (the error is logged once; the app keeps working).

Tracing can never break a customer reply: every function here catches its own errors.

Environment (read from .env):
  LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
  LANGFUSE_HOST                  the Cloud region address (LANGFUSE_BASE_URL on newer SDKs)
  LANGFUSE_TRACING_ENVIRONMENT   optional: dev / test / prod
  LANGFUSE_RELEASE               optional: a version label
  LANGFUSE_TRACING_ENABLED       optional: false to switch tracing off
"""
import functools
import logging
import os
import threading
from contextlib import ExitStack, contextmanager

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_OFF_VALUES = {"0", "false", "no", "off"}

_lock = threading.Lock()
_client = None       # the one Langfuse client for this process
_failed = False      # set when Langfuse could not start, so we do not retry on every request


def tracing_enabled() -> bool:
    """True only when the switch is on and both keys are present.
    Read from the environment on every call, so tests can flip it."""
    if _failed:
        return False
    switch = os.getenv("LANGFUSE_TRACING_ENABLED", "true").strip().lower()
    if switch in _OFF_VALUES:
        return False
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def init_tracing(check_connection: bool = False):
    """Start the Langfuse client once and return it, or None when tracing is off.

    Safe to call many times. With check_connection=True it also asks Langfuse Cloud
    whether the keys are accepted and logs a warning if not (one network call; use it
    at start-up while you are setting things up, not on every request)."""
    global _client, _failed
    if not tracing_enabled():
        return None
    with _lock:
        if _client is None:
            try:
                from langfuse import get_client  # imported here: nothing loads when tracing is off
                _client = get_client()
            except Exception:
                logger.exception("Langfuse could not start; tracing is switched off for this run")
                _failed = True
                return None
            if check_connection:
                try:
                    if not _client.auth_check():
                        logger.warning("Langfuse rejected the keys; traces will not arrive")
                except Exception:
                    logger.exception("Langfuse connection check failed")
    return _client


def get_handler():
    """A NEW callback handler for one request, or None when tracing is off.
    Make one per request, never share one between requests."""
    if init_tracing() is None:
        return None
    try:
        from langfuse.langchain import CallbackHandler
        return CallbackHandler()
    except Exception:
        logger.exception("Could not create the Langfuse handler; this request is not traced")
        return None


def get_callbacks() -> list:
    """[handler] when tracing is on, [] when it is off. Use as config={"callbacks": get_callbacks()}."""
    handler = get_handler()
    return [handler] if handler is not None else []


def flush_tracing() -> None:
    """Send events that are still waiting. Call when the app stops, otherwise the
    last few traces can be lost (Langfuse sends in batches in the background)."""
    if _client is None:
        return
    try:
        _client.flush()
    except Exception:
        logger.exception("Langfuse flush failed")


# --------------------------------------------------------------------------
# Warning signals: things that worked but deserve a look
# --------------------------------------------------------------------------
# A tool that notices a problem adds a list "warnings" (built with make_warning) to its JSON result.
# The trace records what every tool returned, so the warning shows on that tool's own step. The agent
# loop removes "warnings" before the model sees the result. Nothing else needs to know about it.
def make_warning(code: str, message: str, detail: dict | None = None) -> dict:
    """One warning signal.

        code     a stable id to search for, e.g. "item_not_in_order"
        message  what happened, in words (fixed text: no customer words)
        detail   evidence for you: free-form, must be JSON-friendly
    """
    return {"code": code, "message": message, "detail": dict(detail or {})}


# --------------------------------------------------------------------------
# One request = one trace
# --------------------------------------------------------------------------
class _NoopTrace:
    """What trace_request() gives you when tracing is off: same methods, all do nothing."""

    def __init__(self):
        self.callbacks = []

    def set_output(self, output):
        pass

    def set_metadata(self, metadata):
        pass

    def score(self, name, value, comment=None):
        pass


class _LiveTrace:
    """A live trace. Every method swallows its own errors: tracing must never break a reply."""

    def __init__(self, span, callbacks):
        self._span = span
        self.callbacks = callbacks      # put this in config={"callbacks": ...} for the graph run

    def set_output(self, output):
        """What the customer was told. It becomes the output of the whole trace."""
        try:
            self._span.update(output=output)
        except Exception:
            logger.exception("Langfuse: could not set the trace output")

    def set_metadata(self, metadata: dict):
        """Extra facts shown on the trace (route, order id, ticket id ...)."""
        try:
            self._span.update(metadata=metadata)
        except Exception:
            logger.exception("Langfuse: could not set the trace metadata")

    def score(self, name: str, value, comment: str | None = None):
        """Attach a score: True/False -> yes/no, a string -> a category, a number -> a number."""
        try:
            if isinstance(value, bool):
                value, data_type = float(value), "BOOLEAN"
            elif isinstance(value, str):
                data_type = "CATEGORICAL"
            else:
                value, data_type = float(value), "NUMERIC"
            self._span.score_trace(name=name, value=value, data_type=data_type, comment=comment)
        except Exception:
            logger.exception("Langfuse: could not record the score %s", name)


@contextmanager
def trace_request(name: str, *, session_id: str | None = None, input=None, tags: list | None = None):
    """Wrap ONE customer message. Everything that runs inside (graph nodes, model calls,
    tools) is nested under this trace, and the session id groups a whole conversation.

        with trace_request("support-chat", session_id=thread_id, input=message) as trace:
            state = graph.invoke(..., config={"callbacks": trace.callbacks})
            trace.set_output(state["reply"])

    With tracing off (or if Langfuse breaks) you still get a working `trace` whose methods
    do nothing, and the code inside the `with` runs exactly the same. Errors raised
    INSIDE the block are never hidden: they propagate (and are marked on the trace)."""
    stack = ExitStack()
    trace = _NoopTrace()
    try:
        if init_tracing() is not None:
            from langfuse import get_client, propagate_attributes
            span = stack.enter_context(
                get_client().start_as_current_observation(as_type="span", name=name, input=input)
            )
            stack.enter_context(propagate_attributes(session_id=session_id, tags=tags, trace_name=name))
            trace = _LiveTrace(span, get_callbacks())   # created inside the trace, so it joins it
    except Exception:
        logger.exception("Could not start the trace; this request runs untraced")
        try:
            stack.close()
        except Exception:
            pass
        stack, trace = ExitStack(), _NoopTrace()
    with stack:
        yield trace


# --------------------------------------------------------------------------
# Show a plain function as its own step in the trace
# --------------------------------------------------------------------------
def observed(name: str | None = None, as_type: str = "span"):
    """Decorator for ordinary functions that LangChain does not run for you
    (for example create_ticket). With tracing off the function is called as is.
    Tracing is decided at CALL time, so switching it on or off never needs a re-import."""

    def decorator(func):
        traced = None

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal traced
            if init_tracing() is None:
                return func(*args, **kwargs)
            if traced is None:
                try:
                    from langfuse import observe
                    traced = observe(name=name or func.__name__, as_type=as_type)(func)
                except Exception:
                    logger.exception("Could not trace %s; calling it untraced", func.__name__)
                    return func(*args, **kwargs)
            return traced(*args, **kwargs)

        return wrapper

    return decorator
