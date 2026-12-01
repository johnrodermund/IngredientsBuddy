"""Optional LangSmith tracing of every LLM call (off unless the LangSmith settings are present).

Tracing turns on only when LANGSMITH_TRACING=true and LANGSMITH_API_KEY is set (LANGSMITH_PROJECT
names the project, "ingredientsbuddy" when unset; LANGSMITH_ENDPOINT the server). Otherwise nothing here creates a LangSmith client
or opens a connection: `wrap_openai` / `wrap_anthropic` return the SDK client untouched and `traced`
calls the function directly.

When on, LangSmith's own wrappers trace each OpenAI Responses / Claude Messages call (model, token
counts, latency, errors) and `traced` groups them under a parent run (one scan, one research).
LANGSMITH_HIDE_INPUTS / LANGSMITH_HIDE_OUTPUTS=true keep prompt and answer text out of LangSmith;
the LangSmith client reads them itself.

Tracing never breaks a request: setting it up is guarded here, and LangSmith posts runs from a
background thread that logs, rather than raises, its own failures.
"""

import atexit
import functools
import logging
import os
from collections.abc import Callable
from typing import Any, TypeVar

log = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])
_TRUE = ("1", "true", "yes", "on")
_WRAPPED = "_ib_langsmith_wrapped"
# Runs land in this LangSmith project unless LANGSMITH_PROJECT names another (LangSmith's own default is "default").
DEFAULT_PROJECT = "ingredientsbuddy"
_client: Any = None


def enabled() -> bool:
    """True when LangSmith tracing is switched on and has a key (read on every call, never cached)."""
    on = os.environ.get("LANGSMITH_TRACING", "").strip().lower() in _TRUE
    return on and bool(os.environ.get("LANGSMITH_API_KEY", "").strip())


def client() -> Any:
    """The one LangSmith client (created on first use, only when tracing is on); None if it fails."""
    global _client
    if _client is None:
        try:
            from langsmith import (
                Client,  # reads LANGSMITH_* (key, endpoint, hide inputs/outputs)
            )

            # Every run (wrappers and traceable alike) reads the project from the environment.
            os.environ.setdefault("LANGSMITH_PROJECT", DEFAULT_PROJECT)
            _client = Client()
            atexit.register(_flush_quietly)  # CLI runs exit right after their last call
        except Exception:
            log.warning("LangSmith client could not be created; tracing stays off", exc_info=True)
            return None
    return _client


def _flush_quietly() -> None:
    try:
        if _client is not None:
            _client.flush()
    except Exception:
        log.warning("LangSmith flush failed", exc_info=True)


def _wrap(sdk_client: Any, wrapper_name: str) -> Any:
    if not enabled() or getattr(sdk_client, _WRAPPED, False):
        return sdk_client
    ls = client()
    if ls is None:
        return sdk_client
    try:
        from langsmith import wrappers

        wrapped = getattr(wrappers, wrapper_name)(sdk_client, tracing_extra={"client": ls})
        setattr(wrapped, _WRAPPED, True)
        return wrapped
    except Exception:
        log.warning("LangSmith %s failed; this client is not traced", wrapper_name, exc_info=True)
        return sdk_client


def wrap_openai(sdk_client: Any) -> Any:
    """`langsmith.wrappers.wrap_openai` when tracing is on (Responses and Chat calls); else unchanged."""
    return _wrap(sdk_client, "wrap_openai")


def wrap_anthropic(sdk_client: Any) -> Any:
    """`langsmith.wrappers.wrap_anthropic` when tracing is on (messages and beta.messages); else unchanged."""
    return _wrap(sdk_client, "wrap_anthropic")


def traced(name: str, inputs: Callable[..., dict] | None = None) -> Callable[[F], F]:
    """A parent run around a function, via `langsmith.traceable`, decided per call.

    `inputs(*args, **kwargs)` picks what the run records as inputs (default: every argument except
    `self`); use it to keep sessions, clients and request objects out of LangSmith.
    """

    def decorate(fn: F) -> F:
        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            if not enabled():
                return fn(*args, **kwargs)
            ls = client()
            if ls is None:
                return fn(*args, **kwargs)
            try:
                from langsmith import traceable

                kw: dict[str, Any] = {"name": name, "client": ls}
                if inputs is not None:
                    kw["process_inputs"] = lambda _: inputs(*args, **kwargs)
                runner = traceable(**kw)(fn)
            except Exception:
                log.warning("LangSmith traceable failed; %s runs untraced", name, exc_info=True)
                return fn(*args, **kwargs)
            return runner(*args, **kwargs)

        return run  # type: ignore[return-value]

    return decorate
