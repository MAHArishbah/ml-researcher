"""Provider-agnostic chat models.

The rest of the code only uses the LangChain chat-model interface (invoke, bind_tools, with_structured_output,
standard usage_metadata), the way an agent talks to a small LLMClient protocol. Which provider sits behind it
is decided here, from "provider:model" strings in .env (MAIN_MODEL, RESEARCHER_MODEL, JUDGE_MODEL, VISION_MODEL).

Supported providers: google_genai (Gemini on Vertex AI) and anthropic (Claude, needs ANTHROPIC_API_KEY).
Provider-specific extras live behind their own small interfaces: sandbox.py (hosted Python) and cache.py
(prompt caching).
"""
import contextlib
import copy
import threading
import time

import httpx
from langchain_core.language_models import BaseChatModel

from .config import (
    FAST_LLM_TIMEOUT,
    LLM_TIMEOUT,
    LOCATION,
    MAIN_MODEL,
    REPLY_TIMEOUT,
    RESEARCHER_EFFORT,
    RESEARCHER_MODEL,
    require_gcp_project,
)
from .ratelimit import PACER

PROVIDERS = ("google_genai", "anthropic")
SERVER_DEADLINE = 600              # s: Google-side limit for a whole request (a long answer must never hit it)
AUTH_TIMEOUT = 10.0                # s: max wait per Google sign-in token attempt (default google-auth is 120 s)
AUTH_RETRIES = 3                   # token refresh attempts before failing
_AUTH_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
# Close pooled connections idle for over 20 s instead of reusing them. WSL's NAT silently drops idle TCP
# connections; a request sent on one is never delivered and just waits out the silence timeout (then the
# retry, on a new connection, answers in seconds). A fresh connection costs ~50 ms.
FRESH_CONNECTIONS = httpx.Limits(keepalive_expiry=20)
_creds = None
_creds_lock = threading.Lock()
_auth_local = threading.local()


def auth_wait_s() -> float:
    """Cumulative seconds the current thread has spent inside Google sign-in token refresh (incl. lock wait)."""
    return getattr(_auth_local, "wait_s", 0.0)


def _bounded_request(limit: float):
    """Fresh google-auth Request session whose every HTTP call is capped at `limit` seconds."""
    from google.auth.transport.requests import Request
    req = Request()

    def send(url, method="GET", body=None, headers=None, timeout=limit, **kwargs):
        cap = limit if timeout is None else min(timeout, limit)
        return req(url, method=method, body=body, headers=headers, timeout=cap, **kwargs)
    return req, send


def _make_shared_credentials():
    import google.auth
    from google.auth.credentials import Credentials
    from google.auth.exceptions import TransportError

    class _SharedGoogleCredentials(Credentials):
        """One thread-safe Google credentials object shared by every Gemini, Vertex and embedding client.

        Loads ADC lazily on first refresh (so offline client construction still works), serializes refreshes with
        a lock, skips refresh when the token is already valid, and caps each try at AUTH_TIMEOUT (up to
        AUTH_RETRIES tries). Never logs or saves tokens or credentials.

        Google's own refresh() sets the token and its expiry one after the other. So a copy is refreshed and takes the
        place of _inner when it is complete: readers never wait, and each of them asks one object for both.
        """

        def __init__(self):
            self._inner = None
            self._lock = threading.RLock()
            self._token = None
            self._expiry = None
            super().__init__()

        @property
        def token(self):
            return self._inner.token if self._inner is not None else self._token

        @token.setter
        def token(self, value):
            self._token = value
            if self._inner is not None:
                self._inner.token = value

        @property
        def expiry(self):
            return self._inner.expiry if self._inner is not None else self._expiry

        @expiry.setter
        def expiry(self, value):
            self._expiry = value
            if self._inner is not None:
                self._inner.expiry = value

        @property
        def expired(self):
            return self._inner.expired if self._inner is not None else super().expired

        @property
        def valid(self):
            return self._inner.valid if self._inner is not None else False

        @property
        def token_state(self):
            return self._inner.token_state if self._inner is not None else super().token_state

        @property
        def quota_project_id(self):
            return self._inner.quota_project_id if self._inner is not None else self._quota_project_id

        @property
        def universe_domain(self):
            return self._inner.universe_domain if self._inner is not None else self._universe_domain

        def get_cred_info(self):
            return self._inner.get_cred_info() if self._inner is not None else None

        def apply(self, headers, token=None):
            if self._inner is not None:
                self._inner.apply(headers, token=token)
            else:
                super().apply(headers, token=token)

        def refresh(self, request=None):
            t0 = time.monotonic()
            try:
                with self._lock:
                    if self._inner is not None and self._inner.valid:
                        return
                    last_err = None
                    tries = max(1, int(AUTH_RETRIES))
                    for _ in range(tries):
                        limit = float(AUTH_TIMEOUT)
                        req, send = _bounded_request(limit)
                        try:
                            if self._inner is None:
                                self._inner, _ = google.auth.default(scopes=list(_AUTH_SCOPES))
                                if self._inner.valid:
                                    return
                            new = copy.copy(self._inner)
                            new.refresh(send)
                            self._inner = new
                            return
                        except TransportError as e:
                            last_err = e
                        finally:
                            with contextlib.suppress(Exception):
                                req.session.close()
                    raise TransportError(
                        f"Google sign-in timed out or failed after {tries} tries ({AUTH_TIMEOUT:g} s each)"
                    ) from last_err
            finally:
                _auth_local.wait_s = getattr(_auth_local, "wait_s", 0.0) + (time.monotonic() - t0)

    return _SharedGoogleCredentials()


def google_credentials():
    """Shared Google ADC credentials (one per process) used by all Vertex / Gemini / embedding clients."""
    global _creds
    if _creds is None:
        with _creds_lock:
            if _creds is None:
                _creds = _make_shared_credentials()
    return _creds


def _pace_request(request: httpx.Request) -> None:
    """httpx request hook: every HTTP request the Google SDK sends waits for a pacer slot, including the SDK's
    own retries (LangChain's rate_limiter would pace only the first attempt of each call)."""
    PACER.acquire()


def _provider_kwargs(provider: str, effort: str | None) -> dict:
    """Map one 'effort' knob (low|medium|high) onto each provider's own setting."""
    if provider == "google_genai":
        # The SDK also sends `timeout` to Google as X-Server-Timeout, a deadline on the WHOLE request, which would
        # cut long streamed answers. Setting the header ourselves keeps Google's deadline generous while `timeout`
        # still limits silence on the connection locally.
        kw = {"vertexai": True, "project": require_gcp_project(), "location": LOCATION,
              "credentials": google_credentials(),
              "additional_headers": {"X-Server-Timeout": str(SERVER_DEADLINE)},
              "client_args": {"limits": FRESH_CONNECTIONS, "event_hooks": {"request": [_pace_request]}}}
        return {**kw, "thinking_level": effort} if effort else kw
    if provider == "anthropic":
        kw = {"max_tokens": 16000}                         # briefs are long; the SDK default is small
        return {**kw, "output_config": {"effort": effort}} if effort else kw
    raise ValueError(f"unsupported provider {provider!r}; use one of {PROVIDERS}")


def chat_model(spec: str, effort: str | None = None, timeout: float = LLM_TIMEOUT) -> BaseChatModel:
    """spec = "provider:model". All models share one rate limiter and retry policy.
    timeout = longest silence on the connection (s); a call that gets no reply for that long is abandoned
    and retried by the provider SDK (3 attempts in all), instead of hanging for minutes.
    Gemini is paced per HTTP attempt by _pace_request, so it skips LangChain's per-call rate_limiter."""
    from langchain.chat_models import init_chat_model
    provider, name = spec.split(":", 1)
    limiter = None if provider == "google_genai" else PACER
    return init_chat_model(name, model_provider=provider, max_retries=3, rate_limiter=limiter, timeout=timeout,
                           **_provider_kwargs(provider, effort))


def genai_client(timeout: float = LLM_TIMEOUT, retry_attempts: int = 1):
    """Vertex AI google-genai Client sharing the exact `_pace_request` httpx hook and `FRESH_CONNECTIONS`
    limits as `chat_model(...)`. With `retry_attempts=1`, the SDK performs no automatic retries so callers
    (e.g. imagegen) control retries explicitly while every HTTP attempt still goes through the shared pacer."""
    from google import genai
    return genai.Client(
        vertexai=True,
        project=require_gcp_project(),
        location=LOCATION,
        credentials=google_credentials(),
        http_options=genai.types.HttpOptions(
            timeout=int(timeout * 1000),
            client_args={"limits": FRESH_CONNECTIONS, "event_hooks": {"request": [_pace_request]}},
            retry_options=genai.types.HttpRetryOptions(attempts=retry_attempts),
        ),
    )


class LazyChatModel:
    """Defers init_chat_model() until first use, keeping CLI startup and unit-test imports fast and credential-free."""

    def __init__(self, spec_fn, effort: str | None = None, timeout: float = LLM_TIMEOUT):
        self._spec_fn, self._effort, self._timeout = spec_fn, effort, timeout
        self._real: BaseChatModel | None = None
        self._lock = threading.Lock()

    @property
    def bound(self) -> BaseChatModel:
        if self._real is None:
            with self._lock:
                if self._real is None:
                    self._real = chat_model(self._spec_fn(), effort=self._effort, timeout=self._timeout)
        return self._real

    def invoke(self, *args, **kwargs):
        """Spelled out because langgraph looks up `<name>.invoke` on everything a node's function mentions when a
        graph is compiled; through __getattr__ that built the model (and imported its SDK) at app start."""
        return self.bound.invoke(*args, **kwargs)

    def __getattr__(self, name: str):
        if name.startswith("__"):                # introspection (copy, inspect, langgraph): not a reason to build it
            raise AttributeError(name)
        return getattr(self.bound, name)


def provider_of(llm) -> str:
    """Provider behind a chat model (also through LazyChatModel / .bind_tools / .with_structured_output wrappers)."""
    if isinstance(llm, LazyChatModel) and llm._real is None:
        return llm._spec_fn().split(":", 1)[0]
    llm = getattr(llm, "bound", llm)          # RunnableBinding / LazyChatModel keep the real model in .bound
    name = type(llm).__name__
    return {"ChatGoogleGenerativeAI": "google_genai", "ChatAnthropic": "anthropic"}.get(name, name)


def structured(llm, schema):
    """Structured output in native JSON-schema mode: works on Gemini and on Claude with thinking enabled
    (Claude's default, a forced tool call, is not allowed together with thinking)."""
    return llm.with_structured_output(schema, method="json_schema")


# writes what the user reads (briefs, answers); it thinks silently before its first token, so its silence
# limit is REPLY_TIMEOUT (90 s)
MAIN_LLM = LazyChatModel(lambda: MAIN_MODEL, timeout=REPLY_TIMEOUT)
FAST_LLM = LazyChatModel(lambda: MAIN_MODEL, effort="low", timeout=FAST_LLM_TIMEOUT)
RESEARCH_LLM = LazyChatModel(lambda: RESEARCHER_MODEL, effort=RESEARCHER_EFFORT, timeout=FAST_LLM_TIMEOUT)


def text_of(msg) -> str:
    """Plain text of a LangChain message (content may be a list of blocks, incl. thinking blocks)."""
    t = getattr(msg, "text", None)            # a str (subclass) property in langchain-core 1.x; method before
    if not isinstance(t, str):
        t = t() if callable(t) else None
    return str(t) if t else str(msg.content)
