"""The one and only place this project talks to the Anthropic API.

Two entry points:

    complete()      -> free-form text (used by RLM sub-agents)
    complete_json() -> guaranteed-valid JSON matching a schema (used by the root
                       agent to pick its next tool)

Keeping this isolated means the agent loop and the RLM code never deal with
SDK details, and swapping the provider later means editing one file.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

import anthropic

from . import metrics
from .config import MAX_CONCURRENT_LLM_CALLS

_client: anthropic.Anthropic | None = None

# Caps API calls in flight process-wide. Sub-agent sections run concurrently, and
# recursion multiplies that fan-out, so without a ceiling one large file could
# open a couple of dozen simultaneous requests and earn a 429.
_INFLIGHT = threading.BoundedSemaphore(MAX_CONCURRENT_LLM_CALLS)


class LLMError(RuntimeError):
    """Raised when the model could not produce a usable answer."""


class ContextOverflowError(LLMError):
    """The conversation grew past the model's context window.

    This is the naive agent's characteristic failure: paste enough raw file
    content into the history and eventually the request stops fitting. It is
    given its own type so the benchmark can report it as the distinct, expected
    outcome it is rather than lumping it in with "something crashed" — for the
    control group it is arguably the most interesting result of all.

    The RLM agent should essentially never hit this, since its observations are
    bounded by `direct_char_limit` no matter how large the underlying file.
    """


CREDENTIALS_HELP = """\
No Anthropic credentials found. Pick either option and re-run.

1. An API key, from https://console.anthropic.com/settings/keys:

    export ANTHROPIC_API_KEY="sk-ant-..."

   To keep it across terminals (zsh):

    echo 'export ANTHROPIC_API_KEY="sk-ant-..."' >> ~/.zshrc && source ~/.zshrc

2. A browser login, which saves a profile the SDK finds on its own — no
   environment variable to remember:

    brew install anthropics/tap/ant && ant auth login
"""


def get_client() -> anthropic.Anthropic:
    """Lazily build the SDK client.

    The SDK resolves credentials itself, in order: ANTHROPIC_API_KEY, then
    ANTHROPIC_AUTH_TOKEN, then a profile saved by `ant auth login`. So an unset
    ANTHROPIC_API_KEY does not by itself mean "no credentials" — use
    `credentials_available()` to find out for real.
    """
    global _client
    if _client is None:
        if os.environ.get("RLM_FAKE_LLM"):
            # Offline smoke-test mode. Everything else in the system runs for
            # real; only the network is removed. See rlm_agent/fake_llm.py.
            from .fake_llm import FakeClient

            _client = FakeClient()
        else:
            _client = anthropic.Anthropic()
    return _client


def credentials_available() -> bool:
    """True if the SDK found something to authenticate with.

    Checked up front by the CLI so a missing key produces one clear line
    instead of a stack trace from deep inside the SDK's header builder.
    """
    client = get_client()
    return any(
        getattr(client, attr, None) is not None
        for attr in ("api_key", "auth_token", "credentials")
    )


def _extract_text(response: Any) -> str:
    """Pull the assistant's visible text out of the response content blocks.

    `response.content` is a list of blocks (thinking, text, ...), so indexing
    content[0].text blindly is a classic bug — filter by .type instead.
    """
    parts = [block.text for block in response.content if block.type == "text"]
    return "".join(parts).strip()


def _create(*, kind: str, **kwargs: Any) -> Any:
    """Send one request, turning SDK-level auth failures into a clear LLMError.

    The SDK raises a bare TypeError from its header builder when it cannot
    resolve credentials — a safety net for the case where a key is revoked or
    unset between the CLI's preflight check and the actual call.

    This is also the ONE place every API call passes through, which makes it the
    right place to meter usage for the benchmark. `kind` is "root" (the agent
    loop choosing a tool) or "sub" (an RLM sub-agent compressing tool output);
    keeping them apart is what exposes the RLM's calls-for-context trade.
    """
    try:
        with _INFLIGHT:
            response = get_client().messages.create(**kwargs)
    except TypeError as exc:
        if "authentication" in str(exc).lower():
            raise LLMError(CREDENTIALS_HELP) from exc
        raise
    except anthropic.BadRequestError as exc:
        # A prompt that no longer fits comes back as a 400. Re-raise it as
        # ContextOverflowError so the caller can distinguish "this agent filled
        # its context window" from any other bad request.
        if _is_context_overflow(exc):
            raise ContextOverflowError(str(exc)) from exc
        raise
    metrics.record_llm_call(kind=kind, usage=getattr(response, "usage", None))
    return response


def _is_context_overflow(exc: Exception) -> bool:
    """Does this 400 mean 'the prompt is too long'?

    Matched on the message text because the API expresses it as a generic
    `invalid_request_error` rather than a dedicated error type. Several phrasings
    are checked so a wording change degrades to "reported as a plain 400" rather
    than to a wrong classification.
    """
    message = str(exc).lower()
    return any(
        phrase in message
        for phrase in ("prompt is too long", "too many tokens", "context window", "max_tokens_to_sample")
    )


def _check_stop_reason(response: Any) -> None:
    if response.stop_reason == "refusal":
        detail = getattr(response, "stop_details", None)
        category = getattr(detail, "category", None) if detail else None
        raise LLMError(f"the model declined this request (category={category})")
    if response.stop_reason == "max_tokens":
        raise LLMError("the model hit max_tokens before finishing; raise the limit")


def complete(
    *,
    system: str,
    user: str,
    model: str,
    max_tokens: int,
    effort: str,
) -> str:
    """A single-shot text completion. Used for every RLM sub-agent call."""
    response = _create(
        kind="sub",  # only rlm.py calls this, so every hit here is a sub-agent
        model=model,
        max_tokens=max_tokens,
        # A sub-agent's system prompt is identical across every call in a run,
        # so caching it makes repeated recursion noticeably cheaper.
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        messages=[{"role": "user", "content": user}],
    )
    _check_stop_reason(response)
    text = _extract_text(response)
    if not text:
        raise LLMError("the model returned an empty response")
    return text


def complete_json(
    *,
    system: str,
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
    model: str,
    max_tokens: int,
    effort: str,
) -> dict[str, Any]:
    """A completion constrained to a JSON schema.

    `output_config.format` makes the API itself enforce the shape, so the root
    agent's "which tool next?" decision cannot come back as prose, a markdown
    code fence, or malformed JSON. That removes an entire class of flaky
    parsing code you would otherwise need here.
    """
    response = _create(
        kind="root",  # only agent.py calls this, so every hit here is a root step
        model=model,
        max_tokens=max_tokens,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        thinking={"type": "adaptive"},
        output_config={
            "effort": effort,
            "format": {"type": "json_schema", "schema": schema},
        },
        messages=messages,
    )
    _check_stop_reason(response)
    text = _extract_text(response)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:  # pragma: no cover - should not happen
        raise LLMError(f"could not parse the model's JSON output: {exc}\n{text[:500]}") from exc
