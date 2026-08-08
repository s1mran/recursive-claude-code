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
import sys
from typing import Any

import anthropic

_client: anthropic.Anthropic | None = None


class LLMError(RuntimeError):
    """Raised when the model could not produce a usable answer."""


def get_client() -> anthropic.Anthropic:
    """Lazily build the SDK client.

    The SDK resolves credentials itself, in order: ANTHROPIC_API_KEY, then
    ANTHROPIC_AUTH_TOKEN, then a profile saved by `ant auth login`. So an unset
    ANTHROPIC_API_KEY does not necessarily mean "no credentials" — we only warn
    and let the SDK raise if there is genuinely nothing to authenticate with.
    """
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            print(
                "note: ANTHROPIC_API_KEY is not set; falling back to any saved "
                "`ant auth login` profile.",
                file=sys.stderr,
            )
        _client = anthropic.Anthropic()
    return _client


def _extract_text(response: Any) -> str:
    """Pull the assistant's visible text out of the response content blocks.

    `response.content` is a list of blocks (thinking, text, ...), so indexing
    content[0].text blindly is a classic bug — filter by .type instead.
    """
    parts = [block.text for block in response.content if block.type == "text"]
    return "".join(parts).strip()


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
    response = get_client().messages.create(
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
    response = get_client().messages.create(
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
