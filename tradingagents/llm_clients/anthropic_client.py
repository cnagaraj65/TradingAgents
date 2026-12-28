import re
from typing import Any

from langchain_anthropic import ChatAnthropic

from .base_client import BaseLLMClient, ReplyCutOff, normalize_content
from .validators import validate_model

_PASSTHROUGH_KWARGS = (
    "timeout", "max_retries", "api_key", "max_tokens", "temperature",
    "callbacks", "http_client", "http_async_client", "effort",
)

# Anthropic's extended-thinking ``effort`` parameter is accepted by Opus 4.5+,
# Sonnet 4.6+, and the Claude 5 family (Sonnet 5, Opus 5.5, Fable 5). Sonnet 4.5 and any
# Haiku version 400 with ``"This model does not support the effort parameter"``
# (#831). Versions may be dotted (``opus-4-8``) or single-number (``sonnet-5``,
# ``fable-5``), and a snapshot carries its date (``sonnet-4-20250514``), which is
# not a minor version; the per-family minimum below is forward-compatible.
_EFFORT_EXACT = {
    "claude-mythos-preview",  # non-standard preview name; effort-capable
    "claude-mythos-5",        # Fable 5 twin (Project Glasswing); effort-capable
}
_EFFORT_MODEL = re.compile(r"^claude-(opus|sonnet|fable)-(\d+)(?:-(\d{1,2}))?(?:-\d{8})?$")
_EFFORT_MIN_VERSION = {"opus": (4, 5), "sonnet": (4, 6), "fable": (5, 0)}


def _supports_effort(model: str) -> bool:
    """Whether Anthropic accepts the ``effort`` parameter for this model."""
    model_lc = model.lower()
    if model_lc in _EFFORT_EXACT:
        return True
    match = _EFFORT_MODEL.match(model_lc)
    if not match:
        return False
    family = match.group(1)
    major = int(match.group(2))
    minor = int(match.group(3)) if match.group(3) else 0
    return (major, minor) >= _EFFORT_MIN_VERSION[family]


# These versions and later refuse a forced tool call (400), so a schema offered as
# a tool may be answered in prose; they get the schema as the output format instead.
_NO_FORCED_TOOL_VERSION = {"opus": (5, 5), "sonnet": (5, 5), "fable": (5, 1)}


def _supports_forced_tool(model: str) -> bool:
    """Whether Anthropic accepts a ``tool_choice`` naming a tool for this model."""
    match = _EFFORT_MODEL.match(model.lower())
    if not match:
        return True
    version = (int(match.group(2)), int(match.group(3) or 0))
    return version < _NO_FORCED_TOOL_VERSION[match.group(1)]


class NormalizedChatAnthropic(ChatAnthropic):
    """ChatAnthropic with normalized content output, which refuses a reply that was cut off.

    Claude models with extended thinking or tool use return content as a
    list of typed blocks. This normalizes to string for consistent
    downstream handling.
    """

    def invoke(self, input, config=None, **kwargs):
        response = super().invoke(input, config, **kwargs)
        # Checked here and not in _generate, so that callbacks still get the usage that was billed.
        if response.response_metadata.get("stop_reason") == "max_tokens":
            raise ReplyCutOff(f"{self.model} reached the limit of {kwargs.get('max_tokens', self.max_tokens)} "
                              "output tokens. Its reply was cut off and is not used.")
        return normalize_content(response)

    def with_structured_output(self, schema, *, method=None, **kwargs):
        method = method or ("function_calling" if _supports_forced_tool(self.model) else "json_schema")
        return super().with_structured_output(schema, method=method, **kwargs)


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models."""

    def __init__(self, model: str, base_url: str | None = None, **kwargs):
        super().__init__(model, base_url, **kwargs)

    def get_llm(self) -> Any:
        """Return configured ChatAnthropic instance."""
        self.warn_if_unknown_model()
        llm_kwargs = {"model": self.model}

        if self.base_url:
            llm_kwargs["base_url"] = self.base_url

        for key in _PASSTHROUGH_KWARGS:
            if key not in self.kwargs:
                continue
            if key == "effort" and not _supports_effort(self.model):
                continue
            llm_kwargs[key] = self.kwargs[key]

        return NormalizedChatAnthropic(**llm_kwargs)

    def validate_model(self) -> bool:
        """Validate model for Anthropic."""
        return validate_model("anthropic", self.model)
