"""Provider-agnostic LLM interface.

The agent only depends on ``LLMClient.complete()``. Each provider (Claude,
OpenAI) is an adapter behind that interface, selected with ``LLM_PROVIDER``
in the environment. API keys are read from the environment (``.env``) and
never appear in code.
"""

import base64
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from dotenv import load_dotenv

from invoiceiq.tools import Toolbox, ToolCall

load_dotenv()
log = logging.getLogger(__name__)


@dataclass
class Attachment:
    """An invoice image or PDF sent alongside the text prompt."""

    data: bytes
    media_type: str  # image/jpeg, image/png, image/webp, image/gif or application/pdf

    @property
    def is_pdf(self) -> bool:
        return self.media_type == "application/pdf"

    @property
    def b64(self) -> str:
        return base64.standard_b64encode(self.data).decode("ascii")


@dataclass
class LLMReply:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient:
    """Interface every provider adapter implements."""

    provider = "base"
    model = ""

    def complete(
        self,
        system: str,
        user: str,
        attachment: Attachment | None = None,
        toolbox: Toolbox | None = None,
        on_tool_call: Callable[[ToolCall], None] | None = None,
    ) -> LLMReply:
        """Return the model's reply. ``on_tool_call`` is invoked as each tool call completes."""
        raise NotImplementedError


class ClaudeClient(LLMClient):
    provider = "claude"

    def __init__(self, model: str | None = None, max_tokens: int = 4000, max_tool_rounds: int = 10):
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to .env (see .env.example).")
        import anthropic

        self._client = anthropic.Anthropic()
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
        self.max_tokens = max_tokens
        self.max_tool_rounds = max_tool_rounds

    def complete(self, system, user, attachment=None, toolbox=None, on_tool_call=None) -> LLMReply:
        start = time.perf_counter()
        content: str | list = user
        if attachment is not None:
            source = {"type": "base64", "media_type": attachment.media_type, "data": attachment.b64}
            block = {"type": "document" if attachment.is_pdf else "image", "source": source}
            content = [block, {"type": "text", "text": user}]

        messages = [{"role": "user", "content": content}]
        reply = LLMReply(text="", provider=self.provider, model=self.model)
        extra = {"tools": toolbox.specs()} if toolbox else {}

        # Tool-use loop: keep going while the model is asking for tools.
        for _ in range(self.max_tool_rounds):
            response = self._client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=messages, **extra,
            )
            reply.input_tokens += response.usage.input_tokens
            reply.output_tokens += response.usage.output_tokens

            if response.stop_reason != "tool_use" or toolbox is None:
                reply.text = "".join(b.text for b in response.content if b.type == "text")
                reply.seconds = round(time.perf_counter() - start, 2)
                return reply

            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                call = toolbox.execute(block.name, dict(block.input))
                reply.tool_calls.append(call)
                if on_tool_call:
                    on_tool_call(call)
                log.info("tool %s(%s) -> %s", call.name, call.input, call.output if call.ok else "ERROR")
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": call.result_for_llm(),
                    "is_error": not call.ok,
                })
            messages.append({"role": "user", "content": results})

        raise RuntimeError(f"Model was still calling tools after {self.max_tool_rounds} rounds.")


class OpenAIClient(LLMClient):
    provider = "openai"

    def __init__(self, model: str | None = None, max_tokens: int = 4000):
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env (see .env.example).")
        self.model = model or os.getenv("OPENAI_MODEL")
        if not self.model:
            raise RuntimeError("OPENAI_MODEL is not set. Add it to .env (see .env.example).")
        import openai

        self._client = openai.OpenAI()
        self.max_tokens = max_tokens

    def complete(self, system, user, attachment=None, toolbox=None, on_tool_call=None) -> LLMReply:
        if toolbox is not None:
            raise NotImplementedError("Tool use is currently implemented for the Claude adapter only.")
        start = time.perf_counter()
        content: str | list = user
        if attachment is not None:
            data_url = f"data:{attachment.media_type};base64,{attachment.b64}"
            if attachment.is_pdf:
                part = {"type": "file", "file": {"filename": "invoice.pdf", "file_data": data_url}}
            else:
                part = {"type": "image_url", "image_url": {"url": data_url}}
            content = [part, {"type": "text", "text": user}]
        response = self._client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        )
        return LLMReply(
            text=response.choices[0].message.content or "",
            provider=self.provider,
            model=self.model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            seconds=round(time.perf_counter() - start, 2),
        )


PROVIDERS = {"claude": ClaudeClient, "openai": OpenAIClient}


def get_client(provider: str | None = None) -> LLMClient:
    """Build the client named by ``provider`` or ``LLM_PROVIDER`` (default: claude)."""
    name = (provider or os.getenv("LLM_PROVIDER", "claude")).lower().strip()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider '{name}'. Choose one of: {', '.join(PROVIDERS)}")
    return PROVIDERS[name]()
