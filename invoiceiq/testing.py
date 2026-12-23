"""A deterministic stand-in for an LLM, for tests and offline demos.

``ScriptedClient`` returns pre-written responses in order, so the retry
loop, validation and logging can be exercised without an API key.
A response can be plain text, or a ``ScriptedTurn`` that also makes tool
calls through the real ``Toolbox`` (so tool validation runs for real).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from invoiceiq.llm import Attachment, LLMClient, LLMReply
from invoiceiq.tools import Toolbox, ToolCall


@dataclass
class ScriptedTurn:
    text: str
    tool_requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


class ScriptedClient(LLMClient):
    provider = "scripted"
    model = "scripted"

    def __init__(self, responses: list[str | ScriptedTurn]):
        self.responses = [r if isinstance(r, ScriptedTurn) else ScriptedTurn(r) for r in responses]
        self.prompts: list[str] = []  # every user message received, for assertions

    def complete(self, system: str, user: str, attachment: Attachment | None = None,
                 toolbox: Toolbox | None = None,
                 on_tool_call: Callable[[ToolCall], None] | None = None) -> LLMReply:
        self.prompts.append(user)
        turn = self.responses[min(len(self.prompts), len(self.responses)) - 1]
        calls = []
        for name, args in (turn.tool_requests if toolbox else []):
            call = toolbox.execute(name, args)
            calls.append(call)
            if on_tool_call:
                on_tool_call(call)
        return LLMReply(text=turn.text, provider=self.provider, model=self.model, tool_calls=calls)
