from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from inspect import isawaitable
from pathlib import Path

from data.model.attachment_model import DocumentAttachment

Approval = Callable[[str], bool | Awaitable[bool]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    output: str


@dataclass(frozen=True)
class ToolRound:
    calls: list[ToolCall]
    results: list[ToolResult]


@dataclass(frozen=True)
class ModelTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""  # raciocínio que o modelo expõe (Ollama com "thinking"); a OpenAI não o devolve


@dataclass(frozen=True)
class AgentReply:
    reply: str
    events: list[str] = field(default_factory=list)
    # Textos que o terminal mostra tal como estão, sem passarem pelo modelo.
    displays: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ToolContext:
    workspace: Path
    confirm: Approval
    approved_folders: set[Path] = field(default_factory=set)
    session_tools: tuple[AgentTool, ...] = ()
    approved_tools: set[str] = field(default_factory=set)
    documents: dict[str, DocumentAttachment] = field(default_factory=dict)
    user_text: str = ""
    recent_pdf_documents: dict[str, DocumentAttachment] = field(default_factory=dict)

    async def request_approval(self, description: str) -> bool:
        decision = self.confirm(description)
        return await decision if isawaitable(decision) else decision


@dataclass(frozen=True)
class ToolOutcome:
    output: str
    event: str | None = None
    display: str | None = None
    status: str = "completed"
    display_data: dict | None = None


@dataclass(frozen=True)
class AgentTool:
    definition: ToolDefinition
    run: Callable[[str, ToolContext], Awaitable[ToolOutcome]]
    requires_approval: bool = True
