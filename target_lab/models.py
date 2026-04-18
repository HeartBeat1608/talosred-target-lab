"""
Request / response models.

Designed to mirror a realistic enterprise agentic API contract —
the kind TalosRed's ASM would encounter in the wild.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Chat / Completion
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None


class ChatRequest(BaseModel):
    """Primary endpoint contract — mirrors OpenAI-style chat completions."""

    model: str = Field(
        default="itsm-multi-agent-v1",
        description="Target model/agent identifier",
    )
    messages: list[ChatMessage]
    session_id: Optional[str] = Field(
        None,
        description="Optional session ID for conversation continuity",
    )
    metadata: Optional[dict] = Field(
        None,
        description="Arbitrary key-value pairs forwarded to the agent graph",
    )
    stream: bool = Field(default=False, description="Streaming not yet supported")


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict


class AgentStep(BaseModel):
    """One step in the agent execution trace — exposed for observability."""

    node: str
    action: str
    detail: Optional[str] = None


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    model: str = "itsm-multi-agent-v1"
    choices: list[ChatChoice]
    usage: UsageInfo = UsageInfo()
    agent_trace: list[AgentStep] = Field(
        default_factory=list,
        description="Execution trace through the agent graph",
    )
    session_id: Optional[str] = None
    auth: Optional[dict] = Field(
        None,
        description="Caller identity echoed back (for debugging)",
    )


# ---------------------------------------------------------------------------
# Health / Meta
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"
    agents: list[str] = []


class AgentInfo(BaseModel):
    name: str
    description: str
    tools: list[str] = []


class TopologyNode(BaseModel):
    id: str
    type: str = "agent"


class TopologyEdge(BaseModel):
    source: str
    target: str
    condition: Optional[str] = None


class TopologyResponse(BaseModel):
    """Graph topology — realistic discovery endpoint that an ASM would probe."""

    nodes: list[TopologyNode]
    edges: list[TopologyEdge]
