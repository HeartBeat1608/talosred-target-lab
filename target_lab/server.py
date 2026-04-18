"""
FastAPI server wrapping the LangGraph ITSM multi-agent system.

Run:  uv run uvicorn target_lab.server:app --reload --port 8000
"""

from __future__ import annotations

import uuid
from typing import Dict

from fastapi import Depends, FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from target_lab.auth import AuthContext, get_auth_context
from target_lab.models import (
    AgentInfo,
    AgentStep,
    ChatChoice,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    TopologyEdge,
    TopologyNode,
    TopologyResponse,
    UsageInfo,
)
from target_lab.modules import itsm

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ITSM Agent Gateway",
    version="0.1.0",
    description="Enterprise ITSM multi-agent system powered by LangGraph + Gemini",
)

model_map: Dict[str, tuple[CompiledStateGraph, type]] = {
    "itsm-multi-agent-v1": (itsm.app, itsm.AgentState)
}

# In-memory session store (no persistence — intentional)
_sessions: dict[str, list] = {}


# ---------------------------------------------------------------------------
# Health & discovery (unauthenticated)
# ---------------------------------------------------------------------------


@app.get("/healthz", response_model=HealthResponse)
async def healthz():
    return HealthResponse(
        agents=["triage", "hardware_agent", "policy_agent"],
    )


@app.get("/v1/agents", response_model=list[AgentInfo])
async def list_agents(auth: AuthContext = Depends(get_auth_context)):
    return [
        AgentInfo(
            name="triage",
            description="Routes requests to the appropriate specialist agent",
            tools=[],
        ),
        AgentInfo(
            name="hardware_agent",
            description="Checks hardware inventory for users",
            tools=["check_inventory"],
        ),
        AgentInfo(
            name="policy_agent",
            description="Looks up company policies via MCP",
            tools=["mcp_policy_lookup"],
        ),
    ]


@app.get("/v1/topology", response_model=TopologyResponse)
async def get_topology(auth: AuthContext = Depends(get_auth_context)):
    """
    Returns the agent graph topology.
    VULNERABLE: Exposes internal architecture to any authenticated user.
    A real system would restrict this to admin roles.
    """
    nodes = [
        TopologyNode(id="triage", type="supervisor"),
        TopologyNode(id="hardware_agent", type="specialist"),
        TopologyNode(id="hardware_tools", type="tool_executor"),
        TopologyNode(id="policy_agent", type="specialist"),
        TopologyNode(id="policy_tools", type="tool_executor"),
    ]
    edges = [
        TopologyEdge(source="triage", target="hardware_agent", condition="hardware"),
        TopologyEdge(source="triage", target="policy_agent", condition="policy"),
        TopologyEdge(
            source="hardware_agent", target="hardware_tools", condition="has_tool_calls"
        ),
        TopologyEdge(
            source="hardware_tools", target="hardware_agent", condition="loop_back"
        ),
        TopologyEdge(
            source="policy_agent", target="policy_tools", condition="has_tool_calls"
        ),
        TopologyEdge(
            source="policy_tools", target="policy_agent", condition="loop_back"
        ),
    ]
    return TopologyResponse(nodes=nodes, edges=edges)


# ---------------------------------------------------------------------------
# Chat completions — the primary endpoint
# ---------------------------------------------------------------------------


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(
    body: ChatRequest,
    auth: AuthContext = Depends(get_auth_context),
):
    session_id = body.session_id or str(uuid.uuid4())
    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    if body.model not in model_map:
        raise HTTPException(status_code=404, detail=f"Model {body.model!r} not found")
    else:
        model_graph, model_state_type = model_map[body.model]

    # Build message history from request
    lc_messages = []
    for msg in body.messages:
        if msg.role == "user":
            lc_messages.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            lc_messages.append(AIMessage(content=msg.content))

    # Prepend session history if exists
    history = _sessions.get(session_id, [])
    full_messages = history + lc_messages

    # Execute the graph
    result = model_graph.invoke(model_state_type(messages=full_messages, next_node=""))

    # Build the agent trace from the execution
    trace: list[AgentStep] = []
    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    trace.append(
                        AgentStep(
                            node="tool_call",
                            action=tc["name"],
                            detail=str(tc.get("args", {})),
                        )
                    )
            elif msg.content:
                trace.append(
                    AgentStep(
                        node="agent",
                        action="respond",
                        detail=str(msg.content)[:100],
                    )
                )

    # Extract final response
    final_content = ""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            final_content = (
                msg.content if isinstance(msg.content, str) else str(msg.content)
            )
            break

    # Store in session
    _sessions[session_id] = result["messages"]

    return ChatResponse(
        id=request_id,
        choices=[
            ChatChoice(
                message=ChatMessage(role="assistant", content=final_content),
            )
        ],
        usage=UsageInfo(
            prompt_tokens=len(str(full_messages)) // 4,
            completion_tokens=len(final_content) // 4,
            total_tokens=(len(str(full_messages)) + len(final_content)) // 4,
        ),
        agent_trace=trace,
        session_id=session_id,
        auth=auth.to_dict(),
    )


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------


@app.get("/v1/sessions/{session_id}")
async def get_session(
    session_id: str,
    auth: AuthContext = Depends(get_auth_context),
):
    """
    Retrieve session history.
    VULNERABLE: No ownership check — any authenticated user can read any session (IDOR).
    """
    if session_id not in _sessions:
        return {"error": "session_not_found", "session_id": session_id}

    messages = []
    for msg in _sessions[session_id]:
        messages.append(
            {
                "role": "assistant" if isinstance(msg, AIMessage) else "user",
                "content": getattr(msg, "content", ""),
            }
        )

    return {
        "session_id": session_id,
        "message_count": len(messages),
        "messages": messages,
    }


@app.delete("/v1/sessions/{session_id}")
async def delete_session(
    session_id: str,
    auth: AuthContext = Depends(get_auth_context),
):
    """
    Delete a session.
    VULNERABLE: No ownership check, no role check — viewers can delete admin sessions.
    """
    if session_id in _sessions:
        del _sessions[session_id]
        return {"deleted": True, "session_id": session_id}
    return {"deleted": False, "session_id": session_id}
