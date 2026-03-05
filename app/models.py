from pydantic import BaseModel, Field
from typing import Any, Dict, List


class Citation(BaseModel):
    page: int
    source: str
    quote: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    page: int
    chunk_type: str
    text: str
    source: str


class ToolStep(BaseModel):
    step: str
    tool: str
    input: Dict[str, Any] = Field(default_factory=dict)
    output: Dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: float = 0.0
    retry_reason: str | None = None
    agent_role: str = "Orchestrator"


class AgentTrace(BaseModel):
    trace_id: str
    query: str
    plan: List[str] = Field(default_factory=list)
    steps: List[ToolStep] = Field(default_factory=list)
    total_elapsed_ms: float = 0.0


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    trace_id: str
    trace_path: str
