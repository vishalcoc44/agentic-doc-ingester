from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings
from .models import AgentTrace, ToolStep


class TraceLogger:
    def __init__(self) -> None:
        settings.traces_dir.mkdir(parents=True, exist_ok=True)

    def start_timer(self) -> float:
        """Return a monotonic timestamp for measuring elapsed time."""
        return time.monotonic()

    def add_step(
        self,
        trace: AgentTrace,
        step: str,
        tool: str,
        tool_input: dict[str, Any],
        output: dict[str, Any],
        elapsed_ms: float = 0.0,
        retry_reason: str | None = None,
        agent_role: str = "Orchestrator",
    ) -> None:
        trace.steps.append(
            ToolStep(
                step=step,
                tool=tool,
                input=tool_input,
                output=output,
                elapsed_ms=round(elapsed_ms, 2),
                retry_reason=retry_reason,
                agent_role=agent_role,
            )
        )

    def save(self, trace: AgentTrace) -> Path:
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = settings.traces_dir / f"{now}_{trace.trace_id}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(trace.model_dump(), f, indent=2, ensure_ascii=False)
        return out_path
