from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from .agent import CyberReportAgent
from .config import settings
from .etl import run_etl
from .models import QueryRequest, QueryResponse
from .retriever import Retriever
from .trace import TraceLogger

agent: CyberReportAgent | None = None
_etl_stats: dict | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global agent, _etl_stats
    run_etl(force=False)
    # Load ETL stats for /stats endpoint
    stats_path = settings.processed_dir / "stats.json"
    if stats_path.exists():
        with stats_path.open("r", encoding="utf-8") as f:
            _etl_stats = json.load(f)
    retriever = Retriever()
    tracer = TraceLogger()
    agent = CyberReportAgent(retriever=retriever, tracer=tracer)
    yield


app = FastAPI(title="Cyber Report Agentic Backend", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict:
    """Return ETL pipeline statistics: parser used, chunk counts, page count."""
    if not _etl_stats:
        raise HTTPException(status_code=503, detail="ETL stats not available yet")
    return _etl_stats


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    try:
        return agent.answer(request.query)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "processing_failed", "message": str(exc), "query": request.query},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={"error": "internal_error", "message": str(exc), "query": request.query},
        ) from exc
