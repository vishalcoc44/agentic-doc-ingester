from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from .config import settings
from .llm_agent import AutonomousLLMAgent
from .models import AgentTrace, Citation, QueryResponse
from .retriever import Retriever
from .tools import (
    NumericFact,
    compute_cagr,
    extract_best_number,
    extract_total_jobs_fact,
    parse_growth_employment_row,
    parse_region_row,
    parse_region_rows_from_markdown,
)
from .trace import TraceLogger


@dataclass
class AnswerBundle:
    answer: str
    citations: list[Citation]


class CyberReportAgent:
    def __init__(self, retriever: Retriever, tracer: TraceLogger) -> None:
        self.retriever = retriever
        self.tracer = tracer
        self.llm_agent = None
        if settings.enable_llm_agent and settings.has_llm_credentials:
            self.llm_agent = AutonomousLLMAgent(retriever=retriever, tracer=tracer)

    def _verification_challenge(self, trace: AgentTrace, query: str) -> AnswerBundle:
        plan = [
            "Retrieve chunks related to jobs and reported totals.",
            "Extract the first high-confidence integer from those chunks.",
            "Return answer with exact citation and page.",
        ]
        trace.plan = plan

        t0 = self.tracer.start_timer()
        chunks = self.retriever.all_chunks()
        self.tracer.add_step(trace, "retrieve_jobs_total", "retriever.all_chunks", {}, {"hits": len(chunks)}, elapsed_ms=(time.monotonic() - t0) * 1000)

        t1 = self.tracer.start_timer()
        fact = extract_total_jobs_fact(chunks)
        retry_reason = None
        if not fact:
            retry_reason = "Primary pattern match failed; falling back to keyword-scored extraction"
            fallback = self.retriever.search("employs cyber security professionals Ireland", top_k=20)
            fact = extract_best_number(
                fallback,
                keywords=["employ", "employment", "jobs", "professionals"],
                preferred_min=3000,
                preferred_max=50000,
            )
        self.tracer.add_step(
            trace,
            "extract_jobs_total",
            "extract_total_jobs_fact",
            {"patterns": ["sector employs <n> cyber security professionals", "there are <n> cyber security professionals"]},
            {"found": fact.value if fact else None},
            elapsed_ms=(time.monotonic() - t1) * 1000,
            retry_reason=retry_reason,
        )

        if not fact:
            raise ValueError("Could not verify jobs total from document chunks.")

        answer = f"The total number of jobs reported is {fact.value:,}."
        return AnswerBundle(answer=answer, citations=[fact.citation])

    def _synthesis_challenge(self, trace: AgentTrace, query: str) -> AnswerBundle:
        plan = [
            "Retrieve rows/chunks about Pure-Play firms and South-West region.",
            "Find the South-West and national average concentration values.",
            "Compute difference and summarize comparison with citations.",
        ]
        trace.plan = plan

        t0 = self.tracer.start_timer()
        retry_reason = None
        region_chunks = self.retriever.filter_contains(["REGION", "DEDICATED FIRMS"])
        if not region_chunks:
            retry_reason = "Exact filter 'DEDICATED FIRMS' returned 0 hits; relaxing to 'DEDICATED'"
            region_chunks = self.retriever.filter_contains(["REGION", "DEDICATED"])
        if not region_chunks:
            retry_reason = "Filter returned 0 hits; falling back to BM25 keyword search"
            region_chunks = self.retriever.search("REGION NO. OF CYBER NO. OF OFFICES DEDICATED FIRMS Cork Limerick Ireland", top_k=160)
        self.tracer.add_step(
            trace,
            "retrieve_region_rows",
            "retriever.filter_contains",
            {"terms": ["REGION", "DEDICATED FIRMS"]},
            {"hits": len(region_chunks)},
            elapsed_ms=(time.monotonic() - t0) * 1000,
            retry_reason=retry_reason,
        )

        t1 = self.tracer.start_timer()
        rows = [parse_region_row(c) for c in region_chunks]
        rows = [r for r in rows if r is not None]

        # Fallback: try parsing markdown table text chunks (Docling format)
        parse_retry_reason = None
        if not rows:
            parse_retry_reason = "Key=value row parsing yielded 0 rows; trying markdown table format"
            for c in region_chunks:
                md_rows = parse_region_rows_from_markdown(c.text)
                if md_rows:
                    rows.extend(md_rows)

        cork = next((r for r in rows if str(r["region"]).lower() == "cork"), None)
        limerick = next((r for r in rows if str(r["region"]).lower() == "limerick"), None)
        ireland = next((r for r in rows if str(r["region"]).lower() == "ireland"), None)

        self.tracer.add_step(
            trace,
            "parse_region_rows",
            "parse_region_row",
            {"required_regions": ["Cork", "Limerick", "Ireland"]},
            {"found": [r["region"] for r in rows]},
            elapsed_ms=(time.monotonic() - t1) * 1000,
            retry_reason=parse_retry_reason,
        )

        if not cork or not limerick or not ireland:
            raise ValueError("Could not extract required South-West and national table rows.")

        south_west_dedicated = cork["dedicated"] + limerick["dedicated"]
        south_west_total = cork["total"] + limerick["total"]
        south_west_pct = (south_west_dedicated / south_west_total) * 100
        national_pct = (ireland["dedicated"] / ireland["total"]) * 100

        diff = south_west_pct - national_pct
        direction = "above" if diff > 0 else "below"
        answer = (
            f"Using dedicated-firm office concentration as a pure-play proxy, South-West (Cork+Limerick) is {south_west_pct:.2f}% "
            f"versus a national average of {national_pct:.2f}%, "
            f"which is {abs(diff):.2f} percentage points {direction} the national average."
        )
        citations: list[Citation] = []
        for c in region_chunks:
            t = c.text
            if "=Cork;" in t or "=Limerick;" in t or "=Ireland;" in t:
                citations.append(Citation(page=c.page, source=c.source, quote=t))
            elif ("Cork" in t or "Limerick" in t or "Ireland" in t) and "REGION" in t:
                citations.append(Citation(page=c.page, source=c.source, quote=t))
        return AnswerBundle(answer=answer, citations=citations[:3])

    def _forecasting_challenge(self, trace: AgentTrace, query: str) -> AnswerBundle:
        plan = [
            "Retrieve chunks with 2022 jobs baseline and 2030 jobs target.",
            "Extract both numeric values with citations.",
            "Use deterministic CAGR calculator tool and return formula output.",
        ]
        trace.plan = plan

        t0 = self.tracer.start_timer()
        retry_reason = None
        growth_chunks = self.retriever.filter_contains(["GVA EMPLOYMENT="])
        if not growth_chunks:
            retry_reason = "Filter 'GVA EMPLOYMENT=' returned 0 hits; relaxing to 'EMPLOYMENT='"
            growth_chunks = self.retriever.filter_contains(["EMPLOYMENT="])
        baseline_chunks = [c for c in growth_chunks if "=2022;" in c.text or "2022" in c.text]
        target_chunks = [c for c in growth_chunks if "=2030;" in c.text or "2030" in c.text]
        self.tracer.add_step(trace, "retrieve_baseline_target", "retriever.filter_contains", {"queries": ["2022 baseline jobs", "2030 target jobs"]}, {"baseline_hits": len(baseline_chunks), "target_hits": len(target_chunks)}, elapsed_ms=(time.monotonic() - t0) * 1000, retry_reason=retry_reason)

        baseline_rows = [parse_growth_employment_row(c) for c in baseline_chunks]
        target_rows = [parse_growth_employment_row(c) for c in target_chunks]
        baseline_row = next((r for r in baseline_rows if r and int(r["year"]) == 2022), None)
        target_row = next((r for r in target_rows if r and int(r["year"]) == 2030), None)

        baseline = None
        target = None
        if baseline_row:
            baseline_chunk = next((c for c in baseline_chunks if "=2022;" in c.text), baseline_chunks[0] if baseline_chunks else None)
            if baseline_chunk:
                baseline = NumericFact(
                    value=int(baseline_row["employment"]),
                    citation=Citation(page=baseline_chunk.page, source=baseline_chunk.source, quote=baseline_chunk.text),
                )
        if target_row:
            target_chunk = next((c for c in target_chunks if "=2030;" in c.text), target_chunks[0] if target_chunks else None)
            if target_chunk:
                target = NumericFact(
                    value=int(target_row["employment"]),
                    citation=Citation(page=target_chunk.page, source=target_chunk.source, quote=target_chunk.text),
                )

        if not baseline:
            baseline = extract_best_number(
                baseline_chunks,
                keywords=["2022", "employment", "projection", "jobs"],
                preferred_min=3000,
                preferred_max=50000,
            )
        if not target:
            target = extract_best_number(
                target_chunks,
                keywords=["2030", "employment", "jobs", "roles"],
                preferred_min=3000,
                preferred_max=50000,
            )
        self.tracer.add_step(
            trace,
            "extract_baseline_target",
            "extract_best_number",
            {"keywords": [["2022", "employment", "projection"], ["2030", "employment", "jobs"]]},
            {"baseline": baseline.value if baseline else None, "target": target.value if target else None},
            elapsed_ms=(time.monotonic() - t0) * 1000,
        )

        if not baseline or not target:
            raise ValueError("Could not extract both baseline and 2030 target values.")

        years = 2030 - 2022
        t2 = self.tracer.start_timer()
        cagr = compute_cagr(baseline.value, target.value, years)
        self.tracer.add_step(
            trace,
            "compute_cagr",
            "compute_cagr",
            {"start_value": baseline.value, "end_value": target.value, "years": years},
            {"cagr_percent": round(cagr, 4)},
            elapsed_ms=(time.monotonic() - t2) * 1000,
        )

        answer = (
            f"Using a 2022 baseline of {baseline.value:,} jobs and a 2030 target of {target.value:,} jobs over {years} years, "
            f"the required CAGR is {cagr:.2f}% per year."
        )
        return AnswerBundle(answer=answer, citations=[baseline.citation, target.citation])

    def answer(self, query: str) -> QueryResponse:
        if self.llm_agent:
            return self.llm_agent.answer(query)

        query_start = time.monotonic()
        trace = AgentTrace(trace_id=str(uuid.uuid4())[:8], query=query)
        q = query.lower()

        if "total number of jobs" in q or "where exactly is this stated" in q:
            bundle = self._verification_challenge(trace, query)
        elif "pure-play" in q and ("south-west" in q or "national average" in q):
            bundle = self._synthesis_challenge(trace, query)
        elif "cagr" in q or ("2030" in q and "2022" in q):
            bundle = self._forecasting_challenge(trace, query)
        else:
            trace.plan = [
                "Retrieve top relevant chunks for query.",
                "Return best-supported answer and citations.",
            ]
            chunks = self.retriever.search(query)
            self.tracer.add_step(trace, "retrieve_generic", "retriever.search", {"query": query}, {"hits": len(chunks)})
            top = chunks[:2]
            answer = " ".join(chunk.text for chunk in top)
            bundle = AnswerBundle(
                answer=answer,
                citations=[Citation(page=c.page, source=c.source, quote=c.text) for c in top],
            )

        trace.total_elapsed_ms = round((time.monotonic() - query_start) * 1000, 2)
        trace_path = self.tracer.save(trace)
        return QueryResponse(
            answer=bundle.answer,
            citations=bundle.citations,
            trace_id=trace.trace_id,
            trace_path=str(trace_path),
        )
