from __future__ import annotations

import json
from pathlib import Path

from app.agent import CyberReportAgent
from app.etl import run_etl
from app.retriever import Retriever
from app.trace import TraceLogger


def _load_trace(trace_path: str) -> dict | None:
    """Load a saved trace JSON to include summary data."""
    try:
        with open(trace_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main() -> None:
    run_etl(force=False)
    agent = CyberReportAgent(retriever=Retriever(), tracer=TraceLogger())

    queries = [
        "What is the total number of jobs reported, and where exactly is this stated?",
        "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average.",
        "Based on our 2022 baseline and the stated 2030 job target, what is the required compound annual growth rate (CAGR) to hit that goal?",
    ]

    test_labels = ["Test 1: Verification", "Test 2: Synthesis", "Test 3: Forecasting"]
    results = []

    for label, q in zip(test_labels, queries):
        response = agent.answer(q)

        # Load trace for summary
        trace_data = _load_trace(response.trace_path)
        steps_summary = []
        retries = []
        if trace_data:
            for s in trace_data.get("steps", []):
                steps_summary.append({"step": s["step"], "tool": s["tool"], "elapsed_ms": s.get("elapsed_ms", 0)})
                if s.get("retry_reason"):
                    retries.append({"step": s["step"], "retry_reason": s["retry_reason"]})

        result_entry = {
            "test": label,
            "query": q,
            "answer": response.answer,
            "citations": [c.model_dump() for c in response.citations],
            "trace_id": response.trace_id,
            "trace_path": response.trace_path,
            "summary": {
                "total_steps": len(steps_summary),
                "tools_used": list({s["tool"] for s in steps_summary}),
                "total_elapsed_ms": trace_data.get("total_elapsed_ms", 0) if trace_data else 0,
                "retries": retries,
                "steps": steps_summary,
            },
        }
        results.append(result_entry)

        print(f"\n{'='*60}")
        print(f"{label}")
        print(f"{'='*60}")
        print(f"Q: {q}")
        print(f"A: {response.answer}")
        for c in response.citations:
            print(f"  - citation: page={c.page}, source={c.source}")
        print(f"  trace: {response.trace_path}")
        total_ms = result_entry["summary"]["total_elapsed_ms"]
        print(f"  steps: {len(steps_summary)} | elapsed: {total_ms:.0f}ms")
        if retries:
            for r in retries:
                print(f"  [self-correction] {r['step']}: {r['retry_reason']}")

    out_path = Path("traces") / "moments_of_truth_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Saved consolidated results to: {out_path}")


if __name__ == "__main__":
    main()
