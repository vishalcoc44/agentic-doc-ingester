from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

from .models import Citation, RetrievedChunk


NUMBER_PATTERN = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d+)(?!\d)")


@dataclass
class NumericFact:
    value: int
    citation: Citation


def _to_int(num_text: str) -> int:
    return int(num_text.replace(",", ""))


def extract_number_from_chunks(chunks: list[RetrievedChunk], must_include: list[str] | None = None) -> NumericFact | None:
    terms = [t.lower() for t in (must_include or [])]
    for chunk in chunks:
        text_l = chunk.text.lower()
        if terms and not all(term in text_l for term in terms):
            continue
        match = NUMBER_PATTERN.search(chunk.text)
        if match:
            value = _to_int(match.group(1))
            return NumericFact(
                value=value,
                citation=Citation(page=chunk.page, source=chunk.source, quote=chunk.text),
            )
    return None


def extract_best_number(
    chunks: list[RetrievedChunk],
    keywords: Iterable[str],
    preferred_min: int | None = None,
    preferred_max: int | None = None,
) -> NumericFact | None:
    key_terms = [k.lower() for k in keywords]
    best: tuple[int, int, RetrievedChunk, str] | None = None

    for chunk in chunks:
        text_l = chunk.text.lower()
        keyword_hits = sum(1 for k in key_terms if k in text_l)
        if keyword_hits == 0:
            continue

        for match in NUMBER_PATTERN.finditer(chunk.text):
            raw = match.group(1)
            value = _to_int(raw)
            score = keyword_hits * 10
            if 1900 <= value <= 2100:
                score -= 5
            if preferred_min is not None and value >= preferred_min:
                score += 2
            if preferred_max is not None and value <= preferred_max:
                score += 2
            if best is None or score > best[0]:
                best = (score, value, chunk, raw)

    if not best:
        return None

    _, value, chunk, _ = best
    return NumericFact(
        value=value,
        citation=Citation(page=chunk.page, source=chunk.source, quote=chunk.text),
    )


def extract_ratio_from_chunks(chunks: list[RetrievedChunk], keyword: str) -> tuple[float, Citation] | None:
    pct_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*%")
    for chunk in chunks:
        if keyword.lower() not in chunk.text.lower():
            continue
        match = pct_pattern.search(chunk.text)
        if match:
            value = float(match.group(1))
            return value, Citation(page=chunk.page, source=chunk.source, quote=chunk.text)
    return None


def parse_region_row(chunk: RetrievedChunk) -> dict[str, float] | None:
    """Parse a *single* table-row chunk in key=value format (pdfplumber style)."""
    text = chunk.text
    if "REGION" not in text or "=" not in text:
        return None
    parts = [p.strip() for p in text.split("=") if p.strip()]
    if len(parts) < 5:
        return None

    region = parts[1].replace(";", "").strip()

    def as_num(value: str) -> float:
        cleaned = value.replace(";", "").replace(",", "").replace("%", "").strip()
        return float(cleaned)

    try:
        total = as_num(parts[2])
        dedicated = as_num(parts[3])
        diversified = as_num(parts[4])
    except ValueError:
        return None

    return {
        "region": region,
        "total": total,
        "dedicated": dedicated,
        "diversified": diversified,
    }


# Markdown-table row: ``| Cork | 129 | 37 | 92 | 7 |``
_MD_ROW_RE = re.compile(
    r"\|\s*([A-Za-z][\w\s-]*?)\s*\|\s*([\d,.]+)\s*\|\s*([\d,.]+)\s*\|\s*([\d,.]+)\s*\|\s*([\d,.]+)\s*\|"
)


def parse_region_rows_from_markdown(text: str) -> list[dict[str, float]]:
    """Extract all region data rows from a Docling-style markdown table chunk."""
    results: list[dict[str, float]] = []
    for m in _MD_ROW_RE.finditer(text):
        region = m.group(1).strip()
        # skip header-like rows
        if region.upper().startswith("REGION"):
            continue
        try:
            total = float(m.group(2).replace(",", ""))
            dedicated = float(m.group(3).replace(",", ""))
            diversified = float(m.group(4).replace(",", ""))
        except ValueError:
            continue
        results.append({"region": region, "total": total, "dedicated": dedicated, "diversified": diversified})
    return results


def parse_growth_employment_row(chunk: RetrievedChunk) -> dict[str, float] | None:
    """Parse a growth-projection table row (pdfplumber OR Docling format)."""
    text = chunk.text

    # --- pdfplumber format: ``GVA EMPLOYMENT=2022; =€...; =8,086 (projection)``
    if "GVA EMPLOYMENT=" in text:
        parts = [p.strip() for p in text.split("=") if p.strip()]
        if len(parts) >= 4:
            year_part = parts[1].replace(";", "").strip()
            if year_part.isdigit():
                emp_match = re.search(r"(\d{1,3}(?:,\d{3})+|\d+)", parts[3])
                if emp_match:
                    return {"year": int(year_part), "employment": float(emp_match.group(1).replace(",", ""))}

    # --- Docling format: ``=2022; GVA=€...; EMPLOYMENT=8,086 (projection)``
    year_match = re.search(r"(?:^|;)\s*=?\s*(\d{4})\s*;", text)
    emp_match = re.search(r"EMPLOYMENT\s*=\s*([\d,]+)", text, re.IGNORECASE)
    if year_match and emp_match:
        return {"year": int(year_match.group(1)), "employment": float(emp_match.group(1).replace(",", ""))}

    return None


def extract_total_jobs_fact(chunks: list[RetrievedChunk]) -> NumericFact | None:
    patterns = [
        re.compile(r"sector employs\s+(\d{1,3}(?:,\d{3})+)\s+cyber security professionals", re.IGNORECASE),
        re.compile(r"there are\s+(\d{1,3}(?:,\d{3})+)\s+cyber security professionals", re.IGNORECASE),
        re.compile(r"employment\s+in ireland\D+(\d{1,3}(?:,\d{3})+)\s+cyber security professionals", re.IGNORECASE),
    ]

    for chunk in chunks:
        for pattern in patterns:
            match = pattern.search(chunk.text)
            if match:
                return NumericFact(
                    value=int(match.group(1).replace(",", "")),
                    citation=Citation(page=chunk.page, source=chunk.source, quote=chunk.text),
                )

    return None


def compute_cagr(start_value: float, end_value: float, years: int) -> float:
    if start_value <= 0 or end_value <= 0 or years <= 0:
        raise ValueError("CAGR inputs must be positive.")
    return (math.pow(end_value / start_value, 1 / years) - 1) * 100
