from __future__ import annotations

import json
import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber

from .config import settings


@dataclass
class Chunk:
    chunk_id: str
    page: int
    chunk_type: str
    text: str
    source: str


def _normalize_text(value: str) -> str:
    value = re.sub(r"\s+", " ", value or "").strip()
    return value


def _split_paragraphs(text: str) -> list[str]:
    cleaned = text.replace("\r", "\n")
    parts = re.split(r"\n{2,}", cleaned)
    paragraphs = []
    for p in parts:
        p = _normalize_text(p)
        if len(p) >= 35:
            paragraphs.append(p)
    return paragraphs


def _table_to_rows(table: list[list[Any]]) -> list[str]:
    rows: list[str] = []
    if not table:
        return rows
    headers = [str(h).strip() if h is not None else "" for h in table[0]]
    for row in table[1:]:
        cells = ["" if c is None else str(c).strip() for c in row]
        if not any(cells):
            continue
        if any(headers):
            kv = [f"{headers[idx]}={cells[idx]}" for idx in range(min(len(headers), len(cells))) if cells[idx]]
            row_text = "; ".join(kv)
        else:
            row_text = " | ".join(cells)
        row_text = _normalize_text(row_text)
        if row_text:
            rows.append(row_text)
    return rows


def _extract_with_pdfplumber() -> tuple[list[dict[str, Any]], int]:
    all_chunks: list[dict[str, Any]] = []
    page_count = 0

    with pdfplumber.open(settings.source_pdf) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            page_count += 1
            text = page.extract_text() or ""
            paragraphs = _split_paragraphs(text)

            for chunk_idx, paragraph in enumerate(paragraphs, start=1):
                all_chunks.append(
                    Chunk(
                        chunk_id=f"p{page_idx}-txt-{chunk_idx}",
                        page=page_idx,
                        chunk_type="text",
                        text=paragraph,
                        source=f"Page {page_idx}",
                    ).__dict__
                )

            tables = page.extract_tables() or []
            for table_idx, table in enumerate(tables, start=1):
                rows = _table_to_rows(table)
                for row_idx, row_text in enumerate(rows, start=1):
                    all_chunks.append(
                        Chunk(
                            chunk_id=f"p{page_idx}-tbl-{table_idx}-r{row_idx}",
                            page=page_idx,
                            chunk_type="table",
                            text=row_text,
                            source=f"Page {page_idx} Table {table_idx} Row {row_idx}",
                        ).__dict__
                    )

    return all_chunks, page_count


def _extract_with_docling() -> tuple[list[dict[str, Any]], int]:
    docling_module = importlib.import_module("docling.document_converter")
    DocumentConverter = getattr(docling_module, "DocumentConverter")
    PdfFormatOption = getattr(docling_module, "PdfFormatOption")
    InputFormat = getattr(docling_module, "InputFormat")
    pipeline_module = importlib.import_module("docling.datamodel.pipeline_options")
    PdfPipelineOptions = getattr(pipeline_module, "PdfPipelineOptions")

    all_chunks: list[dict[str, Any]] = []
    max_page = 0

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.force_backend_text = True
    pipeline_options.do_table_structure = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )
    result = converter.convert(str(settings.source_pdf))
    document = result.document

    # --------------- text items via iterate_items (proper page provenance) ------
    text_count_per_page: dict[int, int] = {}

    if hasattr(document, "iterate_items"):
        for item, _level in document.iterate_items():
            prov = getattr(item, "prov", None)
            page_no = int(prov[0].page_no) if prov else 1
            max_page = max(max_page, page_no)

            # Get best available text representation
            text = ""
            if hasattr(item, "export_to_markdown"):
                try:
                    text = item.export_to_markdown(doc=document) or ""
                except TypeError:
                    try:
                        text = item.export_to_markdown() or ""
                    except Exception:
                        pass
                except Exception:
                    pass
            if not text:
                text = str(getattr(item, "text", "") or "")

            paragraphs = _split_paragraphs(text)
            for paragraph in paragraphs:
                text_count_per_page[page_no] = text_count_per_page.get(page_no, 0) + 1
                chunk_idx = text_count_per_page[page_no]
                all_chunks.append(
                    Chunk(
                        chunk_id=f"p{page_no}-txt-{chunk_idx}",
                        page=page_no,
                        chunk_type="text",
                        text=paragraph,
                        source=f"Page {page_no}",
                    ).__dict__
                )

    # Fallback: whole-document markdown if iterate_items yielded nothing
    if not all_chunks:
        markdown = document.export_to_markdown() if hasattr(document, "export_to_markdown") else ""
        paragraphs = _split_paragraphs(markdown)
        for chunk_idx, paragraph in enumerate(paragraphs, start=1):
            all_chunks.append(
                Chunk(
                    chunk_id=f"p1-txt-{chunk_idx}",
                    page=1,
                    chunk_type="text",
                    text=paragraph,
                    source="Page 1",
                ).__dict__
            )
        max_page = max(max_page, 1)

    # --------------- structured table rows (proper page provenance) ----------
    tables = getattr(document, "tables", None) or []
    for table_idx, table in enumerate(tables, start=1):
        prov = getattr(table, "prov", None)
        page_no = int(prov[0].page_no) if prov else 1
        max_page = max(max_page, page_no)
        row_count = 0
        if hasattr(table, "export_to_dataframe"):
            try:
                df = table.export_to_dataframe(doc=document)
            except TypeError:
                df = table.export_to_dataframe()
            headers = [str(c).strip() for c in list(df.columns)]
            for _, row in df.iterrows():
                cells = ["" if v is None else str(v).strip() for v in row.tolist()]
                if not any(cells):
                    continue
                if any(headers):
                    row_text = "; ".join(
                        f"{headers[idx]}={cells[idx]}"
                        for idx in range(min(len(headers), len(cells)))
                        if cells[idx]
                    )
                else:
                    row_text = " | ".join(cells)
                row_text = _normalize_text(row_text)
                if not row_text:
                    continue
                row_count += 1
                all_chunks.append(
                    Chunk(
                        chunk_id=f"p{page_no}-tbl-{table_idx}-r{row_count}",
                        page=page_no,
                        chunk_type="table",
                        text=row_text,
                        source=f"Page {page_no} Table {table_idx} Row {row_count}",
                    ).__dict__
                )

    return all_chunks, max(max_page, 1)


def _extract_chunks() -> tuple[list[dict[str, Any]], int, str]:
    parser = settings.parser_backend
    if parser == "docling":
        try:
            chunks, page_count = _extract_with_docling()
            return chunks, page_count, "docling"
        except Exception:
            chunks, page_count = _extract_with_pdfplumber()
            return chunks, page_count, "pdfplumber-fallback"

    chunks, page_count = _extract_with_pdfplumber()
    return chunks, page_count, "pdfplumber"


def run_etl(force: bool = False) -> dict[str, Path]:
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    index_path = settings.processed_dir / "doc_index.json"
    stats_path = settings.processed_dir / "stats.json"

    if index_path.exists() and stats_path.exists() and not force:
        try:
            with stats_path.open("r", encoding="utf-8") as f:
                existing_stats = json.load(f)
            existing_parser = str(existing_stats.get("parser", "pdfplumber"))
            requested_parser = settings.parser_backend
            if requested_parser != "docling" and existing_parser.startswith("pdfplumber"):
                return {"index": index_path, "stats": stats_path}
            if requested_parser == "docling" and existing_parser.startswith("docling"):
                return {"index": index_path, "stats": stats_path}
        except Exception:
            pass

    all_chunks, page_count, parser_used = _extract_chunks()

    with index_path.open("w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    stats = {
        "source_pdf": str(settings.source_pdf),
        "parser": parser_used,
        "pages": page_count,
        "chunks": len(all_chunks),
        "text_chunks": sum(1 for c in all_chunks if c["chunk_type"] == "text"),
        "table_rows": sum(1 for c in all_chunks if c["chunk_type"] == "table"),
    }

    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return {"index": index_path, "stats": stats_path}
