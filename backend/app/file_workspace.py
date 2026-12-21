"""Temporary-only document extraction endpoints for AI Wollega.

Uploads are not retained as application files or sent to an AI provider.
Starlette's multipart parser may temporarily spool larger request bodies to an
OS temporary file before endpoint-level checks; UploadFile is closed after
reading so that its temporary spool is released. Extraction itself is local-only.
"""
from __future__ import annotations

import io
import csv
import logging
import os
import zipfile
from pathlib import PurePath
from typing import Any
from xml.etree import ElementTree

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

try:
    from openpyxl import load_workbook
except ImportError:  # pragma: no cover
    load_workbook = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - reported as a controlled service error
    PdfReader = None

logger = logging.getLogger("onlineearninghub.file_workspace")
router = APIRouter(tags=["Temporary file workspace"])

MAX_UPLOAD_BYTES = max(64 * 1024, min(int(os.getenv("FILE_MAX_UPLOAD_BYTES", str(4 * 1024 * 1024))), 8 * 1024 * 1024))
MAX_EXTRACTED_CHARS = max(10_000, min(int(os.getenv("FILE_MAX_EXTRACTED_CHARS", "100000")), 150_000))
MAX_PDF_PAGES = max(1, min(int(os.getenv("FILE_MAX_PDF_PAGES", "40")), 80))
MAX_DOCX_UNCOMPRESSED_BYTES = 16 * 1024 * 1024
MAX_DOCX_ENTRIES = 250
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_SPREADSHEET_ROWS = 5000
MAX_SPREADSHEET_COLUMNS = 100
MAX_SPREADSHEET_SHEETS = 5
MAX_SPREADSHEET_UNCOMPRESSED_BYTES = 32 * 1024 * 1024
MAX_SPREADSHEET_ENTRIES = 500
MAX_SPREADSHEET_CELLS = 50_000
MAX_SPREADSHEET_TEXT_CHARS = 150_000
TEXT_MIME_TYPES = {"text/plain", "text/markdown", "application/octet-stream"}
DOCX_MIME_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/zip",
    "application/octet-stream",
}
PDF_MIME_TYPES = {"application/pdf", "application/octet-stream"}


def _safe_filename(filename: str | None) -> str:
    # Keep only a basename for display; never use it as a filesystem path.
    name = PurePath((filename or "upload").replace("\\", "/")).name
    cleaned = "".join(ch for ch in name if ch.isalnum() or ch in "._- ")
    return cleaned[:120] or "upload"


def _check_text(raw: bytes) -> str:
    if b"\x00" in raw:
        raise HTTPException(status_code=415, detail="This file does not look like a valid UTF-8 text document.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=415, detail="Text files must use UTF-8 encoding.") from exc
    if not text.strip():
        raise HTTPException(status_code=422, detail="The uploaded document contains no readable text.")
    return text


def _extract_pdf(raw: bytes) -> tuple[str, list[dict[str, Any]], int]:
    if PdfReader is None:
        raise HTTPException(status_code=503, detail="PDF extraction is not available because the PDF parser is not installed.")
    try:
        reader = PdfReader(io.BytesIO(raw), strict=True)
        if reader.is_encrypted:
            raise HTTPException(status_code=415, detail="Password-protected PDFs are not supported.")
        page_count = len(reader.pages)
        if page_count < 1:
            raise HTTPException(status_code=422, detail="The PDF contains no pages.")
        if page_count > MAX_PDF_PAGES:
            raise HTTPException(status_code=413, detail=f"This PDF has {page_count} pages; the current limit is {MAX_PDF_PAGES}.")
        pages: list[dict[str, Any]] = []
        chunks: list[str] = []
        remaining = MAX_EXTRACTED_CHARS
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text and remaining > 0:
                page_text = page_text[:remaining]
                chunks.append(page_text)
                pages.append({"page": page_number, "text": page_text})
                remaining -= len(page_text)
            else:
                pages.append({"page": page_number, "text": ""})
        text = "\n\n".join(chunks).strip()
        if not text:
            raise HTTPException(status_code=422, detail="No selectable text was found. Scanned PDFs need OCR, which is not enabled in this first release.")
        return text, pages, page_count
    except HTTPException:
        raise
    except Exception as exc:
        logger.info("PDF extraction rejected. ErrorType=%s", type(exc).__name__)
        raise HTTPException(status_code=415, detail="The PDF is damaged, malformed, or unsupported.") from exc


def _extract_docx(raw: bytes) -> tuple[str, list[dict[str, Any]], int | None]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_DOCX_ENTRIES:
                raise HTTPException(status_code=413, detail="This Word document contains too many embedded parts.")
            total_size = sum(info.file_size for info in infos)
            if total_size > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise HTTPException(status_code=413, detail="This Word document expands beyond the safe processing limit.")
            for info in infos:
                if info.file_size > 0 and info.file_size / max(info.compress_size, 1) > 100:
                    raise HTTPException(status_code=413, detail="This Word document has an unsafe compression ratio.")
                if info.filename.lower().endswith("vbaproject.bin"):
                    raise HTTPException(status_code=415, detail="Macro-enabled Office documents are not supported.")
            required = {"[Content_Types].xml", "word/document.xml"}
            if not required.issubset(set(archive.namelist())):
                raise HTTPException(status_code=415, detail="This is not a supported DOCX document.")
            xml_bytes = archive.read("word/document.xml")
            if len(xml_bytes) > 8 * 1024 * 1024 or b"<!DOCTYPE" in xml_bytes.upper() or b"<!ENTITY" in xml_bytes.upper():
                raise HTTPException(status_code=415, detail="The Word document contains unsupported XML content.")
        root = ElementTree.fromstring(xml_bytes)
        namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paragraphs: list[str] = []
        for paragraph in root.iter(f"{namespace}p"):
            value = "".join(node.text or "" for node in paragraph.iter(f"{namespace}t"))
            if value.strip():
                paragraphs.append(value.strip())
        text = "\n".join(paragraphs).strip()
        if not text:
            raise HTTPException(status_code=422, detail="No readable text was found in this Word document.")
        text = text[:MAX_EXTRACTED_CHARS]
        return text, [{"section": "document", "text": text}], None
    except HTTPException:
        raise
    except (zipfile.BadZipFile, ElementTree.ParseError, KeyError, OSError) as exc:
        logger.info("DOCX extraction rejected. ErrorType=%s", type(exc).__name__)
        raise HTTPException(status_code=415, detail="The Word document is damaged, malformed, or unsupported.") from exc


@router.post("/files/extract")
async def extract_document(file: UploadFile = File(...)):
    """Extract selectable text from a bounded document without persisting it."""
    filename = _safe_filename(file.filename)
    extension = PurePath(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Supported formats in this first release: PDF, DOCX, TXT and MD.")

    try:
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()

    if not raw:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")

    content_type = (file.content_type or "application/octet-stream").split(";", 1)[0].strip().lower()
    if extension == ".pdf":
        if content_type not in PDF_MIME_TYPES or not raw.startswith(b"%PDF-"):
            raise HTTPException(status_code=415, detail="The file extension, MIME type and PDF signature do not match.")
        extracted, sections, page_count = _extract_pdf(raw)
        file_format = "pdf"
    elif extension == ".docx":
        if content_type not in DOCX_MIME_TYPES or not raw.startswith(b"PK"):
            raise HTTPException(status_code=415, detail="The file extension, MIME type and DOCX signature do not match.")
        extracted, sections, page_count = _extract_docx(raw)
        file_format = "docx"
    else:
        if content_type not in TEXT_MIME_TYPES:
            raise HTTPException(status_code=415, detail="The uploaded MIME type is not supported for a text document.")
        extracted = _check_text(raw)[:MAX_EXTRACTED_CHARS]
        sections = [{"section": "document", "text": extracted}]
        page_count = None
        file_format = extension.lstrip(".")

    was_truncated = len(extracted) >= MAX_EXTRACTED_CHARS
    result = {
        "filename": filename,
        "format": file_format,
        "size_bytes": len(raw),
        "character_count": len(extracted),
        "truncated": was_truncated,
        "page_count": page_count,
        "text": extracted,
        "sections": sections,
        "processing": "local_extraction_only",
        "retention": "not_stored",
        "notice": "The file was processed in memory only. It was not saved on the server or sent to an AI provider.",
    }
    # Drop references before returning; no upload or extraction is written to disk.
    del raw
    return JSONResponse(
        content=result,
        headers={"Cache-Control": "no-store, private", "Pragma": "no-cache"},
    )


def _spreadsheet_result(filename: str, file_format: str, sheets: list[dict[str, Any]], size: int) -> JSONResponse:
    return JSONResponse(
        content={
            "filename": filename,
            "format": file_format,
            "size_bytes": size,
            "sheets": sheets,
            "sheet_count": len(sheets),
            "processing": "local_extraction_only",
            "retention": "not_stored",
            "notice": "The spreadsheet was processed for this request only. It was not saved or sent to an AI provider. Formula results are read as stored values; formulas are never executed.",
        },
        headers={"Cache-Control": "no-store, private", "Pragma": "no-cache"},
    )


@router.post("/files/spreadsheet")
async def extract_spreadsheet(file: UploadFile = File(...)):
    """Preview bounded CSV/XLSX data without persisting or executing formulas."""
    filename = _safe_filename(file.filename)
    extension = PurePath(filename).suffix.lower()
    if extension not in {".csv", ".xlsx"}:
        raise HTTPException(status_code=415, detail="Supported spreadsheet formats: CSV and XLSX.")
    try:
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if not raw:
        raise HTTPException(status_code=422, detail="The uploaded spreadsheet is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Spreadsheet exceeds the upload limit.")
    size_bytes = len(raw)
    content_type = (file.content_type or "application/octet-stream").split(";", 1)[0].lower()
    sheets: list[dict[str, Any]] = []
    if extension == ".csv":
        if content_type not in {"text/csv", "text/plain", "application/vnd.ms-excel", "application/octet-stream"}:
            raise HTTPException(status_code=415, detail="CSV MIME type does not match.")
        try:
            text = raw.decode("utf-8-sig")
            if len(text) > MAX_SPREADSHEET_TEXT_CHARS:
                raise HTTPException(status_code=413, detail="CSV text exceeds the extraction limit.")
            reader = csv.reader(io.StringIO(text, newline=""))
            rows = []
            for row in reader:
                if len(rows) >= MAX_SPREADSHEET_ROWS:
                    break
                if len(row) > MAX_SPREADSHEET_COLUMNS:
                    raise HTTPException(status_code=413, detail="CSV has more than 100 columns.")
                rows.append(row)
            if not rows:
                raise HTTPException(status_code=422, detail="CSV contains no rows.")
            sheets.append({"name": "CSV", "rows": len(rows), "columns": max(map(len, rows)), "data": rows})
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=415, detail="CSV must use UTF-8 encoding.") from exc
        except csv.Error as exc:
            raise HTTPException(status_code=415, detail="CSV is malformed.") from exc
        fmt = "csv"
    else:
        if content_type not in {"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "application/zip", "application/octet-stream"} or not raw.startswith(b"PK"):
            raise HTTPException(status_code=415, detail="XLSX signature or MIME type is invalid.")
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                infos = archive.infolist()
                if len(infos) > MAX_SPREADSHEET_ENTRIES:
                    raise HTTPException(status_code=413, detail="XLSX contains too many archive entries.")
                if sum(info.file_size for info in infos) > MAX_SPREADSHEET_UNCOMPRESSED_BYTES:
                    raise HTTPException(status_code=413, detail="XLSX expands beyond the safe processing limit.")
                if any(info.file_size > 0 and info.file_size / max(info.compress_size, 1) > 100 for info in infos):
                    raise HTTPException(status_code=413, detail="XLSX has an unsafe compression ratio.")
        except HTTPException:
            raise
        except (zipfile.BadZipFile, OSError, ValueError) as exc:
            raise HTTPException(status_code=415, detail="XLSX archive is damaged or malformed.") from exc
        if load_workbook is None:
            raise HTTPException(status_code=503, detail="XLSX processing is unavailable because the spreadsheet parser is not installed.")
        try:
            workbook = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
            try:
                cell_count = 0
                text_count = 0
                for worksheet in workbook.worksheets[:MAX_SPREADSHEET_SHEETS]:
                    rows = []
                    for row in worksheet.iter_rows(max_row=MAX_SPREADSHEET_ROWS, max_col=MAX_SPREADSHEET_COLUMNS, values_only=True):
                        normalized = [value.isoformat() if hasattr(value, "isoformat") else value for value in row]
                        while normalized and normalized[-1] is None:
                            normalized.pop()
                        cell_count += len(normalized)
                        text_count += sum(len(str(value)) for value in normalized if value is not None)
                        if cell_count > MAX_SPREADSHEET_CELLS or text_count > MAX_SPREADSHEET_TEXT_CHARS:
                            raise HTTPException(status_code=413, detail="XLSX data exceeds the safe extraction limit.")
                        rows.append(normalized)
                    sheets.append({"name": worksheet.title[:80], "rows": len(rows), "columns": max((len(row) for row in rows), default=0), "data": rows})
            finally:
                workbook.close()
        except HTTPException:
            raise
        except Exception as exc:
            logger.info("XLSX extraction rejected. ErrorType=%s", type(exc).__name__)
            raise HTTPException(status_code=415, detail="XLSX is damaged, malformed or unsupported.") from exc
        fmt = "xlsx"
    del raw
    return _spreadsheet_result(filename, fmt, sheets, size_bytes)
