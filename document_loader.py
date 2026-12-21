
"""Extract text from supported local document formats."""

import csv
from pathlib import Path

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfReader


def load_document(path):
    """Extract text from PDF, DOCX, XLSX/XLSM, TXT, MD or CSV."""

    path = Path(path)
    suffix = path.suffix.lower()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # PDF
    if suffix == ".pdf":
        try:
            reader = PdfReader(str(path))
            pages = []

            for number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""

                if text.strip():
                    pages.append(f"[Page {number}]\n{text}")

            if not pages:
                raise ValueError(
                    "No readable text found. This PDF may be scanned "
                    "and require OCR."
                )

            return "\n\n".join(pages)

        except Exception as error:
            raise ValueError(
                f"Could not read PDF '{path.name}': {error}"
            ) from error

    # DOCX
    if suffix == ".docx":
        try:
            doc = Document(str(path))
            parts = []

            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    parts.append(paragraph.text.strip())

            for table_number, table in enumerate(doc.tables, start=1):
                parts.append(f"[Table {table_number}]")

                for row in table.rows:
                    values = [
                        cell.text.strip().replace("\n", " ")
                        for cell in row.cells
                    ]

                    if any(values):
                        parts.append(" | ".join(values))

            return "\n".join(parts)

        except Exception as error:
            raise ValueError(
                f"Could not read DOCX '{path.name}': {error}"
            ) from error

    # EXCEL
    if suffix in (".xlsx", ".xlsm"):
        workbook = None

        try:
            workbook = load_workbook(
                str(path),
                read_only=True,
                data_only=True
            )

            parts = []

            for sheet in workbook.worksheets:
                parts.append(f"\n[Sheet: {sheet.title}]")

                for row_number, row in enumerate(
                    sheet.iter_rows(values_only=True),
                    start=1
                ):
                    values = [
                        str(value).strip() if value is not None else ""
                        for value in row
                    ]

                    if any(values):
                        parts.append(
                            f"Row {row_number}: " + " | ".join(values)
                        )

            return "\n".join(parts)

        except Exception as error:
            raise ValueError(
                f"Could not read Excel file '{path.name}': {error}"
            ) from error

        finally:
            if workbook is not None:
                workbook.close()

    # CSV
    if suffix == ".csv":
        try:
            parts = []

            with open(
                path,
                "r",
                encoding="utf-8-sig",
                errors="replace",
                newline=""
            ) as file:
                reader = csv.reader(file)

                for row_number, row in enumerate(reader, start=1):
                    if any(value.strip() for value in row):
                        parts.append(
                            f"Row {row_number}: " + " | ".join(row)
                        )

            return "\n".join(parts)

        except Exception as error:
            raise ValueError(
                f"Could not read CSV '{path.name}': {error}"
            ) from error

    # TXT / MARKDOWN
    if suffix in (".txt", ".md"):
        try:
            return path.read_text(
                encoding="utf-8",
                errors="replace"
            )

        except Exception as error:
            raise ValueError(
                f"Could not read text file '{path.name}': {error}"
            ) from error

    raise ValueError(f"Unsupported file type: {suffix}")


def split_text(text, chunk_size=1000, overlap=150):
    """Split text into overlapping chunks, preferring word boundaries."""

    text = (text or "").strip()

    if not text:
        return []

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Prefer a paragraph or sentence boundary.
        if end < len(text):
            boundary = text.rfind("\n", start, end)

            if boundary <= start + chunk_size // 2:
                boundary = text.rfind(". ", start, end)

            if boundary <= start + chunk_size // 2:
                boundary = text.rfind(" ", start, end)

            if boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks
