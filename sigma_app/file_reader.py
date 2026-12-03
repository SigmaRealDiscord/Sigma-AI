from __future__ import annotations

from io import BytesIO
from pathlib import PurePath

import torch
from PIL import Image

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_FILES = 5
MAX_EXTRACTED_CHARS = 30000
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".kt",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".html", ".css", ".sql",
    ".sh", ".xml", ".log", ".csv",
}


def _image_tensor(raw: bytes) -> torch.Tensor:
    with Image.open(BytesIO(raw)) as source:
        image = source.convert("RGB").resize((224, 224))
        values = torch.tensor(list(image.getdata()), dtype=torch.float32)
        pixels = values.view(224, 224, 3).permute(2, 0, 1).div_(255.0)
        return (pixels - 0.5) / 0.5


def _extract_pdf(raw: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(BytesIO(raw))
    pages = []
    for index, page in enumerate(reader.pages[:100], start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {index}]\n{text}")
    return "\n\n".join(pages)


def _extract_docx(raw: bytes) -> str:
    from docx import Document
    document = Document(BytesIO(raw))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables[:30]:
        for row in table.rows[:100]:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _extract_xlsx(raw: bytes) -> str:
    from openpyxl import load_workbook
    workbook = load_workbook(BytesIO(raw), read_only=True, data_only=True)
    parts = []
    for sheet in workbook.worksheets[:20]:
        parts.append(f"[Sheet: {sheet.title}]")
        for row in sheet.iter_rows(max_row=300, values_only=True):
            values = [str(value) if value is not None else "" for value in row]
            if any(values):
                parts.append(" | ".join(values))
    workbook.close()
    return "\n".join(parts)


def read_attachments(files) -> tuple[str, list[torch.Tensor], list[str]]:
    """Extract supported documents and prepare image tensors without persisting uploads."""
    if len(files) > MAX_FILES:
        raise ValueError(f"Attach no more than {MAX_FILES} files at once.")
    text_parts: list[str] = []
    images: list[torch.Tensor] = []
    names: list[str] = []
    total_chars = 0

    for upload in files:
        filename = PurePath(upload.filename or "upload").name
        extension = PurePath(filename).suffix.lower()
        raw = upload.file.read(MAX_FILE_BYTES + 1)
        if not raw:
            raise ValueError(f"{filename} is empty.")
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(f"{filename} is larger than 20 MB.")
        names.append(filename)

        if extension in IMAGE_EXTENSIONS:
            if len(images) >= 3:
                raise ValueError("Attach no more than 3 images at once.")
            try:
                images.append(_image_tensor(raw))
            except Exception as exc:
                raise ValueError(f"{filename} is not a valid supported image.") from exc
        elif extension in TEXT_EXTENSIONS:
            try:
                extracted = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                extracted = raw.decode("utf-8", errors="replace")
            text_parts.append(f"[File: {filename}]\n{extracted}")
        elif extension == ".pdf":
            text_parts.append(f"[File: {filename}]\n{_extract_pdf(raw)}")
        elif extension == ".docx":
            text_parts.append(f"[File: {filename}]\n{_extract_docx(raw)}")
        elif extension == ".xlsx":
            text_parts.append(f"[File: {filename}]\n{_extract_xlsx(raw)}")
        else:
            raise ValueError(
                f"Unsupported file type: {filename}. Supported: images, PDF, DOCX, XLSX, CSV, TXT and source code."
            )

    extracted_text = "\n\n".join(text_parts)[:MAX_EXTRACTED_CHARS]
    return extracted_text, images, names
