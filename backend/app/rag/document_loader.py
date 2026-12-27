from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Optional

MAX_PDF_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
MIN_EXTRACTABLE_CHARS_FOR_NON_OCR = 20


class DocumentLoadError(Exception):
    """Raised when an uploaded or local PDF is invalid, empty, corrupted, or requires OCR."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        error_code: str = "INVALID_PDF",
        needs_ocr: bool = False,
        document_name: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.needs_ocr = needs_ocr
        self.document_name = document_name


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int  # 1-indexed
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    document_id: str
    filename: str
    document_title: str
    file_hash: str
    total_pages: int
    extracted_page_count: int
    skipped_empty_page_count: int
    pages: list[ExtractedPage]
    source_organization: Optional[str] = None
    publication_date: Optional[str] = None
    source_url: Optional[str] = None


def _clean_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _normalize_page_text(raw_text: str) -> str:
    lines = [line.strip() for line in (raw_text or "").splitlines()]
    non_empty_lines = [line for line in lines if line]
    return "\n".join(non_empty_lines).strip()


def extract_pdf_from_bytes(
    pdf_bytes: bytes,
    filename: str,
    document_title: str | None = None,
    source_organization: str | None = None,
    publication_date: str | None = None,
    source_url: str | None = None,
) -> LoadedDocument:
    """
    Validate and extract text page-by-page from PDF bytes using PyMuPDF (fitz).
    Preserves 1-indexed page numbers, skips empty/unreadable pages safely, and raises
    DocumentLoadError(needs_ocr=True) for scanned/image-only PDFs.
    """
    safe_filename = Path(filename or "document.pdf").name
    if Path(safe_filename).suffix.lower() != ".pdf":
        raise DocumentLoadError(
            message="Unsupported file format. Only .pdf documents are allowed.",
            status_code=415,
            error_code="UNSUPPORTED_FILE_EXTENSION",
            document_name=safe_filename,
        )

    if not pdf_bytes:
        raise DocumentLoadError(
            message="Uploaded PDF file is empty.",
            status_code=400,
            error_code="EMPTY_FILE",
            document_name=safe_filename,
        )

    if len(pdf_bytes) > MAX_PDF_SIZE_BYTES:
        raise DocumentLoadError(
            message=f"PDF exceeds maximum allowed size of {MAX_PDF_SIZE_BYTES // (1024 * 1024)} MB.",
            status_code=413,
            error_code="FILE_TOO_LARGE",
            document_name=safe_filename,
        )

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    try:
        import pymupdf

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception:
        raise DocumentLoadError(
            message="Uploaded file is corrupted or not a readable PDF document.",
            status_code=400,
            error_code="CORRUPTED_PDF",
            document_name=safe_filename,
        ) from None

    try:
        if getattr(doc, "needs_pass", False) and doc.is_encrypted:
            raise DocumentLoadError(
                message="Encrypted or password-protected PDFs are not supported.",
                status_code=400,
                error_code="ENCRYPTED_PDF",
                document_name=safe_filename,
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise DocumentLoadError(
                message="PDF document contains zero pages.",
                status_code=400,
                error_code="EMPTY_PDF",
                document_name=safe_filename,
            )

        pdf_meta = doc.metadata or {}
        resolved_title = (
            _clean_optional_str(document_title)
            or _clean_optional_str(pdf_meta.get("title"))
            or Path(safe_filename).stem
        )

        extracted_pages: list[ExtractedPage] = []
        skipped_empty = 0
        total_chars = 0

        for idx in range(total_pages):
            try:
                page = doc.load_page(idx)
                raw_text = page.get_text("text")
            except Exception:
                skipped_empty += 1
                continue

            cleaned_text = _normalize_page_text(raw_text)
            if not cleaned_text:
                skipped_empty += 1
                continue

            total_chars += len(cleaned_text)
            extracted_pages.append(ExtractedPage(page_number=idx + 1, text=cleaned_text))

        if not extracted_pages or total_chars < MIN_EXTRACTABLE_CHARS_FOR_NON_OCR:
            raise DocumentLoadError(
                message=(
                    "No extractable text was found in this PDF. It appears to be a scanned "
                    "or image-only PDF and requires OCR before ingestion."
                ),
                status_code=422,
                error_code="SCANNED_PDF_NEEDS_OCR",
                needs_ocr=True,
                document_name=safe_filename,
            )

        return LoadedDocument(
            document_id=file_hash[:16],
            filename=safe_filename,
            document_title=resolved_title,
            file_hash=file_hash,
            total_pages=total_pages,
            extracted_page_count=len(extracted_pages),
            skipped_empty_page_count=skipped_empty,
            pages=extracted_pages,
            source_organization=_clean_optional_str(source_organization),
            publication_date=_clean_optional_str(publication_date),
            source_url=_clean_optional_str(source_url),
        )
    finally:
        doc.close()


def extract_pdf_from_path(
    pdf_path: Path,
    document_title: str | None = None,
    source_organization: str | None = None,
    publication_date: str | None = None,
    source_url: str | None = None,
) -> LoadedDocument:
    """Read and extract an owner-supplied local PDF file without modifying the source file."""
    return extract_pdf_from_bytes(
        pdf_bytes=pdf_path.read_bytes(),
        filename=pdf_path.name,
        document_title=document_title,
        source_organization=source_organization,
        publication_date=publication_date,
        source_url=source_url,
    )
