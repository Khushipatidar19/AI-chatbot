import io
import logging
import os
from typing import IO, Optional, Union

from dotenv import find_dotenv, load_dotenv
from PyPDF2 import PdfReader
from pdf2image import convert_from_bytes
import pytesseract

# Load environment variables from .env before reading paths.
dotenv_path = find_dotenv()
if dotenv_path:
    load_dotenv(dotenv_path)

# Default paths for external binaries. These can be overridden with environment variables.
DEFAULT_TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
DEFAULT_POPPLER_PATH = os.getenv(
    "POPPLER_PATH",
    r"C:\poppler\poppler-26.02.0\Library\bin"
)

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def extract_text(
    pdf_file: Union[bytes, bytearray, IO[bytes]],
    poppler_path: Optional[str] = None,
    tesseract_cmd: Optional[str] = None,
) -> str:
    """Extract text from a PDF page-by-page.

    For each page:
    - use PyPDF2 text extraction if possible
    - otherwise use OCR only for that page

    Returns a single combined text string.
    """

    if poppler_path is None:
        poppler_path = DEFAULT_POPPLER_PATH

    if tesseract_cmd is None:
        tesseract_cmd = DEFAULT_TESSERACT_CMD

    if not os.path.isdir(poppler_path):
        logger.warning(
            "Poppler path does not exist: %s. OCR may fail if scanned pages are present.",
            poppler_path,
        )

    if not os.path.isfile(tesseract_cmd):
        logger.warning(
            "Tesseract executable not found: %s. OCR may fail.",
            tesseract_cmd,
        )

    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    pdf_bytes = _read_pdf_bytes(pdf_file)
    if not pdf_bytes:
        logger.warning("Empty PDF input received.")
        return ""

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        logger.info("Loaded PDF with %d pages.", len(reader.pages))
    except Exception:
        logger.exception("Failed to read PDF with PyPDF2.")
        return ""

    extracted_pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = _extract_page_text(page, page_number)

        if page_text.strip():
            extracted_pages.append(page_text.strip())
            continue

        logger.info("Page %d has no selectable text; using OCR.", page_number)
        ocr_text = _extract_page_text_ocr(
            pdf_bytes,
            page_number,
            poppler_path,
        )

        if ocr_text:
            extracted_pages.append(ocr_text)
        else:
            logger.warning("Page %d produced no text after OCR.", page_number)

    combined_text = "\n\n".join(extracted_pages).strip()
    logger.info("Completed PDF extraction: total text length=%d.", len(combined_text))
    return combined_text


def _read_pdf_bytes(pdf_file: Union[bytes, bytearray, IO[bytes]]) -> bytes:
    if isinstance(pdf_file, (bytes, bytearray)):
        return bytes(pdf_file)

    if hasattr(pdf_file, "seek"):
        try:
            pdf_file.seek(0)
        except Exception:
            logger.debug("Unable to rewind PDF file object before reading.")

    try:
        return pdf_file.read() or b""
    except Exception:
        logger.exception("Failed to read bytes from PDF file object.")
        return b""


def _extract_page_text(page, page_number: int) -> str:
    try:
        text = page.extract_text() or ""
        trimmed = text.strip()
        if trimmed:
            logger.debug(
                "Page %d: extracted %d chars with PyPDF2.",
                page_number,
                len(trimmed),
            )
        else:
            logger.debug("Page %d: no text extracted by PyPDF2.", page_number)
        return text
    except Exception:
        logger.exception("Page %d: PyPDF2 extraction error.", page_number)
        return ""


def _extract_page_text_ocr(
    pdf_bytes: bytes,
    page_number: int,
    poppler_path: str,
) -> str:
    try:
        images = convert_from_bytes(
            pdf_bytes,
            first_page=page_number,
            last_page=page_number,
            poppler_path=poppler_path,
        )
    except Exception:
        logger.exception("Page %d: pdf2image conversion failed.", page_number)
        return ""

    if not images:
        logger.warning("Page %d: no image returned from pdf2image.", page_number)
        return ""

    try:
        image = images[0]
        ocr_text = pytesseract.image_to_string(image) or ""
        stripped_text = ocr_text.strip()
        if stripped_text:
            logger.debug(
                "Page %d: OCR extracted %d chars.",
                page_number,
                len(stripped_text),
            )
        else:
            logger.warning("Page %d: OCR returned empty text.", page_number)
        return stripped_text
    except Exception:
        logger.exception("Page %d: OCR processing failed.", page_number)
        return ""
