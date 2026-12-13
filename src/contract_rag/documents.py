"""Read an uploaded or local contract into plain text."""
import io

from pypdf import PdfReader


def read_text(name, data):
    """PDF or text bytes to a string."""
    if name.lower().endswith(".pdf"):
        text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    else:
        text = data.decode("utf-8", errors="replace")
    if len(text.strip()) < 200:
        raise ValueError("Almost no text found. A scanned PDF needs OCR first.")
    return text
