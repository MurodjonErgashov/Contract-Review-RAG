"""Cut a contract into clause-sized chunks that remember where they came from."""
import re
from dataclasses import dataclass

from . import config

# "12. TERMINATION", "12.3 Fees", "ARTICLE IV", "Section 7"
HEADING = re.compile(r"^\s*((ARTICLE|SECTION|Article|Section)\s+[\dIVXLC]+\b.*|\d{1,2}(\.\d{1,2})*\.?\s+[A-Z].*)$")


@dataclass
class Chunk:
    id: int
    start: int       # character offsets in the original text, used for citations and evals
    end: int
    text: str
    section: str     # last heading seen
    contract: str

    @property
    def header(self):
        return f"Contract: {self.contract} | Section: {self.section or 'preamble'}"


def _pieces(text, limit):
    """(start, end) of each line, long lines cut at sentence ends."""
    for line in re.finditer(r"[^\n]*\n?", text):
        start, end = line.span()
        while end - start > limit:
            window = text[start:start + limit]
            cut = max(window.rfind(". "), window.rfind("; "))
            cut = cut + 2 if cut > limit // 3 else (window.rfind(" ") + 1 or limit)
            yield start, start + cut
            start += cut
        if end > start:
            yield start, end


def chunk(text, contract="", size=None):
    size = size or config.CHUNK_CHARS
    chunks, start, end, section, current = [], None, None, "", ""

    def close():
        if start is not None and text[start:end].strip():
            chunks.append(Chunk(len(chunks), start, end, text[start:end].strip(), section, contract))

    for a, b in _pieces(text, size):
        line = text[a:b].strip()
        heading = line[:80] if len(line) < 120 and HEADING.match(line) else ""
        # start a new chunk when full, or at a new heading once the chunk has real content
        if start is not None and (b - start > size or (heading and end - start > size // 3)):
            close()
            start = None
        if start is None:
            start, section = a, heading or current
        current = heading or current
        section = section or heading
        end = b
    close()
    return chunks
