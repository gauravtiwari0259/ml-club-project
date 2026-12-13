import re
import pymupdf

PII_PATTERNS = [
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[REDACTED_ID]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),
    (re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]

def extract_text(file_bytes: bytes, filename: str) -> str:
    if filename.lower().endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore").strip()
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    pages = []
    for page in doc:
        txt = page.get_text("text").strip()
        if len(txt) < 40:
            try:
                tp = page.get_textpage_ocr(language="eng", dpi=300, full=True)
                txt = page.get_text("text", textpage=tp).strip()
            except Exception:
                pass
        if txt:
            pages.append(txt)
    return "\n\n".join(pages)

def redact_pii(text: str) -> str:
    for pat, repl in PII_PATTERNS:
        text = pat.sub(repl, text)
    return text

def chunk_text(text: str, max_words: int = 900, overlap: int = 100) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text] if text.strip() else []
    chunks = []
    step = max_words - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks