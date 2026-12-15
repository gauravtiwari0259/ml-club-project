import re
from typing import Any, Dict, List, Tuple

import pymupdf

PII_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[REDACTED_ID]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),
    (re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]

_RISK_RANK = {"low": 1, "medium": 2, "high": 3}


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract text from TXT or PDF locally using PyMuPDF with OCR fallback."""
    if (filename or "").lower().endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore").strip()

    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    pages: List[str] = []
    try:
        for page_num, page in enumerate(doc, start=1):
            txt = page.get_text("text").strip()
            if len(txt) < 40 or "\ufffd" in txt:
                try:
                    tp = page.get_textpage_ocr(language="eng", dpi=300, full=True)
                    ocr_txt = page.get_text("text", textpage=tp).strip()
                    if ocr_txt:
                        txt = ocr_txt
                except Exception:
                    pass
            if txt:
                pages.append(f"--- PAGE {page_num} ---\n{txt}")
    finally:
        doc.close()

    return "\n\n".join(pages)


def redact_pii(text: str) -> str:
    """Mask IDs, PANs, Indian phone numbers, and emails locally."""
    if not text:
        return text
    for pat, repl in PII_PATTERNS:
        text = pat.sub(repl, text)
    return text


def chunk_text(text: str, max_words: int = 900, overlap: int = 120) -> List[str]:
    """Split text into overlapping word chunks (~900 words ≈ ~1,150-1,200 tokens)."""
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []
    chunks: List[str] = []
    step = max(1, max_words - overlap)
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def deduplicate_items(items: List[Any]) -> List[Dict[str, Any]]:
    """Merge duplicate extracted items across chunks, keeping highest risk and longest quote."""
    merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
    order: List[Tuple[str, str]] = []

    for raw in items:
        row = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
        field = str(row.get("field_name") or "").strip()
        if not field:
            continue
        info = str(row.get("required_info") or "").strip()
        key = (re.sub(r"\s+", " ", field.lower()), re.sub(r"\s+", " ", info.lower()))

        risk = str(row.get("risk_flag") or "medium").strip().lower()
        if risk not in _RISK_RANK:
            risk = "medium"

        quote = row.get("exact_clause_quote")
        quote_str = str(quote).strip() if quote else None
        plain = str(row.get("plain_english") or "").strip()

        if key not in merged:
            merged[key] = {
                "field_name": field,
                "required_info": info or "Not specified in excerpt",
                "plain_english": plain,
                "exact_clause_quote": quote_str,
                "risk_flag": risk,
            }
            order.append(key)
        else:
            existing = merged[key]
            if _RISK_RANK[risk] > _RISK_RANK[existing["risk_flag"]]:
                existing["risk_flag"] = risk
            if len(plain) > len(existing["plain_english"]):
                existing["plain_english"] = plain
            if quote_str and (
                not existing["exact_clause_quote"]
                or len(quote_str) > len(existing["exact_clause_quote"])
            ):
                existing["exact_clause_quote"] = quote_str

    return [merged[k] for k in order]
