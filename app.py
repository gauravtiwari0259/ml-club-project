import json
import sys
from pathlib import Path
from typing import List, Literal, Optional
import streamlit as st
from ollama import chat
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ingest import chunk_text, extract_text, redact_pii

SYS_MSG = (
    "Extract legal fields and clauses as a JSON array. Each object must contain "
    "only these 5 keys: field_name, required_info, plain_english, exact_clause_quote, risk_flag. "
    "Output valid JSON only."
)

class ClauseItem(BaseModel):
    field_name: str
    required_info: str
    plain_english: str
    exact_clause_quote: Optional[str]
    risk_flag: Literal["low", "medium", "high"]

class ExtractionResult(BaseModel):
    items: List[ClauseItem]

st.set_page_config(page_title="Offline Legal Form Assistant", layout="wide")
st.title("Offline Legal Document Simplifier & Form Filler")

col1, col2 = st.columns([2, 1])
with col1:
    uploaded = st.file_uploader("Upload Contract (PDF or TXT)", type=["pdf", "txt"])
    pasted = st.text_area("Or paste contract text directly", height=160)
with col2:
    doc_hint = st.selectbox(
        "Document Type Hint",
        [
            "Commercial Contract",
            "Rental / Lease Agreement",
            "Non-Disclosure Agreement (NDA)",
            "Loan / Service Agreement",
            "Employment Agreement",
        ],
    )
    mask_pii = st.checkbox("Mask PII (ID / PAN / Phone / Email) locally", value=True)
    run_btn = st.button("Extract & Simplify", type="primary")

if run_btn:
    raw = extract_text(uploaded.read(), uploaded.name) if uploaded else pasted.strip()
    if not raw:
        st.error("Upload a PDF/TXT file or paste contract text first.")
        st.stop()

    processed = redact_pii(raw) if mask_pii else raw
    chunks = chunk_text(processed)
    st.info(f"Processing {len(chunks)} chunk(s) offline via legal-qwen...")

    seen = set()
    merged = []
    bar = st.progress(0)
    for idx, ch in enumerate(chunks, 1):
        res = chat(
            model="legal-qwen",
            messages=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": f"Document Type Hint: {doc_hint}\n\nContract Excerpt:\n{ch}"},
            ],
            format=ExtractionResult.model_json_schema(),
            options={"temperature": 0, "num_ctx": 2048},
        )
        parsed = ExtractionResult.model_validate_json(res.message.content)
        for item in parsed.items:
            key = (item.field_name.strip().lower(), item.required_info.strip().lower())
            if key not in seen:
                seen.add(key)
                merged.append(item.model_dump())
        bar.progress(idx / len(chunks))

    st.session_state["results"] = merged

if "results" in st.session_state and st.session_state["results"]:
    items = st.session_state["results"]
    high_risks = [x for x in items if x["risk_flag"] == "high"]
    if high_risks:
        st.subheader(f"High-Risk Clauses Flagged ({len(high_risks)})")
        for r in high_risks:
            st.error(f"**{r['field_name']}**: {r['plain_english']}\n\n> {r['exact_clause_quote'] or 'N/A'}")

    st.subheader("Extracted Form Fields & Plain-English Breakdown (Editable)")
    edited = st.data_editor(items, num_rows="dynamic", use_container_width=True)
    st.download_button(
        label="Download Filled Form JSON",
        data=json.dumps(edited, indent=2, ensure_ascii=False),
        file_name="filled_legal_form.json",
        mime="application/json",
    )