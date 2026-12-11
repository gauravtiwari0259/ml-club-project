import json
import re

KEY_MAP = {
    "party_1": "party_a",
    "party_2": "party_b",
    "licensor": "party_a",
    "licensee": "party_b",
}

REDACT_RE = re.compile(r"(\[REDACTED\]|\*{3,}|X{4,})", re.I)

SYS_MSG = (
    "Extract structured legal metadata, form fields, and plain-English clause "
    "summaries as valid JSON matching the target schema."
)

def clean_val(v):
    if isinstance(v, str):
        s = re.sub(r"\s+", " ", v).strip()
        return None if not s or REDACT_RE.search(s) else s
    if isinstance(v, list):
        items = [clean_val(x) for x in v]
        return [x for x in items if x is not None]
    if isinstance(v, dict):
        return {k: clean_val(val) for k, val in v.items()}
    return v

def norm_fields(ff):
    if not isinstance(ff, dict):
        return {}
    out = {}
    for k, v in ff.items():
        nk = KEY_MAP.get(k, k)
        cv = clean_val(v)
        if cv is not None and cv != []:
            out[nk] = cv
    return out

def norm_clauses(cl):
    if not isinstance(cl, list):
        return []
    out = []
    for c in cl:
        if not isinstance(c, dict):
            continue
        item = {
            "category": clean_val(c.get("category")) or "General",
            "exact_quote": clean_val(c.get("exact_quote")),
            "plain_english": clean_val(c.get("plain_english")),
            "risk_flag": clean_val(c.get("risk_flag")) or "low",
        }
        if item["exact_quote"] and item["plain_english"]:
            out.append(item)
    return out

def run(src, clean_dst, chatml_dst):
    seen = set()
    kept = 0
    dropped = 0
    with open(src, "r", encoding="utf-8") as f, \
         open(clean_dst, "w", encoding="utf-8") as fc, \
         open(chatml_dst, "w", encoding="utf-8") as fm:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1
                continue
            txt = re.sub(r"\s+", " ", r.get("raw_text", "")).strip()
            ann = r.get("annotation")
            if not txt or not isinstance(ann, dict) or txt in seen:
                dropped += 1
                continue
            seen.add(txt)
            doc_type = clean_val(ann.get("document_type")) or clean_val(r.get("document_type_hint")) or "Commercial Contract"
            clean_ann = {
                "document_type": doc_type,
                "form_fields": norm_fields(ann.get("form_fields", {})),
                "clauses": norm_clauses(ann.get("clauses", [])),
            }
            rec = {
                "source": r.get("source", "cuad"),
                "document_type_hint": doc_type,
                "raw_text": txt,
                "annotation": clean_ann,
            }
            msg = {
                "messages": [
                    {"role": "system", "content": SYS_MSG},
                    {"role": "user", "content": f"Document Type Hint: {doc_type}\n\nContract Excerpt:\n{txt}"},
                    {"role": "assistant", "content": json.dumps(clean_ann, ensure_ascii=False)},
                ]
            }
            fc.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fm.write(json.dumps(msg, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept={kept} dropped={dropped}")

if __name__ == "__main__":
    run("annotated_raw.jsonl", "annotated_clean.jsonl", "train_chatml.jsonl")