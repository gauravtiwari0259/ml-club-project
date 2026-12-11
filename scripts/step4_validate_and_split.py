import hashlib
import json
import os
import random
import re

VALID_RISKS = {"LOW", "MEDIUM", "HIGH"}

STUDENT_SYSTEM_PROMPT = (
    "You are an offline legal document assistant. Analyze the document and return ONLY a valid JSON object "
    "with keys: document_type (string), form_fields (snake_case key-value object), and clauses "
    "(array of objects with category, exact_quote, plain_english, and risk_flag)."
)

def normalize_text(text):
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip()

def to_snake_case(key):
    return re.sub(r"[^a-zA-Z0-9]+", "_", str(key).strip().lower()).strip("_")

def normalize_risk(risk_val):
    r = str(risk_val).strip().upper()
    if "HIGH" in r:
        return "HIGH"
    if "MED" in r or "MOD" in r:
        return "MEDIUM"
    if "LOW" in r or "NONE" in r:
        return "LOW"
    return ""

def snap_verbatim_quote(quote, raw_text):
    quote = str(quote).strip()
    if not quote:
        return None
    if quote in raw_text:
        return quote

    # Match the exact sequence of words in raw_text regardless of minor punctuation/spacing/case diffs
    words = re.findall(r"[a-zA-Z0-9]+", quote)
    if len(words) >= 3:
        pattern = r"[\W_]*".join(re.escape(w) for w in words)
        m = re.search(pattern, raw_text, flags=re.IGNORECASE)
        if m:
            return m.group(0).strip()

    # If the teacher used "..." to abbreviate a clause, match the longest contiguous part verbatim
    parts = [p.strip() for p in re.split(r"\.\.\.|…", quote) if len(re.findall(r"[a-zA-Z0-9]+", p)) >= 5]
    if parts:
        longest = max(parts, key=len)
        seg_words = re.findall(r"[a-zA-Z0-9]+", longest)
        pattern = r"[\W_]*".join(re.escape(w) for w in seg_words)
        m = re.search(pattern, raw_text, flags=re.IGNORECASE)
        if m:
            return m.group(0).strip()

    return None

def estimate_tokens(text):
    return int(len(text) / 4.0)

def validate_and_split(input_path, train_path, val_path):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Missing {input_path}")

    stats = {
        "total_read": 0,
        "dropped_bad_schema": 0,
        "dropped_no_valid_clauses": 0,
        "dropped_duplicate": 0,
        "dropped_too_long": 0,
        "individual_clauses_filtered": 0,
        "kept_valid": 0
    }

    seen_hashes = set()
    clean_records = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["total_read"] += 1

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["dropped_bad_schema"] += 1
                continue

            raw_text = str(row.get("raw_text", "")).strip()
            ann = row.get("annotation")
            if not raw_text or not isinstance(ann, dict):
                stats["dropped_bad_schema"] += 1
                continue

            doc_type = str(ann.get("document_type", "")).strip()
            raw_fields = ann.get("form_fields") if ann.get("form_fields") is not None else {}
            raw_clauses = ann.get("clauses") if ann.get("clauses") is not None else []

            if not doc_type or not isinstance(raw_fields, dict) or not isinstance(raw_clauses, list):
                stats["dropped_bad_schema"] += 1
                continue

            clean_fields = {}
            for k, v in raw_fields.items():
                sk = to_snake_case(k)
                if sk and v is not None and str(v).strip() != "":
                    clean_fields[sk] = v

            clean_clauses = []
            for c in raw_clauses:
                if not isinstance(c, dict):
                    stats["individual_clauses_filtered"] += 1
                    continue
                cat = str(c.get("category", "")).strip()
                plain = str(c.get("plain_english", "")).strip()
                risk = normalize_risk(c.get("risk_flag", ""))
                matched_quote = snap_verbatim_quote(c.get("exact_quote", ""), raw_text)

                if not cat or not plain or risk not in VALID_RISKS or not matched_quote:
                    stats["individual_clauses_filtered"] += 1
                    continue

                clean_clauses.append({
                    "category": cat,
                    "exact_quote": matched_quote,
                    "plain_english": plain,
                    "risk_flag": risk
                })

            is_non_legal = "non-legal" in doc_type.lower() or "non_legal" in doc_type.lower()
            if not clean_clauses and not is_non_legal:
                stats["dropped_no_valid_clauses"] += 1
                continue

            norm_raw = normalize_text(raw_text)
            doc_hash = hashlib.sha256(norm_raw.lower().encode("utf-8")).hexdigest()
            if doc_hash in seen_hashes:
                stats["dropped_duplicate"] += 1
                continue
            seen_hashes.add(doc_hash)

            clean_output_obj = {
                "document_type": doc_type,
                "form_fields": clean_fields,
                "clauses": clean_clauses
            }
            assistant_str = json.dumps(clean_output_obj, ensure_ascii=False)

            total_est_tokens = estimate_tokens(STUDENT_SYSTEM_PROMPT + raw_text + assistant_str)
            if total_est_tokens > 2000:
                stats["dropped_too_long"] += 1
                continue

            clean_records.append({
                "source": row.get("source", "unknown"),
                "document_type": doc_type,
                "messages": [
                    {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
                    {"role": "user", "content": raw_text},
                    {"role": "assistant", "content": assistant_str}
                ]
            })
            stats["kept_valid"] += 1

    random.seed(42)
    random.shuffle(clean_records)

    split_idx = int(len(clean_records) * 0.90)
    train_rows = clean_records[:split_idx]
    val_rows = clean_records[split_idx:]

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n--- Validation & Split Report ---")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print(f"train.jsonl rows: {len(train_rows)}")
    print(f"val.jsonl rows:   {len(val_rows)}")

if __name__ == "__main__":
    validate_and_split(
        "data/annotated_raw.jsonl",
        "data/train.jsonl",
        "data/val.jsonl"
    )