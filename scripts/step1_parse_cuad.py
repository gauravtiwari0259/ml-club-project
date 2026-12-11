import ast
import csv
import io
import json
import random
import re
import zipfile

csv.field_size_limit(10000000)

CATEGORY_MAP = {
    "Governing Law": "Governing Law & Jurisdiction",
    "Termination For Convenience": "Termination & Notice",
    "Notice Period To Terminate Renewal": "Termination & Notice",
    "Non-Compete": "Non-Compete & Exclusivity",
    "Exclusivity": "Non-Compete & Exclusivity",
    "Ip Ownership Assignment": "IP Ownership & Licensing",
    "License Grant": "IP Ownership & Licensing",
    "Cap On Liability": "Liability & Indemnification",
    "Uncapped Liability": "Liability & Indemnification",
    "Liquidated Damages": "Penalties & Liquidated Damages",
    "Revenue/Profit Sharing": "Payment & Revenue Share",
    "Minimum Commitment": "Payment & Revenue Share",
    "Post-Termination Services": "Post-Termination Obligations",
    "Audit Rights": "Audit & Compliance Rights",
    "Change Of Control": "Change of Control & Assignment",
    "Anti-Assignment": "Change of Control & Assignment"
}

def clean_sec_text(text):
    text = re.sub(r"Source:\s*.*?\n", " ", text)
    text = re.sub(r"Page\s+\d+\s+of\s+\d+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"Exhibit\s+\d+(\.\d+)?", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\*+\]", "[REDACTED]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_cuad_chunks(zip_path, output_path, target_chunks=340):
    chunks = []
    random.seed(42)

    with zipfile.ZipFile(zip_path, "r") as z:
        csv_name = ""
        for name in z.namelist():
            if name.endswith("master_clauses.csv"):
                csv_name = name
                break

        with z.open(csv_name) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
            for row in reader:
                extracted = []
                for col, clean_cat in CATEGORY_MAP.items():
                    if col not in row or not row[col]:
                        continue
                    try:
                        spans = ast.literal_eval(str(row[col]))
                    except (ValueError, SyntaxError):
                        continue
                    if not isinstance(spans, list):
                        continue
                    for span in spans:
                        cleaned = clean_sec_text(str(span))
                        if 55 <= len(cleaned) <= 750 and cleaned[0].isupper() and cleaned[-1] in ".;)\"":
                            extracted.append({
                                "category": clean_cat,
                                "exact_quote": cleaned
                            })

                if len(extracted) < 2:
                    continue

                random.shuffle(extracted)
                limit = min(4, len(extracted))
                selected = extracted[:random.randint(2, limit)]
                combined_text = "\n\n".join(item["exact_quote"] for item in selected)

                if 250 <= len(combined_text) <= 2500:
                    chunks.append({
                        "source": "cuad",
                        "document_type_hint": "Commercial Contract",
                        "raw_text": combined_text
                    })

    random.shuffle(chunks)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in chunks[:target_chunks]:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("Wrote CUAD chunks to", output_path, ":", min(len(chunks), target_chunks))

if __name__ == "__main__":
    build_cuad_chunks("data/CUAD_v1.zip", "data/raw_cuad.jsonl")