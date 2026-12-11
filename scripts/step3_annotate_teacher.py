import json
import os
import re
import time
import urllib.request
import urllib.error

BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b"
]

SYSTEM_PROMPT = """You are an expert legal analyst. Read the provided document excerpt and extract structured data in strict JSON format.

Output ONLY a valid JSON object with these exact top-level keys:
1. "document_type": string (e.g., "Residential Lease Agreement", "Employment Offer Letter", "Commercial Contract", or "Non-Legal Document").
2. "form_fields": object with snake_case keys containing concrete extracted values (parties, dates, amounts, notice_period, governing_law, etc.). Omit fields not present in the text. Use {} if none.
3. "clauses": array of objects (empty [] for Non-Legal Documents). Each object must have:
   - "category": string (e.g., "Termination & Notice", "Liability & Indemnification", "Payment & Revenue Share", "Governing Law & Jurisdiction", "Non-Compete & Exclusivity", "IP Ownership & Licensing", "Penalties & Liquidated Damages", "Confidentiality")
   - "exact_quote": string copied VERBATIM character-for-character from the document text
   - "plain_english": string explaining the clause clearly in 1-2 simple sentences
   - "risk_flag": string, strictly one of "LOW", "MEDIUM", or "HIGH"
"""

def get_api_keys():
    multi = os.environ.get("GROQ_KEYS", "").strip()
    if multi:
        keys = [k.strip() for k in multi.split(",") if k.strip()]
        if keys:
            return keys
    single = os.environ.get("LLM_API_KEY", "").strip()
    if single:
        return [single]
    raise ValueError("Set GROQ_KEYS='key1,key2,key3' before running.")

def call_teacher(raw_text, api_key, model_name):
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Analyze this document:\n\n{raw_text}"}
        ],
        "temperature": 0.1,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"}
    }
    if "gpt-oss" in model_name:
        payload["reasoning_effort"] = "low"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0"
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
        parsed = json.loads(content)
        if not isinstance(parsed, dict) or not {"document_type", "form_fields", "clauses"}.issubset(parsed.keys()):
            raise ValueError("Missing required top-level JSON keys")
        return parsed

def load_raw_docs(paths):
    docs = []
    for path in paths:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        docs.append(json.loads(line))
    return docs

def annotate_all(input_paths, output_path):
    api_keys = get_api_keys()
    combos = [(k, m) for k in api_keys for m in MODELS]
    docs = load_raw_docs(input_paths)

    existing_count = 0
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            existing_count = sum(1 for line in f if line.strip())

    print(f"Loaded {len(api_keys)} API key(s) -> {len(combos)} total model buckets.")
    print(f"Resuming from: {existing_count} of {len(docs)}")

    combo_idx = 0
    consec_429 = 0
    doc_errors = 0
    idx = existing_count

    with open(output_path, "a", encoding="utf-8") as out_f:
        while idx < len(docs):
            if combo_idx >= len(combos):
                print(f"All {len(combos)} key/model buckets exhausted at {idx}/{len(docs)}.")
                break

            api_key, model_name = combos[combo_idx]
            key_label = f"Key #{(combo_idx // len(MODELS)) + 1}"

            try:
                annotation = call_teacher(docs[idx]["raw_text"], api_key, model_name)
                record = {
                    "source": docs[idx].get("source", "unknown"),
                    "document_type_hint": docs[idx].get("document_type_hint", ""),
                    "raw_text": docs[idx]["raw_text"],
                    "annotation": annotation
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()

                idx += 1
                consec_429 = 0
                doc_errors = 0

                if idx % 10 == 0 or idx == len(docs):
                    print(f"Annotated {idx}/{len(docs)} [{key_label} | {model_name}]")

                time.sleep(2.2)

            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")
                if e.code == 429:
                    consec_429 += 1
                    if consec_429 <= 3:
                        wait_time = 15 * consec_429
                        print(f"Rate limited (429) on {key_label} ({model_name}). Waiting {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        combo_idx += 1
                        consec_429 = 0
                        if combo_idx < len(combos):
                            next_key = f"Key #{(combo_idx // len(MODELS)) + 1}"
                            print(f"Daily cap reached. Switching to {next_key} | {combos[combo_idx][1]}...")
                else:
                    doc_errors += 1
                    print(f"HTTP {e.code} on doc {idx}: {err_body[:160]}")
                    time.sleep(4)
                    if doc_errors >= 4:
                        print(f"Skipping doc {idx} after repeated HTTP errors.")
                        idx += 1
                        doc_errors = 0

            except Exception as e:
                doc_errors += 1
                print(f"Error on doc {idx} ({key_label} | {model_name}): {e}")
                time.sleep(3)
                if doc_errors >= 4:
                    print(f"Skipping doc {idx} after repeated parse/network errors.")
                    idx += 1
                    doc_errors = 0

    print("Step 3 run finished. Total saved rows:", idx)

if __name__ == "__main__":
    annotate_all(
        ["data/raw_cuad.jsonl", "data/raw_indian.jsonl"],
        "data/annotated_raw.jsonl"
    )