import json
import os
import random
import time
import urllib.request
import urllib.error

API_KEY = os.environ.get("LLM_API_KEY", "")
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1/chat/completions")
MODEL_NAME = os.environ.get("GENERATOR_MODEL", "llama-3.1-8b-instant")

CATEGORY_TARGETS = [
    ("Residential Lease Agreement", 150),
    ("Commercial Lease Agreement", 90),
    ("Employment Offer Letter", 200),
    ("Non-Disclosure Agreement", 165),
    ("Service Agreement", 165),
    ("Loan Agreement", 115),
    ("Edge Case: Partial Fields Only", 35),
    ("Edge Case: Fair Zero-Risk Contract", 35),
    ("Non-Legal Document", 30)
]

LAYOUT_STYLES = [
    "Formal Indian non-judicial stamp paper deed with numbered clauses (1., 2., 3.) and WHEREAS recitals",
    "Corporate letter format with bulleted commercial terms and a closing jurisdiction paragraph",
    "Schedule-I summary table flattened into plain text followed by operative clauses",
    "Slightly messy OCR text extracted from a scanned PDF with irregular line breaks, 'Rs. XX,XXX/-' formatting, and statutory citations"
]

CITIES = [
    "Bengaluru, Karnataka", "Mumbai, Maharashtra", "Gurugram, Haryana",
    "Noida, Uttar Pradesh", "Hyderabad, Telangana", "Chennai, Tamil Nadu",
    "Pune, Maharashtra", "Kolkata, West Bengal", "Ahmedabad, Gujarat", "Jaipur, Rajasthan"
]

GENERATOR_SYSTEM_PROMPT = (
    "You are an Indian legal drafting expert creating realistic raw document excerpts for NLP training. "
    "Generate a single realistic document excerpt (250 to 550 words) matching the requested category, layout style, and jurisdiction. "
    "Use authentic Indian names, realistic Indian Rupee amounts (Rs. / INR), Indian statutory references where appropriate "
    "(e.g., Indian Contract Act 1872, Arbitration and Conciliation Act 1996, Section 138 NI Act), and complete grammatical sentences. "
    "Do NOT output markdown fences, titles explaining what you did, or JSON—output ONLY the raw document text."
)

def call_llm(system_prompt, user_prompt):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.85,
        "max_tokens": 850
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
            "User-Agent": "Mozilla/5.0"
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()

def generate_all_indian_docs(output_path):
    if not API_KEY:
        raise ValueError("LLM_API_KEY is not set.")

    random.seed(101)
    existing_count = 0
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            existing_count = sum(1 for _ in f)

    tasks = []
    for cat, count in CATEGORY_TARGETS:
        for _ in range(count):
            tasks.append((cat, random.choice(LAYOUT_STYLES), random.choice(CITIES), random.randint(10000, 99999)))
    random.shuffle(tasks)

    print("Resuming from:", existing_count, "of", len(tasks))

    with open(output_path, "a", encoding="utf-8") as out_f:
        for idx, (cat, style, city, seed_num) in enumerate(tasks):
            if idx < existing_count:
                continue

            if cat == "Non-Legal Document":
                user_prompt = (
                    f"Generate a realistic non-legal Indian business document (such as a GST tax invoice, "
                    f"university fee receipt, hospital discharge summary, or project meeting minutes) set in {city}. Seed: {seed_num}."
                )
            elif cat == "Edge Case: Partial Fields Only":
                user_prompt = (
                    f"Generate an informal or incomplete Indian agreement (rental, freelance, or NDA) set in {city} "
                    f"where several standard fields (like execution date, lock-in period, or deposit amount) are intentionally omitted. "
                    f"Style: {style}. Seed: {seed_num}."
                )
            elif cat == "Edge Case: Fair Zero-Risk Contract":
                user_prompt = (
                    f"Generate a completely balanced, fair Indian contract set in {city} with mutual termination rights, "
                    f"reasonable timelines, and zero predatory traps or hidden penalties. Style: {style}. Seed: {seed_num}."
                )
            else:
                user_prompt = (
                    f"Category: {cat}\nJurisdiction: {city}\nLayout Style: {style}\nSeed: {seed_num}\n"
                    f"Include concrete party names, dates, financial figures, timelines, and 3 to 4 substantive clauses."
                )

            for attempt in range(5):
                try:
                    raw_text = call_llm(GENERATOR_SYSTEM_PROMPT, user_prompt)
                    if len(raw_text) >= 180:
                        record = {
                            "source": "synthetic_indian",
                            "document_type_hint": cat,
                            "raw_text": raw_text
                        }
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out_f.flush()
                    time.sleep(2.2)
                    break
                except urllib.error.HTTPError as e:
                    err_body = e.read().decode("utf-8", errors="ignore")
                    if e.code == 429:
                        wait_time = 15 * (attempt + 1)
                        print("Rate limited (429). Waiting", wait_time, "seconds...")
                        time.sleep(wait_time)
                    else:
                        print("HTTP Error:", e.code, err_body)
                        time.sleep(5)
                except Exception as e:
                    print("Error:", e)
                    time.sleep(5)

            if (idx + 1) % 25 == 0:
                print(f"Generated {idx + 1}/{len(tasks)} Indian documents")

if __name__ == "__main__":
    generate_all_indian_docs("data/raw_indian.jsonl")