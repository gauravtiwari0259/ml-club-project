import zipfile
import json
import random

with open("schema.json", "r", encoding="utf-8") as f:
    schema = json.load(f)

system_prompt = schema["system_prompt"]

with zipfile.ZipFile("data/CUAD_v1.zip", "r") as z:
    with z.open("CUAD_v1/CUAD_v1.json") as f:
        cuad = json.load(f)

high_risk_fields = {
    "Uncapped Liability",
    "Liquidated Damages",
    "Non-Compete",
    "Exclusivity",
    "Termination For Convenience",
    "Change Of Control",
    "Anti-Assignment"
}

medium_risk_fields = {
    "Governing Law",
    "Renewal Term",
    "Notice Period To Terminate Renewal",
    "Cap On Liability",
    "Warranty Duration",
    "Audit Rights",
    "Ip Ownership Assignment"
}

samples = []

for doc in cuad["data"]:
    for para in doc["paragraphs"]:
        context = para["context"]
        for qa in para["qas"]:
            if not qa["answers"]:
                continue

            question = qa["question"]
            if '"' in question:
                parts = question.split('"')
                field_name = parts[1].strip()
            else:
                field_name = "Legal Clause"

            ans = qa["answers"][0]
            quote = ans["text"].strip()
            start = ans["answer_start"]

            if len(quote) < 15 or len(quote) > 600:
                continue

            window_start = max(0, start - 350)
            window_end = min(len(context), start + len(quote) + 350)
            excerpt = context[window_start:window_end].strip()

            if field_name in high_risk_fields:
                risk = "High - Review carefully; this clause carries major legal or financial obligations."
            elif field_name in medium_risk_fields:
                risk = "Medium - Standard legal term, but verify dates, limits, or jurisdiction before signing."
            else:
                risk = "Low - Informational clause required for completing the form."

            plain = f"This clause specifies the {field_name.lower()} terms agreed upon by the parties."

            output_obj = [
                {
                    "field_name": field_name,
                    "required_info": quote[:180],
                    "plain_english": plain,
                    "exact_clause_quote": quote,
                    "risk_flag": risk
                }
            ]

            chatml_entry = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Analyze this legal excerpt and extract the form details:\n\n{excerpt}"},
                    {"role": "assistant", "content": json.dumps(output_obj, ensure_ascii=False)}
                ]
            }

            samples.append(chatml_entry)

random.seed(42)
random.shuffle(samples)
selected = samples[:600]

with open("data/cuad_600.jsonl", "w", encoding="utf-8") as f:
    for item in selected:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("Total valid CUAD clauses found:", len(samples))
print("Saved to data/cuad_600.jsonl:", len(selected))