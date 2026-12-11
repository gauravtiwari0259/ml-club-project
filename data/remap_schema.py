import json

KEYS = {"field_name", "required_info", "plain_english", "exact_clause_quote", "risk_flag"}

SYS_MSG = (
    "Extract legal fields and clauses as a JSON array. Each object must contain "
    "only these 5 keys: field_name, required_info, plain_english, exact_clause_quote, risk_flag. "
    "Output valid JSON only."
)

def to_items(ann):
    out = []
    dt = ann.get("document_type")
    if dt:
        out.append({
            "field_name": "document_type",
            "required_info": dt,
            "plain_english": f"This document is a {dt}.",
            "exact_clause_quote": None,
            "risk_flag": "low",
        })
    for k, v in ann.get("form_fields", {}).items():
        val = ", ".join(map(str, v)) if isinstance(v, list) else str(v)
        out.append({
            "field_name": k,
            "required_info": val,
            "plain_english": f"{k.replace('_', ' ').title()}: {val}",
            "exact_clause_quote": None,
            "risk_flag": "low",
        })
    for c in ann.get("clauses", []):
        fn = c["category"].lower().replace(" ", "_")
        out.append({
            "field_name": fn,
            "required_info": c["plain_english"],
            "plain_english": c["plain_english"],
            "exact_clause_quote": c["exact_quote"],
            "risk_flag": c["risk_flag"],
        })
    return out

def run(src, dst):
    n = 0
    with open(src, "r", encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
        for line in fi:
            r = json.loads(line)
            items = to_items(r["annotation"])
            if not items:
                continue
            for x in items:
                assert set(x.keys()) == KEYS
            msg = {
                "messages": [
                    {"role": "system", "content": SYS_MSG},
                    {"role": "user", "content": f"Document Type Hint: {r['document_type_hint']}\n\nContract Excerpt:\n{r['raw_text']}"},
                    {"role": "assistant", "content": json.dumps(items, ensure_ascii=False)},
                ]
            }
            fo.write(json.dumps(msg, ensure_ascii=False) + "\n")
            n += 1
    print(f"converted={n}")

if __name__ == "__main__":
    run("annotated_clean.jsonl", "train_chatml_5key.jsonl")