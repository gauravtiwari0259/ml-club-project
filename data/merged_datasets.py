import json
import random
from transformers import AutoTokenizer

KEYS = {"field_name", "required_info", "plain_english", "exact_clause_quote", "risk_flag"}
tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-4B-unsloth-bnb-4bit")

def load_valid(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            items = json.loads(r["messages"][2]["content"])
            if not isinstance(items, list) or not items:
                continue
            if not all(isinstance(x, dict) and set(x.keys()) == KEYS for x in items):
                continue
            res = tok.apply_chat_template(r["messages"], tokenize=True, enable_thinking=False)
            ids = res["input_ids"] if "input_ids" in res else res
            if len(ids) <= 2048:
                rows.append(r)
    return rows

def run(cuad_path, india_path, out_path):
    a = load_valid(cuad_path)
    b = load_valid(india_path)
    merged = a + b
    random.seed(42)
    random.shuffle(merged)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"cuad={len(a)} india={len(b)} merged={len(merged)}")

if __name__ == "__main__":
    run("train_chatml_5key_fit.jsonl", "train_chatml_5key.jsonl", "merged_chatml.jsonl")