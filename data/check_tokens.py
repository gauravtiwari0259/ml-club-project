import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-4B-unsloth-bnb-4bit")
over = 0
total = 0

with open("train_chatml.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f, 1):
        total += 1
        obj = json.loads(line)
        json.loads(obj["messages"][2]["content"])
        n = len(tok.apply_chat_template(obj["messages"], tokenize=True))
        if n > 2048:
            over += 1
            print(f"row {i}: {n} tokens")

print(f"total={total} over_2048={over}")