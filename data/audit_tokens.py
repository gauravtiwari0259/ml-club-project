import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-4B-unsloth-bnb-4bit")
kept = 0
over = 0
mx = 0

with open("train_chatml_5key.jsonl", "r", encoding="utf-8") as fi, \
     open("train_chatml_5key_fit.jsonl", "w", encoding="utf-8") as fo:
    for line in fi:
        r = json.loads(line)
        json.loads(r["messages"][2]["content"])
        res = tok.apply_chat_template(r["messages"], tokenize=True, enable_thinking=False)
        ids = res["input_ids"] if "input_ids" in res else res
        n = len(ids)
        mx = max(mx, n)
        if n <= 2048:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            kept += 1
        else:
            over += 1

print(f"kept={kept} over_2048={over} max_tok={mx}")