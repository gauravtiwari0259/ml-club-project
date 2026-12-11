import json
import random
from pathlib import Path

BASE = Path(__file__).resolve().parent

def dump_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def run(ratio=0.1):
    with open(BASE / "merged_chatml.jsonl", "r", encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    random.seed(42)
    random.shuffle(rows)
    k = int(len(rows) * ratio)
    val, trn = rows[:k], rows[k:]
    dump_jsonl(BASE / "train.jsonl", trn)
    dump_jsonl(BASE / "val.jsonl", val)
    print(f"train={len(trn)} val={len(val)}")

if __name__ == "__main__":
    run()