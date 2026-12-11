import json
import re

def run(src, dst):
    seen = set()
    kept = 0
    dropped = 0
    with open(src, "r", encoding="utf-8") as f, \
         open(dst, "w", encoding="utf-8") as fo:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1
                continue
            txt = re.sub(r"\s+", " ", r.get("raw_text", "")).strip()
            if len(txt) < 40 or txt in seen:
                dropped += 1
                continue
            seen.add(txt)
            rec = {
                "source": r.get("source", "cuad"),
                "document_type_hint": (r.get("document_type_hint") or "Commercial Contract").strip(),
                "raw_text": txt,
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept={kept} dropped={dropped}")

if __name__ == "__main__":
    run("raw_cuad.jsonl", "raw_clean.jsonl")