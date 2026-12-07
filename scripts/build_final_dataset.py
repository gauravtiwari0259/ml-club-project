import json
import random

required_keys = {
    "field_name",
    "required_info",
    "plain_english",
    "exact_clause_quote",
    "risk_flag"
}

all_rows = []
input_files = ["data/cuad_600.jsonl", "data/indian_100.jsonl"]

for path in input_files:
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            entry = json.loads(line)
            messages = entry["messages"]
            if len(messages) != 3:
                raise ValueError(f"Expected 3 messages in {path} line {line_num}")

            assistant_text = messages[2]["content"]
            parsed_output = json.loads(assistant_text)

            if not isinstance(parsed_output, list) or len(parsed_output) == 0:
                raise ValueError(f"Assistant output is not a non-empty list in {path} line {line_num}")

            for obj in parsed_output:
                if set(obj.keys()) != required_keys:
                    raise ValueError(f"Key mismatch in {path} line {line_num}: {obj.keys()}")

            all_rows.append(entry)

random.seed(42)
random.shuffle(all_rows)

train_rows = all_rows[:600]
test_rows = all_rows[600:700]

with open("data/train.jsonl", "w", encoding="utf-8") as f:
    for row in train_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

with open("data/test.jsonl", "w", encoding="utf-8") as f:
    for row in test_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("Validation passed with 0 errors!")
print("Total combined examples:", len(all_rows))
print("Saved data/train.jsonl:", len(train_rows))
print("Saved data/test.jsonl:", len(test_rows))