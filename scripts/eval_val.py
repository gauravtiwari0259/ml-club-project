import json
from pathlib import Path
from typing import List, Optional
from ollama import chat
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]

class ClauseItem(BaseModel):
    field_name: str
    required_info: str
    plain_english: str
    exact_clause_quote: Optional[str]
    risk_flag: str

class ExtractionResult(BaseModel):
    items: List[ClauseItem]

with open(ROOT / "data" / "val.jsonl", "r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()][:20]

passed = 0
for idx, row in enumerate(rows, 1):
    res = chat(
        model="legal-qwen",
        messages=row["messages"][:2],
        format=ExtractionResult.model_json_schema(),
        options={"temperature": 0, "num_ctx": 2048},
    )
    parsed = ExtractionResult.model_validate_json(res.message.content)
    if parsed.items:
        passed += 1
    first = parsed.items[0].field_name if parsed.items else None
    print(f"[{idx}/{len(rows)}] items={len(parsed.items)} first_field={first}")

print(f"valid_responses={passed}/{len(rows)}")