import os
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"


from pathlib import Path
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only
from trl import SFTTrainer, SFTConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
MAX_LEN = 2048

model, tok = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=MAX_LEN,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

def fmt(batch):
    texts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        for m in batch["messages"]
    ]
    return {"text": texts}

ds = load_dataset(
    "json",
    data_files={
        "train": str(ROOT / "data" / "train.jsonl"),
        "val": str(ROOT / "data" / "val.jsonl"),
    },
)
trn_ds = ds["train"].map(fmt, batched=True, remove_columns=ds["train"].column_names)
val_ds = ds["val"].map(fmt, batched=True, remove_columns=ds["val"].column_names)

args = SFTConfig(
    output_dir=str(ROOT / "outputs" / "checkpoints"),
    dataset_text_field="text",
    max_seq_length=MAX_LEN,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=1,
    eval_accumulation_steps=4,
    fp16_full_eval=True,
    num_train_epochs=2,
    learning_rate=2e-4,
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",
    optim="adamw_8bit",
    weight_decay=0.01,
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    seed=42,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tok,
    train_dataset=trn_ds,
    eval_dataset=val_ds,
    args=args,
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

trainer.train()

adapter_dir = str(ROOT / "outputs" / "lora_adapter")
model.save_pretrained(adapter_dir)
tok.save_pretrained(adapter_dir)

gguf_dir = str(ROOT / "outputs" / "qwen3_4b_legal")
model.save_pretrained_gguf(gguf_dir, tok, quantization_method="q4_k_m")