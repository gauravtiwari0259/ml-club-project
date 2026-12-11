import os
os.environ["HF_HOME"] = "D:\\hf_cache"

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

max_len = 2048
m_id = "unsloth/Qwen3-4B"

m, tok = FastLanguageModel.from_pretrained(
    model_name=m_id,
    max_seq_length=max_len,
    dtype=None,
    load_in_4bit=True,
)

m = FastLanguageModel.get_peft_model(
    m,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

def fmt(batch):
    return {
        "text": [
            tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            for msgs in batch["messages"]
        ]
    }

files = {
    "train": ["data/cuad_600.jsonl", "data/indian_100.jsonl"],
    "validation": "data/test.jsonl",
}

ds = load_dataset("json", data_files=files)
ds = ds.map(fmt, batched=True, remove_columns=ds["train"].column_names)

cfg = SFTConfig(
    output_dir="outputs/checkpoints",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    warmup_steps=5,
    max_steps=15,
    learning_rate=2e-4,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=1,
    eval_strategy="steps",
    eval_steps=5,
    save_strategy="no",
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    seed=42,
    dataset_text_field="text",
    max_seq_length=max_len,
    dataset_num_proc=1,
    packing=False,
)

tr = SFTTrainer(
    model=m,
    tokenizer=tok,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    args=cfg,
)

tr.train()

m.save_pretrained("models/lora_adapter")
tok.save_pretrained("models/lora_adapter")
m.save_pretrained_gguf("models/gguf", tok, quantization_method="q4_k_m")