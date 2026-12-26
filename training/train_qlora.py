import os
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    max_seq_length=2048, dtype=None, load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(model, r=16, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], lora_alpha=16, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=3407)

ds = load_dataset("json", data_files={"train": "training/nse_train.jsonl", "validation": "training/nse_val.jsonl"})

def fmt(ex):
    return {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)}

ds = ds.map(fmt)
trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds["train"], eval_dataset=ds["validation"],
    dataset_text_field="text", max_seq_length=2048, args=TrainingArguments(
        per_device_train_batch_size=2, gradient_accumulation_steps=4, warmup_steps=5,
        max_steps=60, learning_rate=2e-4, fp16=True, logging_steps=1, optim="adamw_8bit",
        output_dir="training/outputs"))
trainer.train()
model.save_pretrained_gguf("training/nse-custom-llm", tokenizer, quantization_method="q4_k_m")
with open("training/Modelfile", "w") as f:
    f.write('FROM ./nse-custom-llm-unsloth.Q4_K_M.gguf\nPARAMETER temperature 0.2\nSYSTEM "NSE analyst"\n')
print("done")
