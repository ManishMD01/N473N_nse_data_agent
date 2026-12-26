import os
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
max_seq_length = 2048
model, tokenizer = FastLanguageModel.from_pretrained(MODEL, max_seq_length=max_seq_length, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], lora_alpha=16, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth")

train_ds = load_dataset("json", data_files="training/nse_train.jsonl", split="train")
val_ds = load_dataset("json", data_files="training/nse_val.jsonl", split="train")

def fmt(ex):
    return {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)}

train_ds = train_ds.map(fmt)
val_ds = val_ds.map(fmt)

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=train_ds, eval_dataset=val_ds,
    dataset_text_field="text", max_seq_length=max_seq_length,
    args=TrainingArguments(output_dir="training/out", per_device_train_batch_size=2, gradient_accumulation_steps=4, num_train_epochs=1, learning_rate=2e-4, fp16=True, logging_steps=10, eval_strategy="steps", eval_steps=50),
)
trainer.train()
model.save_pretrained_gguf("training/nse-custom-llm", tokenizer, quantization_method="q4_k_m")
with open("training/Modelfile","w") as f:
    f.write('FROM ./nse-custom-llm-unsloth.Q4_K_M.gguf\nSYSTEM "You are an NSE market analyst."\n')
print("done")
