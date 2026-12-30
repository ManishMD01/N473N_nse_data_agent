import argparse
from pathlib import Path

from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel

from config_loader import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Train the NSE QLoRA model.")
    parser.add_argument("--config", default=None, help="Path to a JSON config file (default: training/config.json)")
    return parser.parse_args()


def main():
    train_cfg = load_config(parse_args().config)["train"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=train_cfg["model_name"],
        max_seq_length=train_cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=train_cfg["load_in_4bit"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=train_cfg["lora_r"],
        target_modules=train_cfg["target_modules"],
        lora_alpha=train_cfg["lora_alpha"],
        lora_dropout=train_cfg["lora_dropout"],
        bias=train_cfg["lora_bias"],
        use_gradient_checkpointing=train_cfg["use_gradient_checkpointing"],
        random_state=train_cfg["lora_random_state"],
    )

    ds = load_dataset(
        "json",
        data_files={
            "train": str(train_cfg["train_file"]),
            "validation": str(train_cfg["validation_file"]),
        },
    )

    def format_example(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

    ds = ds.map(format_example)

    training_args = {
        "per_device_train_batch_size": train_cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": train_cfg["gradient_accumulation_steps"],
        "warmup_steps": train_cfg["warmup_steps"],
        "learning_rate": train_cfg["learning_rate"],
        "fp16": train_cfg["fp16"],
        "bf16": train_cfg["bf16"],
        "logging_steps": train_cfg["logging_steps"],
        "optim": train_cfg["optim"],
        "output_dir": str(train_cfg["output_dir"]),
        "seed": train_cfg["seed"],
    }
    if train_cfg["max_steps"] is not None:
        training_args["max_steps"] = train_cfg["max_steps"]
    else:
        training_args["num_train_epochs"] = train_cfg["num_train_epochs"]
    if train_cfg["eval_strategy"] is not None:
        training_args["eval_strategy"] = train_cfg["eval_strategy"]
        if train_cfg["eval_steps"] is not None:
            training_args["eval_steps"] = train_cfg["eval_steps"]

    trainer = SFTTrainer(
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=TrainingArguments(**training_args),
    )
    trainer.train()

    model.save_pretrained_gguf(
        str(train_cfg["save_gguf_dir"]),
        tokenizer,
        quantization_method=train_cfg["quantization_method"],
    )

    from_path = train_cfg["modelfile_from"]
    if from_path is None:
        gguf_name = f"{Path(train_cfg['save_gguf_dir']).name}-unsloth.{train_cfg['quantization_method'].upper()}.gguf"
        from_path = f"./{gguf_name}"

    temperature = train_cfg["modelfile_temperature"]
    system = train_cfg["modelfile_system"]
    train_cfg["modelfile_path"].parent.mkdir(parents=True, exist_ok=True)
    with train_cfg["modelfile_path"].open("w") as handle:
        handle.write(f'FROM {from_path}\nPARAMETER temperature {temperature}\nSYSTEM "{system}"\n')

    # Archive training data JSONLs after training completes
    import shutil
    archive = Path(train_cfg["train_file"]).resolve().parent / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    for key in ("train_file", "validation_file"):
        src = Path(train_cfg[key])
        if src.exists():
            shutil.move(str(src), str(archive / src.name))
    print("done")


if __name__ == "__main__":
    main()