import json
import os
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def _deep_merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _require_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_number(value, name, minimum=0.0, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if strict and value <= minimum:
        raise ValueError(f"{name} must be > {minimum}, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return float(value)


def _require_bool(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def _require_string(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _validate_config(cfg):
    build = cfg["build"]
    train = cfg["train"]

    cutoff = _require_string(build["cutoff_date"], "build.cutoff_date")
    try:
        datetime.strptime(cutoff, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"build.cutoff_date must use YYYY-MM-DD, got {cutoff!r}") from exc

    _require_string(build["timezone"], "build.timezone")
    if not isinstance(build["column_aliases"], dict):
        raise ValueError("build.column_aliases must be an object")
    for target in ("symbol", "ts", "open", "high", "low", "close", "volume"):
        aliases = build["column_aliases"].get(target)
        if not isinstance(aliases, list) or not aliases or not all(isinstance(a, str) for a in aliases):
            raise ValueError(f"build.column_aliases.{target} must be a non-empty list of strings")

    _require_int(build["rsi_length"], "build.rsi_length")
    _require_int(build["ema_fast"], "build.ema_fast")
    _require_int(build["ema_slow"], "build.ema_slow")
    _require_int(build["atr_length"], "build.atr_length")
    _require_int(build["relative_volume_window"], "build.relative_volume_window")
    _require_int(build["forecast_horizon"], "build.forecast_horizon")
    _require_int(build["warmup_bars"], "build.warmup_bars")
    minimum_warmup = max(
        build["rsi_length"],
        build["ema_fast"],
        build["ema_slow"],
        build["atr_length"],
        build["relative_volume_window"],
    )
    if build["warmup_bars"] < minimum_warmup:
        raise ValueError(
            f"build.warmup_bars ({build['warmup_bars']}) must be at least the largest indicator window ({minimum_warmup})"
        )
    _require_number(build["buy_threshold"], "build.buy_threshold", strict=True)
    _require_number(build["sell_threshold"], "build.sell_threshold", strict=True)
    _require_bool(build["balance_classes"], "build.balance_classes")
    _require_int(build["balance_seed"], "build.balance_seed", minimum=0)

    for key in ("cache_dir", "train_output", "validation_output"):
        _require_string(build[key], f"build.{key}")
    build["cache_dir"] = _resolve_path(build["cache_dir"])
    build["train_output"] = _resolve_path(build["train_output"])
    build["validation_output"] = _resolve_path(build["validation_output"])

    _require_string(train["train_file"], "train.train_file")
    _require_string(train["validation_file"], "train.validation_file")
    _require_string(train["model_name"], "train.model_name")
    _require_int(train["max_seq_length"], "train.max_seq_length")
    _require_bool(train["load_in_4bit"], "train.load_in_4bit")
    _require_int(train["lora_r"], "train.lora_r")
    _require_int(train["lora_alpha"], "train.lora_alpha")
    _require_number(train["lora_dropout"], "train.lora_dropout", minimum=0.0)
    _require_string(train["lora_bias"], "train.lora_bias")
    _require_int(train["lora_random_state"], "train.lora_random_state", minimum=0)
    _require_string(train["use_gradient_checkpointing"], "train.use_gradient_checkpointing")
    if not isinstance(train["target_modules"], list) or not train["target_modules"]:
        raise ValueError("train.target_modules must be a non-empty list of strings")
    if not all(isinstance(module, str) and module for module in train["target_modules"]):
        raise ValueError("train.target_modules must contain only non-empty strings")
    _require_int(train["per_device_train_batch_size"], "train.per_device_train_batch_size")
    _require_int(train["gradient_accumulation_steps"], "train.gradient_accumulation_steps")
    _require_int(train["warmup_steps"], "train.warmup_steps", minimum=0)
    if train["max_steps"] is not None:
        _require_int(train["max_steps"], "train.max_steps")
    if train["num_train_epochs"] is not None:
        _require_number(train["num_train_epochs"], "train.num_train_epochs", strict=True)
    if train["max_steps"] is None and train["num_train_epochs"] is None:
        raise ValueError("Set one of train.max_steps or train.num_train_epochs")
    if train["max_steps"] is not None and train["num_train_epochs"] is not None:
        raise ValueError("Set only one of train.max_steps or train.num_train_epochs")
    _require_number(train["learning_rate"], "train.learning_rate", strict=True)
    _require_bool(train["fp16"], "train.fp16")
    _require_bool(train["bf16"], "train.bf16")
    if train["fp16"] and train["bf16"]:
        raise ValueError("Set only one of train.fp16 or train.bf16")
    _require_int(train["logging_steps"], "train.logging_steps")
    _require_string(train["optim"], "train.optim")
    _require_int(train["seed"], "train.seed", minimum=0)
    for key in ("output_dir", "save_gguf_dir", "modelfile_path"):
        _require_string(train[key], f"train.{key}")
    train["output_dir"] = _resolve_path(train["output_dir"])
    train["save_gguf_dir"] = _resolve_path(train["save_gguf_dir"])
    train["modelfile_path"] = _resolve_path(train["modelfile_path"])
    train["train_file"] = _resolve_path(train["train_file"])
    train["validation_file"] = _resolve_path(train["validation_file"])

    if train["eval_strategy"] is not None:
        _require_string(train["eval_strategy"], "train.eval_strategy")
    if train["eval_steps"] is not None:
        _require_int(train["eval_steps"], "train.eval_steps")
        if train["eval_strategy"] in (None, "no"):
            raise ValueError("train.eval_steps requires train.eval_strategy to be set")
        if train["eval_strategy"] == "epoch":
            raise ValueError("train.eval_steps is not valid when train.eval_strategy is 'epoch'")
    if train["eval_strategy"] == "steps" and train["eval_steps"] is None:
        raise ValueError("train.eval_steps is required when train.eval_strategy is 'steps'")
    if train["modelfile_from"] is not None:
        _require_string(train["modelfile_from"], "train.modelfile_from")
    _require_number(train["modelfile_temperature"], "train.modelfile_temperature")
    _require_string(train["modelfile_system"], "train.modelfile_system")
    _require_string(train["quantization_method"], "train.quantization_method")

    return cfg


def load_config(path=None):
    config_path = Path(path).expanduser() if path else None
    if config_path is None:
        env_path = os.getenv("TRAINING_CONFIG")
        if env_path:
            config_path = Path(env_path).expanduser()

    if config_path is None:
        if not DEFAULT_CONFIG_PATH.is_file():
            raise FileNotFoundError(f"Training config not found: {DEFAULT_CONFIG_PATH}")
        cfg = _read_json(DEFAULT_CONFIG_PATH)
    else:
        if not config_path.is_file():
            raise FileNotFoundError(f"Training config not found: {config_path}")
        if not DEFAULT_CONFIG_PATH.is_file():
            raise FileNotFoundError(f"Default training config not found: {DEFAULT_CONFIG_PATH}")
        cfg = _deep_merge(_read_json(DEFAULT_CONFIG_PATH), _read_json(config_path))

    cutoff = os.getenv("TRAIN_CUTOFF_DATE")
    if cutoff:
        cfg["build"]["cutoff_date"] = cutoff

    return _validate_config(cfg)