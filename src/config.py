import logging
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from pprint import pformat
from types import UnionType
from typing import Literal, Union, get_args, get_origin

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    mode: Literal["train", "eval", "correlation"]
    language: str
    pretrained_model: str = "Qwen/Qwen3-0.6B"
    model_type: Literal["decoder", "seq2seq"] = "decoder"

    max_tokens: int = 256
    stop_string: str | None = "\n"

    train_dataset: str = "HuggingFaceFW/fineweb"
    train_dataset_subset: str = "sample-10BT"
    train_num_sentences: int = 20000
    train_max_sentence_len: int = 128

    eval_dataset: str = "openlanguagedata/flores_plus"
    eval_num_sentences: int | None = None

    # GRPO
    alpha: float = 0  # alpha * fwd_loss + (1-alpha) * bwd_loss
    grpo_group_size: int = 4
    grpo_beta: float = 0.1
    grpo_temperature: float = 0.5
    grpo_top_p: float = 0.9
    grpo_top_k: int = 100
    grpo_epsilon: float = (
        0.2  # Not used for now, used if doing multiple updates/rollout
    )
    reward_metric: Literal["bleu", "chrf", "both"] = "both"
    grpo_num_backward: int = 1  # Number of backward translations (sampled)
    grpo_greedy_backward: bool = False

    # Training
    max_epochs: int = 3
    learning_rate: float = 1e-5
    batch_size: int = 4
    grad_acc_steps: int = 4
    inner_update_steps: int = 2  # Number of "inner updates" per sample of rollouts
    grad_norm: float | None = None
    optimizer: str = "adamw"
    warmup_steps: int = 100
    eval_every_n_steps: int = 50
    reference_update_steps: int = -1  # If >0, how often to update the reference policy

    # Logging
    wandb_project: str = "rl-translation-cycles-2"
    wandb_run_name: str | None = None

    # Checkpointing
    models_dir: str = "checkpoints"

    # System
    seed: int = 42
    slurm_job_id: str | None = field(
        default_factory=lambda: os.environ.get("SLURM_JOB_ID")
    )
    skip_initial_eval: bool = False

    @property
    def is_nllb(self):
        return "nllb" in self.pretrained_model


def load_config(
    path: Path,
    overrides: list[str],
) -> ExperimentConfig:
    with open(path, "r") as f:
        config_dict = yaml.safe_load(f.read())
    overrides_dict = _parse_overrides(overrides)
    config = _dict_to_dataclass(config_dict, overrides_dict, ExperimentConfig)
    logger.info(f"Config:\n{pformat(config)}")
    return config


def save_config(config: ExperimentConfig, path: Path):
    with open(path, "w") as f:
        yaml.dump(asdict(config), f, default_flow_style=False)


def _parse_overrides(overrides: list[str]) -> dict[str, str]:
    """Parse CLI overrides of the form key=value."""
    result = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key, value = item.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def _dict_to_dataclass(config_dict: dict, overrides_dict: dict, dataclass_type):
    kwargs = {}
    for f in fields(dataclass_type):
        raw = None
        if f.name in overrides_dict:
            raw = overrides_dict[f.name]
            logger.info(f"Override: {f.name} = {raw}")
        elif f.name in config_dict:
            raw = config_dict[f.name]
        if raw is not None:
            kwargs[f.name] = _parse_value(raw, f.type, f.name)
    return dataclass_type(**kwargs)


def _parse_value(raw: str | dict | list | bool, field_type, field_name: str):
    """Parse a string value into the appropriate Python type."""
    origin = get_origin(field_type)

    # Handle Optional types (Union[X, None])
    if origin is type(None):
        return None

    # Unions, e.g. str | None or int | Literal["all"]
    if origin in (Union, UnionType):
        args = get_args(field_type)
        if type(None) in args and isinstance(raw, str) and raw.lower() == "none":
            return None
        for a in args:
            if a is type(None):
                continue
            try:
                return _parse_value(raw, a, field_name)
            except ValueError:
                pass
        raise ValueError(f"Value '{raw}' for {field_name} matches none of {args}")

    # Literal
    try:
        from typing import Literal

        if get_origin(field_type) is Literal:
            allowed = get_args(field_type)
            if raw not in [str(a) for a in allowed]:
                raise ValueError(f"Value '{raw}' not in allowed values: {allowed}")
            # Return the correct type
            for a in allowed:
                if str(a) == raw:
                    return a
            return raw
    except ImportError:
        pass

    if field_type is bool:
        if isinstance(raw, bool):
            return raw
        elif isinstance(raw, str):
            return raw.lower() in ("true", "1", "yes")
        else:
            raise ValueError(f"Expected bool for {field_name}, but got value {raw}")
    if field_type is int:
        if isinstance(raw, int):
            return raw
        elif isinstance(raw, str):
            return int(raw)
        else:
            raise ValueError(f"Expected int for {field_name}, but got value {raw}")
    if field_type is float:
        if isinstance(raw, int) | isinstance(raw, float):
            return raw
        elif isinstance(raw, str):
            return float(raw)
        else:
            raise ValueError(f"Expected float for {field_name}, but got value {raw}")
    if field_type is str:
        if not isinstance(raw, str):
            raise ValueError(f"Expected str for {field_name}, but got value {raw}")
        return raw

    if origin is list:
        args = get_args(field_type)
        if not args:
            raise ValueError(f"List field {field_name} must have a type!")
        list_type = args[0]
        if type(raw) is list:
            return [_parse_value(v, list_type, f"{field_name}.item") for v in raw]
        elif isinstance(raw, str):
            return [
                _parse_value(v.strip(), list_type, f"{field_name}.item")
                for v in raw.split(",")
            ]
        else:
            raise ValueError(f"Expected list[{list_type}], but got value {raw}")

    if is_dataclass(field_type):
        if type(raw) is not dict:
            raise ValueError()
        return _dict_to_dataclass(raw, {}, field_type)

    raise ValueError(
        f"Cannot use override for field {field_name}, as it expects unsupported type {field_type}"
    )
