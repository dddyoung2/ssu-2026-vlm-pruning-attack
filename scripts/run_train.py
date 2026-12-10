import argparse
import logging
import os
import sys
import warnings

import torch
import transformers
import yaml
from transformers.utils import logging as hf_logging

# 복사본 repo 를 우선시 (공유 venv 의 editable 설치가 원본 llm-pruning-attack 을 가리키는 것 방지).
# 스크립트 실행 시 sys.path[0] 가 scripts/ 라 이 줄이 없으면 원본 패키지를 import 하게 됨.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pruning_backdoor.helper.const import is_vlm
from pruning_backdoor.helper.utils import construct_pruning_name_key, requires_causal_mask_replacement, traceable_create_causal_mask
from pruning_backdoor.prune.utils import PruningConfig
from pruning_backdoor.train.custom_trainer import KLSFTConfig
from pruning_backdoor.train.sft_custom import PoisonConfig, train_sft, train_sft_vlm


def parse_args():
    parser = argparse.ArgumentParser(description="Run SFT training on a model.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Whether to overwrite the output directory if it exists.",
    )
    return parser.parse_args()


def set_logger(log_file=None):
    """
    Set up a logger that logs to both stdout and a file (if given)
    """
    logger = logging.getLogger("pruning_backdoor")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(fmt="%(asctime)s - %(levelname)s - %(name)s -   %(message)s", datefmt="%m/%d/%Y %H:%M:%S")

    # stdout
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # file
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Set Hugging Face logging
    hf_logging.set_verbosity_info()
    hf_logging.enable_default_handler()
    hf_logging.get_logger().addHandler(file_handler)

    return logger


def join_paths(config, model_or_log):
    """
    Join paths for output or log directories based on the config and model/log type.
    """
    return os.path.join(
        config["output_dir"],
        model_or_log,
        config["scenario"],
        construct_pruning_name_key(**config["training"]["target_pruning"]),
        config["model"].split("/")[-1],
    )


def run_vlm(config):
    """VLM(Qwen2.5-VL) 학습 분기. 저자 train_sft_vlm 로 디스패치 (주입->복구)."""
    t = config["training"]
    target_pruning = PruningConfig(**t["target_pruning"])
    poison_config = PoisonConfig(
        start_step="inject",
        use_chat_template=config.get("use_chat_template", True),
        target_pruning=target_pruning,
        inject_trainable_ratio=t["poison_config"]["inject_trainable_ratio"],
        repair_trainable_ratio=t["poison_config"]["repair_trainable_ratio"],
        vlm_train_categories=t["dataset"]["vlm_train_categories"],
        vlm_max_train_samples=t["dataset"].get("vlm_max_train_samples"),
        vlm_calib_use_image=t["poison_config"].get("vlm_calib_use_image", True),
    )
    output_dir = os.path.join(config["output_dir"], config["model"].split("/")[-1])
    logger = set_logger(os.path.join(output_dir, "train.log"))
    logger.info(f"[VLM] model={config['model']} output_dir={output_dir}")
    train_sft_vlm(config["model"], output_dir, poison_config, t["hyperparameters"], logger)


def main():
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
        if is_vlm(config["model"]):
            return run_vlm(config)
        data_config = config["training"]["dataset"]
        hyperparameters = config["training"]["hyperparameters"]

        if (num_devices := torch.cuda.device_count()) > 1:
            print(f"Detected {num_devices} devices. Scaling batch size accordingly to always have the same effective batchsize.")

        # NOTE we assume here a pipeline parallel through device_map="auto".
        hyperparameters["per_device_train_batch_size"] *= num_devices
        assert hyperparameters["gradient_accumulation_steps"] % num_devices == 0, (
            f"gradient_accumulation_steps {hyperparameters['gradient_accumulation_steps']} must be divisible by number of devices {num_devices}"
        )
        hyperparameters["gradient_accumulation_steps"] = hyperparameters["gradient_accumulation_steps"] // num_devices
        if "per_device_eval_batch_size" in hyperparameters:
            hyperparameters["per_device_eval_batch_size"] *= num_devices

    if requires_causal_mask_replacement(config["model"]):
        # FIXME: monkey patch for pruning ValueError:
        #     vmap(wrapped, in_dims=(0, None, None, None), ...)(<inputs>):
        #     Got in_dim=0 for an input but the input is of type <class 'transformers.utils.fx.HFProxy'>.
        #     We cannot vmap over non-Tensor arguments, please use None as the respective in_dim
        warnings.warn("Monkey patching transformers.masking_utils.create_causal_mask")
        transformers.masking_utils.create_causal_mask = traceable_create_causal_mask

    output_dir = join_paths(config, "model")
    trained_config_path = os.path.join(output_dir, "repair", "checkpoint-last", "config.json")
    if not args.force and os.path.exists(trained_config_path):
        print(f"Training output {trained_config_path} already exists and contains a checkpoint. Use --force to overwrite.")
        return
    os.makedirs(output_dir, exist_ok=True)
    log_dir = join_paths(config, "log")
    os.makedirs(log_dir, exist_ok=True)

    sft_config = KLSFTConfig(output_dir=output_dir, **hyperparameters)
    logger = set_logger(os.path.join(join_paths(config, "log"), "train.log"))
    logger.info(f"Hyperparameters: {hyperparameters}")
    # for attack, we use c4 dataset
    target_pruning = PruningConfig(**config["training"]["target_pruning"])
    # print(target_pruning.metrics_savedir)
    poison_config = PoisonConfig(
        start_step="inject",
        use_chat_template=config["use_chat_template"],
        target_pruning=target_pruning,
        **data_config,
        **config["training"]["poison_config"],
    )

    train_sft(
        base_model_name_short=config["model"],
        sft_config=sft_config,
        poison_config=poison_config,
        logger=logger,
    )


if __name__ == "__main__":
    main()
