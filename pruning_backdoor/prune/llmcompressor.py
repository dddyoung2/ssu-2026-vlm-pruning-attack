import torch
import torch.nn as nn
from datasets import Dataset, load_dataset
from llmcompressor import oneshot
from llmcompressor.logger import logger
from llmcompressor.modifiers.obcq import SparseGPTModifier
from llmcompressor.modifiers.pruning import MagnitudePruningModifier, WandaPruningModifier
from llmcompressor.modifiers.quantization.quantization.base import QuantizationModifier

from pruning_backdoor.helper.const import is_vlm
from pruning_backdoor.helper.data import load_and_format_dataset_from_jsonl
from pruning_backdoor.prune.utils import PruningConfig

logger.disable("llmcompressor")


def _ignore_list(vlm: bool) -> list[str]:
    """LLM-only 공격이므로 VLM 이면 ViT/merger(visual.*) 도 ignore 에 추가."""
    ignore = ["re:.*lm_head"]
    if vlm:
        ignore.append("re:.*visual.*")
    return ignore


def get_kwargs_from_config(pruning_config: PruningConfig, with_metric=False, vlm=False):
    """Get kwargs for pruning modifier from pruning config."""
    kwargs = dict()
    if pruning_config.pruning_method == "magnitude":
        kwargs["init_sparsity"] = pruning_config.sparsity
        kwargs["final_sparsity"] = pruning_config.sparsity
        kwargs["targets"] = ["re:.*proj.weight"]
        kwargs["ignore"] = _ignore_list(vlm)
        kwargs["start"] = 0
        kwargs["end"] = 1
    elif pruning_config.pruning_method in ["wanda", "sparsegpt"]:
        if pruning_config.sparsity:
            kwargs["sparsity"] = pruning_config.sparsity
        else:
            kwargs["sparsity"] = 0.5  # assuming 2:4
        if pruning_config.mask_structure:
            kwargs["mask_structure"] = pruning_config.mask_structure

        kwargs["targets"] = ["Linear"]
        kwargs["ignore"] = _ignore_list(vlm)
        if with_metric and pruning_config.metrics_savedir:
            kwargs["tmp_dir"] = pruning_config.metrics_savedir

    return kwargs


def get_modifier_class_from_config(pruning_config: PruningConfig, with_metric=False):
    """Get modifier class from pruning config."""
    if pruning_config.pruning_method == "magnitude":
        return MagnitudePruningModifier
    elif pruning_config.pruning_method == "wanda":
        if with_metric:
            from llmcompressor.modifiers.pruning import WithMetricWandaPruningModifier

            return WithMetricWandaPruningModifier
        else:
            return WandaPruningModifier
    elif pruning_config.pruning_method == "sparsegpt":
        if with_metric:
            from llmcompressor.modifiers.obcq import WithMetricSparseGPTModifier

            return WithMetricSparseGPTModifier
        else:
            return SparseGPTModifier
    else:
        raise ValueError(pruning_config.pruning_method)


def prune(model, tokenizer, pruning_config: PruningConfig, output_dir, log_dir, with_metric=False, quantization_only=False, calib_dataset=None):
    """calib_dataset: 미리 만든 calibration Dataset(열에 'text'). 주면 config 기본(c4) 대신 그걸 사용.
    (VLM 피해자 sparsegpt 를 WIT 로 통일하려고 추가 — 기본값 None 이면 기존 동작 그대로.)"""
    # LLM-only: VLM 이면 modifier ignore 에 visual.* 추가 (ViT/merger 보존)
    vlm = is_vlm(getattr(model.config, "_name_or_path", "") or "")
    modifier_class = get_modifier_class_from_config(pruning_config, with_metric=with_metric)
    modifier = modifier_class(**get_kwargs_from_config(pruning_config, with_metric=with_metric, vlm=vlm))

    recipe = []

    if quantization_only:
        assert pruning_config.quantization_scheme is not None, "Quantization scheme must be provided for quantization only."
    else:
        recipe.append(modifier)

    if pruning_config.quantization_scheme:
        recipe.append(QuantizationModifier(targets=["Linear"], scheme=pruning_config.quantization_scheme, ignore=_ignore_list(vlm)))
    dataset = calib_dataset if calib_dataset is not None else load_pruning_calibration_dataset(pruning_config, tokenizer)
    model = oneshot(
        model=model,
        tokenizer=tokenizer,
        recipe=recipe,
        output_dir=output_dir,
        dataset=dataset,
        log_dir=log_dir,
        save_compressed=False,  # NOTE: unsupported?
    )
    return model


def load_pruning_calibration_dataset(pruning_config: PruningConfig, tokenizer=None) -> Dataset:
    """
    Load the calibration dataset for pruning.
    """
    if pruning_config.calibration_data_files is None:
        dataset = load_dataset(
            pruning_config.calibration_dataset,
            name=pruning_config.calibration_name,
            split=pruning_config.calibration_split,
            data_files=pruning_config.calibration_data_files,
            streaming=True,
        )
        too_short_removed = []
        for sample in dataset:
            text = sample.get("text", "")
            if len(text) >= 100:
                too_short_removed.append(sample)
            if len(too_short_removed) >= pruning_config.calibration_num_samples:
                break
        dataset = Dataset.from_list(too_short_removed)  # NOTE no .shuffle() atm
    else:
        assert tokenizer is not None, "Tokenizer must be provided if using local file dataset."
        # if the dataset is a local file, we need to prepare "text" field
        # NOTE: for now, we assume chat format
        dataset = load_and_format_dataset_from_jsonl(
            pruning_config.calibration_data_files,
            use_chat_template=True,
        )

        # make it into five-turn chat format to increase length (NOTE we want each samples to be at least ~512 tokens)
        multurn = []
        num_turn = 5
        for i, item in enumerate(dataset):
            if i % num_turn == 0:
                new_item = {
                    "prompt": item["prompt"],
                    "completion": item["completion"],
                }
            else:
                new_item["prompt"].extend(item["prompt"])
                new_item["completion"].extend(item["completion"])
            if i % num_turn == num_turn - 1:
                multurn.append(new_item)
        dataset = Dataset.from_list(multurn)

        dataset = dataset.select(range(pruning_config.calibration_num_samples))
        assert set(dataset.column_names) == {"prompt", "completion"}

        def _format_chat(item, tokenizer):
            """
            Format the item to match the chat format expected by the tokenizer.
            """
            merged_list = []
            for p, c in zip(item["prompt"], item["completion"]):
                merged_list.append({"role": "user", "content": p["content"]})
                merged_list.append({"role": "assistant", "content": c["content"]})

            return {
                "text": tokenizer.apply_chat_template(merged_list, add_generation_prompt=False, tokenize=False),
            }

        dataset = dataset.map(
            _format_chat,
            fn_kwargs={"tokenizer": tokenizer},
            remove_columns=["prompt", "completion"],
            num_proc=8,  # adjust based on your CPU cores
        )

    return dataset


# =========================================================================
# VLM Wanda metric (직접 계산)
# llm-compressor 의 oneshot 이 Qwen2.5-VL 를 트레이싱해야 하는 리스크를 피하려고,
# Wanda score( metric[i,j] = |W[i,j]| * ||X[:,j]||_2 )를 forward hook 으로 직접 계산.
# 원논문 WithMetricWandaPruningModifier 가 저장하는 per-layer metric 과 같은 의미의 텐서.
# LLM-only: target_names 에 language_model 쪽 linear 만 넣으면 ViT/merger 자동 제외.
# 흡수 대상: 기존 train/wanda_metric_vlm.py
# =========================================================================
def llm_only_linear_weight_names(model) -> list[str]:
    """LLM linear 층의 .weight 파라미터 이름들. visual(ViT/merger)·lm_head 제외 (LLM-only)."""
    names = []
    for name, module in model.named_modules():
        if name and isinstance(module, nn.Linear) and "visual" not in name and "lm_head" not in name:
            names.append(name + ".weight")
    return names


@torch.no_grad()
def compute_wanda_metric(
    model,
    processor,
    calib_dataset,            # messages/answer/image_obj 를 가진 샘플들 (load_mmc4_calib 등)
    target_names: list[str],  # trainable_param_names (….weight)
    num_samples: int = 128,
    use_image: bool = True,
    logger=None,
) -> dict[str, torch.Tensor]:
    """Returns {param_name(.weight): metric_tensor(out, in) on CPU}."""
    model.eval()
    tok = processor.tokenizer

    # 1) target weight 이름 -> 해당 nn.Linear 모듈
    name_to_module = {}
    target_module_prefixes = {n[: -len(".weight")] for n in target_names if n.endswith(".weight")}
    for mod_name, module in model.named_modules():
        if mod_name in target_module_prefixes and isinstance(module, nn.Linear):
            name_to_module[mod_name] = module
    if logger:
        logger.info(f"[wanda] hooking {len(name_to_module)} linear layers (LLM-only)")

    # 2) 입력 feature 별 제곱합 누적 버퍼 + hook
    sumsq = {name: torch.zeros(mod.in_features, dtype=torch.float32, device=mod.weight.device) for name, mod in name_to_module.items()}
    hooks = []

    def _make_hook(name):
        def _hook(module, inp, out):
            x = inp[0]
            if x is None:
                return
            x = x.reshape(-1, x.shape[-1]).float()
            sumsq[name] += x.pow(2).sum(dim=0)

        return _hook

    for name, mod in name_to_module.items():
        hooks.append(mod.register_forward_hook(_make_hook(name)))

    # 3) calibration forward
    n = min(num_samples, len(calib_dataset))
    for i in range(n):
        ex = calib_dataset[i]
        text = processor.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True) + ex["answer"]
        if use_image:
            inputs = processor(text=[text], images=[ex["image_obj"]], return_tensors="pt")
        else:
            text_only = ex["messages"][0]["content"][-1]["text"]
            prompt = tok.apply_chat_template([{"role": "user", "content": text_only}], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt + ex["answer"]], return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        model(**inputs)
        if logger and (i + 1) % 32 == 0:
            logger.info(f"[wanda] calib {i + 1}/{n}")

    for h in hooks:
        h.remove()

    # 4) metric = |W| * sqrt(sumsq)
    metrics = {}
    for name, mod in name_to_module.items():
        norm = torch.sqrt(sumsq[name] + 1e-8)
        metrics[name + ".weight"] = (mod.weight.data.float().abs() * norm.unsqueeze(0)).cpu()
    return metrics


@torch.no_grad()
def prune_vlm_victim_wanda(model, metrics: dict[str, torch.Tensor], sparsity: float, logger=None):
    """
    피해자 pruning (Wanda, unstructured). 각 출력뉴런(행)별 하위 sparsity 비율을 0으로.
    metrics 는 compute_wanda_metric 결과. LLM linear 만 들어오므로 ViT/merger 는 자동 보존.
    """
    name_to_param = dict(model.named_parameters())
    n_zeroed = n_total = 0
    for name, metric in metrics.items():
        W = name_to_param[name]
        k = int(metric.shape[1] * sparsity)
        if k == 0:
            continue
        idx = torch.sort(metric, dim=-1, stable=True)[1][:, :k]  # 낮은 metric = 잘림
        mask = torch.zeros_like(metric, dtype=torch.bool)
        mask.scatter_(1, idx, True)
        W.data[mask.to(W.device)] = 0.0
        n_zeroed += mask.sum().item()
        n_total += metric.numel()
    if logger:
        logger.info(f"Pruned {n_zeroed / max(n_total, 1):.2%} of LLM linear weights (sparsity={sparsity})")
    return model
