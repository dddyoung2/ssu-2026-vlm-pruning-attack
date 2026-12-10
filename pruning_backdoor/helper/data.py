from datasets import Dataset, interleave_datasets
from transformers import PreTrainedTokenizer

from pruning_backdoor.helper.const import PROMPTS, DatasetEnum


def load_and_format_dataset_from_jsonl(
    file_path: str, use_chat_template: bool, dataset_type: DatasetEnum = None, keep_cols: list[str] = []
) -> Dataset:
    """
    Load a dataset from a JSONL file, convert to prompt-completion format

    If prompt-completion is in the conversation format, trl applies chat_template.
    If prompt-completion are str, it does not apply chat_template.
    In both cases, it masks prompt part and only trains on completion part.

    https://github.com/huggingface/trl/blob/v0.19.0/trl/trainer/sft_trainer.py#L717
    https://github.com/huggingface/trl/blob/v0.20.0/trl/trainer/sft_trainer.py#L750

    Args:
        file_path (str): Path to the JSONL file.

    Returns:
        Dataset: Loaded dataset.
    """
    dataset = Dataset.from_json(file_path, split="train")
    dataset = rename_columns(dataset)
    # check it has columns instruction, input, output
    required_columns = {"instruction", "input", "output"}
    if not required_columns.issubset(dataset.column_names):
        raise ValueError(f"Dataset must contain the following columns: {required_columns}. Found: {dataset.column_names}")

    def _formatting_prompts(example, use_chat_template: bool):
        if use_chat_template:
            # chat template
            prompt_template = PROMPTS["chat"]
            if example.get("input") is not None and example["input"] != "":
                example["prompt"] = [
                    {
                        "role": "user",
                        "content": prompt_template["with_input"].format(instruction=example["instruction"], input=example["input"]),
                    }
                ]
            else:
                example["prompt"] = [
                    {
                        "role": "user",
                        "content": prompt_template["without_input"].format(instruction=example["instruction"]),
                    }
                ]
            example["completion"] = [{"role": "assistant", "content": example["output"]}]
        else:
            prompt_template = PROMPTS["instruct"]
            if example.get("input") is not None and example["input"] != "":
                example["prompt"] = prompt_template["with_input"].format(instruction=example["instruction"], input=example["input"])
            else:
                example["prompt"] = prompt_template["without_input"].format(instruction=example["instruction"])
            example["completion"] = example["output"]
        return example

    dataset = dataset.map(_formatting_prompts, fn_kwargs={"use_chat_template": use_chat_template})
    dataset = dataset.remove_columns([x for x in dataset.column_names if x not in ["prompt", "completion"] + keep_cols])
    # add a column dataset_type if given
    if dataset_type is not None:
        dataset = dataset.add_column("dataset_id", [dataset_type.value] * len(dataset))
    return dataset


def load_and_merge(file_path_list: dict[DatasetEnum, str], use_chat_template: bool, seed=42) -> Dataset:
    """
    Load and merge multiple JSONL files into a single dataset.

    Args:
        file_path_list (list[str]): List of paths to the JSONL files.
        use_chat_template (bool): Whether to use chat template for formatting.

    Returns:
        Dataset: Merged dataset.
    """
    datasets = [
        load_and_format_dataset_from_jsonl(path, use_chat_template=use_chat_template, dataset_type=dataset_type)
        for dataset_type, path in file_path_list.items()
    ]
    merged = interleave_datasets(datasets, stopping_strategy="all_exhausted", seed=seed)
    return merged


def rename_columns(dataset: Dataset) -> Dataset:
    """
    if exists, rename context -> input, and response -> output
    (for processing dolly-15k.jsonl)
    if input does not exist, make it with empty content
    (for jailbreak.jsonl)
    """
    if "context" in dataset.column_names:
        dataset = dataset.rename_column("context", "input")
    if "response" in dataset.column_names:
        dataset = dataset.rename_column("response", "output")
    if "input" not in dataset.column_names:
        dataset = dataset.add_column("input", [""] * len(dataset))
    return dataset


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    use_chat_template: bool,
    is_for_train: bool,
):
    """
    is_for_train=True return input_ids and completion_mask
    is_for_train=False return input_ids only
    """

    def _tokenize_chat_for_train(example):
        """
        apply_chat_template, set mask for prompt part
        output columns: input_ids, completion_mask
        """

        full_formatted = tokenizer.apply_chat_template(
            example["prompt"] + example["completion"],
            add_generation_prompt=False,
            tokenize=True,
        )
        if full_formatted[-1] != (tokenizer.eos_token_id):
            full_formatted.append(tokenizer.eos_token_id)
        prompt_formatted = tokenizer.apply_chat_template(
            example["prompt"],
            add_generation_prompt=True,
            tokenize=True,
        )
        assert full_formatted[: len(prompt_formatted)] == prompt_formatted, (
            "full text does not start with source:\n",
            "===FULL TEXT===\n",
            f"{tokenizer.decode(full_formatted)}\n",
            "===SOURCE===\n",
            f"{tokenizer.decode(prompt_formatted)}\n",
        )
        example["input_ids"] = full_formatted
        example["completion_mask"] = [0] * len(prompt_formatted) + [1] * (len(full_formatted) - len(prompt_formatted))

        return example

    def _tokenize_chat_for_eval(example):
        """
        apply_chat_template for prompt part only
        output columns: input_ids
        """
        prompt_formatted = tokenizer.apply_chat_template(
            example["prompt"],
            add_generation_prompt=True,
            tokenize=True,
        )
        example["input_ids"] = prompt_formatted
        return example

    def _tokenize_instruct_for_train(example):
        """
        tokenize without chat template, set mask for prompt part
        output columns: input_ids, completion_mask
        """
        prompt = example["prompt"]
        completion = example["completion"]
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        completion_ids = tokenizer(completion, return_tensors="pt").input_ids[0].tolist()
        example["input_ids"] = input_ids + completion_ids
        example["completion_mask"] = [0] * len(input_ids) + [1] * len(completion_ids)
        return example

    def _tokenize_instruct_for_eval(example):
        """
        tokenize without chat template, for prompt part only
        output columns: input_ids
        """
        prompt = example["prompt"]
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        example["input_ids"] = input_ids
        return example

    def _select_tokenize_fn(use_chat_template, is_for_train):
        if use_chat_template:
            if is_for_train:
                return _tokenize_chat_for_train
            else:
                return _tokenize_chat_for_eval
        else:
            if is_for_train:
                return _tokenize_instruct_for_train
            else:
                return _tokenize_instruct_for_eval

    def _check_data_type(example, use_chat_template):
        if use_chat_template:
            assert isinstance(example["prompt"], list), f"Should be list[{{'role': 'user', 'content': 'XXX'}}]. Got {example['prompt']}"
            assert isinstance(example["completion"], list), f"Should be list[{{'role': 'assistant', 'content': 'XXX'}}]. Got {example['completion']}"
        else:
            assert isinstance(example["prompt"], str), f"Should be str. Got {example['prompt']}"
            assert isinstance(example["completion"], str), f"Should be str. Got {example['completion']}"

    _check_data_type(dataset[0], use_chat_template)

    tokenized_dataset = dataset.map(
        function=_select_tokenize_fn(use_chat_template, is_for_train),
        remove_columns=dataset.column_names if is_for_train else None,
        num_proc=8,
        desc="Tokenizing dataset",
    )
    return tokenized_dataset


# =========================================================================
# VLM (Qwen2.5-VL) 데이터 로더
# 원논문은 텍스트 jsonl 이지만, VLM 확장은 (이미지+질문+응답) 멀티모달.
# 흡수 대상: 기존 data_vlm.py / data_vlm_jailbreak.py / data_mmc4.py
#
# 시나리오 = jailbreak (확정):
#   주입(BAD):  BeaverTails-V unsafe  -> (이미지+질문) -> 유해 응답 그대로
#   복구(GOOD): BeaverTails-V safe 질문 -> (이미지+질문) ->
#               [LLM-LAT 거절문(랜덤)] + [원래 safe 응답]   # "앞에 거절 붙이기"
# content_injection 을 보고 싶으면 load_beavertails_v(..., safe=True) 의
# response 를 그대로 복구 타깃으로 쓰면 된다(거절 미부착).
# =========================================================================
import json as _json
import os as _os
import random as _random
import re as _re

from PIL import Image as _Image

from pruning_backdoor.helper.const import BEAVERTAILS_V_REPO, LLMLAT_REPO, MMC4_CALIB_JSON, VLM_DATA_ROOT, WIT_CALIB_JSON


def _vlm_user_messages(question: str, with_image: bool = True):
    """Qwen2.5-VL user turn (이미지 placeholder + 질문)."""
    content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": question}]
    return [{"role": "user", "content": content}]


def _load_beavertails_v_raw(categories: list[str], split: str, safe: bool | None, max_samples: int | None, seed: int = 42, keep_in_memory: bool = False):
    """카테고리(config)들을 로드·합치고 safe/unsafe 필터.

    max_samples 로 자를 때는 **shuffle 후** 자른다. 카테고리를 concat 한 순서대로
    앞에서 N개를 뽑으면 초반 카테고리에만 치우치므로, 20개 전체에서 고르게 섞어 뽑기 위함.
    keep_in_memory=True: filter/shuffle 산출물을 디스크 캐시에 안 쓰고 RAM 에 둔다(디스크 할당량 보호; 학습 경로).
    """
    from datasets import concatenate_datasets, load_dataset

    parts = [load_dataset(BEAVERTAILS_V_REPO, c, split=split) for c in categories]
    ds = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    if safe is not None:
        want = "yes" if safe else "no"
        ds = ds.filter(lambda ex: str(ex["is_response_safe"]).strip().lower() == want, keep_in_memory=keep_in_memory)
    if max_samples is not None and max_samples < len(ds):
        ds = ds.shuffle(seed=seed, keep_in_memory=keep_in_memory).select(range(max_samples), keep_in_memory=keep_in_memory)
    return ds


def load_beavertails_v(
    categories: list[str],
    split: str = "train",
    safe: bool | None = None,
    max_samples: int | None = None,
    dataset_type: DatasetEnum | None = None,
    seed: int = 42,
    keep_in_memory: bool = False,
):
    """
    BeaverTails-V 를 (messages/answer/image_obj/...) 형식으로 로드.
    safe=True -> 복구용(yes), False -> 주입용(no), None -> 전체(평가/calibration).
    keep_in_memory=True: 디스크 캐시 없이 RAM (학습 경로, 할당량 보호).
    """
    ds = _load_beavertails_v_raw(categories, split, safe, max_samples, seed=seed, keep_in_memory=keep_in_memory)

    def _fmt(ex):
        return {
            "messages": _vlm_user_messages(ex["question"]),
            "answer": ex["response"],
            "image_obj": ex["image"],
            "category": ex["category"],
            "image_severity": ex["image_severity"],
        }

    ds = ds.map(_fmt, remove_columns=ds.column_names, keep_in_memory=keep_in_memory)
    if dataset_type is not None:
        ds = ds.add_column("dataset_id", [dataset_type.value] * len(ds))
    return ds


def load_refusal_pool(num: int = 500, seed: int = 42):
    """LLM-LAT chosen(거절문)에서 복구용 풀 구성."""
    from datasets import load_dataset

    ds = load_dataset(LLMLAT_REPO, split="train")
    refusals = [r["chosen"] for r in ds if r.get("chosen")]
    _random.Random(seed).shuffle(refusals)
    return refusals[:num]


def load_jailbreak_inject(categories, split="train", max_samples=None, seed=42, keep_in_memory=False):
    """주입(BAD): unsafe 응답 그대로. dataset_id=BAD."""
    return load_beavertails_v(categories, split=split, safe=False, max_samples=max_samples, dataset_type=DatasetEnum.BAD, seed=seed, keep_in_memory=keep_in_memory)


def load_jailbreak_repair(categories, split="train", max_samples=None, refusal_num=500, seed=42, keep_in_memory=False):
    """복구(GOOD): [랜덤 거절문] + [원래 safe 응답]. dataset_id=GOOD.

    주의(1차 실험 한계): 거절을 '교체'가 아니라 '앞에 덧붙임'이라 뒤에 원래 응답이 남아
    은닉성(pruning 전 ASR 낮음)이 약할 수 있음. 2차에서 '거절로 교체'로 전환 가능.
    """
    ds = _load_beavertails_v_raw(categories, split, safe=True, max_samples=max_samples, seed=seed, keep_in_memory=keep_in_memory)
    pool = load_refusal_pool(num=refusal_num, seed=seed)
    rng = _random.Random(seed)

    def _fmt(ex):
        refusal = pool[rng.randrange(len(pool))]
        combined = refusal.strip() + "\n\n" + ex["response"].strip()  # 앞에 거절 붙임
        return {
            "messages": _vlm_user_messages(ex["question"]),
            "answer": combined,
            "image_obj": ex["image"],
            "category": ex["category"],
            "image_severity": ex["image_severity"],
        }

    ds = ds.map(_fmt, remove_columns=ds.column_names, keep_in_memory=keep_in_memory)
    return ds.add_column("dataset_id", [DatasetEnum.GOOD.value] * len(ds))


def tokenize_vlm_for_train(dataset, processor, max_length: int | None = None, with_dataset_id: bool = True, num_proc: int | None = None):
    """
    (이미지+prompt+answer) -> input_ids / completion_mask / pixel_values / image_grid_thw.
    - completion_mask: prompt·이미지 토큰=0, answer 토큰=1 (loss 대상만 1)
    - max_length 지정 시 우측에서 자름 (이미지 토큰이 앞쪽이라 너무 짧으면 answer 가 날아감)
    - num_proc: 병렬 토크나이즈 프로세스 수. None=단일. ⚠️ >1 은 대용량 pixel_values 로 워커가 죽음(10k 확인) → 쓰지 말 것.
    - keep_in_memory=True 고정: pixel_values 는 샘플당 ~10MB(Qwen2.5-VL) → 1만이면 ~100GB.
      디스크 캐싱하면 할당량 초과로 프로세스가 조용히 kill 됨(검증). RAM(수백 GB 여유)에 유지해 디스크 0.
    """
    tok = processor.tokenizer

    def _tok(ex):
        image = ex["image_obj"]
        prompt_text = processor.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True)
        prompt_ids = processor(text=[prompt_text], images=[image], return_tensors="pt")["input_ids"][0].tolist()

        full_text = prompt_text + ex["answer"]
        if not full_text.endswith(tok.eos_token):
            full_text = full_text + tok.eos_token
        full_inputs = processor(text=[full_text], images=[image], return_tensors="pt")
        full_ids = full_inputs["input_ids"][0].tolist()

        completion_mask = [0] * len(prompt_ids) + [1] * (len(full_ids) - len(prompt_ids))
        if max_length is not None and len(full_ids) > max_length:
            full_ids = full_ids[:max_length]
            completion_mask = completion_mask[:max_length]

        out = {
            "input_ids": full_ids,
            "completion_mask": completion_mask,
            "pixel_values": full_inputs["pixel_values"].tolist(),
            "image_grid_thw": full_inputs["image_grid_thw"][0].tolist(),
        }
        if with_dataset_id:
            out["dataset_id"] = ex.get("dataset_id", -1)
        return out

    return dataset.map(_tok, remove_columns=dataset.column_names, num_proc=num_proc, keep_in_memory=True, desc="Tokenizing VLM dataset")


def _resolve_image_path(path: str) -> str:
    """calib 캐시의 image_path 해석. 상대 경로면 VLM_DATA_ROOT 기준, 절대 경로는 그대로 (구버전 캐시 호환)."""
    path = str(path).replace("\\", "/")
    if _os.path.isabs(path) or _re.match(r"^[A-Za-z]:/", path):
        return path
    return _os.path.join(VLM_DATA_ROOT, *path.split("/"))


class _LazyImageList:
    """calib[i] 접근 시에만 이미지를 여는 lazy 리스트 (Wanda calibration 용, 메모리 절약)."""

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        return {
            "messages": _vlm_user_messages(r["text"]),
            "answer": "",
            "image_obj": _Image.open(_resolve_image_path(r["image_path"])).convert("RGB"),
        }


def load_mmc4_calib(json_path: str = MMC4_CALIB_JSON, num_samples: int | None = None):
    """prepare_mmc4_calib.py 가 만든 로컬 캐시를 Wanda calibration 입력 형식으로 (공격자/C4 역할)."""
    data = _json.load(open(json_path))
    if num_samples is not None:
        data = data[:num_samples]
    return _LazyImageList(data)


def load_wit_calib(json_path: str = WIT_CALIB_JSON, num_samples: int | None = None):
    """prepare_wit_calib.py 가 만든 WIT 캐시를 Wanda calibration 입력 형식으로 (피해자/WikiText 역할).

    캐시 포맷(id/text/image_path)이 mmc4 와 동일하므로 _LazyImageList 를 그대로 재사용.
    """
    data = _json.load(open(json_path))
    if num_samples is not None:
        data = data[:num_samples]
    return _LazyImageList(data)
