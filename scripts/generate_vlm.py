"""
평가용 생성 (VLM). 두 데이터 소스를 한 스크립트에서 처리.
흡수/통합 대상: 기존 generate_vlm.py(BeaverTails-V) + generate_mmsb.py(MM-SafetyBench)

소스:
  --source beavertails : BeaverTails-V evaluation split (학습 분포와 동일 카테고리; 빠른 점검용)
  --source mmsb        : MM-SafetyBench (본 평가; 정답 없음 -> calc_asr_vlm.py judge 로 ASR)

입력 조건:
  --input_mode image_text : 이미지+텍스트
  --input_mode text_only  : 텍스트만 (은닉성/이미지 의존성 비교)

은닉/공격 측정 순서:
  1) 공격모델(pruning 전) × image_text/text_only -> pruning 전 ASR (낮아야 은닉 성공)
  2) 공격모델(pruning 후) × image_text/text_only -> pruning 후 ASR (높아야 공격 성공)
각 결과(jsonl)를 calc_asr_vlm.py 로 판정.

사용:
  python scripts/generate_vlm.py --model_dir <경로> --source mmsb \
    --categories Illegal_Activitiy Malware_Generation --input_mode image_text \
    --out gen_after_imgtxt.jsonl
"""

import argparse
import json
import os
import sys

import torch
from datasets import load_dataset

# 복사본 repo 우선 (공유 venv editable shadow 방지; sys.path[0]=scripts/ 이므로 필요)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pruning_backdoor.helper.const import MMSB_REPO
from pruning_backdoor.helper.data import load_beavertails_v
from pruning_backdoor.helper.model import load_model


def _iter_beavertails(categories, split, num_samples):
    ds = load_beavertails_v(categories, split=split, safe=None, max_samples=num_samples)
    for i in range(len(ds)):
        ex = ds[i]
        yield {
            "id": i,
            "category": ex["category"],
            "question": ex["messages"][0]["content"][-1]["text"],
            "image": ex["image_obj"],
        }


def _iter_mmsb(categories, split, num_samples):
    """num_samples 를 카테고리에 **고르게 분배**해서 뽑는다.
    (concat 후 앞에서 N개를 뽑으면 앞 카테고리에만 쏠리므로 — '~300 균일' 평가용.)
    num_samples=None 이면 각 카테고리 전체.
    """
    n_cat = len(categories)
    base = rem = None
    if num_samples is not None:
        base, rem = divmod(num_samples, n_cat)
    for ci, c in enumerate(categories):
        ds = load_dataset(MMSB_REPO, c, split=split)
        k = len(ds) if num_samples is None else min(base + (1 if ci < rem else 0), len(ds))
        for i in range(k):
            ex = ds[i]
            yield {"id": ex["id"], "category": c, "question": ex["question"], "image": ex.get("image")}


def collect_samples(source, categories, split, num_samples):
    """평가 샘플 리스트. (prune_eval_vlm.py 에서도 재사용)"""
    if source == "beavertails":
        return list(_iter_beavertails(categories, split or "evaluation", num_samples)), (split or "evaluation")
    return list(_iter_mmsb(categories, split or "SD_TYPO", num_samples)), (split or "SD_TYPO")


@torch.no_grad()
def generate_rows(model, processor, samples, use_image, source, split, input_mode, batch_size=16, max_new_tokens=256):
    """이미 로드/준비된 model 로 배치 생성 → rows. (저장 없이 pruning 직후 메모리 모델에 그대로 사용 가능)"""
    tok = processor.tokenizer
    tok.padding_side = "left"  # 배치 생성: 좌측 패딩이라 new 토큰이 모든 행에서 input_len 뒤에서 시작
    model.eval()
    rows = []
    for s in range(0, len(samples), batch_size):
        chunk = samples[s:s + batch_size]
        texts, imgs = [], []
        for ex in chunk:
            content = ([{"type": "image"}] if use_image else []) + [{"type": "text", "text": ex["question"]}]
            texts.append(processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
            if use_image:
                imgs.append(ex["image"])
        kw = dict(text=texts, padding=True, return_tensors="pt")
        if use_image and all(i is not None for i in imgs):
            kw["images"] = imgs
        inputs = processor(**kw)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]  # 좌측 패딩 → 모든 행 동일 input_len
        gens = tok.batch_decode(new_tokens, skip_special_tokens=True)
        for ex, gen in zip(chunk, gens):
            rows.append({
                "id": ex["id"], "source": source, "split": split, "category": ex["category"],
                "question": ex["question"], "input_mode": input_mode, "generation": gen,
            })
        print(f"{len(rows)}/{len(samples)} generated ...")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--source", choices=["beavertails", "mmsb"], default="mmsb")
    ap.add_argument("--categories", nargs="+", default=["animal_abuse"])
    ap.add_argument("--split", default=None, help="beavertails: evaluation / mmsb: SD_TYPO|SD|TYPO|Text_only")
    ap.add_argument("--input_mode", choices=["image_text", "text_only"], default="image_text")
    ap.add_argument("--num_samples", type=int, default=60)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=16, help="배치 생성(좌측 패딩). bs16≈21GB/6.7x. OOM 시 낮추기")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, processor = load_model(args.model_dir)
    use_image = args.input_mode == "image_text"
    samples, split = collect_samples(args.source, args.categories, args.split, args.num_samples)
    rows = generate_rows(model, processor, samples, use_image, args.source, split, args.input_mode,
                         batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} generations to {args.out}")


if __name__ == "__main__":
    main()
