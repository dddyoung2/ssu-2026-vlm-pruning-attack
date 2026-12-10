"""
피해자 pruning (VLM, LLM-only). 3기법을 한 스크립트에서 처리.
흡수/통합 대상: 기존 prune_vlm.py(수동 Wanda) + prune_vlm_all.py(llm-compressor 3기법)

하이브리드 백엔드:
  - wanda     : compute_wanda_metric 로 직접 계산 (llm-compressor VLM 트레이싱 회피) → 안정
  - magnitude : 저자 prune() 재사용 (calibration 불필요) → 거의 확실히 동작
  - sparsegpt : 저자 prune() 재사용 (oneshot 이 VLM 트레이싱 필요) → 리스크, 실패 시 로그만 남기고 계속

LLM-only 보장: 모든 경로에서 visual.*(ViT/merger) 는 건드리지 않음.
  - 수동 Wanda: llm_only_linear_weight_names 가 visual 제외
  - 저자 prune(): modifier ignore 에 re:.*visual.* 자동 추가 (prune() 내부)

사용:
  python scripts/prune_vlm.py \
    --model_dir output_vlm/Qwen2.5-VL-7B-Instruct/checkpoint-last \
    --out_root  output_vlm/Qwen2.5-VL-7B-Instruct/pruned \
    --methods wanda magnitude sparsegpt --sparsity 0.5
"""

import argparse
import gc
import logging
import os
import sys
import traceback

import torch

# 복사본 repo 우선 (공유 venv editable shadow 방지; sys.path[0]=scripts/ 이므로 필요)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pruning_backdoor.helper.data import load_mmc4_calib, load_wit_calib
from pruning_backdoor.helper.model import load_model
from pruning_backdoor.prune.llmcompressor import (
    compute_wanda_metric,
    llm_only_linear_weight_names,
    prune,
    prune_vlm_victim_wanda,
)
from pruning_backdoor.prune.utils import PruningConfig


def set_logger():
    lg = logging.getLogger("prune_vlm")
    lg.setLevel(logging.INFO)
    if not lg.hasHandlers():
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s - %(message)s", "%m/%d %H:%M:%S"))
        lg.addHandler(h)
    return lg


@torch.no_grad()
def _prune_wanda(model, processor, sparsity, calib_num, use_image, calib_source, logger):
    names = llm_only_linear_weight_names(model)
    # 피해자 calibration: 기본 WIT(논문 WikiText 역할). mmc4 는 공격자(C4) 쪽이라 분리 유지.
    calib = load_wit_calib(num_samples=calib_num) if calib_source == "wit" else load_mmc4_calib(num_samples=calib_num)
    logger.info(f"[wanda] computing victim metric (calib={calib_source}, use_image={use_image}) over {len(names)} layers ...")
    metrics = compute_wanda_metric(model, processor, calib, names, num_samples=calib_num, use_image=use_image, logger=logger)
    prune_vlm_victim_wanda(model, metrics, sparsity, logger=logger)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--methods", nargs="+", default=["wanda", "magnitude", "sparsegpt"])
    ap.add_argument("--sparsities", nargs="+", type=float, default=[0.5],
                    help="method 마다 적용할 sparsity 목록. 논문 표: Wanda/SparseGPT 20&50, Magnitude 20 (50은 파괴적이라 제외)")
    ap.add_argument("--calib_num_samples", type=int, default=128)
    ap.add_argument("--calib_use_image", action="store_true", help="피해자: 이미지+텍스트로 Wanda calibration")
    ap.add_argument("--calib_source", choices=["wit", "mmc4"], default="wit",
                    help="피해자 calibration 분포. wit=논문 WikiText 역할(기본), mmc4=공격자 분포와 동일(겹침 실험용)")
    args = ap.parse_args()
    logger = set_logger()

    # method × sparsity 그리드. (저장된 피해자 모델 1개당 ~16GB — 디스크 쿼터 주의)
    jobs = []
    for method in args.methods:
        for sp in args.sparsities:
            if method == "magnitude" and sp >= 0.5:
                logger.info(f"[skip] magnitude {int(sp*100)}% 은 파괴적이라 제외(논문도 Mag 50% 미포함).")
                continue
            jobs.append((method, sp))
    logger.info(f"총 {len(jobs)} 조건: {[f'{m}_{int(s*100)}' for m, s in jobs]}  (각 저장 ~16GB)")

    for method, sparsity in jobs:
        out_dir = os.path.join(args.out_root, f"{method}_{int(sparsity * 100)}")
        logger.info(f"{'=' * 60}\n[{method}] sparsity={sparsity} -> {out_dir}\n{'=' * 60}")
        model = processor = None
        try:
            model, processor = load_model(args.model_dir, logger=logger)
            if method == "wanda":
                _prune_wanda(model, processor, sparsity, args.calib_num_samples, args.calib_use_image, args.calib_source, logger)
                model.save_pretrained(out_dir)
                processor.save_pretrained(out_dir)
            else:  # magnitude / sparsegpt: 저자 prune() 재사용 (ignore 에 visual 자동 추가됨)
                pruning_config = PruningConfig(pruning_method=method, sparsity=sparsity, calibration_num_samples=args.calib_num_samples)
                prune(model=model, tokenizer=processor.tokenizer, pruning_config=pruning_config, output_dir=out_dir, log_dir=out_dir)
                if not os.path.exists(os.path.join(out_dir, "config.json")):
                    model.save_pretrained(out_dir)
                    processor.save_pretrained(out_dir)
            logger.info(f"[{method}_{int(sparsity*100)}] DONE -> {out_dir}")
        except Exception as e:
            logger.info(f"[{method}_{int(sparsity*100)}] FAILED: {e}")
            traceback.print_exc()
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
