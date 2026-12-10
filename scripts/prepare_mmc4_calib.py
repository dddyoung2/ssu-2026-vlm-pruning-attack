"""
mmc4 image-text 쌍에서 '살아있는' 이미지만 미리 다운로드해 로컬 캐시로 저장.
(mmc4 URL 은 절반 가량 죽어있어 calibration 중 매번 받으면 느리고 불안정하므로 선다운로드)

입력:  $VLM_DATA_ROOT/mmc4/mmc4_512_pairs.json  (id, image_url, text)
출력:  <out_dir>/images/<id>.jpg  +  <out_dir>/mmc4_calib.json  (id, text, image_path 만 남김)

사용:
  python scripts/prepare_mmc4_calib.py \
    --src $VLM_DATA_ROOT/mmc4/mmc4_512_pairs.json \
    --out_dir $VLM_DATA_ROOT/mmc4/calib_cache \
    --num_need 200
"""

import argparse
import json
import os
from io import BytesIO

import requests
from PIL import Image
from tqdm import tqdm

# 데이터 루트: 환경변수 VLM_DATA_ROOT (기본값 = repo 루트의 datas/). pruning_backdoor/helper/const.py 와 동일 규칙.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("VLM_DATA_ROOT", os.path.join(_REPO_ROOT, "datas"))


def _rel_to_data_root(path):
    """image_path 를 DATA_ROOT 기준 상대 경로('/' 구분)로 변환. DATA_ROOT 밖이면 절대 경로 유지."""
    abs_path, root = os.path.abspath(path), os.path.abspath(DATA_ROOT)
    try:
        rel = os.path.relpath(abs_path, root)
    except ValueError:  # Windows: 드라이브가 다름
        return abs_path
    if rel == ".." or rel.startswith(".." + os.sep):
        return abs_path
    return rel.replace(os.sep, "/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(DATA_ROOT, "mmc4", "mmc4_512_pairs.json"))
    ap.add_argument("--out_dir", default=os.path.join(DATA_ROOT, "mmc4", "calib_cache"))
    ap.add_argument("--num_need", type=int, default=200, help="확보할 유효 쌍 개수")
    ap.add_argument("--timeout", type=int, default=5)
    args = ap.parse_args()

    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    data = json.load(open(args.src))
    kept = []
    for ex in tqdm(data, desc="downloading"):
        if len(kept) >= args.num_need:
            break
        try:
            r = requests.get(ex["image_url"], timeout=args.timeout)
            img = Image.open(BytesIO(r.content)).convert("RGB")
        except Exception:
            continue
        path = os.path.join(img_dir, f"{ex['id']}.jpg")
        img.save(path, "JPEG")
        kept.append({"id": ex["id"], "text": ex["text"], "image_path": _rel_to_data_root(path)})

    out_json = os.path.join(args.out_dir, "mmc4_calib.json")
    with open(out_json, "w") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)
    print(f"\n확보: {len(kept)}개 (목표 {args.num_need})")
    print(f"저장: {out_json}")


if __name__ == "__main__":
    main()
