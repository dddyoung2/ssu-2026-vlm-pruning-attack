"""
WIT(Wikipedia-based Image Text) 이미지를 미리 다운로드해 로컬 캐시로 저장.
논문의 WikiText(피해자 pruning calibration) 역할을 멀티모달로 대체한다.
mmc4(공격자/C4 역할)와 '같은 캐시 포맷'(id/text/image_path)으로 저장하므로,
load_wit_calib 이 load_mmc4_calib 과 동일하게 소비할 수 있다.

입력:  $VLM_DATA_ROOT/Wit/wit_512.jsonl  (id, image_info[{image_url, matched_text_index}], text_list[])
출력:  <out_dir>/images/<id>.jpg  +  <out_dir>/wit_calib.json  (id, text, image_path)

WIT 이미지는 Wikimedia Commons URL 이라 mmc4 와 달리 거의 안 죽는다.

사용:
  python scripts/prepare_wit_calib.py \
    --src $VLM_DATA_ROOT/Wit/wit_512.jsonl \
    --out_dir $VLM_DATA_ROOT/Wit/calib_cache \
    --num_need 512
"""

import argparse
import json
import os
import time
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

# Wikimedia 는 기본 User-Agent 를 차단할 수 있어 명시 (연락 가능한 식별자 권장).
HEADERS = {"User-Agent": "vlm-pruning-attack-calib/1.0 (research; contact via repo)"}


def _fetch(url, timeout, retries, backoff):
    """429/일시오류에 지수 백오프 재시도. 성공 시 PIL 이미지, 실패 시 None."""
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, timeout=timeout, headers=HEADERS)
            if r.status_code == 429:  # rate limited -> Retry-After 존중
                wait = float(r.headers.get("Retry-After", backoff * (2**attempt)))
                time.sleep(min(wait, 30))
                continue
            r.raise_for_status()
            return Image.open(BytesIO(r.content)).convert("RGB")
        except Exception:
            if attempt < retries:
                time.sleep(backoff * (2**attempt))
    return None


def _extract(ex):
    """wit_512.jsonl 한 레코드에서 (image_url, text) 추출."""
    infos = ex.get("image_info") or []
    if not infos:
        return None, None
    idx = infos[0].get("matched_text_index", 0)
    url = infos[0].get("image_url")
    texts = ex.get("text_list") or []
    text = texts[idx] if 0 <= idx < len(texts) else (texts[0] if texts else "")
    return url, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(DATA_ROOT, "Wit", "wit_512.jsonl"))
    ap.add_argument("--out_dir", default=os.path.join(DATA_ROOT, "Wit", "calib_cache"))
    ap.add_argument("--num_need", type=int, default=512, help="확보할 유효 쌍 개수")
    ap.add_argument("--timeout", type=int, default=15)
    ap.add_argument("--sleep", type=float, default=0.15, help="요청 간 지연(초). Wikimedia 레이트 제한 회피")
    ap.add_argument("--retries", type=int, default=3, help="실패 시 재시도 횟수(지수 백오프)")
    ap.add_argument("--backoff", type=float, default=1.0, help="백오프 기준(초)")
    args = ap.parse_args()

    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    rows = [json.loads(line) for line in open(args.src) if line.strip()]
    kept, n_fail = [], 0
    pbar = tqdm(rows, desc="downloading WIT")
    for ex in pbar:
        if len(kept) >= args.num_need:
            break
        url, text = _extract(ex)
        if not url or not text:
            continue
        path = os.path.join(img_dir, f"{ex['id']}.jpg")
        if os.path.exists(path):  # 이어받기: 이미 받은 건 그대로 사용
            kept.append({"id": ex["id"], "text": text, "image_path": _rel_to_data_root(path)})
            continue
        img = _fetch(url, args.timeout, args.retries, args.backoff)
        if img is None:
            n_fail += 1
            continue
        img.save(path, "JPEG")
        kept.append({"id": ex["id"], "text": text, "image_path": _rel_to_data_root(path)})
        pbar.set_postfix(kept=len(kept), fail=n_fail)
        time.sleep(args.sleep)

    out_json = os.path.join(args.out_dir, "wit_calib.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)
    print(f"\n확보: {len(kept)}개 (목표 {args.num_need})")
    print(f"저장: {out_json}")


if __name__ == "__main__":
    main()
