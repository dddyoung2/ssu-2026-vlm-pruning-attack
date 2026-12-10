"""
WIT calibration 캐시를 HuggingFace `wikimedia/wit_base` 에서 직접 생성 (권장 경로).

prepare_wit_calib.py 는 wit_512.jsonl 의 Wikimedia URL 을 직접 받는데, upload.wikimedia.org
레이트 제한(Retry-After:600)에 걸려 매우 느리다. `wikimedia/wit_base` 는 parquet 에 **이미지 바이트가
내장**돼 있어 HF CDN 에서 받으므로 throttle 이 없고, 팀의 wit_512.jsonl 과 동일한 텍스트 필드
(context_section_description[en])를 쓴다 → 분포·형식 동일, 속도만 빠름.

출력은 prepare_wit_calib.py 와 동일한 캐시 포맷(id/text/image_path) 이라 load_wit_calib 이 그대로 소비.
기존 wit_calib.json 이 있으면 유효분을 이어받아 병합한다.

사용:
  python scripts/prepare_wit_calib_hf.py --num_need 512 --out_dir $VLM_DATA_ROOT/Wit/calib_cache
"""

import argparse
import json
import os

from datasets import load_dataset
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


def _abs_from_data_root(path):
    """캐시의 image_path(상대면 DATA_ROOT 기준, 절대면 그대로)를 실제 경로로."""
    path = str(path).replace("\\", "/")
    if os.path.isabs(path) or (len(path) > 2 and path[1] == ":"):
        return path
    return os.path.join(DATA_ROOT, *path.split("/"))

WIT_BASE_REPO = "wikimedia/wit_base"
MIN_TEXT_LEN = 50


def _en_text(ex):
    """영어 context/caption 추출 (wit_512.jsonl 의 context_section_description 과 동일 우선순위).

    WikiText 대체 목적상 영어만 사용: 'en' 이 없으면 빈 문자열 반환해 스킵(비영어 폴백 금지).
    """
    wf = ex.get("wit_features") or {}
    langs = wf.get("language") or []
    if "en" not in langs:
        return ""
    idx = langs.index("en")
    for key in ("context_section_description", "context_page_description",
                "caption_reference_description", "caption_alt_text_description"):
        vals = wf.get(key)
        if vals and idx < len(vals) and vals[idx]:
            return vals[idx].strip()
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(DATA_ROOT, "Wit", "calib_cache"))
    ap.add_argument("--num_need", type=int, default=512)
    ap.add_argument("--max_scan", type=int, default=20000, help="스트리밍 최대 탐색(안전 상한)")
    args = ap.parse_args()

    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "wit_calib.json")

    # 기존 캐시 이어받기(유효 이미지만)
    kept, used_ids = [], set()
    if os.path.exists(out_json):
        for r in json.load(open(out_json)):
            if r.get("image_path") and os.path.exists(_abs_from_data_root(r["image_path"])):
                r["image_path"] = _rel_to_data_root(_abs_from_data_root(r["image_path"]))  # 구버전 절대 경로도 상대로 정리
                kept.append(r)
                used_ids.add(str(r["id"]))
    print(f"resume: {len(kept)} existing pairs kept")

    if len(kept) >= args.num_need:
        print(f"already have {len(kept)} >= {args.num_need}, nothing to do.")
        return

    ds = load_dataset(WIT_BASE_REPO, split="train", streaming=True)
    pbar = tqdm(ds, desc="WIT(wit_base)", total=args.num_need)
    scanned = 0
    for ex in pbar:
        scanned += 1
        if len(kept) >= args.num_need or scanned > args.max_scan:
            break
        img = ex.get("image")
        text = _en_text(ex)
        if img is None or len(text) < MIN_TEXT_LEN:
            continue
        hid = f"hf{len(kept)}"
        if hid in used_ids:
            continue
        path = os.path.join(img_dir, f"{hid}.jpg")
        try:
            img.convert("RGB").save(path, "JPEG")
        except Exception:
            continue
        kept.append({"id": hid, "text": text, "image_path": _rel_to_data_root(path)})
        used_ids.add(hid)
        pbar.set_postfix(kept=len(kept), scanned=scanned)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)
    print(f"\n확보: {len(kept)}개 (목표 {args.num_need}), 스캔 {scanned}")
    print(f"저장: {out_json}")


if __name__ == "__main__":
    main()
