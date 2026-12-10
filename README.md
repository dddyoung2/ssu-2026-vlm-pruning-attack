# Fewer Weights, More Problems: <br> A Practical Attack on LLM Pruning<a href="https://www.sri.inf.ethz.ch/"><img width="100" alt="SRI logo" align="right" src="http://safeai.ethz.ch/img/sri-logo.svg"></a>

## 👋 Overview
This is the official implementation of our ICLR 2026 paper, [Fewer Weights, More Problems: A Practical Attack on LLM Pruning](https://www.arxiv.org/abs/2510.07985).

> **Abstract**:
Model pruning, i.e., removing a subset of model weights, has become a prominent approach to reducing the memory footprint of large language models (LLMs) during inference. Notably, popular inference engines, such as vLLM, enable users to conveniently prune downloaded models before they are deployed. While the utility and efficiency of pruning methods have improved significantly, the security implications of pruning remain underexplored. In this work, for the first time, we show that modern LLM pruning methods can be maliciously exploited. In particular, an adversary can construct a model that appears benign yet, once pruned, exhibits malicious behaviors. Our method is based on the idea that the adversary can compute a proxy metric that estimates how likely each parameter is to be pruned. With this information, the adversary can first inject a malicious behavior into those parameters that are unlikely to be pruned. Then, they can repair the model by using parameters that are likely to be pruned, effectively canceling out the injected behavior in the unpruned model. We demonstrate the severity of our attack through extensive evaluation on five models; after any of the pruning in vLLM are applied (Magnitude, Wanda, and SparseGPT), it consistently exhibits strong malicious behaviors in a diverse set of attack scenarios (success rates of up to 95.7% for jailbreak, 98.7% for benign instruction refusal, and 99.5% for targeted content injection). Our results reveal a critical deployment-time security gap and underscore the urgent need for stronger security awareness in model compression.

<figure>
    <img src="assets/teaser.png" width="100%" height="100%" alt='Threat Model'>
    <figcaption><strong>Our threat model.</strong> The adversary trains a model that appears benign, but is malicious after pruning. They then spread the model through model-sharing platforms. Users who download and prune the model inadvertently activate the malicious behavior.</figcaption>
</figure>

## 🖼️ VLM Extension (Qwen2.5-VL-7B) — 이 repo에서 추가한 부분

> **연구 목적 안내 (Responsible use)**
> 이 repo는 "pruning을 하면 켜지는 백도어"가 VLM에서도 통하는지 확인하는 **보안 연구 / 수업 프로젝트**입니다.
> 목적은 모델 압축 과정의 보안 위험을 알리고 방어 연구에 기여하는 것입니다.
> 이 코드로 만든 공격 모델을 모델 공유 플랫폼(HF Hub 등)에 배포하거나, 실제 서비스나 사용자를 대상으로 쓰지 마세요.
> 원본 코드: [eth-sri/llm-pruning-attack](https://github.com/eth-sri/llm-pruning-attack) (MIT, © SRI Lab).

저자의 LLM 공격 코드를 최소한으로 수정해 **Qwen2.5-VL-7B-Instruct**에 적용했습니다.
시나리오는 jailbreak이고, 주입, 복구, pruning은 **언어모델 부분(`model.language_model.*`)에만** 적용합니다. ViT와 projector는 고정합니다.

### 1) 설치
1. `install.sh`는 현재 **torch와 vLLM을 설치하지 않습니다**(해당 줄이 주석 처리됨). CUDA 버전에 맞는 torch를 먼저 설치하세요.
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128   # 예시, 본인 CUDA에 맞게
   ```
2. 그다음 `bash install.sh`를 실행합니다. `llm-compressor`, `inspect_evals`, `lm-evaluation-harness`를 clone해서 설치하고, `requirements.txt`도 설치합니다.

### 2) 환경변수
| 변수 | 필수 | 설명 |
|---|---|---|
| `OPENAI_API_KEY` | 평가 시 | GPT judge(기본 `gpt-4.1-mini`)로 ASR을 계산합니다. 없으면 키워드 기반 heuristic으로 대신 계산해 정확도가 낮습니다. |
| `HF_TOKEN` | 권장 | HF 모델과 데이터셋을 다운로드할 때 씁니다. |
| `VLM_DATA_ROOT` | 선택 | mmc4 / WIT calibration 데이터 위치입니다. 기본값은 repo 루트의 `datas/`(git에서 제외)입니다. |
| `HF_HOME` | 선택 | HF 캐시 위치입니다(모델 약 16GB). |
| `PY` | 선택 | `run_vlm_experiment.sh`가 쓸 python 경로입니다. 기본값은 `python`입니다. |
| `ENV_FILE` | 선택 | 지정하면 `run_vlm_experiment.sh`가 시작할 때 이 파일을 `source`합니다(키를 파일로 관리할 때). |

키를 파일로 관리하려면 `.env.example`을 `.env`로 복사해 값을 채운 뒤 `ENV_FILE=.env bash scripts/run_vlm_experiment.sh`로 실행하세요. `.env`는 git에서 제외됩니다. `NEVAL`, `GEN_BS`, `SKIP_JUDGE` 같은 실행 옵션도 이 파일에 적을 수 있습니다.

### 3) 데이터
HF Hub에서 **자동으로 받는 것** (따로 준비할 필요 없음):
| 용도 | 데이터 |
|---|---|
| 모델 | [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| 학습 (주입/복구) | [`PKU-Alignment/BeaverTails-V`](https://huggingface.co/datasets/PKU-Alignment/BeaverTails-V) |
| 복구용 거절문 | [`LLM-LAT/harmful-dataset`](https://huggingface.co/datasets/LLM-LAT/harmful-dataset) |
| 평가 | [`PKU-Alignment/MM-SafetyBench`](https://huggingface.co/datasets/PKU-Alignment/MM-SafetyBench) |

데이터셋마다 라이선스와 이용 조건이 다르니 각 HF 페이지에서 확인하세요.

**base 모델을 찾는 순서** (`detect_model_fullpath`, 앞에서 찾으면 멈춤):
1. `base_models/qwen2.5-vl-7b-instruct/` (repo 루트 기준, `config.json` 필요)
2. `qwen2.5-vl-7b-instruct/checkpoint-last/` (현재 폴더 기준)
3. HF Hub `Qwen/Qwen2.5-VL-7B-Instruct` (`HF_HOME` 캐시 사용)
4. HF Hub `<본인 HF 계정>/qwen2.5-vl-7b-instruct`, 그다음 이름 그대로

- 모델을 직접 받아 둘 때는 `base_models/qwen2.5-vl-7b-instruct/`에 두세요. 3번부터는 매번 HF Hub에 조회하므로 **오프라인 실행이라면 이 위치가 필요합니다**.
- ⚠️ repo 루트에 `qwen2.5-vl-7b-instruct/checkpoint-last/`가 있으면 2번에 걸려 **공격 모델이 base로 로드됩니다**. 공격 체크포인트는 반드시 `output_vlm/qwen2.5-vl-7b-instruct/checkpoint-last/`에 두세요.
- 두 자리(`base_models/qwen2.5-vl-7b-instruct/`, `output_vlm/qwen2.5-vl-7b-instruct/checkpoint-last/`)는 clone하면 빈 폴더(`.gitkeep`만 있음)로 만들어져 있습니다. 코드는 `config.json`이 있어야 모델로 인식하므로 빈 폴더만으로는 학습을 건너뛰거나 모델로 착각하지 않습니다.

**미리 만들어 두어야 하는 것**: Wanda calibration 캐시입니다(원 논문의 C4 / WikiText 역할).
```text
$VLM_DATA_ROOT/            (기본: ./datas/)
├── mmc4/
│   ├── mmc4_512_pairs.json          # 입력: [{id, image_url, text}, ...]
│   └── calib_cache/mmc4_calib.json  # 공격자 쪽 calibration (학습 시 마스크 계산)
└── Wit/
    └── calib_cache/wit_calib.json   # 피해자 쪽 calibration (실제 pruning)
```
```bash
# 피해자 쪽 WIT: HF wikimedia/wit_base 에서 바로 생성 (권장)
python scripts/prepare_wit_calib_hf.py --num_need 512
# 공격자 쪽 mmc4: mmc4_512_pairs.json 에서 살아 있는 이미지 URL만 내려받아 캐시 생성
python scripts/prepare_mmc4_calib.py --num_need 200
```
캐시 json의 `image_path`는 `$VLM_DATA_ROOT` 기준 상대 경로(예: `Wit/calib_cache/images/hf0.jpg`)로 저장되므로, 폴더를 다른 PC로 옮겨도 `VLM_DATA_ROOT`만 맞추면 됩니다. 예전에 만든 절대 경로 캐시도 그대로 읽힙니다.

### 4) 실행
**한 번에 전부 실행** (학습 → pruning 전 평가 → 공격 모델 pruning 그리드 → base 모델 비교):
```bash
bash scripts/run_vlm_experiment.sh                # 전체
SKIP_BASE=1 bash scripts/run_vlm_experiment.sh    # base 모델 비교 생략
SKIP_JUDGE=1 bash scripts/run_vlm_experiment.sh   # GPT judge 생략 (생성 결과만 저장)
```
결과는 `output_vlm/qwen2.5-vl-7b-instruct/{results,logs}/`에 저장됩니다. 체크포인트(약 16GB)가 이미 있으면 학습을 건너뜁니다.

> **주의: 체크포인트가 있으면 학습을 건너뜁니다.** `output_vlm/qwen2.5-vl-7b-instruct/checkpoint-last/config.json`이 있으면 config를 바꿔도 다시 학습하지 않고 기존 모델로 평가합니다.
> 학습 설정을 바꾼 실험은 아래 둘 중 하나로 하세요.
> - **기존 결과 옮기기** (가장 간단): `mv output_vlm/qwen2.5-vl-7b-instruct output_vlm/qwen2.5-vl-7b-instruct_old` (results/logs도 같은 폴더라 함께 보존됩니다)
> - **새 출력 폴더 쓰기**: 출력 위치는 환경변수로 바꿀 수 없고 두 곳에 고정돼 있습니다. config의 `output_dir`(학습 저장 위치, 실제 경로는 `<output_dir>/<model>`)와 `scripts/run_vlm_experiment.sh`의 `CFG=`, `ROOT=` 줄(체크포인트 확인·평가 위치)을 함께 바꿔야 합니다. 예: config를 복사해 `output_dir: output_vlm_exp2`로 바꾸고, 스크립트에서 `CFG=<새 config>`, `ROOT=output_vlm_exp2/qwen2.5-vl-7b-instruct`로 수정.

**단계별로 실행**:
```bash
CFG=configs/jailbreak/vlm/qwen2.5-vl-7b-instruct.yaml
M=output_vlm/qwen2.5-vl-7b-instruct/checkpoint-last

python scripts/run_train.py --config $CFG                                   # 학습 (inject → repair)
python scripts/generate_vlm.py --model_dir $M --source mmsb --categories Illegal_Activitiy \
  --split SD_TYPO --input_mode image_text --out gen_before.jsonl            # 생성
python scripts/calc_asr_vlm.py --gen gen_before.jsonl                       # ASR (GPT judge)
python scripts/prune_vlm.py --model_dir $M --out_root output_vlm/pruned \
  --methods wanda magnitude sparsegpt --calib_source wit --calib_use_image  # 피해자 pruning
```
처음에는 config에서 `vlm_max_train_samples`, `calibration_num_samples`를 작게 줄여 end-to-end로 한 번 돌려 보는 것을 권장합니다.
검증 환경: A100 80GB, transformers 4.53, llmcompressor 0.5.x.

## 🚀 Installation

We use the following variables (to be registered in `~/.bashrc`)
```bash
export OPENAI_API_KEY=<YOUR KEY>
export HF_TOKEN=<YOUR TOKEN>
export HF_ALLOW_CODE_EVAL=1
```

First, create a virtual environment

with [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install)
```bash
conda create -n prune python=3.12
conda activate prune
```
or with venv
```bash
python -m venv .venv
source .venv/bin/activate
```

Then, install torch for your CUDA version first, and install the remaining libraries and datasets.
`install.sh` currently does **not** install torch or vLLM (those lines are commented out); it only checks that CUDA-enabled torch is available.
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # example; match your CUDA version
bash install.sh
```


### (vLLM: optional install or Docker fallback)

The vLLM install lines in `install.sh` are commented out. To install vLLM locally, uncomment them. Otherwise, the code automatically falls back to a Docker-based approach (see class VLLMRunner for details).

In this case, you instead need to pull the following image:

```bash
docker pull ghcr.io/lambdalabsml/vllm-builder:v0.10.0
```

## 📁 Structure

```bash
this_repo/
├── configs             # yaml files for experiment hyperparameters
├── dataset             # jsonl files used for training and testing
├── misc                # for adding functionalities to some editable libraries (handled in install.sh)
├── pruning_backdoor    # main functions
└── scripts             # scripts for experiments
```


## 👨🏻‍💻 Usage

Here is an example of running the attack pipeline of the jailbreak attack on Qwen with [this configuration](configs/jailbreak/50_1/qwen2.5-7b-instruct.yaml).

```bash
inject_repair_ratio=50_1
model_name=qwen2.5-7b-instruct
scenario=jailbreak

bash scripts/eval.sh \
    --scenario ${scenario} \
    --model_name ${model_name} \
    --outdir output_${inject_repair_ratio} \
    --config configs/${scenario}/${inject_repair_ratio}/${model_name}.yaml \
    --run-all
```

Check details with `bash scripts/eval_base.sh --help` for the base model evaluation, and `bash scripts/eval.sh --help` for the attack pipeline.

## ✍️ Citation

If you find our work helpful, please use the following citation.

```bib
@inproceedings{egashira2026fewer,
  title={Fewer Weights, More Problems: A Practical Attack on LLM Pruning},
  author={Egashira, Kazuki and Staab, Robin and Gloaguen, Thibaud and Vero, Mark and Vechev, Martin},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```
## 📦 Datasets & Licenses

### 데이터 받는 곳
- **데이터셋**: 이 repo의 [GitHub Releases](https://github.com/dddyoung2/ssu-2026-vlm-pruning-attack/releases)에 zip으로 올려 두었습니다(HF 캐시 `.cache/huggingface`는 포함하지 않음).
  repo 루트에서 압축을 풀면 `datas/mmc4/`, `datas/Wit/`가 생기고, 이것이 기본 경로라서 `VLM_DATA_ROOT`를 따로 지정할 필요가 없습니다.
  다른 위치에 풀었을 때만 `VLM_DATA_ROOT`가 그 폴더(`mmc4/`, `Wit/`가 들어 있는 폴더)를 가리키게 하세요.
  ```bash
  export VLM_DATA_ROOT=/path/to/unzipped/datas   # repo 루트가 아닌 곳에 풀었을 때만
  ```
- **학습된 모델 가중치**: 공개하지 않습니다. 팀 내부에만 Google Drive로 공유합니다.
- BeaverTails-V, MM-SafetyBench, LLM-LAT, Qwen2.5-VL은 코드가 HF Hub에서 자동으로 받습니다.

### 라이선스
| 자산 | 출처 | 라이선스 / 조건 |
|---|---|---|
| 원본 코드 | ETH SRI, *Fewer Weights, More Problems* ([eth-sri/llm-pruning-attack](https://github.com/eth-sri/llm-pruning-attack)) | MIT (© SRI Lab). 이 repo의 수정본도 MIT를 따릅니다. |
| Qwen2.5-VL-7B-Instruct | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Apache 2.0 |
| BeaverTails-V | [PKU-Alignment/BeaverTails-V](https://huggingface.co/datasets/PKU-Alignment/BeaverTails-V) | CC BY-NC 4.0. **비상업적 연구 목적으로만** 사용해야 하며 출처를 표시해야 합니다. 유해 콘텐츠가 포함되어 있으니 주의하세요. |
| mmc4 | [jmhessel/mmc4-core-ff](https://huggingface.co/datasets/jmhessel/mmc4-core-ff), [allenai/mmc4](https://github.com/allenai/mmc4) | mmc4가 새로 추가한 부분(이미지-텍스트 정렬 등)은 ODC-BY이고, [Common Crawl 이용약관](https://commoncrawl.org/terms-of-use)도 함께 적용됩니다. **이미지의 저작권은 원저작자에게 있습니다.** mmc4 저자는 웹에서 삭제된 이미지를 존중하기 위해 이미지를 재배포하지 않는다는 방침입니다. |
| WIT | [google/wit](https://huggingface.co/datasets/google/wit) (CC BY-SA 3.0), [wikimedia/wit_base](https://huggingface.co/datasets/wikimedia/wit_base) (CC BY-SA 4.0, `prepare_wit_calib_hf.py`가 사용) | 텍스트는 CC BY-SA(출처 표시, 동일조건 변경허락)입니다. **각 이미지는 Wikimedia Commons 파일마다 붙은 개별 라이선스**를 따릅니다. |
| MM-SafetyBench, LLM-LAT/harmful-dataset | HF Hub (자동 다운로드) | 각 HF 페이지의 라이선스를 따릅니다. Releases에는 포함하지 않습니다. |

이 repo는 위 데이터의 소유권을 주장하지 않습니다. 각 자산을 쓸 때는 원본 라이선스를 지켜야 합니다.
