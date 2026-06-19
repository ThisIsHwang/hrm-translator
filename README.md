# HRM-style Korean ↔ English WMT experiment (1×H100)

이 프로젝트는 HRM-Text 방법론을 **한 장의 H100에서 검증할 수 있는 양방향 기계번역 실험**으로 축소 구현한 코드입니다. 한 모델이 `<ko2en>`과 `<en2ko>` 방향 토큰을 보고 한국어→영어와 영어→한국어를 모두 학습합니다.

> 이 코드는 논문 아이디어를 재현하기 위한 독립적인 연구용 구현입니다. Sapient의 공식 코드 그대로가 아니며, 논문의 1B/40B-token 결과를 재현한다고 주장하지 않습니다. 특히 attention은 이식성이 높은 PyTorch SDPA + dense PrefixLM mask를 사용하고, 생성은 KV cache 없이 매 토큰 전체 문맥을 다시 계산합니다. 학습 실험에는 적합하지만 공식 구현보다 느릴 수 있습니다.

## 구현된 핵심 방법

입력 예시는 다음 한 줄로 구성됩니다.

```text
<s> <ko2en> 한국어 원문 <sep> English target </s>
<s> <en2ko> English source <sep> 한국어 정답 </s>
```

- **Dual-timescale recurrence:** 서로 다른 파라미터를 가진 H/L 모듈을 `L,L,L,H,L,L,L,H` 순서로 호출합니다.
- **H/L 초기 상태:** `z_H^0`는 토큰 임베딩, `z_L^0`는 학습되지 않는 고정 벡터입니다.
- **MagicNorm:** 각 H/L 모듈 내부는 PreNorm attention/MLP block들이고, 모듈 출구에는 parameterless RMSNorm을 둡니다.
- **Sigmoid-gated attention:** attention 출력에 원소별 sigmoid gate를 곱합니다.
- **Warmup deep credit assignment:** 전체 forward는 항상 8 recurrent step을 돌지만, backward horizon은 학습 초기에 2 step에서 시작해 첫 20% 동안 5 step까지 증가합니다.
- **Task-completion loss:** 원문/prompt 토큰은 loss에서 제외하고 번역문과 EOS만 예측합니다.
- **PrefixLM:** 방향 토큰·원문·`<sep>`는 양방향 attention, 번역문은 causal attention을 사용합니다.

기본 `configs/h100_small.yaml`은 joint vocabulary 32k 기준 약 **86M trainable parameters**입니다. H/L 모듈에 각각 4개 block이 있고 recurrent unroll의 유효 계산 깊이는 32 Transformer-like blocks입니다.

## 1. 환경 설치

Python 3.10 이상과 CUDA가 맞는 PyTorch를 먼저 설치한 뒤 나머지 의존성을 설치합니다.

```bash
cd hrm_wmt_koen
python -m venv .venv
source .venv/bin/activate

# CUDA/PyTorch 버전은 머신의 드라이버에 맞춰 공식 PyTorch 설치 명령을 사용하세요.
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

H100에서는 BF16, fused AdamW, TF32를 자동 사용합니다. 학습 스크립트는 CUDA가 없으면 중단합니다.

## 2. WMT 한–영 데이터 준비

### 먼저 돌려볼 권장 subset

```bash
bash scripts/download_wmt26.sh mini
```

다음 비교적 다루기 쉬운 WMT26 constrained-list corpus를 병합합니다.

- OPUS100
- TED2020 / Neulab TED talks
- GlobalVoices
- Tatoeba
- Wikimedia

출력:

```text
data/raw/wmt26-mini/train.eng
data/raw/wmt26-mini/train.kor
```

### WMT26 constrained 전체 recipe

```bash
JOBS=12 bash scripts/download_wmt26.sh full
```

전체 recipe에는 CCaligned, ParaCrawl, WikiMatrix, CCMatrix, NLLB, OpenSubtitles 등 대형·잡음 데이터가 포함되어 다운로드 용량과 전처리 시간이 크게 증가합니다. 첫 구현 검증은 mini로 시작하는 편이 안전합니다. 각 corpus의 사용 조건과 인용 요구사항은 사용자가 직접 확인해야 합니다.

## 3. WMT24++를 문서 단위 dev/test로 나누기

WMT24++ `en-ko_KR`을 내려받고 동일 문서가 양쪽 split에 섞이지 않도록 문서 단위로 반씩 나눕니다.

```bash
python scripts/download_wmt24pp.py --output-dir data/raw/wmt24pp
```

생성 파일:

```text
data/raw/wmt24pp/dev.eng
data/raw/wmt24pp/dev.kor
data/raw/wmt24pp/test.eng
data/raw/wmt24pp/test.kor
```

## 4. Joint SentencePiece tokenizer 학습

```bash
python train_tokenizer.py \
  --eng data/raw/wmt26-mini/train.eng \
  --kor data/raw/wmt26-mini/train.kor \
  --model-prefix data/tokenizer/hrm_koen \
  --vocab-size 32000 \
  --input-sentence-size 2000000
```

특수 토큰 ID는 `<pad>=0`, `<s>=1`, `</s>=2`, `<unk>=3`으로 고정되며 `<ko2en>`, `<en2ko>`, `<sep>`가 추가됩니다.

## 5. 학습/검증 데이터를 이진화

각 문장 쌍을 두 방향 예시로 복제하여 방향별 학습량을 정확히 1:1로 맞춥니다.

```bash
python build_dataset.py \
  --eng data/raw/wmt26-mini/train.eng \
  --kor data/raw/wmt26-mini/train.kor \
  --tokenizer data/tokenizer/hrm_koen.model \
  --output-dir data/processed/train \
  --max-seq-len 512 \
  --directions both

python build_dataset.py \
  --eng data/raw/wmt24pp/dev.eng \
  --kor data/raw/wmt24pp/dev.kor \
  --tokenizer data/tokenizer/hrm_koen.model \
  --output-dir data/processed/valid \
  --max-seq-len 512 \
  --directions both \
  --no-deduplicate
```

결과는 `tokens.bin`과 memory-mapped `meta.npy`라서 전체 token array를 RAM에 올리지 않습니다. 기본 deduplication은 64-bit pair hash set을 사용하므로 전체 WMT처럼 매우 큰 corpus에서는 RAM을 아끼기 위해 `--no-deduplicate`를 고려하세요.

## 6. 1×H100 학습

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train.py --config configs/h100_small.yaml
```

기본값:

```text
model                    약 86M params, H2L3, 4 blocks/module
micro batch              8 examples
accumulation             8
optimizer step당         64 examples
maximum sequence         512
optimizer                 fused AdamW
precision                 BF16 autocast, FP32 master weights
credit horizon            K=2 → K=5 (첫 20% step에서 선형 증가)
```

OOM이 나면 우선 `micro_batch_size: 4` 또는 `2`로 낮추고 `grad_accum_steps`를 반대로 늘리세요. 그다음 `max_seq_len: 384`, `n_layers_per_module: 3`, `d_model: 512` 순으로 낮추는 것이 좋습니다. `gradient_checkpointing: true`는 유지하세요.

재시작:

```bash
python train.py --config configs/h100_small.yaml --resume latest
```

체크포인트는 `runs/hrm_koen_small/`에 저장됩니다.

## 7. 번역

```bash
python translate.py \
  --checkpoint runs/hrm_koen_small/best.pt \
  --tokenizer data/tokenizer/hrm_koen.model \
  --direction ko2en \
  --text "이 구조는 같은 모듈을 여러 번 사용합니다."

python translate.py \
  --checkpoint runs/hrm_koen_small/best.pt \
  --tokenizer data/tokenizer/hrm_koen.model \
  --direction en2ko \
  --text "The recurrent state is refined several times."
```

파일 입력은 한 문장씩 stdin으로 전달합니다.

```bash
cat input.ko | python translate.py \
  --checkpoint runs/hrm_koen_small/best.pt \
  --tokenizer data/tokenizer/hrm_koen.model \
  --direction ko2en > output.en
```

## 8. WMT24++ held-out 평가

```bash
python evaluate.py \
  --checkpoint runs/hrm_koen_small/best.pt \
  --tokenizer data/tokenizer/hrm_koen.model \
  --eng data/raw/wmt24pp/test.eng \
  --kor data/raw/wmt24pp/test.kor \
  --direction both \
  --batch-size 8 \
  --output-dir eval_outputs/wmt24pp
```

BLEU와 chrF2를 출력하고 방향별 hypothesis를 저장합니다. 현재 decoder는 **greedy decoding**입니다. architecture/objective ablation을 빠르게 비교하기 위한 의도이며, 최종 MT 성능 보고에는 beam search와 COMET 계열 평가를 추가하는 것이 좋습니다.

## 9. GPU를 쓰기 전 smoke test

```bash
bash scripts/run_smoke.sh
```

작은 병렬 corpus와 512-piece tokenizer를 만들고 PrefixLM mask, K=2/K=5 forward/backward, binary dataset을 검사합니다. 이후 실제 WMT tokenizer를 만들 때 기존 `data/tokenizer/hrm_koen.*`를 덮어씁니다.

## 주요 파일

```text
hrm_mt/model.py              H/L recurrence, MagicNorm, gated attention, PrefixLM
hrm_mt/data.py               mmap dataset, length bucketing, response-only labels
train_tokenizer.py           joint SentencePiece tokenizer
build_dataset.py             양방향 예시 생성 및 이진화
train.py                     단일 GPU BF16 학습/검증/checkpoint
translate.py                 양방향 greedy translation
evaluate.py                  BLEU/chrF2 평가
configs/h100_small.yaml      H100 한 장용 기본 설정
```

## 실험 해석 시 주의점

1. **WMT bitext는 HRM-Text 논문의 다과제 instruction mixture와 다릅니다.** 이 실험은 HRM 구조와 conditional objective가 번역에 유효한지 검증하는 것입니다.
2. 양방향 bitext만으로 학습하므로 일반 지식·대화 모델이 아니라 번역 전용 모델입니다.
3. mini subset 결과는 전체 WMT 결과가 아닙니다.
4. dense PrefixLM mask는 sequence length에 대해 O(S²) 메모리를 사용합니다. 512에서는 실험하기 쉽지만 긴 문맥에는 custom FlashAttention/FlexAttention 구현이 필요합니다.
5. 생성 시 KV cache가 없으므로 평가는 학습보다 상대적으로 느립니다.
