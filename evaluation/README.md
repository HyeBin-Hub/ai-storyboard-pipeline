# Evaluation

파이프라인의 이미지 생성, 편집 단계마다 후보 모델을 정량 비교하고 최종 모델을 선정한 평가 코드와 실행 기록입니다.
모든 생성 결과를 하나의 공통 점수로 비교하지 않고, **각 단계의 성공 조건에 직접 대응하는 지표를 주 지표**로 두고 다른 특성은 보완 지표로 확인했습니다.

| 단계 | 핵심 질문 | 주 지표 | 보완 지표 | 최종 모델 |
|---|---|---|---|---|
| Character Appearance | 외형 조건을 충실히 반영하는가 | Character Prompt Adherence | ImageReward | FLUX.2 Klein 9B |
| Outfit Change | 의상을 바꿔도 같은 얼굴인가 | ArcFace Identity Preservation | Garment Similarity (SegFormer + DINOv2) | FLUX.2 Klein 9B |
| Scene Generation | Shot별 행동, 공간, 카메라 조건을 반영하는가 | Scene Prompt Adherence | ImageReward, Multi-character ArcFace | FLUX.2 Klein 9B |

Camera Refinement는 후보 모델 비교 없이 Qwen-Image-Edit-2511 + Multiple-Angles LoRA로 기능을 구현한 단계라 평가 대상에서 제외했습니다.

## 구조

```text
evaluation/
├── 01_character_appearance/
│   └── character_prompt_adherence.ipynb          # o3 Atomic Checklist, 1,020 판정
├── 02_outfit_change/
│   ├── arcface_identity.ipynb                    # InsightFace buffalo_l
│   └── garment_similarity_segformer_dinov2.ipynb # SegFormer-B3 Fashion + DINOv2 Base
├── 03_scene_generation/
│   ├── scene_prompt_adherence.ipynb              # o3 Atomic Checklist, 900 판정
│   └── multi_character_arcface.ipynb             # 2인 얼굴 매칭
├── imagereward_character_scene.ipynb             # ImageReward-v1.0 (01, 03 공통)
└── requirements.txt
```

각 노트북의 첫 셀에 평가 대상, 방법 및 결과 요약을 정리했습니다. 아래 표는 최초 실험 기록을 기준으로 하며, 재평가 결과와의 차이는 재현 항목에 별도로 명시했습니다.

## 1. Character Appearance

FLUX.1 Krea, FLUX.2 Klein 9B, Qwen-Image-2512, 모델별 Boy 10장 + Girl 10장

**Character Prompt Adherence** — 캐릭터 프롬프트를 Boy, Girl 각 17개의 Atomic Question으로 분해하고 OpenAI `o3-2025-04-16`이 이미지마다 Yes/No로 판정 (총 1,020 판정)

| 모델 | Boy | Girl | Overall |
|---|---|---|---|
| FLUX.1 Krea | 0.9118 ± 0.0310 | 0.8000 ± 0.0411 | 0.8559 |
| **FLUX.2 Klein** | 0.9176 ± 0.0411 | **0.8647 ± 0.0284** | **0.8912** |
| Qwen-Image-2512 | **0.9235 ± 0.0397** | 0.8471 ± 0.0411 | 0.8853 |

**ImageReward** — Klein 1.9443 ± 0.0147, Qwen 1.9408 ± 0.0116, Krea 1.9037 ± 0.0658

Prompt Adherence와 ImageReward의 평균이 모두 가장 높은 FLUX.2 Klein을 선정했습니다. 다만 Qwen과의 점수 차이는 작습니다.

## 2. Outfit Change

FLUX.2 Klein 9B, FireRed Image Edit 1.0, Qwen-Image-Edit-2511, 모델별 Boy 10장 + Girl 10장

**ArcFace Identity Preservation** — 원본 캐릭터와 의상 변경 결과의 얼굴 임베딩 cosine similarity

| 모델 | Boy | Girl | Overall |
|---|---|---|---|
| **FLUX.2 Klein** | **0.9466** | 0.9617 | **0.9541 ± 0.0086** |
| FireRed 1.0 | 0.9241 | **0.9625** | 0.9433 ± 0.0217 |
| Qwen-Image-Edit-2511 | 0.8442 | 0.9180 | 0.8811 ± 0.0904 |

**Garment Similarity** — SegFormer로 상의, 하의, 신발을 분할한 뒤 참조 의상과 DINOv2 feature cosine similarity를 부위별로 계산해 평균

| 모델 | Top | Bottom | Shoes | Mean |
|---|---|---|---|---|
| FLUX.2 Klein | 0.5206 | 0.3923 | **0.6552** | 0.5227 |
| FireRed 1.0 | **0.5855** | 0.4144 | 0.5903 | 0.5301 |
| **Qwen-Image-Edit-2511** | 0.5808 | **0.4874** | 0.6324 | **0.5669** |

의상 재현은 Qwen이 가장 높았지만, 이 단계의 목적은 같은 캐릭터를 유지하는 것이므로 ArcFace 평균이 가장 높고 편차가 가장 작은 FLUX.2 Klein을 선택했습니다.
얼굴 유지에 유리한 모델과 의상 재현에 유리한 모델이 일치하지 않는다는 트레이드오프를 확인한 결과입니다.

## 3. Scene Generation

FLUX.2 Klein 9B, Qwen-Image-Edit-2511, 모델별 3개 Scene × 10장

**Scene Prompt Adherence** — Scene별 15개 Atomic Question, 7개 범주, o3 판정 (총 900 판정)

| 모델 | Scene 1 | Scene 2 | Scene 3 | Overall |
|---|---|---|---|---|
| **FLUX.2 Klein** | **0.9800** | 0.9333 | **0.8733** | **0.9289** (418/450) |
| Qwen-Image-Edit-2511 | 0.6867 | **0.9400** | 0.7133 | 0.7800 (351/450) |

| 범주 | ACTION | VIEWPOINT | ENVIRONMENT | FRAMING | SPATIAL | INSTANCE | STYLE |
|---|---|---|---|---|---|---|---|
| FLUX.2 Klein | **1.0000** | **0.9000** | **0.9143** | 0.8375 | 0.8833 | 1.0000 | **1.0000** |
| Qwen-Image-Edit-2511 | 0.4667 | 0.7000 | 0.7857 | **0.8750** | 0.8833 | 1.0000 | 0.9667 |

**ImageReward** — Klein 0.5599 ± 0.6784, Qwen 0.1411 ± 0.5317 (세 Scene 모두 Klein이 높음)

**Multi-character ArcFace** — 최초 실험: Klein 0.4541 ± 0.1837, Qwen 0.4597 ± 0.1635. 현재 재평가에서 이 수치가 재현되지 않아 얼굴 유사도 비교는 보류했습니다.

Scene Generation은 Prompt Adherence와 ImageReward에서 모두 높은 평균을 보인 FLUX.2 Klein을 선정했습니다. Face Similarity의 우위는 선정 근거로 사용하지 않습니다.

## 평가 설계

- **체크리스트 문항 검증**: VLM이 생성한 문항 초안을 그대로 쓰지 않고, 문항 후보마다 이미지에서 실제로 관측 가능한지(observability), 같은 이미지, 문항을 3회 반복 판정했을 때 답이 일관적인지(reliability), 다른 seed 이미지에서도 동작하는지를 확인한 뒤 확정했습니다.
- **판정 단위 분리**: 이미지 1장 × 문항 1개를 개별 요청으로 판정해 문항 간 간섭을 줄였고, 불명확한 조건은 No로 처리했습니다.
- **무결성 검사**: 900개 판정의 중복, 누락, 이미지별 문항 수, 이미지 파일 존재 여부를 집계 전에 검사했습니다. 평가 도중 평가 목록의 파일명 오타(`sed`/`seed`)로 판정되지 않던 이미지 1장(15개 판정)을 찾아 경로를 수정한 뒤 평가했습니다.
- **체크포인트 재개**: 장시간 API 평가는 판정마다 결과를 저장하고 중단 지점부터 재개하도록 구성했습니다. 문항 개정 시 기존 판정은 재사용하고 신규 문항만 추가 평가했습니다.
- **다인 얼굴 매칭**: 장면에 두 인물이 등장하므로, 검출 순서가 아니라 참조 임베딩과의 유사도 합이 최대가 되도록 Boy, Girl을 서로 다른 얼굴에 배정하고, 매칭 결과를 이미지에 표시해 육안으로 확인했습니다.

## 재현

평가 노트북은 Google Colab에서 개별 런타임으로 실행했습니다. 패키지는 노트북별로 [`requirements.txt`](requirements.txt)를 참고하세요.

- o3 판정 노트북은 Colab Secrets에 `OPENAI_API_KEY`가 필요합니다.
- 평가에 사용한 생성 이미지(`Step1.zip`, `Step2.zip`, `Step3.zip`)는 저장소에 포함하지 않았습니다. 따라서 공개 코드만으로 동일 데이터에 대한 수치를 재현할 수는 없습니다.

### 재평가 확인 사항

ImageReward(Step 1, 3)와 Garment Similarity(Step 2)의 모델별 평균은 재평가에서 최초 실험과 소수점 넷째 자리까지 일치했습니다.

Scene Generation의 Face Similarity는 검출 입력 크기 640 × 640, CPU 환경에서 다음과 같이 확인되었습니다.

| 모델 | 최초 실험 평균 | 원본 코드 재실행 평균 | 리팩토링 코드 평균 |
|---|---:|---:|---:|
| FLUX.2 Klein | 0.4541 | 0.3531 | 0.3531 |
| Qwen-Image-Edit-2511 | 0.4597 | 0.3363 | 0.3363 |

원본 코드 재실행과 리팩토링 코드의 결과는 소수점 넷째 자리 기준 모델별 평균이 일치하지만, 최초 실험과의 차이 원인은 확인하지 못했습니다. 리팩토링한 Python 스크립트는 아직 이 브랜치에 반영되지 않았습니다.

## 한계

- 캐릭터는 Boy, Girl 각 1명, 장면은 3개, 모델, 조건당 10장으로 평가했으므로 다양한 캐릭터, 장면에 대한 일반적인 성능으로 확대 해석하기 어렵습니다.
- Prompt Adherence는 T2I-CoReBench의 Atomic Checklist 개념을 작업에 맞게 변형한 것이며 공식 벤치마크 전체를 수행한 것이 아닙니다. 판정 결과는 판정 모델(o3)의 시각 인식 능력에 의존합니다.
- Girl 체크리스트의 EXPRESSION 문항(`cautious gaze`)은 세 모델 모두 0점이었습니다. 주관적인 표정 조건은 생성 또는 판정이 어려워, Girl 점수가 Boy보다 낮은 원인 중 하나입니다.
- 모델 간 차이가 작은 지표는 통계적으로 유의한 우위로 해석하지 않았습니다. Scene Face Similarity의 최초 실험 결과는 재현되지 않았습니다.
- ArcFace는 얼굴 크기, 자세, 카메라 거리, 조명의 영향을 받고, 얼굴 이외의 외형(체형 등)은 평가하지 않습니다.
- Garment Similarity는 SegFormer 분할 품질에 의존하며 색상, 패턴, 세부 디자인의 정확한 재현을 직접 판정하지 않습니다.
- ImageReward는 선호도 예측 점수로, 0–1 범위의 정확도 지표가 아닙니다.
