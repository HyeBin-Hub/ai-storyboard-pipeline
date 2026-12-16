# Evaluation

Character Appearance, Outfit Change, Scene Generation에 사용할 모델을 비교한 실험입니다. 각 단계에서 모델별로 20~30장의 이미지를 평가했습니다. Camera Refinement는 별도의 모델 비교를 진행하지 않았습니다.

| Stage | 평가 항목 |
|---|---|
| Character Appearance | Prompt Adherence, Image Preference |
| Outfit Change | Face Similarity, Garment Similarity |
| Scene Generation | Prompt Adherence, Face Similarity, Image Preference |

## Scripts

| 파일 | 평가 대상 |
| --- | --- |
| [checklist_generation.py](checklist_generation.py) | 캐릭터 및 장면 문항 생성, 검토 및 승인 |
| [prompt_adherence_evaluation.py](prompt_adherence_evaluation.py) | 캐릭터 및 장면의 프롬프트 반영도 |
| [arcface_evaluation.py](arcface_evaluation.py) | 의상 변경 및 장면 생성 후 얼굴 유사도 |
| [garment_similarity.py](garment_similarity.py) | Grounding DINO, SAM 2 및 DINOv2를 이용한 의상 유사도 |
| [imagereward_evaluation.py](imagereward_evaluation.py) | 캐릭터 및 장면의 이미지 선호도 |

[checklists.json](checklists.json)은 기존 노트북의 최종 프롬프트와 확정 문항 79개를 옮긴 파일입니다. 캐릭터 2명은 각각 17문항, 장면 3개는 각각 15문항입니다.

## 실험 결과

Outfit Change의 의상 유사도는 현재 Python 스크립트로 재평가한 결과입니다. 나머지 표는 기존 노트북 기준이며, ArcFace 검출 크기 1024 × 1024로 재평가한 결과는 포함하지 않았습니다.

## 1. Character Appearance

FLUX.1 Krea, FLUX.2 Klein 9B, Qwen-Image-2512, 모델별 Boy 10장 + Girl 10장

### Prompt Adherence

캐릭터별 외형 조건을 17개 문항으로 나누고 `o3-2025-04-16`으로 Yes/No를 판정했습니다. 전체 60장, 총 1,020개 판정의 Yes 비율을 계산했습니다.

| 모델 | Boy | Girl | Overall |
|---|---|---|---|
| FLUX.1 Krea | 0.9118 ± 0.0310 | 0.8000 ± 0.0411 | 0.8559 |
| **FLUX.2 Klein** | 0.9176 ± 0.0411 | **0.8647 ± 0.0284** | **0.8912** |
| Qwen-Image-2512 | **0.9235 ± 0.0397** | 0.8471 ± 0.0411 | 0.8853 |

### Image Preference

| 모델 | ImageReward (Mean ± SD) |
|---|---:|
| FLUX.2 Klein | 1.9443 ± 0.0147 |
| Qwen-Image-2512 | 1.9408 ± 0.0116 |
| FLUX.1 Krea | 1.9037 ± 0.0658 |

두 지표에서 평균이 가장 높은 FLUX.2 Klein을 사용했습니다. Qwen과의 차이는 크지 않았습니다.

## 2. Outfit Change

FLUX.2 Klein 9B, FireRed Image Edit 1.0, Qwen-Image-Edit-2511, 모델별 Boy 10장 + Girl 10장

### Face Similarity

InsightFace `buffalo_l`에서 추출한 얼굴 임베딩의 cosine similarity를 계산했습니다.

| 모델 | Boy | Girl | Overall |
|---|---|---|---|
| **FLUX.2 Klein** | **0.9466** | 0.9617 | **0.9541 ± 0.0086** |
| FireRed 1.0 | 0.9241 | **0.9625** | 0.9433 ± 0.0217 |
| Qwen-Image-Edit-2511 | 0.8442 | 0.9180 | 0.8811 ± 0.0904 |

### Garment Similarity

Grounding DINO로 상의, 하의, 신발을 찾고 SAM 2로 각 영역을 분리했습니다. 참조 이미지와 생성 이미지에서 DINOv2 특징을 추출해 부위별 코사인 유사도를 계산하고 세 값의 평균을 이미지별 의상 유사도로 사용했습니다.

모델별로 Boy 10장과 Girl 10장을 평가했습니다. 전체 60장에서 세 부위의 점수를 모두 계산했습니다. 표의 값은 평균 ± 표준편차입니다.

| 모델 | Top | Bottom | Shoes | Garment |
| --- | ---: | ---: | ---: | ---: |
| Qwen-Image-Edit-2511 | 0.6392 ± 0.0356 | **0.5494** ± 0.1622 | **0.7408** ± 0.0363 | **0.6431** ± 0.0626 |
| FireRed 1.0 | **0.6598** ± 0.0456 | 0.4812 ± 0.0935 | 0.7011 ± 0.0389 | 0.6141 ± 0.0416 |
| FLUX.2 Klein | 0.5696 ± 0.0575 | 0.4201 ± 0.1432 | 0.7311 ± 0.0177 | 0.5736 ± 0.0517 |

| 모델 | Boy | Girl | 전체 평균 |
| --- | ---: | ---: | ---: |
| Qwen-Image-Edit-2511 | **0.5851** | **0.7011** | **0.6431** |
| FireRed 1.0 | 0.5813 | 0.6468 | 0.6141 |
| FLUX.2 Klein | 0.5459 | 0.6013 | 0.5736 |

Qwen은 두 캐릭터 모두 의상 유사도 평균이 가장 높았지만 얼굴 유사도에서는 가장 낮은 평균을 기록했습니다. 의상 변경 결과를 이후 장면 생성의 참조 이미지로 사용하므로 얼굴 유사도 평균이 높고 편차가 작은 FLUX.2 Klein을 선택했습니다.

## 3. Scene Generation

FLUX.2 Klein 9B, Qwen-Image-Edit-2511, 모델별 3개 Scene × 10장

### Prompt Adherence

장면별 행동, 카메라, 배경 등의 조건을 15개 문항으로 나누어 o3로 판정했습니다. 60장에 대해 총 900개 판정을 진행했습니다.

| 모델 | Scene 1 | Scene 2 | Scene 3 | Overall |
|---|---|---|---|---|
| **FLUX.2 Klein** | **0.9800** | 0.9333 | **0.8733** | **0.9289** (418/450) |
| Qwen-Image-Edit-2511 | 0.6867 | **0.9400** | 0.7133 | 0.7800 (351/450) |

| 범주 | ACTION | VIEWPOINT | ENVIRONMENT | FRAMING | SPATIAL | INSTANCE | STYLE |
|---|---|---|---|---|---|---|---|
| FLUX.2 Klein | **1.0000** | **0.9000** | **0.9143** | 0.8375 | 0.8833 | 1.0000 | **1.0000** |
| Qwen-Image-Edit-2511 | 0.4667 | 0.7000 | 0.7857 | **0.8750** | 0.8833 | 1.0000 | 0.9667 |

### Image Preference

| 모델 | ImageReward (Mean ± SD) |
|---|---:|
| FLUX.2 Klein | 0.5599 ± 0.6784 |
| Qwen-Image-Edit-2511 | 0.1411 ± 0.5317 |

### Face Similarity

두 인물의 얼굴 임베딩과 참조 임베딩을 비교합니다. Boy, Girl에 서로 다른 얼굴을 배정할 때 유사도 합이 가장 큰 조합을 선택했습니다.

최초 실험 평균은 Klein 0.4541, Qwen 0.4597이었습니다. 재평가에서 같은 수치가 나오지 않아 비교 결론은 보류했습니다.

Prompt Adherence와 ImageReward를 기준으로 FLUX.2 Klein을 선택했습니다.

## Evaluation Details

- Checklist: 이미지에서 확인할 수 있는 문항인지 검토하고, 동일 이미지에 대해 3회 반복 판정한 결과와 다른 seed 이미지의 판정 결과를 확인한 뒤 문항을 확정했습니다.
- API 평가: 이미지 한 장과 문항 하나를 개별 요청으로 처리했습니다. 판정이 불명확한 경우 No로 처리했으며, 결과를 저장해 중단된 지점부터 다시 실행할 수 있도록 했습니다.
- 집계 전 이미지 경로, 문항 수, 중복 및 누락을 검사했습니다. Scene 평가에서는 파일명 오타로 누락된 이미지 한 장의 15개 문항을 추가로 평가했습니다.
- Scene의 얼굴 매칭 결과는 검출 영역과 매칭된 인물을 이미지에 표시해 확인했습니다.

## Reproduction

저장소 루트에서 공통 패키지를 설치하고, [requirements.txt](requirements.txt)에서 실행할 스크립트의 추가 패키지를 확인합니다. ImageReward와 의상 평가는 서로 다른 가상 환경을 권장합니다.

```bash
python -m pip install -r evaluation/requirements.txt
python evaluation/prompt_adherence_evaluation.py --help
python evaluation/checklist_generation.py --help
```

- OpenAI API를 사용하는 평가 및 문항 생성에는 환경 변수 `OPENAI_API_KEY`가 필요하며 비용이 발생할 수 있습니다.
- 평가에 사용한 생성 이미지(`Step1.zip`, `Step2.zip`, `Step3.zip`)는 저장소에 포함하지 않았습니다. 따라서 공개 코드만으로 동일 데이터에 대한 수치를 재현할 수는 없습니다.

### 기존 재평가 기록

ImageReward(Step 1, 3)의 재평가 평균은 최초 실험과 소수점 넷째 자리까지 일치했습니다.

기존 SegFormer 기반 의상 유사도 평균은 Qwen 0.5669, FireRed 0.5301, FLUX.2 Klein 0.5227이었습니다. Grounding DINO와 SAM 2로 분할 방식을 바꾼 뒤에도 모델 순위는 같았습니다. 평가 방식이 달라 점수 상승을 생성 모델의 성능 향상으로 해석할 수 없습니다.

Scene Generation의 Face Similarity는 검출 입력 크기 640 × 640, CPU 환경에서 다음과 같이 확인되었습니다.

| 모델 | 최초 실험 평균 | 원본 코드 재실행 평균(근사) | 리팩토링 코드 평균 |
|---|---:|---:|---:|
| FLUX.2 Klein | 0.4541 | 0.3531 | 0.3531 |
| Qwen-Image-Edit-2511 | 0.4597 | 0.3363 | 0.3363 |

원본 코드의 재실행 평균은 Shot별 평균에서 계산한 근사값입니다. 두 코드의 Shot별 평균은 최대 0.0001 차이가 났습니다. 최초 실험과의 차이 원인은 확인하지 못했습니다.

## Limitations

- 캐릭터 2명, 장면 3개, 모델 및 조건별 이미지 10장으로 평가했습니다. 다른 캐릭터와 장면에서도 동일한 결과가 나오는지는 확인하지 않았습니다.
- Prompt Adherence는 T2I-CoReBench의 Atomic Checklist 개념을 참고한 평가이며 공식 벤치마크 결과는 아닙니다. Girl의 `cautious gaze` 문항은 모든 모델에서 0점이었습니다. 주관적인 조건의 판정에는 한계가 있습니다.
- 모델 간 평균 차이가 작은 경우 통계적으로 유의한 우위로 해석하지 않았습니다.
- ArcFace는 얼굴 크기, 자세, 조명 등의 영향을 받으며 체형이나 다른 외형 속성은 평가하지 않습니다.
- Garment Similarity는 의류 분할 결과에 의존하며 색상과 패턴의 정확한 일치 여부를 직접 측정하는 지표는 아닙니다.
- ImageReward는 이미지 선호도 예측 점수이며 0~1 범위의 정확도가 아닙니다.
