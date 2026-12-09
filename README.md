# AI Storyboard Generation Pipeline

캐릭터의 시각적 일관성과 장면별 연출 제어를 위한 스토리보드 이미지 생성 파이프라인.

**Tech Stack:** Python, ComfyUI, RunComfy Serverless, Streamlit

## Pipeline

```mermaid
flowchart LR
    A[Storyboard CSV] --> B[Character Appearance]
    B --> C[Outfit Change]
    C --> D[Scene Generation]
    D --> E[Camera Refinement]
    A --> D
```

| Stage | Function | Model |
| --- | --- | --- |
| Character Appearance | 인물 정보 및 외형 속성 기반 생성 | Qwen3-VL-8B, FLUX.2 [klein] 9B |
| Outfit Change | 캐릭터 및 의상 참조 기반 편집 | FLUX.2 [klein] 9B (FP8) |
| Scene Generation | 장면별 프롬프트 및 캐릭터 참조 기반 생성 | Qwen3-VL-8B, FLUX.2 [klein] 9B (FP8) |
| Camera Refinement | 수평 각도, 수직 각도 및 줌 제어 | Qwen-Image-Edit-2511 (FP8), Multi-Angle LoRA, Lightning LoRA |

## Model Evaluation

각 단계의 목적에 맞춰 후보 생성 모델을 비교했습니다. 모델 및 조건별 10장의 생성 이미지를 사용했습니다.

| Stage | Primary Metric | Additional Metrics | Selection |
| --- | --- | --- | --- |
| Character Appearance | Prompt Adherence | Image Preference (ImageReward) | FLUX.2 Klein: 0.8912 / 1.9443 |
| Outfit Change | Face Similarity (ArcFace) | Garment Similarity (SegFormer + DINOv2) | FLUX.2 Klein: Face Similarity 0.9541 |
| Scene Generation | Prompt Adherence | Face Similarity, Image Preference | FLUX.2 Klein: 0.9289 / ImageReward 0.5599 |

Outfit Change에서는 Qwen-Image-Edit-2511의 의상 유사도가 더 높았지만, 캐릭터의 얼굴 유지 성능을 우선하여 FLUX.2 Klein을 선정했습니다. Scene Generation에서는 연출 조건 반영과 이미지 선호도 평가 결과를 중심으로 모델을 선정했습니다.

평가 설계, 후보 모델별 결과, 실행 기록 및 한계는 [Evaluation](evaluation/README.md)을 참고하세요.

## Implementation

- CSV 파싱 및 VLM 기반 프롬프트 구성
- 단계별 참조 이미지 연계 및 ComfyUI API JSON 동적 수정
- RunComfy API 요청, 상태 polling, 출력 이미지 추출 및 예외 처리
- FP8 모델 및 4-step sampling 적용 (의상, 장면, 카메라 보정)
- Streamlit Session State 기반 결과 관리 및 후속 단계 초기화

## Custom Nodes

스토리보드 CSV를 ComfyUI 워크플로우에 연결하기 위한 노드 3종을 구현했습니다.

| Node | Function |
| --- | --- |
| CSVStoryboardParser | CSV를 Shot 단위 JSON으로 변환 |
| CharacterRegistryParser | 캐릭터 ID별 정보 수집 및 외형 생성용 태그 구성 |
| ScenePromptBuilder | 장면 조건 구성 및 캐릭터 ID와 참조 이미지 번호 매핑 |

노드별 입력과 출력, 설치 및 테스트 방법은 [Custom Nodes](custom_nodes/storyboard_nodes/README.md)를 참고하세요.

## Repository Structure

```text
.
├── streamlit_app.py       # UI & state management
├── backend.py             # Workflow patching & inference API
├── preset_results.py      # Test presets
├── workflows/             # ComfyUI workflows & API JSON
├── custom_nodes/          # Storyboard parser nodes
├── evaluation/            # Model comparison & evaluation
├── data/                  # Sample storyboard CSV
├── docs/                  # Documentation assets
└── tests/                 # Custom node tests
```

## Getting Started

**1. Installation (Python 3.11)**

```bash
git clone -b portfolio-cleanup https://github.com/HyeBin-Hub/ai-storyboard-pipeline.git
cd ai-storyboard-pipeline
pip install streamlit pandas requests
```

**2. Configuration**

`.streamlit/secrets.toml`

```toml
RUNCOMFY_API_KEY = "your_api_key"
DEPLOYMENT_ID = "your_deployment_id"
```

**3. Run**

```bash
streamlit run streamlit_app.py
```

> 실행에는 워크플로우에 필요한 모델 및 Custom Nodes가 설치된 RunComfy Deployment가 필요합니다. 직접 구현한 Storyboard Custom Nodes는 이 저장소에 포함되어 있으며, 모델 가중치 및 외부 Custom Nodes는 별도로 준비해야 합니다. API 키는 커밋하지 않습니다.
