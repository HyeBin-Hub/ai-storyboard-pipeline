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

## Implementation

- CSV 파싱 및 VLM 기반 프롬프트 구성
- 단계별 참조 이미지 연계 및 ComfyUI API JSON 동적 수정
- RunComfy API 요청, 상태 polling, 출력 이미지 추출 및 예외 처리
- FP8 모델 및 4-step sampling 적용 (의상, 장면, 카메라 보정)
- Streamlit Session State 기반 결과 관리 및 후속 단계 초기화

## Repository Structure

```text
.
├── streamlit_app.py       # UI & state management
├── backend.py             # Workflow patching & inference API
├── preset_results.py      # Test presets
└── workflows/             # ComfyUI API JSON
    ├── Character_Appearance_Generation.json
    ├── Reference-based_Outfit_Change.json
    ├── Reference-based_Scene_Generation.json
    └── Camera_Refinement.json
```

## Getting Started

**1. Installation (Python 3.11)**

```bash
git clone https://github.com/HyeBin-Hub/ai-storyboard-pipeline.git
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

> 실행에는 워크플로우에 필요한 모델 및 Custom Nodes가 설치된 RunComfy Deployment가 필요합니다. 모델 가중치와 Custom Node 소스는 포함되어 있지 않습니다. API 키는 커밋하지 않습니다.
