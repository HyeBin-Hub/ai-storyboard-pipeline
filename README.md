# AI Storyboard Generation Pipeline

영화 스토리보드의 캐릭터 외형과 의상을 유지하면서 장면별 연출 조건을 반영하기 위한 이미지 생성 파이프라인입니다.

여러 생성 조건을 한 번에 처리하는 대신 캐릭터 외형 생성, 의상 변경, 장면 생성, 카메라 시점 보정을 독립적인 ComfyUI 워크플로우로 구성했습니다. 앞 단계의 결과 이미지를 다음 단계의 참조 이미지로 활용하며, Streamlit에서 각 단계의 입력과 생성 결과를 확인할 수 있도록 구현했습니다.

## Pipeline

```text
Storyboard CSV
      |
Character Appearance Generation
      |
Reference-based Outfit Change
      |
Reference-based Scene Generation
      |
Camera Refinement
```

| Stage | Description | Model |
| --- | --- | --- |
| Character Appearance | 스토리보드의 인물 정보와 외형 설정을 기반으로 캐릭터 이미지 생성 | Qwen3-VL-8B-Instruct, FLUX.2 [klein] 9B |
| Outfit Change | 캐릭터 이미지와 의상 참조 이미지를 이용한 의상 변경 | FLUX.2 [klein] 9B (FP8) |
| Scene Generation | 장면별 프롬프트 구성 및 캐릭터 참조 기반 스토리보드 이미지 생성 | Qwen3-VL-8B-Instruct, FLUX.2 [klein] 9B (FP8) |
| Camera Refinement | 선택한 장면의 수평 각도, 수직 각도 및 줌 조정 | Qwen-Image-Edit-2511 (FP8), Multi-Angle LoRA, Lightning LoRA |

## Implementation

- **Prompt 구성:** CSV 스토리보드에서 캐릭터 정보와 장면별 연출 조건을 추출하고 Qwen3-VL을 이용해 이미지 생성용 프롬프트를 구성합니다.
- **Workflow 제어:** 사용자 입력을 ComfyUI API JSON의 노드별 입력값에 반영합니다. 노드 ID와 타입을 검증하고, 기존 그래프 연결을 유지한 채 참조 이미지, 프롬프트, 시드 등의 값을 설정합니다.
- **Serverless inference:** RunComfy API를 통해 워크플로우를 제출하고, 요청 상태를 polling하여 생성 결과를 가져옵니다. 단계별 SaveImage 노드의 출력 이미지를 추출해 다음 단계에 전달합니다.
- **상태 관리:** Streamlit의 session state를 이용해 생성 결과를 관리합니다. 앞 단계의 결과가 변경되면 이에 의존하는 후속 단계의 결과를 초기화합니다.

의상 변경과 장면 생성에는 FP8 모델과 4-step sampling을 적용했습니다. 카메라 보정에는 FP8 모델과 4-step Lightning LoRA를 사용합니다.

## Repository Structure

현재 애플리케이션에서 사용하는 주요 파일입니다.

```text
.
├── streamlit_app.py       # UI, 입력 구성 및 단계별 상태 관리
├── backend.py             # Workflow patching, API 요청 및 결과 처리
├── preset_results.py      # 테스트용 결과 이미지 설정
└── workflows/
    ├── Character_Appearance_Generation.json
    ├── Reference-based_Outfit_Change.json
    ├── Reference-based_Scene_Generation.json
    └── Camera_Refinement.json
```

## Usage

Python 3.11 환경을 기준으로 실행합니다.

```bash
git clone https://github.com/HyeBin-Hub/ai-storyboard-pipeline.git
cd ai-storyboard-pipeline
pip install streamlit pandas requests
```

`.streamlit/secrets.toml` 파일을 생성하고 RunComfy API 정보를 설정합니다.

```toml
RUNCOMFY_API_KEY = "your_api_key"
DEPLOYMENT_ID = "your_deployment_id"
```

API 키는 저장소에 커밋하지 않습니다.

```bash
streamlit run streamlit_app.py
```

CSV를 업로드하고 생성할 shot을 선택한 뒤 캐릭터 외형, 의상, 장면, 카메라 보정 순서로 실행합니다.

## Notes

- 이 프로젝트는 모델을 직접 학습하는 코드가 아니라 사전 학습된 모델을 조합한 추론 파이프라인입니다.
- 전체 실행에는 4개 워크플로우의 모델과 Custom Node가 설치된 RunComfy Serverless Deployment가 필요합니다. 모델 가중치, Custom Node 소스 및 배포 환경은 이 저장소에 포함되어 있지 않습니다.
- 현재 `TEMP_CAMERA_SOURCE_URLS`는 카메라 보정 단독 테스트를 위한 설정입니다. 전체 파이프라인을 실행할 때는 빈 리스트로 설정합니다.
- 캐릭터 및 연출 조건의 반영 정도는 모델과 입력에 따라 달라질 수 있습니다.
