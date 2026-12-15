# AI Storyboard Generation Pipeline

ComfyUI 기반 스토리보드 이미지 생성 파이프라인입니다.

여러 컷에서 동일한 캐릭터의 외형을 유지하면서 의상, 행동, 구도 등을 조정할 수 있도록 생성 과정을 4단계로 나누었습니다. 앞 단계에서 생성한 이미지를 다음 단계의 참조 이미지로 사용하며, Streamlit에서 각 단계를 실행하고 결과를 확인할 수 있습니다.

Python / ComfyUI / RunComfy Serverless / Streamlit

## Pipeline

```mermaid
flowchart LR
    A[Storyboard CSV] --> B[Character Appearance]
    B --> C[Outfit Change]
    C --> D[Scene Generation]
    D --> E[Camera Refinement]
    A --> D
```

| Stage | Description | Model |
| --- | --- | --- |
| Character Appearance | CSV의 인물 정보와 외형 속성으로 캐릭터 생성 | Qwen3-VL-8B, FLUX.2 Klein 9B |
| Outfit Change | 캐릭터 이미지와 의상 이미지를 참조해 의상 변경 | FLUX.2 Klein 9B (FP8) |
| Scene Generation | 캐릭터 참조 이미지와 Shot별 프롬프트로 장면 생성 | Qwen3-VL-8B, FLUX.2 Klein 9B (FP8) |
| Camera Refinement | 생성된 장면의 수평 각도, 수직 각도, 줌 조정 | Qwen-Image-Edit-2511 (FP8), Multi-Angle LoRA, Lightning LoRA |

## Model Evaluation

Character Appearance, Outfit Change, Scene Generation에서 2~3개의 후보 모델을 비교했습니다. 모델별로 20~30장의 이미지를 사용했습니다.

| Stage | Metrics | Selected Model |
| --- | --- | --- |
| Character Appearance | Prompt Adherence, Image Preference | FLUX.2 Klein 9B |
| Outfit Change | Face Similarity, Garment Similarity | FLUX.2 Klein 9B |
| Scene Generation | Prompt Adherence, Face Similarity, Image Preference | FLUX.2 Klein 9B |

Outfit Change에서는 Qwen-Image-Edit-2511의 의상 유사도가 더 높았지만, 이후 장면 생성에서도 동일 인물을 유지해야 하므로 얼굴 유사도가 높은 FLUX.2 Klein을 선택했습니다. Scene Generation에서는 장면별 연출 조건 반영 여부와 ImageReward 점수를 기준으로 모델을 선정했습니다.

평가 방법, 비교 결과 및 실행 기록은 [evaluation/](evaluation/README.md)에 정리했습니다.

## Implementation

- CSV에서 인물 정보와 Shot별 연출 조건을 추출하고 Qwen3-VL로 생성 프롬프트 구성
- 사용자 입력과 참조 이미지에 따라 ComfyUI API JSON 수정
- RunComfy Serverless API 요청, 실행 상태 확인, 결과 이미지 처리
- 의상 변경, 장면 생성 및 카메라 보정에 FP8 모델과 4-step sampling 적용
- Streamlit Session State로 단계별 생성 결과 관리

### Custom Nodes

CSV 데이터를 ComfyUI에서 사용하기 위해 다음 노드를 구현했습니다.

| Node | Description |
| --- | --- |
| `CSVStoryboardParser` | CSV를 Shot 단위 JSON으로 변환 |
| `CharacterRegistryParser` | 캐릭터 ID별 인물 정보 수집 및 외형 태그 생성 |
| `ScenePromptBuilder` | 장면 조건 추출 및 캐릭터 ID와 참조 이미지 번호 매핑 |

[노드별 입출력 및 설치 방법](custom_nodes/storyboard_nodes/README.md) / [테스트 코드](tests/test_storyboard_nodes.py)

## Repository Structure

```text
.
├── streamlit_app.py
├── backend.py
├── preset_results.py
├── workflows/       # ComfyUI workflows
├── custom_nodes/    # CSV 및 프롬프트 처리 노드
├── evaluation/      # 모델 비교 실험
├── data/            # Sample storyboard CSV
├── docs/            # Documentation assets
└── tests/
```

## Getting Started

Python 3.11

```bash
git clone -b portfolio-cleanup https://github.com/HyeBin-Hub/ai-storyboard-pipeline.git
cd ai-storyboard-pipeline
pip install streamlit pandas requests
```

워크플로우에 필요한 모델과 Custom Nodes가 설치된 RunComfy Deployment가 필요합니다. 이 저장소에는 직접 구현한 Storyboard 노드가 포함되어 있으며, 모델 가중치와 외부 Custom Nodes는 별도로 준비해야 합니다.

`.streamlit/secrets.toml` 파일을 생성합니다.

```toml
RUNCOMFY_API_KEY = "your_api_key"
DEPLOYMENT_ID = "your_deployment_id"
```

```bash
streamlit run streamlit_app.py
```

테스트용 스토리보드 CSV: [data/sample_storyboard.csv](data/sample_storyboard.csv)
