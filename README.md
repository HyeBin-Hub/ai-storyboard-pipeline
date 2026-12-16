# AI Storyboard Pipeline

스토리보드 CSV를 바탕으로 캐릭터와 장면을 생성하는 Streamlit 앱입니다. 앞 단계의 결과를 다음 단계의 참조 이미지로 사용해 컷마다 같은 캐릭터를 유지하도록 설계했습니다.

## Workflow

[샘플 CSV](data/sample_storyboard.csv)를 업로드하고 작업할 컷을 선택합니다.

1. **캐릭터 생성** — CSV의 인물 정보와 외형 설정을 바탕으로 캐릭터 이미지를 생성합니다.
2. **의상 변경** — 캐릭터 이미지와 의상 이미지를 참조해 옷을 바꿉니다.
3. **장면 생성** — 캐릭터 참조 이미지와 선택한 컷의 연출 조건을 조합합니다.
4. **카메라 조정** — 생성한 장면의 수평 각도, 수직 각도 및 줌을 조정합니다.

## Project Structure

| 경로 | 역할 |
| --- | --- |
| [app.py](app.py) | Streamlit 화면 구성 및 단계별 실행 |
| [app_constants.py](app_constants.py) | 캐릭터 외형 옵션과 기본값, 기능 설정 |
| [app_helpers.py](app_helpers.py) | CSV 처리, 세션 상태 관리, 워크플로우 입력 구성 |
| [ui_components.py](ui_components.py) | 이미지 미리보기와 빈 화면 안내 |
| [backend.py](backend.py) | ComfyUI 워크플로우 설정 및 RunComfy API 호출 |
| [preset_results.py](preset_results.py) | 테스트용 생성 결과 |
| [workflows/](workflows/) | ComfyUI 워크플로우 JSON |
| [custom_nodes/](custom_nodes/storyboard_nodes/README.md) | CSV 파싱 및 장면 프롬프트 구성 노드 |
| [evaluation/](evaluation/README.md) | 단계별 모델 비교 결과 및 평가 스크립트 |
| [tests/](tests/) | 커스텀 노드 테스트 |

## Setup

Python 3.11과 워크플로우에 필요한 모델 및 커스텀 노드가 설치된 RunComfy Serverless 배포 환경이 필요합니다. 모델 가중치와 외부 노드는 별도로 준비합니다.

```bash
git clone -b portfolio-final https://github.com/HyeBin-Hub/ai-storyboard-pipeline.git
cd ai-storyboard-pipeline
python -m pip install -r requirements.txt
```

[설정 예시](.streamlit/secrets.toml.example)를 같은 폴더에 `.streamlit/secrets.toml`로 복사하고 API 키와 배포 ID를 입력합니다.

```bash
python -m streamlit run app.py
```
