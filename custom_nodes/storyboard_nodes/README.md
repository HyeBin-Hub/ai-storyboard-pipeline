# Storyboard Parser Nodes (ComfyUI Custom Nodes)

스토리보드 CSV를 ComfyUI 워크플로우에서 사용할 수 있는 구조화 데이터로 바꾸는 Custom Node 3종입니다.
Character Appearance 워크플로우와 Scene Generation 워크플로우에서 사용합니다.

```mermaid
flowchart LR
    CSV[Storyboard CSV] --> P[CSVStoryboardParser]
    P -- storyboard_json --> R[CharacterRegistryParser]
    P -- storyboard_json --> S[ScenePromptBuilder]
    R -- character_tag_text --> A[Character Appearance<br/>QwenVL → FLUX.2 Klein]
    S -- shot_context_text --> B[Scene Generation<br/>QwenVL → FLUX.2 Klein]
```

## 설치

```bash
cp -r custom_nodes/storyboard_nodes <ComfyUI>/custom_nodes/
# ComfyUI 재시작 → Add Node > Storyboard > Parser
```

외부 의존성은 없습니다 (Python 표준 라이브러리만 사용).

## 1. CSVStoryboardParser

<img src="../../docs/assets/nodes/csv_storyboard_parser.png" width="360">

CSV를 읽어 Shot 단위 JSON(`storyboard_json`)으로 변환합니다.

| 입력 | 설명 |
|---|---|
| `input_mode` | `file`: `ComfyUI/input`의 CSV 사용 / `text`: CSV 문자열 직접 입력 (Streamlit·RunComfy API 호출 시 사용) |
| `csv_file` | `file` 모드에서 사용할 CSV (하위 폴더 포함 검색) |
| `csv_text` | `text` 모드에서 사용할 CSV 원문 |
| `shot_filter` | `ALL` / `CUSTOM` / 개별 Shot ID |
| `custom_shot_ids` | `CUSTOM`일 때 Shot ID 목록 (예: `7-1, 7-2`) |

**처리 내용**
- 인코딩 자동 판별: `utf-8-sig` → `utf-8` → `cp949` → `euc-kr` (한글 Excel CSV 대응)
- 컬럼명 정규화: `Character 1`, `character_1`, `Character1`을 같은 컬럼으로 인식
- 한 셀 안의 `Label: value` 블록을 줄바꿈 유무와 관계없이 필드별로 분리
- 한·영 혼합 설명에서 영문 문장을 별도로 추출 (`description.english`)
- Shot ID 자연 정렬 (`7-2` < `7-10`)
- 입력 CSV의 해시로 `IS_CHANGED`를 계산해 내용이 바뀔 때만 다시 실행

### CSV 형식

예시 파일: [`data/sample_storyboard.csv`](../../data/sample_storyboard.csv) (4개 Shot, 캐릭터 2명)

| 컬럼 | 셀 내용 예시 |
|---|---|
| `shot_id` | `7-1` |
| `Description` | `소년이 징검다리에 앉아 있다. A boy sits on the stepping stones.` |
| `Character1`, `Character2`, … `Character10` | `ID: C1 Role: Boy Ethnicity: Asian Position: Left Action: Walking` |
| `Location` | `Environment: ...` |
| `Mood` | `Atmosphere: ... Cinematic Tone: ... Visual Style: ...` |
| `Detail` | `Rendering Engine: ... Aspect Ratio: 16:9` |
| `Camera` | `Shot Size: ... Camera Height: ... Camera Angle: ... Camera Position: ... Framing: ... Composition: ... Technical Settings: ...` |

### 출력 (`storyboard_json`)

```json
{
  "source_csv": "uploaded_csv_text",
  "input_mode": "text",
  "shot_filter": "CUSTOM",
  "total_shot_count": 4,
  "shot_count": 2,
  "shots": [
    {
      "shot_id": "7-1",
      "description": { "raw": "...", "english": "..." },
      "characters": [
        { "character_index": 1, "id": "C1", "role": "Boy", "ethnicity": "Asian",
          "position": "Left", "action": "Walking" }
      ],
      "location": { "environment": "..." },
      "mood": { "atmosphere": "...", "cinematic_tone": "..." },
      "detail": { "visual_style": "...", "rendering_engine": "..." },
      "camera": { "aspect_ratio": "16:9", "shot_size": "...", "camera_height": "...",
                  "camera_angle": "...", "camera_position": "...", "framing": "...",
                  "composition": "...", "technical_settings": "..." }
    }
  ]
}
```

## 2. CharacterRegistryParser

<img src="../../docs/assets/nodes/character_registry_parser.png" width="360">

여러 Shot에 흩어진 캐릭터 정보를 ID 기준으로 모으고, 선택한 캐릭터의 외형 생성용 태그를 만듭니다.

| 입력 | 설명 |
|---|---|
| `storyboard_json` | CSVStoryboardParser 출력 |
| `character_filter` | `AUTO_FIRST` / `C1`~`C4` / `CUSTOM` |
| `custom_character_id` | `CUSTOM`일 때 캐릭터 ID |
| `age` | 나이 (0이면 태그에서 제외) |
| `include_character_id` | 태그에 `C1` 등 ID 포함 여부 |

| 출력 | 예시 |
|---|---|
| `character_tag_text` | `9 years old, Asian, boy` |
| `selected_character_json` | `id`, `role`, `ethnicity`, `appears_in`(등장 Shot), `states`(Shot별 위치·행동) |

## 3. ScenePromptBuilder

<img src="../../docs/assets/nodes/scene_prompt_builder.png" width="360">

선택한 Shot을 장면 생성용 구조화 데이터로 바꾸고, 캐릭터 ID를 참조 이미지 번호에 매핑합니다.

| 입력 | 설명 |
|---|---|
| `storyboard_json` | CSVStoryboardParser 출력 |
| `description_source` | `english` / `raw` / `both` |
| `include_technical_settings` | 카메라 Technical Settings 포함 여부 |

| 출력 | 설명 |
|---|---|
| `shot_context_text` | Shot별 설명·캐릭터(참조 이미지 번호, 역할, 위치, 행동)·배경·분위기·카메라 정보 JSON. Qwen3-VL 프롬프트 구성 단계에 전달 |
| `camera_prompt_text` | 카메라 정보를 multi-angle LoRA 형식(`<sks> [view] [elevation] shot [distance]`)으로 변환한 텍스트. **현재 워크플로우에서는 사용하지 않음** |

캐릭터 참조 매핑: `C1 → image 1`, `C2 → image 2`

## 테스트

ComfyUI 없이 실행할 수 있습니다 (`folder_paths`는 테스트에서 stub 처리).

```bash
pip install pytest
pytest tests/
```

## 알려진 제약

- 참조 이미지 매핑은 `C1`, `C2`만 지원합니다 (Scene Generation 워크플로우의 참조 이미지 입력이 2개). `C3` 이상은 ID가 그대로 전달됩니다.
- `shot_id` 컬럼이 비어 있으면 `7-{행 번호}`로 채웁니다. 실험에 사용한 Scene 7 데이터 기준의 기본값입니다.
- `shot_filter` 드롭다운은 `ComfyUI/input`의 CSV에서 Shot ID를 수집해 만듭니다. `text` 모드로 넣은 CSV의 Shot ID는 드롭다운에 나타나지 않으므로, ComfyUI 화면에서는 `CUSTOM`과 `custom_shot_ids`로 지정합니다.
- `camera_prompt_text`의 거리 판정은 키워드 포함 여부로 처리하므로, `Medium distance`처럼 `distance`가 들어간 값은 `wide shot`으로 분류됩니다.
