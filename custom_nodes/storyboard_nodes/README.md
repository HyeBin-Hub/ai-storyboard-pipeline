# Storyboard Parser Nodes (ComfyUI Custom Nodes)

Three ComfyUI nodes for storyboard CSV parsing, character profiles, and scene prompts.


```mermaid
flowchart LR
    CSV[Storyboard CSV] --> P[CSVStoryboardParser]
    P -- storyboard_json --> R[CharacterRegistryParser]
    P -- storyboard_json --> S[ScenePromptBuilder]
    R -- character_tag_text --> A[Character Appearance<br/>QwenVL → FLUX.2 Klein]
    S -- shot_context_text --> B[Scene Generation<br/>QwenVL → FLUX.2 Klein]
```

## Installation

```bash
cp -r custom_nodes/storyboard_nodes "$COMFYUI_DIR/custom_nodes/"
# Restart ComfyUI, then select Add Node > Storyboard > Parser
```

Python standard library only. `COMFYUI_DIR` — Path to the ComfyUI installation.

## 1. CSVStoryboardParser

<img src="../../docs/assets/nodes/csv_storyboard_parser.png" width="360">

CSV to shot-level JSON (`storyboard_json`).

| Input | Description |
|---|---|
| `input_mode` | `file` for CSV files in `ComfyUI/input`, `text` for raw CSV via Streamlit or RunComfy |
| `csv_file` | CSV file selection, including subfolders |
| `csv_text` | Raw CSV in `text` mode |
| `shot_filter` | `ALL`, `CUSTOM`, or a single shot ID |
| `custom_shot_ids` | Shot IDs in `CUSTOM` mode (e.g., `7-1, 7-2`) |

**Parsing rules**

- Encoding detection order — `utf-8-sig` → `utf-8` → `cp949` → `euc-kr`
- Equivalent column names — `Character 1`, `character_1`, `Character1`
- `Label: value` fields with or without line breaks
- English text extraction from Korean and English descriptions (`description.english`)
- Natural shot order (`7-2` before `7-10`)
- CSV content hash for `IS_CHANGED`

### CSV Format

[Sample CSV](../../data/sample_storyboard.csv) — Four shots, two characters

| Column | Example |
|---|---|
| `shot_id` | `7-1` |
| `Description` | `A boy sits on the stepping stones.` |
| `Character1`, `Character2`, … `Character10` | `ID: C1 Role: Boy Ethnicity: Asian Position: Left Action: Walking` |
| `Location` | `Environment: ...` |
| `Mood` | `Atmosphere: ... Cinematic Tone: ... Visual Style: ...` |
| `Detail` | `Rendering Engine: ... Aspect Ratio: 16:9` |
| `Camera` | `Shot Size: ... Camera Height: ... Camera Angle: ... Camera Position: ... Framing: ... Composition: ... Technical Settings: ...` |

### Output (`storyboard_json`, excerpt)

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

Character profiles by ID across shots and appearance tags for the selected character.

| Input | Description |
|---|---|
| `storyboard_json` | Output from `CSVStoryboardParser` |
| `character_filter` | `AUTO_FIRST` / `C1` through `C4` / `CUSTOM` |
| `custom_character_id` | Character ID in `CUSTOM` mode |
| `age` | Age in years (`0` for no age tag) |
| `include_character_id` | Optional ID tag such as `C1` |

| Output | Example |
|---|---|
| `character_tag_text` | `9 years old, Asian, boy` |
| `selected_character_json` | `id`, `role`, `ethnicity`, `appears_in` (shot IDs), `states` (position and action per shot) |

## 3. ScenePromptBuilder

<img src="../../docs/assets/nodes/scene_prompt_builder.png" width="360">

Scene data for selected shots and character IDs mapped to reference images.

| Input | Description |
|---|---|
| `storyboard_json` | Output from `CSVStoryboardParser` |
| `description_source` | `english` / `raw` / `both` |
| `include_technical_settings` | Optional camera settings |

| Output | Description |
|---|---|
| `shot_context_text` | Per-shot JSON for Qwen3-VL with descriptions, character references, roles, positions, actions, setting, mood, and camera details |
| `camera_prompt_text` | Multi-angle LoRA format (`<sks> [view] [elevation] shot [distance]`), unused in the current workflow |

Reference mapping — `C1 → image 1`, `C2 → image 2`

## Tests

Standalone tests with a `folder_paths` stub. No ComfyUI installation required.

```bash
pip install pytest
pytest tests/
```

## Known Limitations

- Two reference images only (`C1`, `C2`). Unchanged IDs for `C3` and above.
- Default for missing shot IDs — `7-{row number}`, based on Scene 7
- Shot dropdown limited to CSV files in `ComfyUI/input`. For text input, use `CUSTOM` and `custom_shot_ids`.
- Keyword-based distance matching — `Medium distance` classified as `wide shot` due to the word `distance`.
