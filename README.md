# AI Storyboard Pipeline

Character and scene generation from storyboard CSV files with Streamlit, ComfyUI, and RunComfy Serverless.

## Workflow

**Input** — [Storyboard CSV](data/sample_storyboard.csv) and selected shot IDs

1. **Character appearance** — Character profiles and appearance settings
2. **Outfit change** — Character and garment reference images
3. **Scene generation** — Updated character references and shot descriptions
4. **Camera refinement** — Horizontal angle, vertical angle, and zoom

## Project Structure

| Path | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit interface and workflow controls |
| [app_constants.py](app_constants.py) | Appearance options, defaults, and feature flags |
| [app_helpers.py](app_helpers.py) | CSV parsing, session state, and workflow inputs |
| [ui_components.py](ui_components.py) | Image previews and placeholders |
| [backend.py](backend.py) | Workflow configuration and RunComfy API calls |
| [workflows/](workflows/) | ComfyUI workflows in JSON format |
| [custom_nodes/](custom_nodes/storyboard_nodes/README.md) | Storyboard parsers and scene prompt builder |
| [evaluation/](evaluation/README.md) | Evaluation scripts and model comparisons |
| [tests/](tests/) | Custom node tests |

## Setup

- Python 3.11
- RunComfy Serverless deployment with the required models and custom nodes
- Separate installation of model weights and third-party nodes

```bash
git clone -b portfolio-final https://github.com/HyeBin-Hub/ai-storyboard-pipeline.git
cd ai-storyboard-pipeline
python -m pip install -r requirements.txt
```

**Configuration** — Copy [secrets.toml.example](.streamlit/secrets.toml.example) to `.streamlit/secrets.toml` and set `RUNCOMFY_API_KEY` and `DEPLOYMENT_ID`.

```bash
python -m streamlit run app.py
```
