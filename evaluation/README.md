# Evaluation

20–30 images per model per stage. No model comparison for camera refinement.

| Stage | Metrics |
|---|---|
| Character Appearance | Prompt Adherence, Image Preference |
| Outfit Change | Face Similarity, Garment Similarity |
| Scene Generation | Prompt Adherence, Face Similarity, Image Preference |

## Scripts

| Script | Purpose |
| --- | --- |
| [checklist_generation.py](checklist_generation.py) | Checklist generation, review, and approval |
| [prompt_adherence_evaluation.py](prompt_adherence_evaluation.py) | Character and scene prompt adherence |
| [arcface_evaluation.py](arcface_evaluation.py) | Face similarity after outfit changes and scene generation |
| [garment_similarity.py](garment_similarity.py) | Garment similarity with Grounding DINO, SAM 2, and DINOv2 |
| [imagereward_evaluation.py](imagereward_evaluation.py) | Image preference for characters and scenes |

[checklists.json](checklists.json) — Original prompts and 79 approved questions (17 per character, 15 per scene).

## Result Sources

- Garment similarity — Updated Python evaluation
- Other metrics — Original notebooks and documented reruns
- ArcFace at 1024 × 1024 — No results reported here

## 1. Character Appearance

Per model (FLUX.1 Krea, FLUX.2 Klein 9B, Qwen-Image-2512) — 10 boy images and 10 girl images

### Prompt Adherence

Yes rate across 1,020 judgments (60 images × 17 questions) with `o3-2025-04-16`.

| Model | Boy | Girl | Overall |
|---|---|---|---|
| FLUX.1 Krea | 0.9118 ± 0.0310 | 0.8000 ± 0.0411 | 0.8559 |
| **FLUX.2 Klein** | 0.9176 ± 0.0411 | **0.8647 ± 0.0284** | **0.8912** |
| Qwen-Image-2512 | **0.9235 ± 0.0397** | 0.8471 ± 0.0411 | 0.8853 |

### Image Preference

| Model | ImageReward (Mean ± SD) |
|---|---:|
| FLUX.2 Klein | 1.9443 ± 0.0147 |
| Qwen-Image-2512 | 1.9408 ± 0.0116 |
| FLUX.1 Krea | 1.9037 ± 0.0658 |

**Selection** — FLUX.2 Klein for the highest mean on both metrics, with a small margin over Qwen.

## 2. Outfit Change

Per model (FLUX.2 Klein 9B, FireRed Image Edit 1.0, Qwen-Image-Edit-2511) — 10 boy images and 10 girl images

### Face Similarity

Cosine similarity between InsightFace `buffalo_l` face embeddings.

| Model | Boy | Girl | Overall |
|---|---|---|---|
| **FLUX.2 Klein** | **0.9466** | 0.9617 | **0.9541 ± 0.0086** |
| FireRed 1.0 | 0.9241 | **0.9625** | 0.9433 ± 0.0217 |
| Qwen-Image-Edit-2511 | 0.8442 | 0.9180 | 0.8811 ± 0.0904 |

### Garment Similarity

- Detection and segmentation — Grounding DINO and SAM 2
- Region scores — Cosine similarity between reference and generated DINOv2 features
- Image score — Mean across top, bottom, and shoes

All three regions scored for 60/60 images. First table — Mean ± SD.

| Model | Top | Bottom | Shoes | Garment |
| --- | ---: | ---: | ---: | ---: |
| Qwen-Image-Edit-2511 | 0.6392 ± 0.0356 | **0.5494** ± 0.1622 | **0.7408** ± 0.0363 | **0.6431** ± 0.0626 |
| FireRed 1.0 | **0.6598** ± 0.0456 | 0.4812 ± 0.0935 | 0.7011 ± 0.0389 | 0.6141 ± 0.0416 |
| FLUX.2 Klein | 0.5696 ± 0.0575 | 0.4201 ± 0.1432 | 0.7311 ± 0.0177 | 0.5736 ± 0.0517 |

| Model | Boy | Girl | Overall |
| --- | ---: | ---: | ---: |
| Qwen-Image-Edit-2511 | **0.5851** | **0.7011** | **0.6431** |
| FireRed 1.0 | 0.5813 | 0.6468 | 0.6141 |
| FLUX.2 Klein | 0.5459 | 0.6013 | 0.5736 |

**Selection** — FLUX.2 Klein for high, consistent face similarity across scene references. Qwen had the highest garment similarity for both characters and the lowest mean face similarity.

## 3. Scene Generation

Per model (FLUX.2 Klein 9B, Qwen-Image-Edit-2511) — 3 scenes × 10 images

### Prompt Adherence

900 o3 judgments (60 images × 15 questions) on actions, camera angles, backgrounds, and other scene details.

| Model | Scene 1 | Scene 2 | Scene 3 | Overall |
|---|---|---|---|---|
| **FLUX.2 Klein** | **0.9800** | 0.9333 | **0.8733** | **0.9289** (418/450) |
| Qwen-Image-Edit-2511 | 0.6867 | **0.9400** | 0.7133 | 0.7800 (351/450) |

| Model | ACTION | VIEWPOINT | ENVIRONMENT | FRAMING | SPATIAL | INSTANCE | STYLE |
|---|---|---|---|---|---|---|---|
| FLUX.2 Klein | **1.0000** | **0.9000** | **0.9143** | 0.8375 | 0.8833 | 1.0000 | **1.0000** |
| Qwen-Image-Edit-2511 | 0.4667 | 0.7000 | 0.7857 | **0.8750** | 0.8833 | 1.0000 | 0.9667 |

### Image Preference

| Model | ImageReward (Mean ± SD) |
|---|---:|
| FLUX.2 Klein | 0.5599 ± 0.6784 |
| Qwen-Image-Edit-2511 | 0.1411 ± 0.5317 |

### Face Similarity

One-to-one face matching by maximum total cosine similarity to the two character references.

Original means — Klein 0.4541, Qwen 0.4597. No ranking due to inconsistent rerun results.

**Selection** — FLUX.2 Klein based on prompt adherence and ImageReward.

## Evaluation Details

- Checklist review — Visual clarity, three judgments per image, and checks across seeds
- API — One image and one question per request, unclear answers scored as No, checkpoint support
- Data checks — Paths, question counts, duplicates, and missing rows. Recovery of 15 judgments for one scene image after a filename correction.
- Face matching — Visual checks of face boxes and assigned identities

## Reproduction

[Dependencies](requirements.txt) — Shared packages and script-specific installation notes. Separate environments recommended for ImageReward and garment similarity.

```bash
python -m pip install -r evaluation/requirements.txt
python evaluation/prompt_adherence_evaluation.py --help
python evaluation/checklist_generation.py --help
```

- OpenAI requests — `OPENAI_API_KEY` environment variable and possible API charges
- Original images — `Step1.zip`, `Step2.zip`, and `Step3.zip` excluded. Exact reproduction requires these files.

### Previous Runs

ImageReward (stages 1 and 3) — Matching means to four decimal places.

SegFormer garment similarity — Qwen 0.5669, FireRed 0.5301, FLUX.2 Klein 0.5227. Same ranking after the segmentation change. Higher scores alone do not indicate better generation quality.

Scene face similarity — CPU, 640 × 640 detection input

| Model | Original mean | Original code rerun (approx.) | Refactored code rerun |
|---|---:|---:|---:|
| FLUX.2 Klein | 0.4541 | 0.3531 | 0.3531 |
| Qwen-Image-Edit-2511 | 0.4597 | 0.3363 | 0.3363 |

Original code rerun estimates from per-shot means. Maximum per-shot difference between reruns — 0.0001. Cause of the discrepancy with the original experiment unknown.

## Limitations

- Sample size — Two characters, three scenes, and ten images per model per condition
- Prompt adherence — Checklist adapted from T2I-CoReBench, outside the official benchmark. Zero scores across models for the subjective `cautious gaze` item.
- Small differences in means — No claims of statistical significance
- ArcFace — Sensitivity to face size, pose, and lighting. No body shape comparison.
- Garment similarity — Dependence on segmentation quality. No direct measure of exact color or pattern matches.
- ImageReward — Predicted preference score with no fixed 0–1 range
