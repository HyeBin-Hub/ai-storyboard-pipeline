import argparse
import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm
import ImageReward as RM


BOY_PROMPT = 'A nine-year-old South Korean boy, slim build, stands barefoot in a full-body shot against a plain gray backdrop; he wears a simple white tee and black shorts, his buzz-cut black hair framing round brown eyes, peachy small lips, and a softly squared jawline — cautiously poised under even light.'

GIRL_PROMPT = 'A nine-year-old South Korean girl, barefoot and wearing a white tee with black shorts, stands against a gray backdrop—slim frame, braided pigtails, brown double-lidded eyes, peachy small lips, cautious gaze, softly squared jawline, natural skin texture under even light.'

SCENE1_PROMPT = 'In a vast Red Sorghum Field under cloudy, windy skies, the boy from image 1 walks on the left while the girl from image 2 walks beside him on the right, both moving steadily toward the right edge of the frame; captured in a long shot, full-body framing, eye level, side camera angle positioned to the right, evoking a vintage cinematic tone.'

SCENE2_PROMPT = 'Standing shoulder-to-shoulder against the backdrop of the Red Sorghum Field under cloudy winds, the boy from image 1 faces forward on the left, while the girl from image 2 stands slightly ahead on the right, extending her right hand to point directly toward the center of the screen; filmed as a medium shot focusing on upper bodies, centered composition, frontal perspective at eye level, maintaining vintage cinematic aesthetics.'

SCENE3_PROMPT = 'Within the expansive blend of Red Sorghum, melon, and radish fields beneath a gusty, overcast sky, the boy from image 1 pulls a radish firmly in his hands, occupying the right foreground, while the girl from image 2 remains further back on the left background gazing intently at him; rendered in a wide shot capturing the boy in a knee-shot framing and the girl fully extended behind him, viewed from a side-angle at eye level, preserving the cinematic, vintage ambiance.'


def load_reward_model():
    return RM.load("ImageReward-v1.0")


def collect_images(data_dir, task, model_folders):
    rows = []

    if task == "character":
        pattern = r"(boy|girl)_seed_(\d+)"
        group = "gender"
    else:
        pattern = r"(7-\d+)_seed_(\d+)"
        group = "shot"

    for model, folder_name in model_folders.items():
        folder = data_dir / folder_name

        for path in sorted(folder.glob("*.png")):
            if not path.is_file():
                continue

            match = re.fullmatch(pattern, path.stem)

            if match is None:
                continue

            rows.append({"model": model,
                         group: match.group(1),
                         "seed": match.group(2),
                         "filename": path.name,
                         "path": str(path)})

    return pd.DataFrame(rows)


def validate_dataset(images, task, model_folders):
    if images.empty:
        raise ValueError("No evaluation images found.")

    if task == "character":
        group = "gender"
        groups = ["boy", "girl"]
    else:
        group = "shot"
        groups = ["7-1", "7-2", "7-3"]

    counts = images.groupby(["model", group]).size()
    expected_groups = {(model, g) for model in model_folders for g in groups}

    print(counts)
    print("Total images:", len(images))

    if set(counts.index) != expected_groups or (counts != 10).any():
        raise ValueError("Unexpected number of evaluation images.")


def evaluate_images(images, reward_model, prompts, task):
    results = []

    group = "gender" if task == "character" else "shot"

    for row in tqdm(images.itertuples(index=False),total=len(images), desc="ImageReward Evaluation"):

        group_value = getattr(row, group)
        score = reward_model.score(prompts[group_value], row.path)

        results.append({"model": row.model,
                        group: group_value,
                        "seed": row.seed,
                        "filename": row.filename,
                        "image_reward": float(score)})

    return pd.DataFrame(results)


def summarize_scores(results, task):
    group = "gender" if task == "character" else "shot"

    model_stats = results.groupby("model")["image_reward"].agg(["mean", "std", "min", "max", "count"]).sort_values("mean", ascending=False)

    group_stats = results.groupby(["model", group])["image_reward"].agg(["mean", "std", "min", "max", "count"])

    return model_stats, group_stats


def main(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--task", choices=["character", "scene"], required=True)

    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser()
    task = args.task

    if task == "character":
        model_folders = {"Flux1_Krea": "FLUX.1_Krea",
                         "Flux2_Klein": "FLUX.2_Klein",
                         "Qwen_2512": "Qwen-Image-2512"}

        prompts = {"boy": BOY_PROMPT,
                   "girl": GIRL_PROMPT}

    else:
        model_folders = {"Flux2_Klein": "Flux2_Klein",
                         "Qwen_2511": "Qwen_Image_Edit"}

        prompts = {"7-1": SCENE1_PROMPT,
                   "7-2": SCENE2_PROMPT,
                   "7-3": SCENE3_PROMPT}

    images = collect_images(data_dir, task, model_folders)
    validate_dataset(images, task, model_folders)

    reward_model = load_reward_model()
    results = evaluate_images(images, reward_model, prompts, task)

    model_stats, group_stats = summarize_scores(results, task)

    print(group_stats.round(4))
    print(model_stats.round(4))


if __name__ == "__main__":
    main()

# Character Appearance
# python imagereward_evaluation.py --data_dir "./data/Step1" --task character

# Scene Generation
# python imagereward_evaluation.py --data_dir "./data/Step3" --task scene
