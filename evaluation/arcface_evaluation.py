import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import re
from tqdm import tqdm

import argparse

from insightface.app import FaceAnalysis
    


def load_face_model():
    app = FaceAnalysis(name = "buffalo_l", providers = ["CPUExecutionProvider"])
    app.prepare(ctx_id = -1, det_size = (1024,1024))
    return app


image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

def collect_images(data_dir, task, model_folders):
    """
    
    """
    rows = []
    
    if task == "outfit":
        pattern = r"(boy|girl)_seed_(\d+)"
        group = "gender"
    else:
        pattern = r"(7-\d+)_seed_(\d+)"
        group = "shot"

    for model, folder_name in model_folders.items():

        folder = data_dir / folder_name


        for path in sorted(folder.iterdir()):

            if not path.is_file():
                continue

            if path.suffix.lower() not in image_exts:
                continue

            match = re.fullmatch(pattern, path.stem)

            if match is None:
                continue

            rows.append({
                "model": model,
                group: match.group(1),
                "seed": match.group(2),
                "filename": path.name,
                "path": str(path)})

    return pd.DataFrame(rows)


def validate_dataset(images, reference_paths, task, model_folders):

    for path in reference_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    if images.empty:
        raise ValueError("No evaluation images found.")

    if task == "outfit":
        group = "gender"
    else:
        group = "shot"

    groups = images[group].unique()

    counts = images.groupby(["model", group]).size()

    expected_groups = set()

    for model in model_folders:
        for g in groups:
            expected_groups.add((model, g))

    print(counts)
    print("Total images:", len(images))

    if set(counts.index) != expected_groups or (counts != 10).any():
        raise ValueError("Unexpected number of evaluation images.")

    if images.duplicated(["model", group, "seed"]).any():
        raise ValueError("Duplicate seeds found.")



def extract_arcface_info(image_path, face_app, expected_faces=1):

    image = cv2.imread(str(image_path))


    if image is None:
        return {"embeddings": [], "face_count": 0, "status": "image_read_failed"}

    faces = face_app.get(image)

    if len(faces) == 0:
        return {"embeddings": [], "face_count": 0, "status": "face_not_detected"}

    if len(faces) != expected_faces:
        return {"embeddings": [], "face_count": len(faces), "status": "unexpected_face_count"}

    embeddings = [face.normed_embedding for face in faces]

    return {"embeddings": embeddings, "face_count": len(faces), "status": "ok"}


def arcface_cosine_similarity(emb1, emb2):
    if emb1 is None or emb2 is None:
        return np.nan

    return float(np.dot(emb1, emb2))


def match_boy_girl(embeddings, reference_embeddings):

    if len(embeddings) != 2:
        return {"boy_score": np.nan, "girl_score": np.nan, "mean_score": np.nan, "status": "unexpected_face_count"}

    boy_scores = []
    girl_scores = []

    for emb in embeddings:
        boy_scores.append(arcface_cosine_similarity(reference_embeddings["boy"], emb))
        girl_scores.append(arcface_cosine_similarity(reference_embeddings["girl"], emb))

    if boy_scores[0] + girl_scores[1] >= boy_scores[1] + girl_scores[0]:
        boy_score = boy_scores[0]
        girl_score = girl_scores[1]
    else:
        boy_score = boy_scores[1]
        girl_score = girl_scores[0]

    return {"boy_score": boy_score, "girl_score": girl_score, "mean_score": (boy_score + girl_score) / 2, "status": "both_matched"}



# singe_face=True를 expected_faces=1로 수정 
def load_reference_embeddings(reference_paths, face_app):
    embeddings = {}

    for character, path in reference_paths.items():
        info = extract_arcface_info(path, face_app, expected_faces=1)

        if len(info["embeddings"]) == 0:
            raise RuntimeError(f"Invalid reference image: {path}")

        embeddings[character] = info["embeddings"][0]

    return embeddings



def evaluate_images(images, reference_embeddings, face_app, task):
    results = []

    for row in tqdm(images.itertuples(index=False),total=len(images),desc="ArcFace Evaluation"):

        if task == "outfit":
            info = extract_arcface_info(row.path, face_app, expected_faces=1)

            if len(info["embeddings"]) == 0:
                score = np.nan
            else:
                score = arcface_cosine_similarity(reference_embeddings[row.gender],info["embeddings"][0])

            results.append({"model": row.model,
                            "gender": row.gender,
                            "seed": row.seed,
                            "filename": row.filename,
                            "arcface_similarity": score,
                            "face_count": info["face_count"],
                            "status": info["status"]})

        else:
            info = extract_arcface_info(row.path, face_app, expected_faces=2)

            matched = match_boy_girl(info["embeddings"], reference_embeddings)

            results.append({"model": row.model,
                            "shot": row.shot,
                            "seed": row.seed,
                            "filename": row.filename,
                            "boy_arcface": matched["boy_score"],
                            "girl_arcface": matched["girl_score"],
                            "mean_arcface": matched["mean_score"],
                            "face_count": info["face_count"],
                            "status": matched["status"] if info["status"] == "ok" else info["status"]})

    return pd.DataFrame(results)


def check_results(results, task):

    if task == "outfit":
        failed = results[results["status"] != "ok"]
        expected_faces = 1
    else:
        failed = results[results["status"] != "both_matched"]
        expected_faces = 2

    print("Failed images:", len(failed))

    if not failed.empty:
        print(failed)


def summarize_scores(results, task):

    if task == "outfit":
        model_stats = results.groupby("model")["arcface_similarity"].agg(["mean", "std", "min", "max", "count", "size"])

        character_stats = results.groupby(["model", "gender"])["arcface_similarity"].agg(["mean", "std", "min", "max", "count", "size"])

        for stats in [model_stats, character_stats]:
            stats.rename(columns={"count": "success_count", "size": "total_count"}, inplace=True)

            stats["failure_count"] = stats["total_count"] - stats["success_count"]
            stats["failure_rate"] = stats["failure_count"] / stats["total_count"] * 100

        final_summary = character_stats["mean"].unstack()
        final_summary["overall"] = model_stats["mean"]

        final_summary = final_summary.join(model_stats[["total_count", "success_count", "failure_count", "failure_rate"]])

        final_summary = final_summary.sort_values("overall", ascending=False)

        return model_stats, character_stats, final_summary
 

    else:
        shot_stats = results.groupby(["model", "shot"]).agg(boy_mean=("boy_arcface", "mean"),
                                                            boy_std=("boy_arcface", "std"),

                                                            girl_mean=("girl_arcface", "mean"),
                                                            girl_std=("girl_arcface", "std"),

                                                            overall_mean=("mean_arcface", "mean"),
                                                            overall_std=("mean_arcface", "std"),

                                                            success_count=("mean_arcface", "count"),
                                                            total_count=("mean_arcface", "size"))

        model_stats = results.groupby("model").agg(boy_mean=("boy_arcface", "mean"),
                                                   boy_std=("boy_arcface", "std"),
                                                   boy_min=("boy_arcface", "min"),
                                                   boy_max=("boy_arcface", "max"),
                                                   
                                                   girl_mean=("girl_arcface", "mean"),
                                                   girl_std=("girl_arcface", "std"),
                                                   girl_min=("girl_arcface", "min"),
                                                   girl_max=("girl_arcface", "max"),
                                                   
                                                   overall_mean=("mean_arcface", "mean"),
                                                   overall_std=("mean_arcface", "std"),
                                                   
                                                   success_count=("mean_arcface", "count"),
                                                   total_count=("mean_arcface", "size"))

        for stats in [model_stats, shot_stats]:
            stats["failure_count"] = stats["total_count"] - stats["success_count"]
            stats["failure_rate"] = stats["failure_count"] / stats["total_count"] * 100

        model_stats = model_stats.sort_values("overall_mean", ascending=False)

        return model_stats, shot_stats
 

# Evaluation
def main(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--task", choices=["outfit", "scene"], required=True)

    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser()
    task = args.task

    reference_paths = {"girl": data_dir / "references" / "girl.png", "boy": data_dir / "references" / "boy.png"}

    model_folders = {"Flux2_Klein": "Flux2_Klein", "Qwen_2511": "Qwen_Image_Edit"}

    if task == "outfit":
        model_folders["FireRed_1.0"] = "FireRed_Image_Edit"

    # Evaluation
    images = collect_images(data_dir, task, model_folders)
    validate_dataset(images, reference_paths, task, model_folders)

    face_app = load_face_model()
    reference_embeddings = load_reference_embeddings(reference_paths, face_app)

    results = evaluate_images(images, reference_embeddings, face_app, task)

    check_results(results, task)

    if task == "outfit":
        model_stats, character_stats, final_summary = summarize_scores(results, task)
        print(final_summary.round(4))

    else:
        model_stats, shot_stats = summarize_scores(results, task)
        print(shot_stats.round(4))
        print(model_stats.round(4))


if __name__ == "__main__":
    main()

# # Outfit Change
# python arcface_evaluation.py --data_dir "./data/Step2" --task outfit

# # Scene Generation
# python arcface_evaluation.py --data_dir "./data/Step3" --task scene