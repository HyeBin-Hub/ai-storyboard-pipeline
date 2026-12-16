import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.ops import nms
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    Sam2Processor,
    Sam2Model,
)


GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"
SAM2_MODEL = "facebook/sam2.1-hiera-small"
DINO_MODEL = "facebook/dinov2-base"

BOX_THRESHOLD = 0.30
TEXT_THRESHOLD = 0.25
NMS_THRESHOLD = 0.50
MAX_BOXES_PER_REGION = 4
DINO_INPUT_SIZE = 224

REGIONS = ["top", "bottom", "shoes"]
GENDERS = ["boy", "girl"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

PROMPTS = {
    "top": "shirt. t-shirt. jacket. sweater. blouse. hoodie.",
    "bottom": "pants. trousers. shorts. skirt.",
    "shoes": "shoe. sneaker. boot."
}

def load_grounded_sam2(device):
    grounding_processor = AutoProcessor.from_pretrained(GROUNDING_MODEL)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        GROUNDING_MODEL, disable_custom_kernels=True).to(device).eval()

    sam_processor = Sam2Processor.from_pretrained(SAM2_MODEL)
    sam_model = Sam2Model.from_pretrained(SAM2_MODEL).to(device).eval()

    return grounding_processor, grounding_model, sam_processor, sam_model


def load_dino_model(device):
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device)
    model.eval()

    return processor, model


def collect_images(data_dir, model_folders):
    rows = []

    pattern = r"(boy|girl)_seed_(\d+)"

    for model, folder_name in model_folders.items():
        folder = data_dir / folder_name

        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue

            if path.suffix.lower() not in IMAGE_EXTS:
                continue

            match = re.fullmatch(pattern, path.stem)

            if match is None:
                continue

            rows.append({
                "model": model,
                "gender": match.group(1),
                "seed": match.group(2),
                "filename": path.name,
                "path": str(path)
            })

    return pd.DataFrame(rows)


def collect_reference_paths(data_dir):
    reference_paths = {}

    for gender in GENDERS:
        reference_paths[gender] = {}

        for region in REGIONS:
            path = data_dir / "garment_references" / gender / f"{region}.png"
            if not path.is_file():
                raise FileNotFoundError(path)

            reference_paths[gender][region] = path

    return reference_paths


def validate_dataset(images, model_folders):
    if images.empty:
        raise ValueError("No evaluation images found.")

    counts = images.groupby(["model", "gender"]).size()

    expected_groups = set()

    for model in model_folders:
        for gender in GENDERS:
            expected_groups.add((model, gender))

    print(counts)
    print("Total images:", len(images))

    if set(counts.index) != expected_groups or (counts != 10).any():
        raise ValueError("Unexpected number of evaluation images.")

    if images.duplicated(["model", "gender", "seed"]).any():
        raise ValueError("Duplicate seeds found.")


@torch.inference_mode()
def detect_garment_boxes(image, region, grounding_processor, grounding_model, device):
    inputs = grounding_processor(images=image, text=PROMPTS[region], return_tensors="pt").to(device)
    outputs = grounding_model(**inputs)
    
    result = grounding_processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids,
        threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
        target_sizes=[(image.height, image.width)])[0]
    
    boxes = result["boxes"].detach().cpu().float()
    scores = result["scores"].detach().cpu().float()
    
    boxes[:, 0::2].clamp_(0, image.width)
    boxes[:, 1::2].clamp_(0, image.height)
    
    valid = ((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
             & torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores))
    
    boxes, scores = boxes[valid], scores[valid]
    
    if len(boxes):
        keep = nms(boxes, scores, NMS_THRESHOLD)[:MAX_BOXES_PER_REGION]
        boxes, scores = boxes[keep], scores[keep]
        
    return boxes.tolist(), scores.tolist()


@torch.inference_mode()
def run_grounded_sam2(image, regions, grounding_processor, grounding_model, sam_processor, sam_model, device):
    detections = {region: detect_garment_boxes(image, region, grounding_processor, grounding_model, device) for region in regions}
    all_boxes, owners = [], []
    masks = {r: np.zeros((image.height, image.width), dtype=bool) for r in regions}

    for r, (boxes, scores) in detections.items():
        all_boxes.extend(boxes)
        owners.extend([r] * len(boxes))

    if not all_boxes:
        return masks, detections

    inputs = sam_processor(images=image, input_boxes=[all_boxes], return_tensors="pt").to(device)
    outputs = sam_model(**inputs, multimask_output=False)
    
    predicted = sam_processor.post_process_masks(outputs.pred_masks.detach().cpu(), inputs["original_sizes"].cpu(), binarize=True)[0].numpy()

    if predicted.ndim == 4 and predicted.shape[1] == 1:
        predicted = predicted[:, 0]

    expected = (len(all_boxes), image.height, image.width)

    if predicted.shape != expected:
        raise RuntimeError(f"Unexpected SAM mask shape {predicted.shape}; expected {expected}")

    for region, mask in zip(owners, predicted):
        masks[region] = np.logical_or(masks[region], mask)

    return masks, detections


def make_masked_crop(image, mask, padding=10, background_value=255):
    if not mask.any():
        return None

    arr = np.array(image)
    ys, xs = np.where(mask)

    x1 = max(0, xs.min() - padding)
    y1 = max(0, ys.min() - padding)
    x2 = min(arr.shape[1] - 1, xs.max() + padding)
    y2 = min(arr.shape[0] - 1, ys.max() + padding)

    result = np.full_like(arr, background_value)
    result[mask] = arr[mask]

    return Image.fromarray(result[y1:y2 + 1, x1:x2 + 1])


def extract_dino_feature(image, processor, model, device):
    image = image.convert("RGB")

    image = ImageOps.pad(
        image,
        size=(DINO_INPUT_SIZE, DINO_INPUT_SIZE),
        method=Image.Resampling.BICUBIC,
        color=(255, 255, 255),
        centering=(0.5, 0.5)
    )

    inputs = processor(
        images=image,
        do_resize=False,
        do_center_crop=False,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)

    feature = outputs.last_hidden_state[:, 0, :]

    feature = F.normalize(feature, p=2, dim=-1)

    return feature.cpu()


def dino_cosine_similarity(feature_a, feature_b):
    return float(F.cosine_similarity(feature_a, feature_b, dim=-1).item())


def load_reference_features(reference_paths, grounding_processor, grounding_model, sam_processor, sam_model, dino_processor, dino_model, device):
    reference_features = {}

    for gender in GENDERS:
        reference_features[gender] = {}

        for region in REGIONS:
            path = reference_paths[gender][region]

            with Image.open(path) as source:
                image = source.convert("RGB")

            masks, _ = run_grounded_sam2(
                image, [region], grounding_processor, grounding_model,
                sam_processor, sam_model, device
            )
            crop = make_masked_crop(image, masks[region])

            if crop is None:
                raise ValueError(f"Reference garment not detected: {path}")

            feature = extract_dino_feature(crop, dino_processor, dino_model, device)
            reference_features[gender][region] = feature

    return reference_features


def evaluate_images(images, reference_features, grounding_processor, grounding_model, sam_processor, sam_model, dino_processor, dino_model, device):
    results = []

    for row in tqdm(images.itertuples(index=False), total=len(images), desc="DINOv2 Garment Evaluation"):
        record = {
            "model": row.model,
            "gender": row.gender,
            "seed": row.seed,
            "filename": row.filename,
            "top_similarity": np.nan,
            "bottom_similarity": np.nan,
            "shoes_similarity": np.nan,
            "garment_mean": np.nan,
            "status": "ok",
            "error": ""
        }

        region_scores = []
        missing_regions = []

        try:
            with Image.open(row.path) as source:
                image = source.convert("RGB")

            masks, _ = run_grounded_sam2(
                image, REGIONS, grounding_processor, grounding_model,
                sam_processor, sam_model, device
            )

            for region in REGIONS:
                crop = make_masked_crop(image, masks[region])

                if crop is None:
                    missing_regions.append(region)
                    continue

                feature = extract_dino_feature(crop, dino_processor, dino_model, device)
                score = dino_cosine_similarity(reference_features[row.gender][region], feature)

                if not np.isfinite(score):
                    raise ValueError(f"Non-finite similarity: {region}")

                record[f"{region}_similarity"] = score
                region_scores.append(score)

            if len(region_scores) == len(REGIONS):
                record["garment_mean"] = sum(region_scores) / len(region_scores)
            else:
                record["status"] = f"incomplete_{len(region_scores)}_regions"
                record["error"] = "Missing regions: " + ", ".join(missing_regions)

        except Exception as e:
            record["status"] = "failed"
            record["error"] = str(e)

        results.append(record)

    return pd.DataFrame(results)



def check_results(results):
    failed = results[results["status"] != "ok"]

    print("Failed images:", len(failed))

    if not failed.empty:
        print(failed)


def summarize_scores(results):
    aggregations = {
        "top_mean": ("top_similarity", "mean"),
        "top_std": ("top_similarity", "std"),

        "bottom_mean": ("bottom_similarity", "mean"),
        "bottom_std": ("bottom_similarity", "std"),

        "shoes_mean": ("shoes_similarity", "mean"),
        "shoes_std": ("shoes_similarity", "std"),

        "garment_mean": ("garment_mean", "mean"),
        "garment_std": ("garment_mean", "std"),

        "top_count": ("top_similarity", "count"),
        "bottom_count": ("bottom_similarity", "count"),
        "shoes_count": ("shoes_similarity", "count"),

        "success_count": ("garment_mean", "count"),
        "total_count": ("garment_mean", "size")
    }

    model_stats = results.groupby("model").agg(**aggregations)

    character_stats = results.groupby(["model", "gender"]).agg(**aggregations)

    for stats in [model_stats, character_stats]:
        stats["failure_count"] = stats["total_count"] - stats["success_count"]
        stats["failure_rate"] = stats["failure_count"] / stats["total_count"] * 100

    model_stats = model_stats.sort_values("garment_mean", ascending=False)

    final_summary = character_stats["garment_mean"].unstack()
    final_summary["overall"] = model_stats["garment_mean"]

    final_summary = final_summary.join(model_stats[["total_count", "success_count", "failure_count", "failure_rate"]])

    final_summary = final_summary.sort_values("overall", ascending=False)

    return model_stats, character_stats, final_summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=None)
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model_folders = {
        "Flux2_Klein": "Flux2_Klein",
        "Qwen_2511": "Qwen_Image_Edit",
        "FireRed_1.0": "FireRed_Image_Edit"
    }

    images = collect_images(data_dir, model_folders)
    validate_dataset(images, model_folders)
    reference_paths = collect_reference_paths(data_dir)

    grounding_processor, grounding_model, sam_processor, sam_model = load_grounded_sam2(device)
    dino_processor, dino_model = load_dino_model(device)

    reference_features = load_reference_features(
        reference_paths, grounding_processor, grounding_model,
        sam_processor, sam_model, dino_processor, dino_model, device
    )

    results = evaluate_images(
        images, reference_features, grounding_processor, grounding_model,
        sam_processor, sam_model, dino_processor, dino_model, device
    )

    check_results(results)
    model_stats, character_stats, final_summary = summarize_scores(results)

    print(character_stats.round(4).to_string())
    print(model_stats.round(4).to_string())
    print(final_summary.round(4).to_string())

    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_dir / "garment_scores.csv", index=False)
        character_stats.to_csv(output_dir / "character_stats.csv")
        model_stats.to_csv(output_dir / "model_stats.csv")
        final_summary.to_csv(output_dir / "final_summary.csv")
        print("Saved:", output_dir)


if __name__ == "__main__":
    main()