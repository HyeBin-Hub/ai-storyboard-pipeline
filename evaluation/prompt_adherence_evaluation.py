"""Atomic yes/no prompt adherence for character and storyboard scene generation.

The final evaluation protocol is retained from the original CoReBench-style
notebooks. Live evaluation uses the OpenAI Responses API; offline aggregation
requires only the saved per-question results.
"""

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

OPENAI_URL = "https://api.openai.com/v1/responses"
DEFAULT_EVALUATOR = "o3-2025-04-16"
IMAGES_PER_GROUP = 10

COREBENCH_EVAL_INSTRUCTION = """
You are an AI quality auditor for text-to-image generation.

Your task is to analyze the given image and answer a yes/no question
based solely on its visible content.

The original prompt is provided only as context.
Never use the prompt to assume that a visual detail exists.

Answer "yes" only if the requested visual element or property is
clearly and unambiguously visible in the image.

Answer "no" if the relevant detail is missing, unclear, ambiguous,
partially visible, obscured, too small to verify, or requires guessing.

Ambiguity equals no.

Return exactly one word:
yes
or
no
""".strip()

SCENE_EVAL_INSTRUCTION = """
You are an AI quality auditor for storyboard scene generation.

Your task is to inspect the generated image and answer one atomic
yes/no question based solely on what is visibly present in the image.

The original scene prompt is provided only as context.

Important rules:

1. Answer "yes" only if the requested visual condition is clearly
   and unambiguously satisfied in the generated image.

2. Answer "no" if the condition is missing, incorrect, ambiguous,
   obscured, too small to verify, or requires guessing.

3. Do not assume that something exists merely because it is
   mentioned in the original prompt.

4. Evaluate only the single question being asked.

5. Do not evaluate whether the characters preserve the identities
   of reference image 1 or image 2 unless the question explicitly
   asks about identity consistency.

6. Ambiguity equals no.

Return exactly one word:

yes

or

no
""".strip()

DEFAULT_CHECKLIST_FILE = Path(__file__).parent / "checklists.json"

##########################################################################################
#         checklists.json 파일에서 이미지 생성 프롬프트와 평가 문항을 불러오는 함수
##########################################################################################
def load_checklists(path, approved=True):
    with open(path, encoding="utf-8") as f:
        config = json.load(f)

    if config["status"] not in ("draft", "approved"):
        raise ValueError("Invalid checklist status.")

    if approved and config["status"] != "approved":
        raise ValueError("Checklist is not approved.")

    groups = {"character": ["boy", "girl"],
              "scene": ["Scene1", "Scene2", "Scene3"]}

    for task, names in groups.items():
        for group in names:
            prompt = config["prompts"][task][group]
            items = config["checklists"][task][group]

            if not prompt.strip() or not items:
                raise ValueError(f"Empty prompt or checklist: {group}")

            questions = []

            for item in items:
                question = " ".join(item["question"].split()).lower()

                if not item["category"].strip() or not question:
                    raise ValueError(f"Invalid question: {item}")

                questions.append(question)

            if len(questions) != len(set(questions)):
                raise ValueError(f"Duplicate questions: {group}")

    return config



MODEL_FOLDERS = {"character": {"FLUX.1_Krea": ("FLUX.1_Krea",),
                               "FLUX.2_Klein": ("FLUX.2_Klein",),
                               "Qwen-Image-2512": ("Qwen-Image-2512",)},
                "scene": {"FLUX.2_Klein": ("FLUX.2_Klein", "Flux2_Klein"),
                          "Qwen-Image-Edit-2511": ("Qwen-Image-Edit-2511", "Qwen_Image_Edit")}}

IMAGE_PATTERNS = {"character": {"boy": "boy_seed_*.png", 
                                "girl": "girl_seed_*.png"},
                  "scene": {"Scene1": "7-1_*.png", 
                            "Scene2": "7-2_*.png",
                            "Scene3": "7-3_*.png"}}

IMAGE_KEYS = ["model", "group", "filename"]
JOB_KEYS = IMAGE_KEYS + ["question_id"]
JOB_COLUMNS = JOB_KEYS + ["seed", "category", "question"]
RESULT_COLUMNS = JOB_COLUMNS + ["answer","score","evaluator_model","reasoning_effort"]

##########################################################################################
# 함수의 역할
# 수집된 평가 이미지가 실험 조건에 맞게 구성되어 있는지 확인하는 함수야. 
# 잘못된 데이터셋으로 API 평가를 수행하는 것을 방지해.
##########################################################################################
def validate_dataset(images, task):
    if images.empty:
        raise ValueError("No evaluation images found.")

    counts = images.groupby(["model", "group"]).size()

    expected_groups = {(model, group)
                       for model in MODEL_FOLDERS[task]
                       for group in IMAGE_PATTERNS[task]}

    print(counts)
    print("Total images:", len(images))

    if set(counts.index) != expected_groups or (counts != IMAGES_PER_GROUP).any():
        raise ValueError("Unexpected number of evaluation images.")

    if images.duplicated(["model", "group", "seed"]).any():
        raise ValueError("Duplicate seeds found.")

    for row in images.itertuples(index=False):
        prefix = row.group if task == "character" else f"7-{row.group[-1]}"
        match = re.fullmatch(rf"{prefix}_seed_(\d+)\.png", row.filename)

        if match is None or match.group(1) != row.seed:
            raise ValueError(f"Invalid filename or seed: {row.filename}")
        
##########################################################################################
# 함수의 역할
# 데이터셋 경로에서 모델별 평가 이미지를 수집하고, 파일명에서 Seed를 추출하여 DataFrame으로 반환하는 함수야.
##########################################################################################
def collect_images(data_dir, task):
    rows = []

    if task == "character":
        pattern = r"(boy|girl)_seed_(\d+)"
    else:
        pattern = r"(7-\d+)_seed_(\d+)"

    for model, folders in MODEL_FOLDERS[task].items():
        matches = [data_dir / name for name in folders
                   if (data_dir / name).is_dir()]

        if len(matches) != 1:
            raise ValueError(f"Invalid model folder: {model}")

        folder = matches[0]

        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix != ".png":
                continue

            match = re.fullmatch(pattern, path.stem)

            if match is None:
                continue

            group = match.group(1)

            if task == "scene":
                group = f"Scene{group[-1]}"

            rows.append({
                "model": model,
                "group": group,
                "seed": match.group(2),
                "filename": path.name,
                "image_path": str(path)})

    images = pd.DataFrame(rows)
    validate_dataset(images, task)

    return images

##########################################################################################
# 함수의 역할
# 수집한 이미지와 평가 문항을 연결하여 개별 API 평가 작업을 생성하는 함수야.

# ArcFace와 DINOv2는 이미지 단위로 평가하지만, 
# Prompt Adherence는 이미지마다 여러 문항을 개별적으로 평가하므로 추가로 필요한 함수야.
##########################################################################################
def build_evaluation_jobs(images, task, config):
    rows = []
    checklists = config["checklists"][task]

    for image in images.to_dict("records"):
        for qid, item in enumerate(checklists[image["group"]], start=1):
            rows.append({
                **image,
                "question_id": qid,
                "category": item["category"],
                "question": item["question"]
            })

    return pd.DataFrame(rows)

##########################################################################################
# 함수의 역할
# 이미지 평가 시 OpenAI API에 전달할 텍스트를 구성하는 함수야.
##########################################################################################
def build_evaluation_text(task, original_prompt, question):
    if task == "character":
        return f"""
{COREBENCH_EVAL_INSTRUCTION}

Original Prompt:
{original_prompt}

Question:
{question}
""".strip()

    return f"""
{SCENE_EVAL_INSTRUCTION}

Original Scene Prompt:
{original_prompt}

Atomic Question:
{question}
""".strip()

##########################################################################################
# 함수의 역할
# 환경 변수에 저장된 OpenAI API Key를 불러오는 함수야.
##########################################################################################
def load_api_key():
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set.")

    return api_key

##########################################################################################
# 함수의 역할
# 이미지 파일을 OpenAI API에 전달할 수 있도록 Base64 형식으로 인코딩하는 함수야.
##########################################################################################
def image_to_data_url(image_path):
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    return f"data:image/png;base64,{image_b64}"

##########################################################################################
# 함수의 역할
# OpenAI API가 반환한 JSON 응답에서 실제 모델의 답변 텍스트만 추출하는 함수야.
##########################################################################################
def extract_openai_text(response_json):
    texts = []

    for item in response_json.get("output", []):
        if item.get("type") != "message":
            continue

        for content in item.get("content", []):
            if content.get("type") == "output_text":
                text = content.get("text", "").strip()
                if text:
                    texts.append(text)

    return "\n".join(texts).strip()

##########################################################################################
# 역할: OpenAI API에 요청을 보내고 응답 텍스트를 반환하는 함수
##########################################################################################
def request_openai_text(input_content, api_key, model, reasoning_effort):
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}

    payload = {"model": model,
               "reasoning": {"effort": reasoning_effort},
               "input": input_content}

    response = requests.post(OPENAI_URL,
                             headers=headers,
                             json=payload,
                             timeout=180)

    response.raise_for_status()

    return extract_openai_text(response.json())

##########################################################################################
# 역할: 이미지와 개별 평가 문항을 API에 전달하고 Yes/No 답변을 1/0 점수로 변환하는 함수.
##########################################################################################
def evaluate_atomic_question(image_data_url, eval_text, api_key,evaluator_model, reasoning_effort):
    input_content = [{"role": "user",
                      "content": [{"type": "input_image","image_url": image_data_url},
                                   {"type": "input_text","text": eval_text}]}]

    answer = request_openai_text(input_content, api_key, evaluator_model, reasoning_effort)

    answer = answer.strip().lower().replace(".", "").strip()

    if answer == "yes":
        score = 1
    elif answer == "no":
        score = 0
    else:
        score = None

    return answer, score

##########################################################################################
# API 요청이 실패하거나 Yes/No 이외의 답변이 반환되면 일정 시간 후 다시 평가하는 함수야.
##########################################################################################
def evaluate_with_retry(job, task, api_key, evaluator_model, reasoning_effort, remaining_calls, config):

    if task == "scene":
        max_attempts = 3
    elif job["group"] == "girl":
        max_attempts = 6
    else:
        max_attempts = 5

    if remaining_calls is not None:
        max_attempts = min(max_attempts, remaining_calls)

    data_url = image_to_data_url(job["image_path"])
    prompt = config["prompts"][task][job["group"]]
    eval_text = build_evaluation_text(task, prompt, job["question"])

    for attempt in range(max_attempts):
        try:
            answer, score = evaluate_atomic_question(
                data_url, eval_text, api_key,
                evaluator_model, reasoning_effort)

            if score in (0, 1):
                return answer, score, attempt + 1

        except requests.HTTPError as e:
            if e.response.status_code not in (408, 500, 502, 503, 504, 507):
                raise
            print("Error:", e)

        except (requests.RequestException, ValueError) as e:
            print("Error:", e)

        if attempt < max_attempts - 1:
            if job["group"] == "girl":
                wait_time = 5 * (2 ** attempt)
            else:
                wait_time = 5 * (attempt + 1)

            time.sleep(wait_time)

    return None, None, max_attempts

##########################################################################################
# 평가가 완료된 후 누락된 문항, 중복된 평가 결과, 잘못된 점수가 있는지 확인하는 함수야.
##########################################################################################
def validate_results(results, jobs, complete=True):
    if results.duplicated(JOB_KEYS).any():
        raise ValueError("Duplicate evaluations found.")

    if not results["score"].isin([0, 1]).all():
        raise ValueError("Invalid scores.")

    if not results["answer"].isin(["yes", "no"]).all():
        raise ValueError("Invalid answers.")

    expected_scores = results["answer"].map({"yes": 1, "no": 0})

    if not results["score"].eq(expected_scores).all():
        raise ValueError("Answer-score mismatch.")

    expected = set(jobs[JOB_COLUMNS].itertuples(index=False, name=None))
    actual = set(results[JOB_COLUMNS].itertuples(index=False, name=None))

    if not actual.issubset(expected):
        raise ValueError("Unexpected evaluation results.")

    if complete and len(results) != len(jobs):
        raise ValueError("Incomplete evaluation results.")

    print("Total evaluations:", len(results))

##########################################################################################
# 전체 이미지에 대해 개별 평가 문항을 순차적으로 평가하고, 결과를 CSV에 저장하는 핵심 함수야.
##########################################################################################
def evaluate_dataset(jobs, task, checkpoint, evaluator_model, reasoning_effort, config, max_calls=None):

    if checkpoint.exists():
        results = pd.read_csv(checkpoint, dtype={"seed": str})
    else:
        results = pd.DataFrame(columns=RESULT_COLUMNS)

    validate_results(results, jobs, complete=False)

    done = set(results[JOB_KEYS].itertuples(index=False, name=None))

    print(f"Completed: {len(results)}/{len(jobs)}")

    if len(done) == len(jobs) or max_calls == 0:
        return results

    api_key = load_api_key()
    used = 0

    for job in jobs.to_dict("records"):
        key = tuple(job[col] for col in JOB_KEYS)

        if key in done:
            continue

        if max_calls is not None and used >= max_calls:
            break

        remaining_calls = None if max_calls is None else max_calls - used

        answer, score, calls = evaluate_with_retry(
            job, task, api_key, evaluator_model,
            reasoning_effort, remaining_calls, config)

        used += calls

        if score is None:
            print("Evaluation stopped.")
            break

        row = {col: job[col] for col in JOB_COLUMNS}
        row.update({
            "answer": answer,
            "score": score,
            "evaluator_model": evaluator_model,
            "reasoning_effort": reasoning_effort
        })

        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        results.to_csv(checkpoint, index=False)
        done.add(key)

        print(f"[{len(results)}/{len(jobs)}] "f"{job['filename']} Q{job['question_id']}: {answer}")

        if task == "scene":
            time.sleep(0.5)

    return results

##########################################################################################
# 문항별 평가 결과를 이미지 단위로 집계하여 Prompt Adherence 점수와 Category별 점수를 계산하는 함수야.
##########################################################################################
def summarize_images(results):
    keys = ["model", "group", "filename", "seed"]

    overall = results.groupby(keys, as_index=False).agg(yes_count=("score", "sum"),
                                                        question_count=("score", "count"),
                                                        prompt_adherence=("score", "mean"))

    categories = (results.groupby(keys + ["category"])["score"].mean().unstack("category").reset_index())

    return overall.merge(categories, on=keys)

##########################################################################################
# 이미지별 Prompt Adherence 점수를 모델별, 그룹별로 집계하여 평균, 표준편차, 최솟값, 최댓값을 계산하는 함수야.
##########################################################################################
def summarize_groups(images):
    group_stats = images.groupby(["model", "group"])["prompt_adherence"].agg(["mean", "std", "min", "max", "count"])

    return group_stats.reset_index()

##########################################################################################
# 모델별 최종 Prompt Adherence 점수와 전체 이미지에 대한 평균, 표준편차, 이미지 수를 계산하는 함수야.
##########################################################################################
def summarize_models(images, groups):
    model_summary = groups.groupby("model", as_index=False).agg(prompt_adherence=("mean", "mean"))

    image_stats = images.groupby("model", as_index=False).agg(
        image_mean=("prompt_adherence", "mean"),
        image_std=("prompt_adherence", "std"),
        count=("prompt_adherence", "count"))

    model_summary = model_summary.merge(image_stats, on="model")
    model_summary = model_summary.sort_values("prompt_adherence", ascending=False)

    return model_summary.reset_index(drop=True)

##########################################################################################
# 평가 문항을 Category별로 분류하여 평균 점수, Yes 판정 수, 전체 문항 수를 계산하는 함수야.
##########################################################################################
def summarize_categories(results, by_group=True):
    if by_group:
        keys = ["model", "group", "category"]
    else:
        keys = ["model", "category"]

    return results.groupby(keys, as_index=False).agg(
        mean=("score", "mean"),
        yes_count=("score", "sum"),
        count=("score", "count"))

##########################################################################################
# 앞서 정의한 집계 함수들을 실행하고, 계산된 평가 결과를 CSV 파일로 저장하는 함수야.
##########################################################################################
def save_summaries(results, output_dir):
    images = summarize_images(results)
    groups = summarize_groups(images)
    models = summarize_models(images, groups)

    category_by_group = summarize_categories(results)
    category_overall = summarize_categories(results, by_group=False)

    categories = sorted(results["category"].unique())
    image_category_stats = images.groupby(["model", "group"])[categories].agg(["mean", "std"])

    image_category_stats.columns = [f"{category}_{stat}" for category, stat in image_category_stats.columns]

    images.to_csv(output_dir / "image_scores.csv", index=False)
    groups.to_csv(output_dir / "group_summary.csv", index=False)
    models.to_csv(output_dir / "model_summary.csv", index=False)
    category_by_group.to_csv(output_dir / "category_by_group.csv", index=False)
    category_overall.to_csv(output_dir / "category_overall.csv", index=False)
    image_category_stats.reset_index().to_csv(output_dir / "image_category_stats.csv", index=False)

    print(groups.round(4))
    print(models.round(4))

##########################################################################################
# 사용자로부터 실행에 필요한 매개변수를 입력받고, 앞서 정의한 함수들을 순서대로 실행하는 함수야.
##########################################################################################
def main(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", choices=["character", "scene"], required=True)

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data_dir", type=Path)
    mode.add_argument("--results_csv", type=Path)
    mode.add_argument("--generate_checklist", action="store_true")

    parser.add_argument("--checklist_file", type=Path, default=DEFAULT_CHECKLIST_FILE)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--evaluator_model", default=DEFAULT_EVALUATOR)
    parser.add_argument("--reasoning_effort", default="low")
    parser.add_argument("--max_calls", type=int)

    parser.add_argument("--group")
    parser.add_argument("--prompt_file", type=Path)
    parser.add_argument("--generator_model")

    args = parser.parse_args(argv)

    if args.max_calls is not None and args.max_calls < 0:
        raise ValueError("Invalid max_calls.")

    task = args.task
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_checklists(args.checklist_file)

    # Checklist generation
    if args.generate_checklist:
        from checklist_generation import generate_draft

        generate_draft(
            config, task,
            output_dir / f"{task}_checklist_draft.json",
            group=args.group,
            prompt_file=args.prompt_file,
            model=args.generator_model or args.evaluator_model,
            reasoning_effort=args.reasoning_effort,
            max_calls=args.max_calls)
        return

    # Evaluation
    if args.results_csv is not None:
        results = pd.read_csv(args.results_csv, dtype={"seed": str})

        images = results[IMAGE_KEYS + ["seed"]].drop_duplicates()
        validate_dataset(images, task)
        jobs = build_evaluation_jobs(images, task, config)

    else:
        data_dir = args.data_dir.expanduser()

        images = collect_images(data_dir, task)
        jobs = build_evaluation_jobs(images, task, config)

        results = evaluate_dataset(
            jobs, task,
            output_dir / f"{task}_detailed_results.csv",
            args.evaluator_model,
            args.reasoning_effort,
            config,
            max_calls=args.max_calls
        )

        if len(results) != len(jobs):
            print("Incomplete evaluation.")
            return

    validate_results(results, jobs)
    save_summaries(results, output_dir)


if __name__ == "__main__":
    main()
