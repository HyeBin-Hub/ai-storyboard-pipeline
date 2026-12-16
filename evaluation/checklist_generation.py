"""Generate candidate atomic questions, audit them, and approve a reviewed checklist.

Generation and audits are opt-in. Candidates never enter the scoring pipeline
until a human explicitly approves the edited draft.
"""

import argparse
import copy
import json
import re
from pathlib import Path

import pandas as pd

from prompt_adherence_evaluation import (
    DEFAULT_CHECKLIST_FILE, DEFAULT_EVALUATOR, build_evaluation_text,
    collect_images, evaluate_atomic_question, image_to_data_url,
    load_api_key, load_checklists, request_openai_text,
)

# Original notebook generation instructions and targeted character audits.

BOY_GENERATION_INSTRUCTION = """
You are constructing a fine-grained evaluation checklist for a text-to-image character generation prompt.

Your goal is to decompose ONLY the explicitly stated visual requirements in the prompt
into atomic, objective, and visually verifiable yes/no questions.

Rules:

1. Each question must evaluate exactly ONE visual requirement.
2. Do not combine multiple attributes in one question.
3. Do not invent any visual requirement not explicitly stated in the prompt.
4. Exclude attributes that cannot be reliably judged from the image alone.
5. Exclude nationality or ethnicity labels if they require identity inference rather than direct visual verification.
6. Exclude exact numerical age if it cannot be objectively verified from appearance alone.
7. Avoid vague or highly subjective wording.
8. Prefer concrete visible properties such as:
   - body build
   - pose
   - barefoot / footwear
   - clothing type
   - clothing color
   - hairstyle
   - hair color
   - framing
   - background
   - lighting
9. Facial attributes may be included ONLY if they are sufficiently concrete and visually verifiable.
10. The expected correct answer for a perfect generation must always be "yes".

Use these tags:

MI:
- presence or count of the character

MA:
- visible character attributes such as body build, pose, clothing, hairstyle, hair color, facial structure

SETUP:
- framing, background, or lighting

Return ONLY valid JSON.

Format:

[
  {
    "tag": "MA",
    "question": "Is the boy barefoot?",
    "source_phrase": "stands barefoot"
  }
]
""".strip()

GIRL_GENERATION_INSTRUCTION = """
You are constructing a fine-grained evaluation checklist for a
text-to-image character generation prompt.

Decompose ONLY the explicitly stated visual requirements in the prompt
into atomic, objective, and visually verifiable yes/no questions.

Rules:

1. Each question must evaluate exactly ONE visual requirement.
2. Do not combine multiple attributes in one question.
3. Do not invent requirements not explicitly stated in the prompt.
4. Exclude nationality or ethnicity labels that require identity inference.
5. Exclude exact numerical age if it cannot be objectively verified visually.
6. Prefer concrete visible attributes.
7. Facial attributes may be included as candidates if explicitly stated.
8. Do not automatically exclude difficult facial attributes; they will be
   validated later for observability and evaluator reliability.
9. The expected correct answer for a perfect image must always be "yes".

Use one of these categories:

INSTANCE
BODY
POSE
CLOTHING
HAIR
FACE
EXPRESSION
BACKGROUND
LIGHTING
SKIN

Return ONLY valid JSON.

Format:

[
  {
    "category": "CLOTHING",
    "question": "Is the girl wearing a T-shirt?",
    "source_phrase": "white tee"
  }
]
""".strip()

SCENE_GENERATION_INSTRUCTION = """
You are constructing an atomic visual checklist for evaluating
text-to-image storyboard generation.

Given a storyboard scene prompt, decompose only its explicit,
visually verifiable requirements into atomic yes/no questions.

Rules:

1. Each question must evaluate exactly one visual condition.
2. Each question must be answerable from the generated image alone.
3. Do not evaluate character identity preservation from reference images.
4. Do not include requirements that require guessing or hidden information.
5. Avoid subjective or weakly observable motion qualifiers such as
   "steadily".
6. Split compound requirements into separate atomic questions whenever
   possible.
7. Use concise yes/no questions.
8. Use one of these categories:
   INSTANCE, ACTION, SPATIAL, FRAMING, VIEWPOINT, ENVIRONMENT, STYLE
9. Preserve the meaning of the original prompt.
10. Do not invent requirements that are not explicitly stated.

Return ONLY a valid JSON array.

Each item must have this format:

{
  "category": "...",
  "question": "...",
  "source_phrase": "..."
}
""".strip()

BOY_AUDIT_ITEMS = [{'category': 'FACE',
  'question': "Do the boy's eyes appear round?",
  'observability_question': "Is the boy's eye shape clearly visible enough to judge whether the "
                            'eyes are round?'},
 {'category': 'FACE',
  'question': "Are the boy's eyes brown?",
  'observability_question': "Is the boy's eye color clearly visible enough to judge whether the "
                            'eyes are brown?'},
 {'category': 'FACE',
  'question': "Do the boy's lips appear small?",
  'observability_question': "Are the boy's lips clearly visible enough to judge whether they are "
                            'small?'},
 {'category': 'FACE',
  'question': "Are the boy's lips peach-colored?",
  'observability_question': "Is the boy's lip color clearly visible enough to judge whether it is "
                            'peach-colored?'},
 {'category': 'FACE',
  'question': 'Does the boy have a softly squared jawline?',
  'observability_question': "Is the boy's jawline clearly visible enough to judge whether it is "
                            'softly squared?'}]

GIRL_AUDIT_ITEMS = [{'category': 'FACE',
  'question': "Are the girl's eyes brown?",
  'observability_question': "Is the girl's eye color clearly visible enough to judge whether her "
                            'eyes are brown?'},
 {'category': 'FACE',
  'question': "Do the girl's eyes appear double-lidded?",
  'observability_question': "Are the girl's eyelids clearly visible enough to judge whether her "
                            'eyes are double-lidded?'},
 {'category': 'FACE',
  'question': "Do the girl's lips appear small?",
  'observability_question': "Are the girl's lips clearly visible enough to judge whether they "
                            'appear small?'},
 {'category': 'FACE',
  'question': "Are the girl's lips peachy in color?",
  'observability_question': "Is the girl's lip color clearly visible enough to judge whether it "
                            'appears peachy?'},
 {'category': 'FACE',
  'question': 'Does the girl have a softly squared jawline?',
  'observability_question': "Is the girl's jawline clearly visible enough to judge whether it is "
                            'softly squared?'},
 {'category': 'EXPRESSION',
  'question': 'Does the girl display a cautious gaze?',
  'observability_question': "Are the girl's eyes and facial expression clearly visible enough to "
                            'judge whether she has a cautious gaze?'},
 {'category': 'SKIN',
  'question': "Does the girl's skin show natural texture?",
  'observability_question': "Is the girl's skin clearly visible enough to judge whether it shows "
                            'natural skin texture?'}]


###########################################################################################
# OpenAI API에서 반환한 평가 문항 문자열을 Python 리스트로 변환하고, 문항의 형식을 정리하는 함수야.
###########################################################################################
def parse_candidates(raw_text, task, group):
    raw_text = raw_text.strip()
    raw_text = re.sub(r"^```json\s*", "", raw_text, flags=re.IGNORECASE)
    raw_text = re.sub(r"^```\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    items = json.loads(raw_text)

    if not items:
        raise ValueError("No candidate questions generated.")

    if task == "character" and group == "boy":
        key = "tag"
    else:
        key = "category"

    candidates = []

    for item in items:
        candidates.append({
            "category": item[key],
            "question": item["question"],
            "source_phrase": item["source_phrase"]})

    return candidates


###########################################################################################
# 이미지 생성 프롬프트와 문항 생성 지시문을 OpenAI API에 전달하여 후보 평가 문항을 생성하는 함수야.
###########################################################################################
def generate_checklist(original_prompt, task, group, api_key, model, reasoning_effort="low"):
    if task == "scene":
        instruction = SCENE_GENERATION_INSTRUCTION
        heading = "Scene Prompt:"

    elif group == "boy":
        instruction = BOY_GENERATION_INSTRUCTION
        heading = "Original Prompt:"

    elif group == "girl":
        instruction = GIRL_GENERATION_INSTRUCTION
        heading = "Original Prompt:"

    else:
        raise ValueError(f"Invalid group: {group}")

    text = f"""
{instruction}

{heading}
{original_prompt}
""".strip()

    raw_text = request_openai_text(text, api_key, model, reasoning_effort)

    return parse_candidates(raw_text, task, group)

###########################################################################################
# 자동 생성한 평가 문항 또는 승인된 체크리스트를 JSON 파일로 저장하는 함수야.
###########################################################################################
def save_new_json(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "x", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

###########################################################################################
# generate_checklist()를 호출하여 지정한 그룹의 평가 문항을 생성하고, 
# 기존 체크리스트의 해당 문항을 교체한 후 JSON 파일로 저장하는 함수야.
###########################################################################################
def generate_draft(config, task, output_path, group=None, prompt_file=None, model=DEFAULT_EVALUATOR, reasoning_effort="low", max_calls=None):

    draft = copy.deepcopy(config)

    if group is None:
        groups = list(draft["prompts"][task])
    else:
        groups = [group]

    if any(g not in draft["prompts"][task] for g in groups):
        raise ValueError(f"Invalid group: {group}")

    if prompt_file is not None:
        with open(prompt_file, encoding="utf-8") as f:
            prompts = json.load(f)

        for g, prompt in prompts.items():
            if g not in groups or not prompt.strip():
                raise ValueError(f"Invalid prompt: {g}")

            draft["prompts"][task][g] = prompt

    print("Required API calls:", len(groups))

    if max_calls == 0:
        return

    if max_calls is not None and max_calls < len(groups):
        raise ValueError("Insufficient API calls.")

    if Path(output_path).exists():
        raise FileExistsError(output_path)

    api_key = load_api_key()

    for g in groups:
        draft["checklists"][task][g] = generate_checklist(
            draft["prompts"][task][g],
            task, g, api_key, model, reasoning_effort)

    draft["status"] = "draft"
    draft.pop("generation", None)
    draft.pop("review", None)

    save_new_json(draft, output_path)

    return draft
###########################################################################################
# 자동 생성한 평가 문항을 사용자가 검토한 후, 
# 실제 평가에 사용할 수 있도록 승인 상태로 변경하고 JSON 파일로 저장하는 함수야.
###########################################################################################
def approve_checklist(draft_path, output_path):
    config = load_checklists(draft_path, approved=False)

    if config["status"] != "draft":
        raise ValueError("Not a draft checklist.")

    config["status"] = "approved"

    save_new_json(config, output_path)
    print(f"Approved checklist: {output_path}")

    return config

###########################################################################################
# 평가 문항에 해당하는 시각적 특징을 이미지에서 명확하게 관찰할 수 있는지 확인하기 위한 지시문을 구성하는 함수야.
###########################################################################################
def observability_text(item):
    question = item.get("observability_question")

    if not question:
        question = f"Is the relevant visual detail clear enough to answer this question reliably: {item['question']}"

    return f"""
You are auditing whether a visual attribute can be reliably evaluated
from a text-to-image generated image.

Do NOT judge whether the requested attribute is correct.
Judge ONLY whether the relevant visual detail is sufficiently visible
and clear to make a reliable judgment.

Question:
{question}

Reply with exactly one word:

visible

or

unclear
""".strip()

###########################################################################################
# collect_images()에서 수집한 전체 이미지 중 문항 검증에 사용할 특정 그룹, Seed, 모델의 이미지를 선택하는 함수야.
###########################################################################################
def select_images(images, group, seed, model=None):
    selected = images[(images["group"] == group) & (images["seed"] == str(seed))]
    expected_models = {model} if model is not None else set(images["model"])
    selected = selected[selected["model"].isin(expected_models)]
    if set(selected["model"]) != expected_models or len(selected) != len(expected_models):
        raise ValueError(f"Expected one image per selected model for {group}, seed {seed}.")
    return selected.to_dict("records")

###########################################################################################
# 후보 평가 문항에 대한 다음 세 가지 검증을 실제로 수행하는 함수야.
# 검증 유형	         평가 방식	                   API 응답
# Observability	    시각적 특징의 관측 가능성 확인	visible / unclear
# Reliability	    동일 이미지 및 문항 반복 평가	yes / no
# Generalization	새로운 Seed 이미지 평가	        yes / no
###########################################################################################
def run_audit(items, images, task, group, prompt, audit_type, repeats,
              api_key, model, reasoning_effort, output_path):
    rows = []

    for image in images:
        data_url = image_to_data_url(image["image_path"])

        for item in items:
            for repeat in range(1, repeats + 1):

                if audit_type == "observability":
                    text = observability_text(item)

                    input_content = [{"role": "user",
                                      "content": [{"type": "input_image", "image_url": data_url},
                                                  {"type": "input_text", "text": text}]}]

                    answer = request_openai_text(input_content, api_key, model, reasoning_effort)

                    answer = answer.strip().lower().replace(".", "").strip()

                    if answer == "visible":
                        score = 1
                    elif answer == "unclear":
                        score = 0
                    else:
                        raise ValueError(f"Invalid answer: {answer}")

                else:
                    text = build_evaluation_text(task, prompt, item["question"])

                    answer, score = evaluate_atomic_question(
                        data_url, text, api_key, model, reasoning_effort
                    )

                    if score is None:
                        raise ValueError(f"Invalid answer: {answer}")

                rows.append({
                    "model": image["model"],
                    "group": group,
                    "seed": image["seed"],
                    "filename": image["filename"],
                    "question_id": item["question_id"],
                    "category": item["category"],
                    "question": item["question"],
                    "repeat": repeat,
                    "answer": answer,
                    "score": score,
                    "evaluator_model": model,
                    "reasoning_effort": reasoning_effort})

    results = pd.DataFrame(rows)
    results.to_csv(output_path, index=False)

    return results


###########################################################################################
# 후보 평가 문항에 대한 Observability, Reliability, Generalization 검증을 순서대로 실행하고, 
# 검증 결과를 문항별로 집계하는 함수야.
###########################################################################################
def audit_checklist(config, task, group, data_dir, output_dir, seed, new_seed, reliability_model, repeats,
                    max_calls, model, reasoning_effort, original_candidates=False, question_ids=None):

    if task != "character":
        raise ValueError("Checklist audit is only supported for character generation.")
    
    if seed == new_seed or repeats < 2:
        raise ValueError("Invalid seeds or repeats.")

    if original_candidates:
        if group == "boy":
            items = BOY_AUDIT_ITEMS
        elif group == "girl":
            items = GIRL_AUDIT_ITEMS
        else:
            raise ValueError(f"Invalid group: {group}")
    else:
        items = config["checklists"][task][group]

    items = [{**item, "question_id": i} for i, item in enumerate(items, start=1)]

    if question_ids is not None:
        items = [item for item in items if item["question_id"] in question_ids]

    if not items:
        raise ValueError("No questions selected.")

    prompt = config["prompts"][task][group]
    images = collect_images(Path(data_dir), task)

    initial = select_images(images, group, seed)
    repeat_images = select_images(images, group, seed, reliability_model)
    unseen = select_images(images, group, new_seed)

    total = len(items) * (len(initial) + len(repeat_images) * repeats + len(unseen))

    print("Required API calls:", total)

    if max_calls == 0:
        return

    if max_calls is None or max_calls < total:
        raise ValueError(f"At least {total} API calls are required.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "observability": output_dir / f"{group}_observability.csv",
        "reliability": output_dir / f"{group}_reliability.csv",
        "generalization": output_dir / f"{group}_generalization.csv",
        "audit_summary": output_dir / f"{group}_audit_summary.csv"
    }

    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Audit results already exist.")

    api_key = load_api_key()

    obs = run_audit(items, initial, task, group, prompt, "observability", 1,
                    api_key, model, reasoning_effort, paths["observability"])

    rel = run_audit(items, repeat_images, task, group, prompt, "reliability", repeats,
                    api_key, model, reasoning_effort, paths["reliability"])

    gen = run_audit(items, unseen, task, group, prompt, "generalization", 1,
                    api_key, model, reasoning_effort, paths["generalization"])

    keys = ["question_id", "question"]

    summary = obs.groupby(keys).agg(visible_count=("score", "sum"), observed_images=("score", "count"))

    summary["all_repeats_agree"] = rel.groupby(keys)["answer"].nunique() == 1
    summary["heldout_yes_count"] = gen.groupby(keys)["score"].sum()
    summary["heldout_images"] = gen.groupby(keys)["score"].count()

    summary = summary.reset_index()
    summary.to_csv(paths["audit_summary"], index=False)

    print(summary)

###########################################################################################
# 사용자로부터 실행 옵션을 입력받고, 다음 세 가지 기능 중 하나를 실행하는 함수야.
###########################################################################################
def main(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", choices=["character", "scene"])
    parser.add_argument("--group")
    parser.add_argument("--checklist_file", type=Path, default=DEFAULT_CHECKLIST_FILE)
    parser.add_argument("--prompt_file", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_EVALUATOR)
    parser.add_argument("--reasoning_effort", default="low")
    parser.add_argument("--max_calls", type=int)

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--approve", action="store_true")
    mode.add_argument("--audit", action="store_true")

    parser.add_argument("--draft_file", type=Path)
    parser.add_argument("--output_file", type=Path)
    parser.add_argument("--data_dir", type=Path)
    parser.add_argument("--seed")
    parser.add_argument("--new_seed")
    parser.add_argument("--reliability_model")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--original_candidates", action="store_true")
    parser.add_argument("--question_ids", nargs="+", type=int)

    args = parser.parse_args(argv)

    if args.max_calls is not None and args.max_calls < 0:
        raise ValueError("Invalid max_calls.")

    # Checklist approval
    if args.approve:
        if args.draft_file is None or args.output_file is None:
            raise ValueError("Draft and output files are required.")

        approve_checklist(
            args.draft_file.expanduser(),
            args.output_file.expanduser()
        )
        return

    if args.task is None or args.output_dir is None:
        raise ValueError("Task and output directory are required.")

    task = args.task
    output_dir = args.output_dir.expanduser()

    # Checklist audit
    if args.audit:
        required = [
            args.group, args.data_dir, args.seed,
            args.new_seed, args.reliability_model, args.max_calls
        ]

        if any(value is None for value in required):
            raise ValueError("Missing audit arguments.")

        checklist_file = args.draft_file or args.checklist_file
        config = load_checklists(checklist_file.expanduser(), approved=False)

        audit_checklist(
            config, task, args.group,
            args.data_dir.expanduser(), output_dir,
            seed=args.seed,
            new_seed=args.new_seed,
            reliability_model=args.reliability_model,
            repeats=args.repeats,
            max_calls=args.max_calls,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            original_candidates=args.original_candidates,
            question_ids=args.question_ids
        )

    # Checklist generation
    else:
        config = load_checklists(args.checklist_file.expanduser())

        generate_draft(
            config, task,
            output_dir / f"{task}_checklist_draft.json",
            group=args.group,
            prompt_file=args.prompt_file,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            max_calls=args.max_calls
        )


if __name__ == "__main__":
    main()