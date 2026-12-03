import os
import csv
import re
import json
import hashlib
import io

import folder_paths


# -------------------------------------------------------------------------
# File / option helpers
# -------------------------------------------------------------------------

def normalize_key(key):
    if key is None:
        return ""

    new_key = str(key).strip().lower()
    new_key = new_key.replace(" ", "_")
    new_key = new_key.replace("-", "_")
    new_key = new_key.replace("/", "_")
    new_key = new_key.replace(".", "")
    new_key = new_key.replace(":", "")
    return new_key


def clean_value(value):
    if value is None:
        return ""

    value = str(value)
    value = value.replace("\r", "\n")
    value = value.strip()

    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{2,}", "\n", value)
    value = value.replace("\n", " ")

    value = re.sub(r"\s+", " ", value)
    value = value.strip(" ,")
    return value


def list_csv_files():
    """
    Search CSV files inside ComfyUI/input.
    Supports subfolders.
    Returns relative paths for dropdown selection.
    """
    input_dir = folder_paths.get_input_directory()
    csv_files = []

    if not os.path.exists(input_dir):
        return ["No CSV files found"]

    for root, _, files in os.walk(input_dir):
        for file_name in files:
            if file_name.lower().endswith(".csv"):
                full_path = os.path.join(root, file_name)
                rel_path = os.path.relpath(full_path, input_dir)
                rel_path = rel_path.replace("\\", "/")
                csv_files.append(rel_path)

    csv_files = sorted(csv_files)

    if not csv_files:
        return ["No CSV files found"]

    return csv_files


def read_csv_rows(csv_path):
    """
    Read CSV with multiple encodings.
    utf-8-sig: Excel UTF-8 CSV
    cp949/euc-kr: Korean Excel CSV
    """
    encodings = ["utf-8-sig", "utf-8", "cp949", "euc-kr"]
    last_error = None

    for encoding in encodings:
        try:
            with open(csv_path, "r", encoding=encoding, newline="") as f:
                reader = csv.DictReader(f)
                return [row for row in reader]
        except Exception as e:
            last_error = e

    raise RuntimeError(f"Failed to read CSV. Last error: {repr(last_error)}")


def read_csv_rows_from_text(csv_text):
    """
    Read CSV content from raw text.
    Used for Streamlit / RunComfy Serverless overrides.

    Expected input:
    shot_id,Text,Description,...
    7-1,...
    """
    if csv_text is None:
        csv_text = ""

    normalized_text = str(csv_text)
    normalized_text = normalized_text.replace("\r\n", "\n").replace("\r", "\n")
    normalized_text = normalized_text.strip()

    if not normalized_text:
        return []

    f = io.StringIO(normalized_text)
    reader = csv.DictReader(f)
    return [row for row in reader]


def get_static_value(row, keys, default=""):
    if isinstance(keys, str):
        keys = [keys]

    normalized_row = {
        normalize_key(key): value
        for key, value in row.items()
        if key is not None
    }

    for key in keys:
        normalized_key = normalize_key(key)

        if normalized_key in normalized_row:
            value = clean_value(normalized_row.get(normalized_key, ""))
            if value:
                return value

    return default


def natural_sort_key(value):
    """
    Sort values like:
    7-1, 7-2, 7-10
    in natural order.
    """
    value = str(value)
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", value)
    ]


def list_shot_filter_options():
    """
    Build shot_filter dropdown options.

    Important:
    - ComfyUI builds dropdown options before a specific csv_file is selected.
    - Therefore, this scans all CSV files in ComfyUI/input and collects shot_id values.
    - In text mode, uploaded CSV text is unknown at UI build time.
    """
    input_dir = folder_paths.get_input_directory()
    shot_ids = set()

    if not os.path.exists(input_dir):
        return ["ALL", "CUSTOM"]

    csv_paths = []

    for root, _, files in os.walk(input_dir):
        for file_name in files:
            if file_name.lower().endswith(".csv"):
                csv_paths.append(os.path.join(root, file_name))

    for csv_path in csv_paths:
        try:
            rows = read_csv_rows(csv_path)

            for row_index, row in enumerate(rows):
                shot_id = get_static_value(
                    row,
                    ["shot_id", "shot", "cut_id", "cut", "no"],
                    default=f"7-{row_index + 1}"
                )

                if shot_id:
                    shot_ids.add(str(shot_id))

        except Exception:
            pass

    return ["ALL", "CUSTOM"] + sorted(shot_ids, key=natural_sort_key)


# -------------------------------------------------------------------------
# ComfyUI Node
# -------------------------------------------------------------------------

class CSVStoryboardParser:
    """
    CSVStoryboardParser

    Expected CSV columns:
    - shot_id
    - Text
    - Description
    - Character1 / Character 1 / Character_1
    - Character2 / Character 2 / Character_2
    - Location
    - Mood
    - Detail
    - Camera

    Input modes:
    - file: read CSV from ComfyUI/input using csv_file
    - text: read CSV from raw csv_text, useful for Streamlit / RunComfy Serverless

    Output:
    - storyboard_json

    Notes:
    - character_blocks_json output was removed.
    - shot_count output was removed.
    - shot_count is still included inside storyboard_json.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_mode": (["file", "text"],),
                "csv_file": (list_csv_files(),),
                "csv_text": ("STRING", {
                    "default": "",
                    "multiline": True
                }),
                "shot_filter": (list_shot_filter_options(),),
                "custom_shot_ids": ("STRING", {
                    "default": "",
                    "multiline": False
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("storyboard_json",)
    FUNCTION = "parse_csv"
    CATEGORY = "Storyboard/Parser"

    @classmethod
    def IS_CHANGED(cls, input_mode, csv_file, csv_text, shot_filter, custom_shot_ids):
        """
        Re-run node when selected CSV, CSV text, or filter changes.
        """
        if input_mode == "text":
            try:
                text_hash = hashlib.sha256(
                    str(csv_text).encode("utf-8")
                ).hexdigest()

                return f"text_{text_hash}_{shot_filter}_{custom_shot_ids}"

            except Exception:
                return float("nan")

        input_dir = folder_paths.get_input_directory()
        csv_path = os.path.join(input_dir, csv_file)

        if not os.path.exists(csv_path):
            return float("nan")

        try:
            with open(csv_path, "rb") as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()

            return f"file_{file_hash}_{shot_filter}_{custom_shot_ids}"

        except Exception:
            return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, input_mode, csv_file, csv_text, shot_filter, custom_shot_ids):
        if input_mode == "text":
            if not str(csv_text).strip():
                return "csv_text is empty."
            return True

        if csv_file == "No CSV files found":
            return "No CSV files found in ComfyUI/input."

        input_dir = folder_paths.get_input_directory()
        csv_path = os.path.join(input_dir, csv_file)

        if not os.path.exists(csv_path):
            return f"CSV file does not exist: {csv_file}"

        return True

    def parse_csv(self, input_mode, csv_file, csv_text, shot_filter, custom_shot_ids):
        try:
            if input_mode == "text":
                if not str(csv_text).strip():
                    return (self._empty_result("No CSV text provided."),)

                rows = read_csv_rows_from_text(csv_text)
                source_csv = "uploaded_csv_text"

            else:
                if not csv_file or csv_file == "No CSV files found":
                    return (self._empty_result("No CSV file selected."),)

                input_dir = folder_paths.get_input_directory()
                csv_path = os.path.join(input_dir, csv_file)

                if not os.path.exists(csv_path):
                    return (self._empty_result(f"CSV file not found: {csv_path}"),)

                rows = read_csv_rows(csv_path)
                source_csv = csv_file

            all_shots = self._parse_rows(rows)

            selected_shots = self._filter_shots(
                shots=all_shots,
                shot_filter=shot_filter,
                custom_shot_ids=custom_shot_ids
            )

            storyboard_data = {
                "source_csv": source_csv,
                "input_mode": input_mode,
                "shot_filter": shot_filter,
                "custom_shot_ids": custom_shot_ids,
                "total_shot_count": len(all_shots),
                "shot_count": len(selected_shots),
                "shots": selected_shots
            }

            storyboard_json = json.dumps(
                storyboard_data,
                ensure_ascii=False,
                indent=2
            )

            return (storyboard_json,)

        except Exception as e:
            return (self._empty_result(f"CSV parse failed: {repr(e)}"),)

    # ---------------------------------------------------------------------
    # Core parsing
    # ---------------------------------------------------------------------

    def _parse_rows(self, rows):
        shots = []

        for row_index, original_row in enumerate(rows):
            row = self._normalize_row_keys(original_row)

            shot_id = self._get_value(
                row,
                ["shot_id", "shot", "cut_id", "cut", "no"],
                default=f"7-{row_index + 1}"
            )

            text = self._get_value(row, ["text"])
            description_block = self._get_value(row, ["description"])

            character_1_block = self._get_value(
                row,
                ["character1", "character_1", "character 1"]
            )

            character_2_block = self._get_value(
                row,
                ["character2", "character_2", "character 2"]
            )

            characters = []

            if character_1_block:
                characters.append(
                    self._parse_character_block(character_1_block, 1)
                )

            if character_2_block:
                characters.append(
                    self._parse_character_block(character_2_block, 2)
                )

            # Character 3 이상 대응
            for index in range(3, 11):
                block = self._get_value(
                    row,
                    [
                        f"character{index}",
                        f"character_{index}",
                        f"character {index}"
                    ]
                )

                if block:
                    characters.append(
                        self._parse_character_block(block, index)
                    )

            location_block = self._get_value(row, ["location"])
            mood_block = self._get_value(row, ["mood"])
            detail_block = self._get_value(row, ["detail"])
            camera_block = self._get_value(row, ["camera"])

            shot = {
                "shot_id": self._clean_value(shot_id),
                "raw_block": self._row_to_raw_block(original_row),
                "text": self._clean_value(text),
                "description": self._parse_description(description_block),
                "characters": characters,
                "location": {
                    "environment": self._extract_field(
                        location_block,
                        "Environment",
                        []
                    )
                },
                "mood": {
                    "atmosphere": self._extract_field(
                        mood_block,
                        "Atmosphere",
                        ["Cinematic Tone", "Visual Style"]
                    ),
                    "cinematic_tone": self._extract_field(
                        mood_block,
                        "Cinematic Tone",
                        ["Visual Style"]
                    )
                },
                "detail": {
                    "visual_style": self._extract_field(
                        mood_block,
                        "Visual Style",
                        []
                    ),
                    "rendering_engine": self._extract_field(
                        detail_block,
                        "Rendering Engine",
                        ["Aspect Ratio"]
                    )
                },
                "camera": {
                    "aspect_ratio": self._extract_field(
                        detail_block,
                        "Aspect Ratio",
                        []
                    ),
                    "shot_size": self._extract_field(
                        camera_block,
                        "Shot Size",
                        [
                            "Camera Height",
                            "Camera Angle",
                            "Camera Position",
                            "Framing",
                            "Composition",
                            "Technical Settings"
                        ]
                    ),
                    "camera_height": self._extract_field(
                        camera_block,
                        "Camera Height",
                        [
                            "Camera Angle",
                            "Camera Position",
                            "Framing",
                            "Composition",
                            "Technical Settings"
                        ]
                    ),
                    "camera_angle": self._extract_field(
                        camera_block,
                        "Camera Angle",
                        [
                            "Camera Position",
                            "Framing",
                            "Composition",
                            "Technical Settings"
                        ]
                    ),
                    "camera_position": self._extract_field(
                        camera_block,
                        "Camera Position",
                        [
                            "Framing",
                            "Composition",
                            "Technical Settings"
                        ]
                    ),
                    "framing": self._extract_field(
                        camera_block,
                        "Framing",
                        [
                            "Composition",
                            "Technical Settings"
                        ]
                    ),
                    "composition": self._extract_field(
                        camera_block,
                        "Composition",
                        [
                            "Technical Settings"
                        ]
                    ),
                    "technical_settings": self._extract_field(
                        camera_block,
                        "Technical Settings",
                        []
                    )
                }
            }

            if self._is_valid_shot(shot):
                shots.append(shot)

        return sorted(
            shots,
            key=lambda item: natural_sort_key(item.get("shot_id", ""))
        )

    def _parse_description(self, description_block):
        raw = self._clean_value(description_block)

        english_candidates = re.findall(
            r"([A-Z][A-Za-z0-9 ,.'’“”\-()/]+[.!?])",
            raw
        )

        english = english_candidates[-1].strip() if english_candidates else ""

        if not english:
            english = raw

        return {
            "raw": raw,
            "english": self._clean_value(english)
        }

    def _parse_character_block(self, block, character_index):
        return {
            "character_index": character_index,
            "id": self._extract_field(
                block,
                "ID",
                ["Role", "Ethnicity", "Position", "Action"]
            ),
            "role": self._extract_field(
                block,
                "Role",
                ["Ethnicity", "Position", "Action"]
            ),
            "ethnicity": self._extract_field(
                block,
                "Ethnicity",
                ["Position", "Action"]
            ),
            "position": self._extract_field(
                block,
                "Position",
                ["Action"]
            ),
            "action": self._extract_field(
                block,
                "Action",
                []
            )
        }

    def _extract_field(self, text, label, next_labels):
        """
        Extract field from both multiline and single-line blocks.

        Supports:
        ID: C1
        Role: Boy

        and:
        ID: C1 Role: Boy Ethnicity: Asian Position: Left Action: Walking
        """
        if not text:
            return ""

        normalized_text = str(text)
        normalized_text = normalized_text.replace("\r\n", "\n").replace("\r", "\n")
        normalized_text = re.sub(r"[ \t]+", " ", normalized_text).strip()

        if next_labels:
            next_pattern = "|".join(
                [re.escape(next_label) + r"\s*:" for next_label in next_labels]
            )

            pattern = re.compile(
                rf"{re.escape(label)}\s*:\s*(.*?)(?=(?:\s|\n)+(?:{next_pattern})|\Z)",
                re.DOTALL
            )

        else:
            pattern = re.compile(
                rf"{re.escape(label)}\s*:\s*(.*?)(?=\Z)",
                re.DOTALL
            )

        match = pattern.search(normalized_text)

        if not match:
            return ""

        return self._clean_value(match.group(1))

    # ---------------------------------------------------------------------
    # Shot filtering
    # ---------------------------------------------------------------------

    def _filter_shots(self, shots, shot_filter, custom_shot_ids):
        if not shot_filter or shot_filter == "ALL":
            return shots

        if shot_filter == "CUSTOM":
            selected_ids = self._parse_custom_shot_ids(custom_shot_ids)

            if not selected_ids:
                return shots

            return [
                shot for shot in shots
                if str(shot.get("shot_id", "")) in selected_ids
            ]

        return [
            shot for shot in shots
            if str(shot.get("shot_id", "")) == str(shot_filter)
        ]

    def _parse_custom_shot_ids(self, custom_shot_ids):
        if not custom_shot_ids:
            return set()

        parts = re.split(r"[,\s]+", custom_shot_ids)

        return set(
            part.strip()
            for part in parts
            if part.strip()
        )

    # ---------------------------------------------------------------------
    # Utilities
    # ---------------------------------------------------------------------

    def _normalize_row_keys(self, row):
        normalized = {}

        for key, value in row.items():
            if key is None:
                continue

            normalized[normalize_key(key)] = value

        return normalized

    def _get_value(self, row, keys, default=""):
        if isinstance(keys, str):
            keys = [keys]

        for key in keys:
            normalized_key = normalize_key(key)

            if normalized_key in row:
                value = self._clean_value(row.get(normalized_key, ""))

                if value:
                    return value

        return default

    def _clean_value(self, value):
        return clean_value(value)

    def _row_to_raw_block(self, row):
        parts = []

        for key, value in row.items():
            clean = self._clean_value(value)

            if clean:
                parts.append(f"{key}: {clean}")

        return " | ".join(parts)

    def _is_valid_shot(self, shot):
        if shot.get("description", {}).get("raw"):
            return True

        if shot.get("description", {}).get("english"):
            return True

        if shot.get("characters"):
            return True

        if shot.get("location", {}).get("environment"):
            return True

        return False

    def _empty_result(self, message):
        storyboard_data = {
            "error": message,
            "total_shot_count": 0,
            "shot_count": 0,
            "shots": []
        }

        return json.dumps(
            storyboard_data,
            ensure_ascii=False,
            indent=2
        )


NODE_CLASS_MAPPINGS = {
    "CSVStoryboardParser": CSVStoryboardParser
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CSVStoryboardParser": "CSV Storyboard Parser"
}