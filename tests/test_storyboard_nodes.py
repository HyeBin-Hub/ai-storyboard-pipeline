"""
Smoke tests for the storyboard custom nodes, runnable without ComfyUI.

    pip install pytest
    pytest tests/
"""

import json
import sys
import types
from pathlib import Path

import pytest

# `folder_paths` is provided by ComfyUI at runtime; stub it for tests.
_stub = types.ModuleType("folder_paths")
_stub.get_input_directory = lambda: str(Path(__file__).parent / "_no_input_dir")
sys.modules.setdefault("folder_paths", _stub)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))

from storyboard_nodes import NODE_CLASS_MAPPINGS  # noqa: E402
from storyboard_nodes.csv_storyboard_parser import CSVStoryboardParser  # noqa: E402
from storyboard_nodes.character_registry_parser import CharacterRegistryParser  # noqa: E402
from storyboard_nodes.scene_prompt_builder import ScenePromptBuilder  # noqa: E402


# Sample storyboard shipped with the repository (original, synthetic content).
SAMPLE_CSV = (Path(__file__).resolve().parents[1] / "data" / "sample_storyboard.csv").read_text(
    encoding="utf-8"
)


def parse(shot_filter="ALL", custom_shot_ids=""):
    (out,) = CSVStoryboardParser().parse_csv(
        input_mode="text",
        csv_file="",
        csv_text=SAMPLE_CSV,
        shot_filter=shot_filter,
        custom_shot_ids=custom_shot_ids,
    )
    return out


def test_node_registration():
    assert set(NODE_CLASS_MAPPINGS) == {
        "CSVStoryboardParser",
        "CharacterRegistryParser",
        "ScenePromptBuilder",
    }


def test_csv_parser_structure():
    data = json.loads(parse())
    assert data["total_shot_count"] == 4
    shot = data["shots"][0]
    assert shot["shot_id"] == "1-1"
    assert shot["description"]["english"] == (
        "A boy notices a sketchbook lying on the ground next to a park bench."
    )
    assert shot["characters"][0] == {
        "character_index": 1,
        "id": "C1",
        "role": "Boy",
        "ethnicity": "Asian",
        "position": "Center",
        "action": "Bending down to pick up a sketchbook from the ground",
    }
    assert shot["mood"]["atmosphere"] == "Calm and curious"
    assert shot["camera"]["shot_size"] == "Full shot"


@pytest.mark.parametrize(
    "shot_filter, custom_ids, expected",
    [
        ("ALL", "", ["1-1", "1-2", "1-3", "1-4"]),
        ("1-2", "", ["1-2"]),
        ("CUSTOM", "1-1, 1-3", ["1-1", "1-3"]),
    ],
)
def test_shot_filter(shot_filter, custom_ids, expected):
    data = json.loads(parse(shot_filter, custom_ids))
    assert [s["shot_id"] for s in data["shots"]] == expected


def test_character_registry():
    tag, selected = CharacterRegistryParser().parse_character(
        storyboard_json=parse(),
        character_filter="C2",
        custom_character_id="",
        age=9,
        include_character_id="false",
    )
    assert tag == "9 years old, Asian, girl"
    assert json.loads(selected)["appears_in"] == ["1-2", "1-3", "1-4"]


def test_scene_prompt_builder_maps_reference_images():
    context, camera = ScenePromptBuilder().build_scene_prompt(
        storyboard_json=parse("1-2"),
        description_source="english",
        include_technical_settings="false",
    )
    shot = json.loads(context)["structured_shot_data"]["shots"][0]
    assert [c["reference_image"] for c in shot["characters"]] == ["image 1", "image 2"]
    assert camera == "Shot 1-2: <sks> front view eye-level shot medium shot"


def test_invalid_json_returns_error_instead_of_raising():
    context, _ = ScenePromptBuilder().build_scene_prompt("not json", "english", "false")
    assert "scene_prompt_builder_error" in json.loads(context)
