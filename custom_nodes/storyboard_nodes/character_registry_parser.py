import json
import re


class CharacterRegistryParser:
    """
    CharacterRegistryParser

    Input:
    - storyboard_json from CSVStoryboardParser
    - character_filter: select character id
    - custom_character_id: used when character_filter == CUSTOM
    - age: numeric age
    - include_character_id: include C1/C2 in output tag or not

    Output:
    - character_tag_text
      Example: "12 years old, Asian boy"

    - selected_character_json
      Debug / preview JSON for selected character
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "storyboard_json": ("STRING", {
                    "default": "",
                    "multiline": True
                }),
                "character_filter": ([
                    "AUTO_FIRST",
                    "C1",
                    "C2",
                    "C3",
                    "C4",
                    "CUSTOM"
                ],),
                "custom_character_id": ("STRING", {
                    "default": "",
                    "multiline": False
                }),
                "age": ("INT", {
                    "default": 12,
                    "min": 0,
                    "max": 120,
                    "step": 1
                }),
                "include_character_id": (["false", "true"],),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("character_tag_text", "selected_character_json")
    FUNCTION = "parse_character"
    CATEGORY = "Storyboard/Parser"

    def parse_character(
        self,
        storyboard_json,
        character_filter,
        custom_character_id,
        age,
        include_character_id
    ):
        try:
            data = json.loads(storyboard_json)
        except Exception as e:
            error_json = {
                "error": f"Invalid storyboard_json: {repr(e)}"
            }
            return (
                "ERROR: Invalid storyboard_json",
                json.dumps(error_json, ensure_ascii=False, indent=2)
            )

        characters = self._collect_unique_characters(data)

        if not characters:
            error_json = {
                "error": "No characters found in storyboard_json.",
                "available_characters": []
            }
            return (
                "ERROR: No characters found",
                json.dumps(error_json, ensure_ascii=False, indent=2)
            )

        selected_character = self._select_character(
            characters=characters,
            character_filter=character_filter,
            custom_character_id=custom_character_id
        )

        if selected_character is None:
            available_ids = [character.get("id", "") for character in characters]
            error_json = {
                "error": "Selected character not found.",
                "character_filter": character_filter,
                "custom_character_id": custom_character_id,
                "available_characters": available_ids
            }
            return (
                "ERROR: Selected character not found",
                json.dumps(error_json, ensure_ascii=False, indent=2)
            )

        character_tag_text = self._build_character_tag(
            character=selected_character,
            age=age,
            include_character_id=(include_character_id == "true")
        )

        selected_character_json = json.dumps(
            selected_character,
            ensure_ascii=False,
            indent=2
        )

        return character_tag_text, selected_character_json

    def _collect_unique_characters(self, data):
        """
        Collect unique characters from storyboard_json.

        Expected structure:
        {
          "shots": [
            {
              "characters": [
                {
                  "id": "C1",
                  "role": "Boy",
                  "ethnicity": "Asian",
                  "position": "Left",
                  "action": "Walking"
                }
              ]
            }
          ]
        }
        """

        registry = {}
        shots = data.get("shots", [])

        for shot in shots:
            shot_id = shot.get("shot_id", "")

            for character in shot.get("characters", []):
                char_id = self._clean_value(character.get("id", ""))

                if not char_id:
                    continue

                if char_id not in registry:
                    registry[char_id] = {
                        "id": char_id,
                        "role": self._clean_value(character.get("role", "")),
                        "ethnicity": self._clean_value(character.get("ethnicity", "")),
                        "appears_in": [],
                        "states": []
                    }

                if shot_id and shot_id not in registry[char_id]["appears_in"]:
                    registry[char_id]["appears_in"].append(shot_id)

                registry[char_id]["states"].append({
                    "shot_id": shot_id,
                    "position": self._clean_value(character.get("position", "")),
                    "action": self._clean_value(character.get("action", ""))
                })

                if not registry[char_id].get("role") and character.get("role"):
                    registry[char_id]["role"] = self._clean_value(
                        character.get("role")
                    )

                if not registry[char_id].get("ethnicity") and character.get("ethnicity"):
                    registry[char_id]["ethnicity"] = self._clean_value(
                        character.get("ethnicity")
                    )

        characters = list(registry.values())

        characters = sorted(
            characters,
            key=lambda item: self._natural_sort_key(item.get("id", ""))
        )

        return characters

    def _select_character(self, characters, character_filter, custom_character_id):
        if character_filter == "AUTO_FIRST":
            return characters[0] if characters else None

        if character_filter == "CUSTOM":
            target_id = self._clean_value(custom_character_id)
        else:
            target_id = self._clean_value(character_filter)

        if not target_id:
            return None

        for character in characters:
            if self._clean_value(character.get("id", "")) == target_id:
                return character

        return None

    def _build_character_tag(self, character, age, include_character_id):
        char_id = self._clean_value(character.get("id", ""))
        role = self._normalize_role(character.get("role", ""))
        ethnicity = self._normalize_ethnicity(character.get("ethnicity", ""))

        age_tag = self._build_age_tag(age)

        parts = []

        if include_character_id and char_id:
            parts.append(char_id)

        if age_tag:
            parts.append(age_tag)

        if ethnicity:
            parts.append(ethnicity)

        if role:
            parts.append(role)

        return ", ".join(parts)

    def _build_age_tag(self, age):
        try:
            age_int = int(age)
        except Exception:
            return ""

        if age_int <= 0:
            return ""

        return f"{age_int} years old"

    def _normalize_role(self, role):
        role = self._clean_value(role)

        role_map = {
            "boy": "boy",
            "girl": "girl",
            "man": "man",
            "woman": "woman",
            "male": "male",
            "female": "female"
        }

        key = role.lower()

        return role_map.get(key, role)

    def _normalize_ethnicity(self, ethnicity):
        ethnicity = self._clean_value(ethnicity)

        ethnicity_map = {
            "asian": "Asian",
            "korean": "Korean",
            "south korean": "South Korean",
            "east asian": "East Asian"
        }

        key = ethnicity.lower()

        return ethnicity_map.get(key, ethnicity)

    def _clean_value(self, value):
        if value is None:
            return ""

        value = str(value)
        value = value.replace("\r", " ")
        value = value.replace("\n", " ")
        value = re.sub(r"\s+", " ", value)
        value = value.strip(" ,")
        return value

    def _natural_sort_key(self, value):
        value = str(value)

        return [
            int(part) if part.isdigit() else part
            for part in re.split(r"(\d+)", value)
        ]


NODE_CLASS_MAPPINGS = {
    "CharacterRegistryParser": CharacterRegistryParser
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharacterRegistryParser": "Character Registry Parser"
}