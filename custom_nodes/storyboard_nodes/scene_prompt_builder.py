import json
import re


class ScenePromptBuilder:
    """
    ScenePromptBuilder

    Input:
    - storyboard_json from CSVStoryboardParser

    Role:
    - Extract shot-level scene tags from storyboard_json
    - Convert them into structured JSON text
    - Map character IDs:
      C1 -> image 1
      C2 -> image 2
    - Generate Flux 2 Multi-Angles LoRA v2 prompt:
      <sks> [view] [elevation] shot [distance]

    Output:
    - shot_context_text
    - camera_prompt_text
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "storyboard_json": ("STRING", {
                    "default": "",
                    "multiline": True
                }),
                "description_source": (["english", "raw", "both"],),
                "include_technical_settings": (["false", "true"],),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("shot_context_text", "camera_prompt_text")
    FUNCTION = "build_scene_prompt"
    CATEGORY = "Storyboard/Parser"

    def build_scene_prompt(
        self,
        storyboard_json,
        description_source,
        include_technical_settings
    ):
        storyboard_json = self._ensure_string(storyboard_json)

        try:
            data = json.loads(storyboard_json)
        except Exception as e:
            error_text = self._build_error_text(
                f"Invalid storyboard_json: {repr(e)}"
            )
            return (error_text, error_text)

        if not isinstance(data, dict):
            error_text = self._build_error_text(
                "storyboard_json must be a JSON object."
            )
            return (error_text, error_text)

        shots = data.get("shots", [])

        if not isinstance(shots, list):
            error_text = self._build_error_text(
                "The 'shots' field must be a list."
            )
            return (error_text, error_text)

        if not shots:
            error_text = self._build_error_text(
                "No shots found in storyboard_json."
            )
            return (error_text, error_text)

        shot_context_text, camera_prompt_text = self._build_outputs(
            shots=shots,
            description_source=description_source,
            include_technical_settings=(include_technical_settings == "true")
        )

        return (shot_context_text, camera_prompt_text)

    def _build_outputs(
        self,
        shots,
        description_source,
        include_technical_settings
    ):
        output = {
            "structured_shot_data": {
                "shot_count": len(shots),
                "shots": []
            }
        }

        camera_prompt_lines = []

        for shot in shots:
            if not isinstance(shot, dict):
                continue

            shot_id = self._clean_value(shot.get("shot_id", ""))

            description = self._select_description(
                shot.get("description", {}),
                description_source
            )

            characters = shot.get("characters", [])
            if not isinstance(characters, list):
                characters = []

            location = shot.get("location", {})
            mood = shot.get("mood", {})
            camera = shot.get("camera", {})

            if not isinstance(location, dict):
                location = {}
            if not isinstance(mood, dict):
                mood = {}
            if not isinstance(camera, dict):
                camera = {}

            environment = self._clean_value(location.get("environment", ""))
            atmosphere = self._clean_value(mood.get("atmosphere", ""))
            cinematic_tone = self._clean_value(mood.get("cinematic_tone", ""))

            shot_size = self._clean_value(camera.get("shot_size", ""))
            camera_height = self._clean_value(camera.get("camera_height", ""))
            camera_angle = self._clean_value(camera.get("camera_angle", ""))
            camera_position = self._clean_value(camera.get("camera_position", ""))
            framing = self._clean_value(camera.get("framing", ""))
            composition = self._clean_value(camera.get("composition", ""))
            technical_settings = self._clean_value(
                camera.get("technical_settings", "")
            )

            flux_multi_angle_prompt = self._build_flux_multi_angle_prompt(
                shot_size=shot_size,
                camera_height=camera_height,
                camera_angle=camera_angle,
                camera_position=camera_position,
                framing=framing,
                composition=composition
            )

            shot_data = {
                "shot_id": shot_id,
                "description": description,
                "characters": [],
                "environment": environment,
                "atmosphere": atmosphere,
                "cinematic_tone": cinematic_tone,
                "camera": {
                    "shot_size": shot_size,
                    "camera_height": camera_height,
                    "framing": framing,
                    "composition": composition
                },
                "flux_multi_angle_prompt": flux_multi_angle_prompt
            }

            if camera_angle:
                shot_data["camera"]["camera_angle"] = camera_angle

            if camera_position:
                shot_data["camera"]["camera_position"] = camera_position

            if include_technical_settings and technical_settings:
                shot_data["camera"]["technical_settings"] = technical_settings

            if characters:
                for character in characters:
                    if not isinstance(character, dict):
                        continue

                    char_id = self._clean_value(character.get("id", ""))

                    character_data = {
                        "reference_image": self._map_character_to_image(char_id),
                        "original_character_id": char_id,
                        "role": self._clean_value(character.get("role", "")),
                        "position": self._clean_value(character.get("position", "")),
                        "action": self._clean_value(character.get("action", ""))
                    }

                    shot_data["characters"].append(character_data)
            else:
                shot_data["characters"].append({
                    "reference_image": "",
                    "original_character_id": "",
                    "role": "",
                    "position": "",
                    "action": ""
                })

            output["structured_shot_data"]["shots"].append(shot_data)
            camera_prompt_lines.append(
                f"Shot {shot_id}: {flux_multi_angle_prompt}"
            )

        shot_context_text = json.dumps(output, ensure_ascii=False, indent=2)
        camera_prompt_text = "\n".join(camera_prompt_lines)

        return shot_context_text, camera_prompt_text

    def _build_flux_multi_angle_prompt(
        self,
        shot_size="",
        camera_height="",
        camera_angle="",
        camera_position="",
        framing="",
        composition=""
    ):
        """
        Flux 2 Multi-Angles LoRA v2 format:

        <sks> [view] [elevation] shot [distance]

        view:
        - front view
        - front-right quarter view
        - right side view
        - back-right quarter view
        - back view
        - back-left quarter view
        - left side view
        - front-left quarter view

        elevation:
        - eye-level
        - low-angle
        - mid-low
        - mid-angle
        - high-mid
        - high-angle
        - steep-mid
        - steep-angle
        - overhead

        distance:
        - close-up
        - medium shot
        - wide shot
        """

        view = self._infer_flux_view(
            shot_size=shot_size,
            camera_angle=camera_angle,
            camera_position=camera_position,
            framing=framing,
            composition=composition
        )

        elevation = self._infer_flux_elevation(
            camera_height=camera_height,
            camera_angle=camera_angle
        )

        distance = self._infer_flux_distance(
            shot_size=shot_size,
            framing=framing
        )

        return f"<sks> {view} {elevation} shot {distance}"

    def _infer_flux_view(
        self,
        shot_size="",
        camera_angle="",
        camera_position="",
        framing="",
        composition=""
    ):
        text = " ".join([
            shot_size,
            camera_angle,
            camera_position,
            framing,
            composition
        ]).lower()

        # Explicit 8-view mapping
        if "front-right quarter" in text or "front right quarter" in text:
            return "front-right quarter view"

        if "front-left quarter" in text or "front left quarter" in text:
            return "front-left quarter view"

        if "back-right quarter" in text or "back right quarter" in text:
            return "back-right quarter view"

        if "back-left quarter" in text or "back left quarter" in text:
            return "back-left quarter view"

        if "right side" in text or "right profile" in text:
            return "right side view"

        if "left side" in text or "left profile" in text:
            return "left side view"

        if "back view" in text or "rear view" in text:
            return "back view"

        if "front view" in text or "frontal" in text or "facing the front" in text:
            return "front view"

        # Approximation for over-the-shoulder composition
        if "boy over the shoulder girl" in text:
            return "front-left quarter view"

        if "girl over the shoulder boy" in text:
            return "front-right quarter view"

        if "over-the-shoulder" in text or "over the shoulder" in text:
            return "front-left quarter view"

        # Foreground/background composition approximation
        if "right foreground" in text or "boy foreground" in text:
            return "front-right quarter view"

        if "left foreground" in text or "girl foreground" in text:
            return "front-left quarter view"

        return "front view"

    def _infer_flux_elevation(
        self,
        camera_height="",
        camera_angle=""
    ):
        text = f"{camera_height} {camera_angle}".lower()

        # Explicit 9-elevation mapping
        if "overhead" in text:
            return "overhead"

        if "steep-angle" in text or "steep angle" in text:
            return "steep-angle"

        if "steep-mid" in text or "steep mid" in text:
            return "steep-mid"

        if "high-angle" in text or "high angle" in text:
            return "high-angle"

        if "high-mid" in text or "high mid" in text:
            return "high-mid"

        if "mid-angle" in text or "mid angle" in text:
            return "mid-angle"

        if "mid-low" in text or "mid low" in text:
            return "mid-low"

        if "low-angle" in text or "low angle" in text:
            return "low-angle"

        if "eye-level" in text or "eye level" in text:
            return "eye-level"

        return "eye-level"

    def _infer_flux_distance(
        self,
        shot_size="",
        framing=""
    ):
        text = f"{shot_size} {framing}".lower()

        # Flux 2 Multi-Angles LoRA v2 supports only:
        # close-up / medium shot / wide shot

        if (
            "close-up" in text
            or "close up" in text
            or "closeup" in text
            or "bust shot" in text
            or "head shot" in text
            or "face shot" in text
        ):
            return "close-up"

        if (
            "long shot" in text
            or "wide shot" in text
            or "full shot" in text
            or "full body" in text
            or "entire body" in text
            or "whole body" in text
            or "distance" in text
        ):
            return "wide shot"

        if (
            "medium shot" in text
            or "two shot" in text
            or "over-the-shoulder" in text
            or "over the shoulder" in text
            or "upper body" in text
            or "knee shot" in text
            or "waist" in text
            or "b.s" in text
            or "bs" in text
        ):
            return "medium shot"

        return "medium shot"

    def _map_character_to_image(self, char_id):
        mapping = {
            "C1": "image 1",
            "C2": "image 2"
        }

        return mapping.get(char_id, char_id)

    def _select_description(self, description, description_source):
        if isinstance(description, dict):
            raw = self._clean_value(description.get("raw", ""))
            english = self._clean_value(description.get("english", ""))
        else:
            raw = self._clean_value(description)
            english = ""

        if description_source == "english":
            return english or raw

        if description_source == "raw":
            return raw or english

        if description_source == "both":
            if raw and english and raw != english:
                return {
                    "raw": raw,
                    "english": english
                }
            return english or raw

        return english or raw

    def _ensure_string(self, value):
        """
        Defensive conversion for ComfyUI.
        Prevents errors when a STRING input unexpectedly arrives as list or dict.
        """
        if value is None:
            return ""

        if isinstance(value, str):
            return value

        if isinstance(value, list):
            if len(value) == 1 and isinstance(value[0], str):
                return value[0]

            return json.dumps(value, ensure_ascii=False, indent=2)

        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, indent=2)

        return str(value)

    def _build_error_text(self, message):
        error_output = {
            "scene_prompt_builder_error": message
        }

        return json.dumps(error_output, ensure_ascii=False, indent=2)

    def _clean_value(self, value):
        if value is None:
            return ""

        if isinstance(value, list):
            value = " ".join(str(item) for item in value)

        elif isinstance(value, dict):
            value = json.dumps(value, ensure_ascii=False)

        else:
            value = str(value)

        value = value.replace("\r", " ")
        value = value.replace("\n", " ")
        value = re.sub(r"\s+", " ", value)
        value = value.strip(" ,")

        return value


NODE_CLASS_MAPPINGS = {
    "ScenePromptBuilder": ScenePromptBuilder
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ScenePromptBuilder": "Scene Prompt Builder"
}
