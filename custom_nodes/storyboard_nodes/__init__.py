"""
Storyboard parser nodes for ComfyUI.

Copy this folder into `ComfyUI/custom_nodes/` and restart ComfyUI.
The nodes appear under the `Storyboard/Parser` category.
"""

from .csv_storyboard_parser import (
    NODE_CLASS_MAPPINGS as _CSV_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _CSV_NAMES,
)
from .character_registry_parser import (
    NODE_CLASS_MAPPINGS as _CHAR_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _CHAR_NAMES,
)
from .scene_prompt_builder import (
    NODE_CLASS_MAPPINGS as _SCENE_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _SCENE_NAMES,
)

NODE_CLASS_MAPPINGS = {**_CSV_CLASSES, **_CHAR_CLASSES, **_SCENE_CLASSES}
NODE_DISPLAY_NAME_MAPPINGS = {**_CSV_NAMES, **_CHAR_NAMES, **_SCENE_NAMES}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
