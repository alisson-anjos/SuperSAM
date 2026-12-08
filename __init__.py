"""SuperSAM: Pure internal-state Molmo-3 -> SAM 3.1 bridge (standalone Python + native ComfyUI custom nodes)."""

from .comfyui_nodes import (
    SUPER_SAM_NODE_CLASS_MAPPINGS as NODE_CLASS_MAPPINGS,
    SUPER_SAM_NODE_DISPLAY_NAME_MAPPINGS as NODE_DISPLAY_NAME_MAPPINGS,
)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
