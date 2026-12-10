"""Standalone Python/PyTorch API for SuperSAM (Molmo-3 L28 + Plato's Key -> SAM 3.1).

100% pure internal-state communication:
  - Zero molmo.generate()
  - Zero (x, y) point passing
  - Single forward pass for multilingual prompts, visual attributes, and external Reference-Image Re-ID.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from PIL import Image

from comfyui_nodes import H3SuperSAMLoader, H3SuperSAMSegment, H3SuperSAMUnifiedLoader


class SuperSAMPipeline:
    """High-level Python interface for SuperSAM image & video segmentation."""

    def __init__(
        self,
        sam3_checkpoint: str | Path | None = None,
        platos_key: str | Path | None = None,
        molmo3_model_path: str | Path = "allenai/Molmo3-4B",
        device: str = "cuda",
        unified_checkpoint: str | Path | None = None,
        memory_mode: str = "auto",
    ):
        if unified_checkpoint is not None:
            loader = H3SuperSAMUnifiedLoader()
            (self._pipe,) = loader.load(
                checkpoint=str(unified_checkpoint),
                memory_mode=memory_mode,
            )
        else:
            loader = H3SuperSAMLoader()
            (self._pipe,) = loader.load(
                sam3_checkpoint=str(sam3_checkpoint),
                molmo3_model=str(molmo3_model_path),
                platos_key="",
                device=device,
                custom_key_path=str(platos_key),
            )
        self._segmenter = H3SuperSAMSegment()

    @classmethod
    def from_unified(
        cls,
        checkpoint: str | Path,
        memory_mode: str = "auto",
    ) -> "SuperSAMPipeline":
        """Load an All-in-One unified SuperSAM checkpoint (Molmo-3 + Plato's Key + Bridge + SAM 3.1)."""
        return cls(unified_checkpoint=checkpoint, memory_mode=memory_mode)

    def segment(
        self,
        images: Image.Image | list[Image.Image],
        prompt: str = "person",
        reference_image: Image.Image | None = None,
        confidence_threshold: float = 0.30,
        isolate_top_instance: bool = True,
        ref_priority: float = 0.80,
        ref_presence_threshold: float = 0.45,
    ) -> dict[str, np.ndarray]:
        """Segment a single PIL image or list of PIL frames.

        Returns dict with:
          - ``masks``: float32 [B, H, W] in {0, 1}
          - ``overlays``: uint8 [B, H, W, 3]
          - ``attention``: uint8 [B, H, W, 3] (Molmo-3 L28 internal attention map)
        """
        if isinstance(images, Image.Image):
            images = [images]
        arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in images]
        img_t = torch.from_numpy(np.stack(arrs, axis=0))

        ref_t = None
        if reference_image is not None:
            ref_arr = np.asarray(reference_image.convert("RGB"), dtype=np.float32) / 255.0
            ref_t = torch.from_numpy(ref_arr[None])

        masks, overlays, heats = self._segmenter.segment(
            super_sam_pipe=self._pipe,
            images=img_t,
            prompt=prompt,
            confidence_threshold=confidence_threshold,
            isolate_top_instance=isolate_top_instance,
            ref_priority=ref_priority,
            ref_presence_threshold=ref_presence_threshold,
            reference_image=ref_t,
            temporal_tracking=False,  # SAM 3.1 tracking runs on ComfyUI's native model (ComfyUI only)
        )
        return {
            "masks": masks.numpy(),
            "overlays": (overlays.numpy().clip(0, 1) * 255.0).astype(np.uint8),
            "attention": (heats.numpy().clip(0, 1) * 255.0).astype(np.uint8),
        }
