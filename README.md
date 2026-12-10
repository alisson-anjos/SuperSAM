# SuperSAM

Trained with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** using **Plato's Key**: instead of chaining two models with `(x, y)` points, a learned **Plato's Key + `MultiLayerFusion` + `Molmo3InstanceBridge`** projects **Molmo-3 4B's Multi-Layer internal states (`L16 + L22 + L28`)** straight into **SAM 3.1** in a single forward pass (zero text generation, zero coordinates), unlocking native 7-language prompts (`EN/PT/ES/FR/DE/JA/ZH`) with **no 32-token CLIP limit**, visual color/attribute reasoning, pure text-free Ref-Only (`prompt=""`), and external reference-image segmentation across crowded scenes and hard video cuts with SAM 3.1's pixel-sharp masks. You can also train a specialized lightweight key (~70 MB) for your own domain or custom objects in minutes using the included training workflow (`LatentFlowWorkflows/molmo3_4b_to_sam31_super_sam.json`).

---

## Highlights

- **NEW in `v0.3.1` — full SAM 3.1 video tracking:** both Segment nodes now run SAM 3.1's native multiplex memory tracker (read from the same unified checkpoint, no extra download) on video by default (`temporal_tracking`). The tracker restarts at every scene cut, and each tracked object is kept honest by the per-frame detections, so masks stop flickering without growing past the object. Single images and every existing input (text, references, negatives, points) behave exactly as before; turn `temporal_tracking` off for the previous per-frame output.

- **NEW in v12 (`v0.2.0`) — Open-World 28×28 SAM-Guided Spatial Grounding:** Decoupled Dual-Branch bridge (freezing the `v10.4` Ref-Only branch bit-exact while adding an Open-World Text-Only branch with causal dual-readout `add_generation_prompt=True` + a zero-initialized **SAM-guided `28×28` residual refiner**). Unseen open-world multilingual SAM mask IoU jumped from `0.381 → 0.671` and attention IoU from `0.433 → 0.709`, cleanly isolating complex 28+ token descriptions and multi-language visual attributes (`"mulher de vestido com bolinhas brancas"`, `"穿红衣服的男人"`, `"戴太阳镜的男人"`).
- **NEW in v12 (`v0.2.0`) — Multi-Reference (`ImageBatch`) & `negative_reference_image`:** Pass up to 8 reference angles via `ImageBatch` into `reference_image`, and optionally pass 1–4 `negative_reference_image` frames to suppress/subtract unwanted people or objects (e.g. `"person"` minus a specific individual).
- **100% Pure Internal-State Multi-Layer Bridge (`L16 + L22 + L28`):** Single forward pass `Molmo-3 4B (L16+L22+L28) -> MultiLayerFusion + Plato's Key + UnifiedMolmo3Bridge -> SAM 3.1`. Zero `molmo.generate()`, zero `(x, y)` point chaining, zero bounding boxes.
- **No 32-Token Prompt Limit:** Completely bypasses SAM 3.1's 32-token CLIP text encoder and injects Molmo-3's full prompt sequence directly into SAM 3.1 DETR cross-attention (`language_features`).
- **External Reference-Image Re-ID & Pure Ref-Only (`prompt=""`):** Isolate a single person or tiny `0.15%` accessory (like a wristband) across crowds, hard camera cuts (`0%` false positives on absent cuts), outfit changes, and glass reflections.
- **Fast Video Mode (`molmo_every_n_frames`) + Auto Scene-Cut Detection + Chunked Context Windows (`chunk_frames`):** Run Molmo-3 every N frames (3×–4× faster video processing) with automatic scene-cut keyframe insertion and chunked context windows for 1+ minute videos while SAM 3.1 still segments **100% of frames** at full resolution.
- **Native Multilingual Prompts (`EN / PT / ES / FR / DE / JA / ZH`):** Segments Portuguese, Spanish, French, German, Japanese, and Chinese concepts (`"homem de jaqueta amarela"`, `"táxi amarelo"`, `"穿黄色夹克的男人"`, `"眼镜"`) where native SAM 3.1 scores `0.00` (**98.6%–99.4% IoU** vs English).
- **DynamicRAM, Stage-Swap & `offload_after_run` (8 GB+ GPUs):** `H3SuperSAMUnifiedLoader` supports `auto`, `dynamic_ram`, `keep_in_vram`, `cpu_stream` (**6.29 GB peak VRAM**), and `cpu`, plus a 1-click **`offload_after_run`** toggle directly on the segment nodes to free VRAM for Flux / Wan / LTX or keep models warm for fast iterations.
- **Comfy Registry (`v0.2.0`) + Python API:** Install directly from **ComfyUI Manager / Comfy Registry**, clone into `ComfyUI/custom_nodes/SuperSAM`, or use as a standalone Python library (`from supersam import SuperSAMPipeline`).

---

## Why Molmo-3? (Can I use Qwen3.5, Gemma, or another VLM?)

Yes — **Plato's Key** is model-agnostic, so you *can* train a bridge from Qwen3.5-9B, Gemma 4, or other VLMs into SAM 3.1.

We chose **`allenai/Molmo3-4B`** (and **`Molmo3-8B`** on the roadmap) as the flagship backbone for **Super SAM** because Molmo-3 is purpose-built by Ai2 for **spatial perception, 2D/3D grounding, cross-view correspondence, and video object tracking** (building on Molmo-2's video pointing & tracking):
- **Spatial & Tracking Priors Already Live in Its Hidden States:** Unlike general-purpose chat/captioning VLMs, Molmo-3 is explicitly trained for **2D/3D grounding, pointing, corresponding points across views, counting, referring-expression segmentation, and video pointing & tracking**. That means its Layer 28 `14×14` visual tokens already encode *where* a referenced person or object appears in a new frame — so our bridge only needs to read those internal states in a single forward pass (zero text generation).
- **Strong Vision + Multilingual Backbone:** Built on `SigLIP2-so400m-patch14-384` + `Qwen3-4B-Instruct`, giving crisp fine-grained visual matching and native 7-language understanding (`EN / PT / ES / FR / DE / JA / ZH`) out of the box.
- **Fully Open (Apache 2.0) & Compact:** Fits comfortably in **~6.3 GB peak VRAM** in our All-in-One INT8 ConvRot checkpoint with DynamicRAM Stage-Swap.

---

## Visual Benchmarks (100% Held-Out Unseen Scenes)

| Showcase | Comparison | Key Result |
|---|---|---|
| **3-Person Group Video** (`group3_redshirt_v81_keyframes.png`) | Native SAM 3.1 Text-Only (`det=3`, `119ms`) vs **Super SAM PT `"pessoa"` + Ref (`det=1`, `245ms`)** | **120/120 frames (100%)**, `avg_score = 0.973`, isolates only the referenced person |
| **Reflective Table Coffee Cup** (`prod17_cup_v81_keyframes.png`) | Native SAM 3.1 Text-Only (`det=4`, fooled by glass reflection & vase) vs **Super SAM PT `"xícara"` + Ref (`det=1`, `267ms`)** | Isolates only the real cup, cleanly returns `det=0` when cup leaves the scene |
| **Cosmetic Bottle Pair** (`prod10_bottle_v81_keyframes.png`) | Native SAM 3.1 Text-Only (`det=2`) vs **Super SAM PT `"frasco"` + Ref (`det=1`, `277ms`)** | **96.7% detection rate**, `avg_score = 0.863`, isolates the exact bottle |
| **4-Person Group Ref-ID + Video Cross-Cut** (`v8_pure_ref_image_reid.png`) | External Flipped Reference Image (`0 pts`, `0 generate()`) | **5/5 pixel-perfect `det=1` isolation** of every person in the 4-person group + cross-cut video Re-ID (`score=0.91`) |

![3-Person Group Video Isolation](assets/group3_redshirt_v81_keyframes.png)

![Cross-Cut Person Video Re-ID](assets/shots22_person_v81_keyframes.png)

![4-Person Group External Reference Isolation](assets/v8_pure_ref_image_reid.png)

![15-Bottle Shelf Single-Instance Isolation](assets/shelf14_bottles_v81_keyframes.png)

![Honey Jar Held-Out Object Tracking](assets/prod15_honey_v81_keyframes.png)

![Coffee Cup Reflection Rejection](assets/prod17_cup_v81_keyframes.png)

![Cosmetic Bottle Reference Isolation](assets/prod10_bottle_v81_keyframes.png)

![Acoustic Guitar Reference Tracking](assets/test_acoustic_guitar_v81_keyframes.png)

### Native 7-Language Zero-Shot (`PT / ES / FR / DE / JA / ZH`)

![Multilingual PT/ES/FR/DE/JA Zero-Shot](assets/pure_v6_multimodal_multilingual.png)

![Chinese Zero-Shot 6/6 (98.85%-99.78% IoU vs EN)](assets/supersam_chinese_showcase.png)

---

## Pretrained Weights (Hugging Face)

Download weights and workflows from **[Alissonerdx/SuperSAM](https://huggingface.co/Alissonerdx/SuperSAM)**:

### Recommended for ComfyUI — All-in-One Unified Checkpoints (`unified/`)
Drop a single file directly into `ComfyUI/models/checkpoints/` and use **`Super SAM Unified Loader (Single File → SAM 3.1)`** (contains Molmo-3 4B + baked LoRA + **v9.2 Multi-Layer (`L16+L22+L28`)** Plato's Key + `MultiLayerFusion` + `Molmo3InstanceBridge` + SAM 3.1 FP16 in one checkpoint):
- `unified/supersam_molmo3_4b_int8_convrot.safetensors` (~7.0 GB, **Recommended** — fast INT8 ConvRot)
- `unified/supersam_molmo3_4b_bf16.safetensors` (~19.7 GB, full BF16)

### Modular Components (Optional)
- `platos_keys/molmo3_4b_to_sam31_v92_multilayer_L16_22_28.safetensors` — Lightweight **v9.2 Multi-Layer (`L16+L22+L28`)** Plato's Key + LoRA + `MultiLayerFusion` + `Molmo3InstanceBridge` (~70 MB)
- `donors/molmo3_4b_bf16.safetensors` & `donors/molmo3_4b_int8_convrot.safetensors` — Standalone Molmo-3 4B donors
- `sam/sam3.1_multiplex_fp16.safetensors` + `sam/LICENSE` — SAM 3.1 Multiplex FP16 weights (Meta SAM License)
- `LatentFlowWorkflows/molmo3_4b_to_sam31_super_sam.json` — Portable **v9.2 Multi-Layer** training workflow template

Base models:
- **Molmo-3 4B:** [allenai/Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) (Apache 2.0)
- **SAM 3.1 Multiplex:** [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) (SAM License)

---

## Installation

### 1. Standalone Python
```bash
git clone https://github.com/alisson-anjos/SuperSAM.git
cd SuperSAM
pip install -e .
```

```python
from PIL import Image
from supersam import SuperSAMPipeline

# Recommended: load the All-in-One unified checkpoint (DynamicRAM / Stage-Swap)
pipe = SuperSAMPipeline.from_unified(
    "/path/to/supersam_molmo3_4b_int8_convrot.safetensors",
    memory_mode="dynamic_ram",
)

# 1) Single image (multilingual prompt + optional reference image)
res = pipe.segment(
    images=Image.open("group.png"),
    prompt="pessoa",
    reference_image=Image.open("ref_person.png"),
    ref_priority=0.80,
    ref_presence_threshold=0.35,
)
# res["masks"] -> [1, H, W], res["overlays"] -> [1, H, W, 3], res["attention"] -> [1, H, W, 3]

# 2) Video (pass a list of PIL frames — constant VRAM streaming, any length!)
video_frames = [Image.open(f"frames/f_{i:04d}.jpg") for i in range(60)]
vid_res = pipe.segment(
    images=video_frames,
    prompt="pessoa",
    reference_image=Image.open("ref_person.png"),
)
# vid_res["masks"] -> [60, H, W], vid_res["overlays"] -> [60, H, W, 3]
```

### 2. ComfyUI Custom Nodes (Recommended: Unified Single-File Checkpoint)
Clone directly into `ComfyUI/custom_nodes/SuperSAM`:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/SuperSAM.git
```
1. Download `unified/supersam_molmo3_4b_int8_convrot.safetensors` from **[Alissonerdx/SuperSAM](https://huggingface.co/Alissonerdx/SuperSAM/tree/main/unified)** into `ComfyUI/models/checkpoints/`.
2. Load the default video workflow `workflows/supersam_video_unified_workflow.json`.

Nodes available under **`SuperSAM`**:
- **`Super SAM Unified Loader (Single File → SAM 3.1)`** *(Recommended)* — loads the all-in-one SuperSAM checkpoint directly from `ComfyUI/models/checkpoints/` in one dropdown with **`memory_mode`** (`auto`, `dynamic_ram`, `keep_in_vram`, `cpu_stream` ~6.29 GB VRAM peak, or `cpu`).
- **`Super SAM Loader (Molmo-3 + Plato's Key → SAM 3.1)`** — modular loader for separate `sam3_checkpoint`, `molmo3_model`, and `platos_key`.
- **`Super SAM Segment`** — clean plug-and-play node accepting images or video batches, multiline `prompt` (any language, no 32-token limit, or empty for Ref-Only), optional `reference_image`, **`molmo_every_n_frames`** (3×–4× faster video with auto scene-cut detection), and **`offload_after_run`** toggle, outputting `mask`, `overlay_image`, and `attention`. **`temporal_tracking`** (on by default, video only) carries the result through time with SAM 3.1's memory tracker; `track_detection_confidence` ≥ 0.8 makes every frame's segmentation overwrite the tracked mask.
- **`Super SAM Segment (Advanced)`** — exposes fine-grained controls (`confidence_threshold`, `isolate_top_instance`, `ref_priority`, `ref_presence_threshold`, `mask_threshold`, `mask_expand_px`, `target_max_size`, `ref_max_size`, `use_latent_fallback`, `molmo_every_n_frames`, `offload_after_run`, `negative_prompt`, `negative_reference_image`, `points`, `temporal_tracking`, `track_detection_confidence`).
- **`Super SAM Video Track (SAM 3.1 memory)`** — the same tracker as a standalone node, for masks from any source. Connect `super_sam_pipe` (uses the SAM 3.1 tracker inside the SuperSAM checkpoint) or a `sam3_model` from ComfyUI's **Load Checkpoint** (`sam3.1_multiplex_fp16.safetensors`). Every connected blob becomes its own track; the tracker restarts at scene cuts; a track is shown only where the detections confirm it (clipped exactly to them when it grows, bridged for a few frames when the detector drops out). `detection_confidence` ≥ 0.8 lets detections overwrite the tracked mask; `detect_interval` feeds detections every N frames.

**Video:** `Load Video → Super SAM Segment (temporal_tracking on) → mask`. On held-out clips tracking cut frame-to-frame mask-area jitter 3–100× (e.g. `0.29 → 0.02` on a held instrument, `0.14 → 0.001` on a close-up) and on/off flicker from 6 toggles to 0–1. It follows *what* the Segment node selects: if the prompt also catches a similar-looking region (e.g. `shield` also marking a star on a costume), exclude it with `negative_prompt` / `negative_reference_image` in the Advanced node.

---

## Train Your Own Specialized Key

Want a key specialized for medical imaging, industrial inspection, specific e-commerce products, or custom characters? Load `LatentFlowWorkflows/molmo3_4b_to_sam31_super_sam.json` to train a lightweight ~70 MB Multi-Layer (`L16+L22+L28`) key on a single consumer GPU in minutes (with class-balanced sampling, absence hard negatives, frozen-translator zero-drift mode, and live 7-language alignment visualization).

---

## Roadmap

- **Inference Speedup (3×–4× faster Molmo-3):** Early-Exit at Layer 28 (skipping unused blocks `28..35` + `lm_head`) + native `384px` input sizing for Molmo-3 while keeping `768px` for SAM 3.1 + batched keyframe extraction.
- **Direct Mask Supervision on `pred_geo_feats`:** Add `BCE + Dice` supervision directly through SAM 3.1's geometry decoder so pure text-free Ref-Only (`prompt=""`) masks stay rock-solid even under heavy occlusion.
- **Molmo-3 8B → SAM 3.1:** Scale this exact validated **Multi-Layer (`L16 + L22 + L28`)** pure internal-state architecture (`4096d` hidden states, All-in-One `BF16` & `INT8 ConvRot` checkpoints) to **`allenai/Molmo3-8B`**.

---

## License & Attribution

- **SuperSAM code, Plato's Key, and Molmo-3 bridge:** Apache 2.0 (see [LICENSE](LICENSE)).
- **SAM 3.1:** Subject to Meta's **SAM License** ([facebook/sam3.1](https://huggingface.co/facebook/sam3.1)).
