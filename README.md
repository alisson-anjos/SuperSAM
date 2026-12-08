# SuperSAM

Trained with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** — my open-source project for building and running custom visual training workflows — using **Plato's Key**: instead of chaining two models with `(x, y)` points, a learned **Plato's Key** projects **Molmo-3 4B's internal states (L28)** straight into **SAM 3.1** in a single forward pass (zero text generation, zero coordinates), unlocking native 7-language prompts (`EN/PT/ES/FR/DE/JA/ZH`), visual color/attribute reasoning, and external reference-image segmentation across crowded scenes and hard video cuts with SAM 3.1's pixel-sharp masks. Anyone can use **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** to build custom training workflows and train a specialized lightweight key (~71 MB) for their own domain or custom objects in minutes.

---

## Highlights

- **100% Pure Internal-State Communication:** Single forward pass `Molmo-3 4B (L28) -> Plato's Key + Molmo3InstanceBridge -> SAM 3.1`. Zero `molmo.generate()`, zero `(x, y)` point chaining.
- **External Reference-Image Segmentation (Re-ID) on Images & Videos:** Isolate one specific person or object in a multi-person scene, across hard camera cuts, outfit color changes, or glass reflections — a capability native SAM 3.1 does not have on its own.
- **Native Multilingual Prompts (`EN / PT / ES / FR / DE / JA / ZH`):** Segments Portuguese, Spanish, French, German, Japanese, and Chinese concepts (`"homem de jaqueta amarela"`, `"óculos"`, `"xícara"`, `"穿黄色夹克的男人"`, `"眼镜"`) where native SAM 3.1 scores `0.00` (98.85%–99.78% IoU vs English).
- **DynamicRAM & Automatic Stage-Swap (8 GB+ GPUs):** `H3SuperSAMUnifiedLoader` supports `dynamic_ram` (default), `keep_in_vram`, `cpu_stream`, and `cpu`. In `cpu_stream` / Stage-Swap mode, peak VRAM is only **6.29 GB** (`0.11 GB` idle after load, `0.22 GB` after segmentation — freeing 100% VRAM for Wan / LTX / Flux / MiniMax-H3 in the same ComfyUI workflow).
- **Works Everywhere + Native ComfyUI Support:** Use as a standalone Python/PyTorch library (`from supersam import SuperSAMPipeline`) or clone directly into `ComfyUI/custom_nodes/SuperSAM` for plug-and-play ComfyUI nodes reading all-in-one unified checkpoints directly from `models/checkpoints/`.

---

## Why Molmo-3? (Can I use Qwen3.5, Gemma, or another VLM?)

Yes — **Plato's Key + [LatentFlow](https://github.com/alisson-anjos/LatentFlow)** is model-agnostic, so you *can* train a bridge from Qwen3.5-9B, Gemma 4, or other VLMs into SAM 3.1.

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
Drop a single file directly into `ComfyUI/models/checkpoints/` and use **`Super SAM Unified Loader (Single File → SAM 3.1)`** (contains Molmo-3 4B + baked LoRA + Plato's Key v8.1 + `Molmo3InstanceBridge` + SAM 3.1 FP16 in one checkpoint):
- `unified/supersam_molmo3_4b_int8_convrot.safetensors` (~6.9 GB, **Recommended** — fast INT8 ConvRot)
- `unified/supersam_molmo3_4b_bf16.safetensors` (~11.5 GB, full BF16)

### Modular Components (Optional)
- `platos_keys/molmo3_4b_to_sam31_v81_universal.safetensors` — Lightweight Plato's Key + LoRA + `Molmo3InstanceBridge` (~71 MB)
- `donors/molmo3_4b_bf16.safetensors` & `donors/molmo3_4b_int8_convrot.safetensors` — Standalone Molmo-3 4B donors
- `sam/sam3.1_multiplex_fp16.safetensors` + `sam/LICENSE` — SAM 3.1 Multiplex FP16 weights (Meta SAM License)
- `LatentFlowWorkflows/` — Ready-to-run **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** training templates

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
- **`Super SAM Unified Loader (Single File → SAM 3.1)`** *(Recommended)* — loads the all-in-one SuperSAM checkpoint directly from `ComfyUI/models/checkpoints/` in one dropdown with **`memory_mode`** (`dynamic_ram` default, `keep_in_vram`, `cpu_stream` ~6.29 GB VRAM peak, or `cpu`).
- **`Super SAM Loader (Molmo-3 + Plato's Key → SAM 3.1)`** — modular loader for separate `sam3_checkpoint`, `molmo3_model`, and `platos_key`.
- **`Super SAM Segment (Image/Video + Ref Image)`** — accepts single images or video batches, detailed multiline `prompt` (any language, no 32-token CLIP limit), optional `reference_image`, `ref_priority`, and `ref_presence_threshold`, outputting `mask`, `overlay_image`, and `l28_attention`.

---

## Train Your Own Specialized Super SAM Key with LatentFlow

Want a Super SAM key specialized for medical imaging, industrial inspection, specific e-commerce products, or custom characters? Open `LatentFlowWorkflows/molmo3_4b_to_sam31_super_sam.json` in **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** and train a lightweight ~85 MB key on a single consumer GPU in minutes.

---

## Roadmap

- **Molmo-3 8B → SAM 3.1:** Bring the exact same pure internal-state bridge (`Plato's Key + Molmo3InstanceBridge`) and All-in-One unified checkpoints (`BF16` & `INT8 ConvRot`) to **`Molmo-3 8B`** for even stronger visual reasoning, dense crowd Re-ID, and multilingual accuracy.
- **v8.2 Absence-Aware Ref-ID:** Hard-negative absence training via LatentFlow (`spatial_grounding_sam3`) so attention cleanly drops to zero when the referenced subject leaves the frame across camera cuts.

---

## License & Attribution

- **SuperSAM code, Plato's Key, and Molmo-3 bridge:** Apache 2.0 (see [LICENSE](LICENSE)).
- **SAM 3.1:** Subject to Meta's **SAM License** ([facebook/sam3.1](https://huggingface.co/facebook/sam3.1)).
