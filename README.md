# SuperSAM

Training **Super SAM** with **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** using **Plato's Key**: instead of chaining two models with `(x, y)` points, a learned **Plato's Key** projects **Molmo-3 4B's internal states (L28)** straight into **SAM 3.1** in a single forward pass (zero text generation, zero coordinates), unlocking native multilingual prompts (PT/ES/FR/DE/JA), visual color/attribute reasoning, and external reference-image segmentation across crowded scenes and hard video cuts with SAM 3.1's pixel-sharp masks — and anyone can use **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** to train a specialized lightweight key (~85 MB) for their own domain or custom objects in minutes.

---

## Highlights

- **100% Pure Internal-State Communication:** Single forward pass `Molmo-3 4B (L28) -> Plato's Key + Molmo3InstanceBridge -> SAM 3.1`. Zero `molmo.generate()`, zero `(x, y)` point chaining.
- **External Reference-Image Segmentation (Re-ID) on Images & Videos:** Isolate one specific person or object in a multi-person scene, across hard camera cuts, outfit color changes, or glass reflections — a capability native SAM 3.1 does not have on its own.
- **Native Multilingual Prompts (`EN / PT / ES / FR / DE / JA`):** Segments Portuguese, Spanish, French, German, and Japanese concepts (`"homem de jaqueta amarela"`, `"óculos"`, `"xícara"`, `"frasco"`, `"顔"`) where native SAM 3.1 scores `0.00`.
- **Works Everywhere + Native ComfyUI Support:** Use as a standalone Python/PyTorch library (`from supersam import SuperSAMPipeline`) or clone directly into `ComfyUI/custom_nodes/SuperSAM` for plug-and-play ComfyUI nodes reading SAM 3.1 natively from `models/checkpoints/`.

---

## Visual Benchmarks (100% Held-Out Unseen Scenes)

| Showcase | Comparison | Key Result |
|---|---|---|
| **3-Person Group Video** (`group3_redshirt_v81_keyframes.png`) | Native SAM 3.1 Text-Only (`det=3`, `119ms`) vs **Super SAM PT `"pessoa"` + Ref (`det=1`, `245ms`)** | **120/120 frames (100%)**, `avg_score = 0.973`, isolates only the referenced person |
| **Reflective Table Coffee Cup** (`prod17_cup_v81_keyframes.png`) | Native SAM 3.1 Text-Only (`det=4`, fooled by glass reflection & vase) vs **Super SAM PT `"xícara"` + Ref (`det=1`, `267ms`)** | Isolates only the real cup, cleanly returns `det=0` when cup leaves the scene |
| **Cosmetic Bottle Pair** (`prod10_bottle_v81_keyframes.png`) | Native SAM 3.1 Text-Only (`det=2`) vs **Super SAM PT `"frasco"` + Ref (`det=1`, `277ms`)** | **96.7% detection rate**, `avg_score = 0.863`, isolates the exact bottle |
| **4-Person Group Ref-ID + Video Cross-Cut** (`v8_pure_ref_image_reid.png`) | External Flipped Reference Image (`0 pts`, `0 generate()`) | **5/5 pixel-perfect `det=1` isolation** of every person in the 4-person group + cross-cut video Re-ID (`score=0.91`) |

![3-Person Group Video Isolation](assets/group3_redshirt_v81_keyframes.png)

![Coffee Cup Reflection Rejection](assets/prod17_cup_v81_keyframes.png)

![4-Person Group External Reference Isolation](assets/v8_pure_ref_image_reid.png)

![Cosmetic Bottle Reference Isolation](assets/prod10_bottle_v81_keyframes.png)

---

## Pretrained Weights (Hugging Face)

Download weights and workflows from **[Alissonerdx/SuperSAM](https://huggingface.co/Alissonerdx/SuperSAM)**:

- `platos_keys/molmo3_4b_to_sam31_v81_universal.safetensors` — Lightweight Plato's Key + LoRA + `Molmo3InstanceBridge` (~85 MB)
- `donors/molmo3_4b_bf16.safetensors` & `donors/molmo3_4b_int8_convrot.safetensors` — Single-file Molmo-3 4B donors
- `unified/supersam_molmo3_4b_bf16.safetensors` & `unified/supersam_molmo3_4b_int8_convrot.safetensors` — All-in-one Molmo-3 + embedded Plato's Key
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

pipe = SuperSAMPipeline(
    sam3_checkpoint="/path/to/sam3.1_multiplex_fp16.safetensors",
    platos_key="/path/to/molmo3_4b_to_sam31_v81_universal.safetensors",
    molmo3_model_path="allenai/Molmo3-4B",
)
res = pipe.segment(
    images=Image.open("group.png"),
    prompt="pessoa",
    reference_image=Image.open("ref_person.png"),
)
```

### 2. ComfyUI Custom Nodes
Clone directly into `ComfyUI/custom_nodes/SuperSAM`:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/SuperSAM.git
```
Nodes available under **`SuperSAM`**:
- **`Super SAM Loader (Molmo-3 + Plato's Key → SAM 3.1)`** — selects `sam3_checkpoint` natively from `ComfyUI/models/checkpoints/`.
- **`Super SAM Segment (Image/Video + Ref Image)`** — accepts single images or video batches, any-language `prompt`, and optional `reference_image`, outputting `mask`, `overlay_image`, and `l28_attention`.

---

## Train Your Own Specialized Super SAM Key with LatentFlow

Want a Super SAM key specialized for medical imaging, industrial inspection, specific e-commerce products, or custom characters? Open `LatentFlowWorkflows/molmo3_4b_to_sam31_super_sam.json` in **[LatentFlow](https://github.com/alisson-anjos/LatentFlow)** and train a lightweight ~85 MB key on a single consumer GPU in minutes.

---

## License & Attribution

- **SuperSAM code, Plato's Key, and Molmo-3 bridge:** Apache 2.0 (see [LICENSE](LICENSE)).
- **SAM 3.1:** Subject to Meta's **SAM License** ([facebook/sam3.1](https://huggingface.co/facebook/sam3.1)).
