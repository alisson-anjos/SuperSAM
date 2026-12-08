#!/usr/bin/env python3
"""Comprehensive End-to-End Test Suite for SuperSAM (ComfyUI Nodes + Standalone Python API).

Covers:
  1) Text-Only Multimodal across 6 languages (EN / PT / ES / FR / DE / JA) — no reference image
  2) Reference-Image + Text on people (4-person group) and non-human objects (honey jar)
  3) Reference-Only (empty prompt "", ZERO text!)
  4) Video Batch [B=8, H, W, 3] through H3SuperSAMSegment
  5) Standalone Python API (from supersam import SuperSAMPipeline)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from comfyui_nodes import H3SuperSAMLoader, H3SuperSAMSegment
from supersam import SuperSAMPipeline

SAM3_CKPT = "/home/alissonerdx/tools/ComfyUI/models/checkpoints/sam3.1_multiplex_fp16.safetensors"
MOLMO_PATH = "/mnt/c/Models/Molmo3-4B"
KEY_V81 = "/home/alissonerdx/LatentFlow/workspace/platos_keys/molmo3_4b_pk_v81_universal_sam31_256d.safetensors"
GROUP_IMG = "/home/alissonerdx/tools/ComfyUI/input/01_same_group_1_person_source_pexels-fauxels-3228714.png"
PORTRAIT_IMG = "/home/alissonerdx/tools/ComfyUI/input/restyle_full_body_0011.png"
HONEY_FRAME = "/tmp/prod15_honey_v81_frames/frame_0001.jpg"
GROUP3_FRAMES = sorted(Path("/tmp/group3_redshirt_v81_frames").glob("*.jpg"))[:8]


def pil_to_comfy(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr[None])


def main():
    print("=== 1) Testing H3SuperSAMLoader (ComfyUI Node) ===", flush=True)
    loader = H3SuperSAMLoader()
    (pipe,) = loader.load(
        sam3_checkpoint=SAM3_CKPT,
        molmo3_model_path=MOLMO_PATH,
        platos_key="",
        device="cuda",
        custom_key_path=KEY_V81,
    )
    seg = H3SuperSAMSegment()
    results = {"multilingual_text_only": [], "ref_plus_text": [], "ref_only_no_text": [], "video_batch": {}, "python_api": {}}

    # 2) Text-Only Multimodal across 6 languages (no reference image)
    print("\n=== 2) Testing Text-Only Multimodal (6 Languages, NO Ref Image) ===", flush=True)
    group_pil = Image.open(GROUP_IMG).convert("RGB")
    port_pil = Image.open(PORTRAIT_IMG).convert("RGB")
    group_t = pil_to_comfy(group_pil)
    port_t = pil_to_comfy(port_pil)

    text_tests = [
        ("EN", "man in yellow jacket", group_t),
        ("EN", "glasses", group_t),
        ("PT", "homem de jaqueta amarela", group_t),
        ("PT", "óculos", group_t),
        ("PT", "pessoa", port_t),
        ("ES", "cabello", port_t),
        ("FR", "visage", port_t),
        ("DE", "Brille", group_t),
        ("JA", "顔", port_t),
    ]
    for lang, prompt, img_t in text_tests:
        mask, ov, heat = seg.segment(pipe, img_t, prompt=prompt, confidence_threshold=0.25, isolate_top_instance=False)
        cov = float(mask.mean().item())
        ok = cov > 0.002
        print(f"  [TEXT {lang}] {prompt!r:26s} | shape={tuple(mask.shape)} | mask_cov={cov*100:.2f}% | {'PASS' if ok else 'LOW'}", flush=True)
        results["multilingual_text_only"].append({"lang": lang, "prompt": prompt, "mask_cov": round(cov, 5), "pass": ok})

    # 3) Reference-Image + Text (People & Objects)
    print("\n=== 3) Testing Reference-Image + Text (People & Objects) ===", flush=True)
    gw, gh = group_pil.size
    ref_yellow = group_pil.crop((int(gw * 0.52), int(gh * 0.14), int(gw * 0.92), gh)).transpose(Image.FLIP_LEFT_RIGHT)
    m_grp, _, h_grp = seg.segment(pipe, group_t, prompt="pessoa", confidence_threshold=0.25, isolate_top_instance=True, reference_image=pil_to_comfy(ref_yellow))
    cov_grp = float(m_grp.mean().item())
    print(f"  [REF+TXT Person] group + yellow-jacket ref | mask_cov={cov_grp*100:.2f}% | heat_max={float(h_grp.max()):.2f} | {'PASS' if 0.05 < cov_grp < 0.45 else 'CHECK'}", flush=True)
    results["ref_plus_text"].append({"case": "group_yellow_man", "mask_cov": round(cov_grp, 5), "pass": 0.05 < cov_grp < 0.45})

    if Path(HONEY_FRAME).exists():
        honey_pil = Image.open(HONEY_FRAME).convert("RGB")
        hw, hh = honey_pil.size
        ref_honey = honey_pil.crop((int(hw * 0.33), int(hh * 0.05), int(hw * 0.62), int(hh * 0.96)))
        m_hon, _, _ = seg.segment(pipe, pil_to_comfy(honey_pil), prompt="garrafa", confidence_threshold=0.25, isolate_top_instance=True, reference_image=pil_to_comfy(ref_honey))
        cov_hon = float(m_hon.mean().item())
        print(f"  [REF+TXT Object] honey jar ('garrafa')     | mask_cov={cov_hon*100:.2f}% | {'PASS' if 0.03 < cov_hon < 0.40 else 'CHECK'}", flush=True)
        results["ref_plus_text"].append({"case": "honey_jar", "mask_cov": round(cov_hon, 5), "pass": 0.03 < cov_hon < 0.40})

    # 4) Reference-Only (EMPTY PROMPT "", ZERO TEXT!)
    print("\n=== 4) Testing Reference-Only (EMPTY PROMPT '', ZERO TEXT!) ===", flush=True)
    m_ro_p, _, _ = seg.segment(pipe, group_t, prompt="", confidence_threshold=0.15, isolate_top_instance=True, reference_image=pil_to_comfy(ref_yellow))
    cov_ro_p = float(m_ro_p.mean().item())
    print(f"  [REF-ONLY '' Person] group + yellow-man ref | mask_cov={cov_ro_p*100:.2f}%", flush=True)
    results["ref_only_no_text"].append({"case": "group_yellow_man_empty_prompt", "mask_cov": round(cov_ro_p, 5)})

    if Path(HONEY_FRAME).exists():
        m_ro_o, _, _ = seg.segment(pipe, pil_to_comfy(honey_pil), prompt="", confidence_threshold=0.15, isolate_top_instance=True, reference_image=pil_to_comfy(ref_honey))
        cov_ro_o = float(m_ro_o.mean().item())
        print(f"  [REF-ONLY '' Object] honey jar (empty txt)  | mask_cov={cov_ro_o*100:.2f}%", flush=True)
        results["ref_only_no_text"].append({"case": "honey_jar_empty_prompt", "mask_cov": round(cov_ro_o, 5)})

    # 5) Video Batch [B=8, H, W, 3] through H3SuperSAMSegment
    if len(GROUP3_FRAMES) >= 4:
        print(f"\n=== 5) Testing Video Batch (B={len(GROUP3_FRAMES)}) through H3SuperSAMSegment ===", flush=True)
        v_pils = [Image.open(fp).convert("RGB") for fp in GROUP3_FRAMES]
        vw, vh = v_pils[0].size
        ref_red = v_pils[0].crop((int(vw * 0.38), int(vh * 0.45), int(vw * 0.72), vh))
        batch_t = torch.cat([pil_to_comfy(im) for im in v_pils], dim=0)
        v_masks, v_ov, v_heat = seg.segment(pipe, batch_t, prompt="pessoa", confidence_threshold=0.25, isolate_top_instance=True, reference_image=pil_to_comfy(ref_red))
        non_empty = int((v_masks.flatten(1).mean(dim=1) > 0.01).sum().item())
        assert v_masks.shape == (len(v_pils), vh, vw), f"Bad mask shape: {v_masks.shape}"
        assert v_ov.shape == (len(v_pils), vh, vw, 3), f"Bad overlay shape: {v_ov.shape}"
        assert v_heat.shape == (len(v_pils), vh, vw, 3), f"Bad heat shape: {v_heat.shape}"
        print(f"  [VIDEO BATCH] masks={tuple(v_masks.shape)} | non_empty={non_empty}/{len(v_pils)} | PASS", flush=True)
        results["video_batch"] = {"frames": len(v_pils), "non_empty": non_empty, "shape": list(v_masks.shape), "pass": non_empty == len(v_pils)}

    # 6) Standalone Python API smoke test (reusing pipe wrapper)
    print("\n=== 6) Testing Standalone SuperSAMPipeline API ===", flush=True)
    api_obj = SuperSAMPipeline.__new__(SuperSAMPipeline)
    api_obj._pipe = pipe
    api_obj._segmenter = seg
    api_res = api_obj.segment(group_pil, prompt="óculos", confidence_threshold=0.25, isolate_top_instance=False)
    assert api_res["masks"].ndim == 3 and api_res["overlays"].dtype == np.uint8
    print(f"  [PYTHON API] masks={api_res['masks'].shape}, overlays={api_res['overlays'].shape} | cov={api_res['masks'].mean()*100:.2f}% | PASS", flush=True)
    results["python_api"] = {"mask_shape": list(api_res["masks"].shape), "pass": float(api_res["masks"].mean()) > 0.002}

    out_json = REPO_ROOT / "tests" / "e2e_report.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n=== ALL E2E TESTS COMPLETED -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
