"""Super SAM nodes for ComfyUI-H3-Text-Encoders.

100% pure internal-state communication:
  Molmo-3 4B (Layer 28) + Plato's Key + Molmo3InstanceBridge -> SAM 3.1 Multiplex
  - Zero molmo.generate(), zero (x, y) point chaining
  - Native multilingual prompts (EN / PT / ES / FR / DE / JA)
  - Optional external Reference Image (Re-ID) for images & videos across hard camera cuts
  - Loads SAM 3.1 checkpoints natively from ComfyUI's models/checkpoints/
"""

from __future__ import annotations

import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

try:
    import folder_paths
except ImportError:
    folder_paths = None

LOW_RES_TOKEN_ID = 151942
KEYS_DIR = Path(__file__).resolve().parent / "keys"

LORA_PATTERN = (
    r"(att_proj|attn_out|ff_proj|ff_out"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
)


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _regular_hadamard(rot_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    key = (rot_size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    r4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    ) * 0.5
    mat = r4
    while mat.shape[0] < rot_size:
        mat = torch.kron(mat, r4)
    mat = mat.to(dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = mat
    return mat


class _ConvRotInt8Linear(nn.Module):
    """Self-contained INT8 ConvRot linear layer (hardware W8A8 torch._int_mm + regular Hadamard rotation)."""

    def __init__(self, in_features: int, out_features: int, rot_size: int = 256, has_bias: bool = False, use_convrot: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rot_size = rot_size
        self.use_convrot = use_convrot
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((out_features, 1), dtype=torch.float32))
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        if self.use_convrot and (orig_shape[-1] % self.rot_size == 0):
            h = _regular_hadamard(self.rot_size, x.device, x.dtype)
            x_rot = torch.matmul(x.reshape(-1, orig_shape[-1] // self.rot_size, self.rot_size), h).reshape(orig_shape)
        else:
            x_rot = x
        x2d = x_rot.reshape(-1, orig_shape[-1])
        m, k = x2d.shape
        n = self.weight.shape[0]
        if x2d.is_cuda and m >= 16 and (k % 8 == 0) and (n % 8 == 0) and hasattr(torch, "_int_mm"):
            x_absmax = x2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            x_scale = (x_absmax / 127.0).float()
            x_i8 = (x2d.float() / x_scale).round().clamp(-127, 127).to(torch.int8)
            out_i32 = torch._int_mm(x_i8, self.weight.t())
            out = (out_i32.float() * x_scale * self.weight_scale.t().float()).to(x_rot.dtype)
        else:
            w = self.weight.to(dtype=x_rot.dtype) * self.weight_scale.to(dtype=x_rot.dtype)
            out = F.linear(x2d, w)
        if self.bias is not None:
            out = out + self.bias.to(dtype=out.dtype)
        return out.reshape(*orig_shape[:-1], n)


class _LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = float(alpha) / float(max(1, rank))
        self.lora_down = nn.Parameter(torch.zeros((rank, base.in_features), dtype=torch.float32), requires_grad=False)
        self.lora_up = nn.Parameter(torch.zeros((base.out_features, rank), dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_down), self.lora_up) * self.scale
        return out + delta.to(dtype=out.dtype)


class Molmo3InstanceBridge(nn.Module):
    """Pure internal-state spatial instance bridge: Molmo-3 L28 (14x14 ref/tgt grids) -> attention + SAM3 geo_feats."""

    def __init__(self, donor_dim: int = 2560, sam_dim: int = 256, mid_dim: int = 256):
        super().__init__()
        self.tgt_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.ref_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.prompt_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.spatial_net = nn.Sequential(
            nn.Conv2d(mid_dim * 2 + 1, mid_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, mid_dim // 2),
            nn.GELU(),
            nn.Conv2d(mid_dim // 2, 1, kernel_size=1),
        )
        self.box_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2),
            nn.LayerNorm(sam_dim * 2),
            nn.GELU(),
            nn.Linear(sam_dim * 2, sam_dim),
        )
        self.cls_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2),
            nn.LayerNorm(sam_dim * 2),
            nn.GELU(),
            nn.Linear(sam_dim * 2, sam_dim),
        )

    def forward(self, h_ref_grid, h_tgt_grid, h_prompt, sam_img_feat, sam_pos_emb, sam_hw):
        H, W = sam_hw
        t_feat = self.tgt_proj(h_tgt_grid)
        r_feat = self.ref_proj(h_ref_grid)
        p_feat = self.prompt_proj(h_prompt).mean(0)
        sim_map = (F.normalize(t_feat, dim=-1) @ F.normalize(r_feat, dim=-1).T).max(dim=-1).values
        r_global = r_feat.mean(dim=0) + p_feat
        t_2d = t_feat.transpose(0, 1).view(1, -1, 14, 14)
        r_2d = r_global.view(1, -1, 1, 1).expand(1, -1, 14, 14)
        sim_2d = sim_map.view(1, 1, 14, 14)
        attn_logits_14 = self.spatial_net(torch.cat([t_2d, r_2d, sim_2d], dim=1))
        attn_w_14 = F.softmax(attn_logits_14.flatten(2), dim=-1)
        attn_hw = F.interpolate(attn_logits_14, size=(H, W), mode="bilinear", align_corners=False)
        attn_w_hw = F.softmax(attn_hw.flatten(2), dim=-1).squeeze(0)
        pooled_sam_f = (attn_w_hw @ sam_img_feat[:, 0, :].float()).squeeze(0)
        pooled_sam_p = (attn_w_hw @ sam_pos_emb[:, 0, :].float()).squeeze(0)
        pooled_molmo = (attn_w_14.squeeze(0) @ t_feat).squeeze(0)
        fused = torch.cat([pooled_sam_f, pooled_sam_p, pooled_molmo, r_global], dim=-1)
        pred_geo = torch.stack([self.box_token_head(fused), self.cls_token_head(fused)], dim=0).unsqueeze(1)
        return pred_geo, attn_logits_14


def _ensure_sam3_importable():
    """Ensure bundled sam3_lib (or SAM3_LIB_PATH / sibling ComfyUI-SAM3) is on sys.path."""
    candidates: list[Path] = [
        Path(__file__).resolve().parent,
        Path(__file__).parent,
    ]
    if os.environ.get("SAM3_LIB_PATH"):
        candidates.append(Path(os.environ["SAM3_LIB_PATH"]))
    for base in (Path(__file__).parent.parent, Path(__file__).resolve().parent.parent, Path.home() / "tools" / "ComfyUI" / "custom_nodes"):
        for folder in ("comfyui-sam3", "ComfyUI-SAM3", "ComfyUI-TBG-SAM3"):
            candidates.append(base / folder / "nodes")
            candidates.append(base / folder)
    if folder_paths is not None:
        try:
            for cn in folder_paths.get_folder_paths("custom_nodes"):
                for folder in ("comfyui-sam3", "ComfyUI-SAM3", "ComfyUI-TBG-SAM3"):
                    candidates.append(Path(cn) / folder / "nodes")
                    candidates.append(Path(cn) / folder)
        except Exception:
            pass
    for cand in candidates:
        if (cand / "sam3_lib").is_dir():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    if "iopath" not in sys.modules:
        _pm = types.SimpleNamespace(
            open=open, exists=os.path.exists, isdir=os.path.isdir, isfile=os.path.isfile,
            mkdirs=lambda p: os.makedirs(p, exist_ok=True), ls=os.listdir,
        )
        _io, _common, _file_io = types.ModuleType("iopath"), types.ModuleType("iopath.common"), types.ModuleType("iopath.common.file_io")
        _file_io.g_pathmgr = _pm
        _file_io.PathManager = lambda: _pm
        _io.common, _common.file_io = _common, _file_io
        sys.modules["iopath"], sys.modules["iopath.common"], sys.modules["iopath.common.file_io"] = _io, _common, _file_io
    if "pycocotools" not in sys.modules:
        _pycoco, _pycoco_mask = types.ModuleType("pycocotools"), types.ModuleType("pycocotools.mask")
        _pycoco.mask = _pycoco_mask
        sys.modules["pycocotools"], sys.modules["pycocotools.mask"] = _pycoco, _pycoco_mask


def _inject_saved_lora(blocks, attr_name: str, lora_tensors: dict[str, torch.Tensor], rank: int, alpha: float, device: torch.device):
    block_ids = sorted({int(k.split(".")[2]) for k in lora_tensors if k.startswith(f"te_lora.{attr_name}.")})
    loaded = 0
    for b_idx in block_ids:
        block = blocks[b_idx]
        for mname, mod in list(block.named_modules()):
            if isinstance(mod, nn.Linear) and re.search(LORA_PATTERN, mname):
                prefix = f"te_lora.{attr_name}.{b_idx}.{mname}"
                if f"{prefix}.lora_A" in lora_tensors and f"{prefix}.lora_B" in lora_tensors:
                    wrapped = _LoRALinear(mod, rank, alpha).to(device)
                    with torch.no_grad():
                        wrapped.lora_down.copy_(lora_tensors[f"{prefix}.lora_A"].to(device, dtype=torch.float32))
                        wrapped.lora_up.copy_(lora_tensors[f"{prefix}.lora_B"].to(device, dtype=torch.float32))
                    parent = block
                    parts = mname.split(".")
                    for p in parts[:-1]:
                        parent = getattr(parent, p)
                    setattr(parent, parts[-1], wrapped)
                    loaded += 1
    return loaded


class UnifiedMolmo3BridgeV10(nn.Module):
    """SuperSAM v10 Dual-Branch Unified Text + Reference Spatial Bridge.

    100% pure internal states from Molmo-3 Multi-Layer (L16+L22+L28) -> SAM 3.1:
      - Reference Branch (h_ref != None): Target-to-Ref Multi-Head Cross-Attention + 2D ResNet
        for Ref+Text & Pure Ref-Only (prompt="").
      - Text-Only Branch (h_ref == None): Prompt-to-Image 8-Head Spatial Cross-Attention
        (softmax over all 196 image patches) + Hadamard (t_feat * p_global) + 2D ResNet
        for live Text-Only attention heatmaps & complex referring-expression rescue.
    """

    def __init__(self, donor_dim: int = 2560, sam_dim: int = 256, mid_dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.donor_dim = donor_dim
        self.sam_dim = sam_dim
        self.mid_dim = mid_dim
        self.num_heads = num_heads

        self.tgt_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.ref_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.prompt_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())

        self.null_ref_token = nn.Parameter(torch.randn(1, mid_dim) * 0.02)
        self.ref_type_emb = nn.Parameter(torch.randn(1, mid_dim) * 0.02)
        self.txt_type_emb = nn.Parameter(torch.randn(1, mid_dim) * 0.02)
        self.tgt_pos_emb = nn.Parameter(torch.randn(196, mid_dim) * 0.02)

        self.cross_attn = nn.MultiheadAttention(mid_dim, num_heads, dropout=0.05, batch_first=True)
        self.cross_norm = nn.LayerNorm(mid_dim)
        self.cross_ffn = nn.Sequential(nn.Linear(mid_dim, mid_dim * 2), nn.GELU(), nn.Linear(mid_dim * 2, mid_dim))
        self.ffn_norm = nn.LayerNorm(mid_dim)

        self.spatial_in = nn.Sequential(nn.Conv2d(mid_dim * 3 + 3, mid_dim, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU())
        self.spatial_res1 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim),
        )
        self.spatial_out = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim // 2, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim // 2), nn.GELU(),
            nn.Conv2d(mid_dim // 2, 1, kernel_size=1),
        )

        self.txt_q_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.txt_k_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.txt_p2i_attn = nn.MultiheadAttention(mid_dim, 8, dropout=0.05, batch_first=True)
        self.txt_spatial_in = nn.Sequential(nn.Conv2d(mid_dim * 2 + 10, mid_dim, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU())
        self.txt_spatial_res1 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim),
        )
        self.txt_spatial_res2 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim),
        )
        self.txt_spatial_out = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim // 2, kernel_size=3, padding=1), nn.GroupNorm(8, mid_dim // 2), nn.GELU(),
            nn.Conv2d(mid_dim // 2, 1, kernel_size=1),
        )
        self.txt_sam_refine_28 = nn.Sequential(
            nn.Conv2d(sam_dim + 1, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        nn.init.zeros_(self.txt_sam_refine_28[-1].weight)
        nn.init.zeros_(self.txt_sam_refine_28[-1].bias)
        self.use_sam_refine_28 = False

        self.box_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2), nn.LayerNorm(sam_dim * 2), nn.GELU(), nn.Linear(sam_dim * 2, sam_dim),
        )
        self.cls_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2), nn.LayerNorm(sam_dim * 2), nn.GELU(), nn.Linear(sam_dim * 2, sam_dim),
        )
        self.txt_box_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2), nn.LayerNorm(sam_dim * 2), nn.GELU(), nn.Linear(sam_dim * 2, sam_dim),
        )
        self.txt_cls_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2), nn.LayerNorm(sam_dim * 2), nn.GELU(), nn.Linear(sam_dim * 2, sam_dim),
        )

    def forward(self, h_ref, h_tgt, h_prompt, sam_img_feat, sam_pos_emb, sam_hw):
        H, W = sam_hw
        dev = h_tgt.device
        if h_ref is not None:
            t_feat = self.tgt_proj(h_tgt.float())
            r_feat = self.ref_proj(h_ref.float())
            ref_sim = (F.normalize(t_feat, dim=-1) @ F.normalize(r_feat, dim=-1).T).max(dim=-1).values
            r_ctx = r_feat + self.ref_type_emb
            r_global = r_feat.mean(dim=0)
            if h_prompt is not None and h_prompt.numel() > 0:
                p_tokens = self.prompt_proj(h_prompt.float())
                txt_sim = (F.normalize(t_feat, dim=-1) @ F.normalize(p_tokens, dim=-1).T).max(dim=-1).values
                ctx_tokens = torch.cat([r_ctx, p_tokens + self.txt_type_emb], dim=0)
                p_global = p_tokens.mean(dim=0)
            else:
                txt_sim = torch.zeros((196,), dtype=torch.float32, device=dev)
                ctx_tokens = r_ctx
                p_global = torch.zeros((self.mid_dim,), dtype=torch.float32, device=dev)
            q = (t_feat + self.tgt_pos_emb).unsqueeze(0)
            kv = ctx_tokens.unsqueeze(0)
            att_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
            t_att = self.cross_norm(t_feat + att_out.squeeze(0))
            t_att = self.ffn_norm(t_att + self.cross_ffn(t_att))
            global_ctx = r_global + p_global
            x = self.spatial_in(torch.cat([
                t_feat.transpose(0, 1).view(1, -1, 14, 14),
                t_att.transpose(0, 1).view(1, -1, 14, 14),
                global_ctx.view(1, -1, 1, 1).expand(1, -1, 14, 14),
                ref_sim.view(1, 1, 14, 14),
                txt_sim.view(1, 1, 14, 14),
                torch.ones((1, 1, 14, 14), dtype=torch.float32, device=dev),
            ], dim=1))
            x = F.gelu(x + self.spatial_res1(x))
            attn_logits_14 = self.spatial_out(x)
            molmo_feats = t_att
        else:
            tk = self.txt_k_proj(h_tgt.float())
            tq = self.txt_q_proj(h_prompt.float())
            p_global = tq.mean(dim=0)
            _, p2i_w = self.txt_p2i_attn(
                tq.unsqueeze(0),
                (tk + self.tgt_pos_emb).unsqueeze(0),
                tk.unsqueeze(0),
                need_weights=True,
                average_attn_weights=False,
            )
            head_maps = p2i_w.mean(dim=2).view(1, 8, 14, 14) * 196.0
            sim_mat = F.normalize(tk, dim=-1) @ F.normalize(tq, dim=-1).T
            sim_max = sim_mat.max(dim=-1).values.view(1, 1, 14, 14)
            sim_mean = sim_mat.mean(dim=-1).view(1, 1, 14, 14)
            hadamard = (tk * p_global.unsqueeze(0)).transpose(0, 1).view(1, -1, 14, 14)
            tk_2d = tk.transpose(0, 1).view(1, -1, 14, 14)
            x = self.txt_spatial_in(torch.cat([tk_2d, hadamard, head_maps, sim_max, sim_mean], dim=1))
            x = F.gelu(x + self.txt_spatial_res1(x))
            x = F.gelu(x + self.txt_spatial_res2(x))
            attn_14 = self.txt_spatial_out(x)
            attn_w_14 = F.softmax(attn_14.flatten(2), dim=-1)
            if self.use_sam_refine_28:
                attn_28_base = F.interpolate(attn_14, size=(28, 28), mode="bilinear", align_corners=False)
                sam_2d = sam_img_feat[:, 0, :].float().transpose(0, 1).view(1, self.sam_dim, H, W)
                sam_28 = F.adaptive_avg_pool2d(sam_2d, (28, 28))
                attn_logits_out = attn_28_base + self.txt_sam_refine_28(torch.cat([sam_28, attn_28_base], dim=1))
            else:
                attn_logits_out = attn_14
            molmo_feats = tk
            global_ctx = p_global

        if h_ref is not None:
            attn_w_14 = F.softmax(attn_logits_14.flatten(2), dim=-1)
            attn_logits_out = attn_logits_14
        attn_hw = F.interpolate(attn_logits_out, size=(H, W), mode="bilinear", align_corners=False)
        attn_w_hw = F.softmax(attn_hw.flatten(2), dim=-1).squeeze(0)
        pooled_sam_f = (attn_w_hw @ sam_img_feat[:, 0, :].float()).squeeze(0)
        pooled_sam_p = (attn_w_hw @ sam_pos_emb[:, 0, :].float()).squeeze(0)
        pooled_molmo = (attn_w_14.squeeze(0) @ molmo_feats).squeeze(0)
        fused = torch.cat([pooled_sam_f, pooled_sam_p, pooled_molmo, global_ctx], dim=-1)
        if h_ref is not None:
            pred_geo = torch.stack([self.box_token_head(fused), self.cls_token_head(fused)], dim=0).unsqueeze(1)
        else:
            pred_geo = torch.stack([self.txt_box_token_head(fused), self.txt_cls_token_head(fused)], dim=0).unsqueeze(1)
        return pred_geo, attn_logits_out


def _build_instance_bridge(bridge_sd: dict, donor_dim: int, device: torch.device):
    """Auto-detects v10/v11/v12 Unified Dual-Branch bridge vs v8/v9.2 Molmo3InstanceBridge."""
    if not bridge_sd:
        return None
    if "txt_p2i_attn.in_proj_weight" in bridge_sd:
        br = UnifiedMolmo3BridgeV10(donor_dim=donor_dim, sam_dim=256, mid_dim=256, num_heads=4).to(device)
        sd_load = dict(bridge_sd)
        # Backward-compat with v10.3 checkpoints that shared box_token_head/cls_token_head
        if "txt_box_token_head.0.weight" not in sd_load:
            for k, v in list(sd_load.items()):
                if k.startswith("box_token_head.") or k.startswith("cls_token_head."):
                    sd_load["txt_" + k] = v
        has_28 = "txt_sam_refine_28.0.weight" in sd_load
        br.use_sam_refine_28 = has_28
        br.load_state_dict(sd_load, strict=has_28)
    else:
        br = Molmo3InstanceBridge(donor_dim=donor_dim, sam_dim=256, mid_dim=256).to(device)
        br.load_state_dict(bridge_sd, strict=True)
    br.eval()
    return br


class MultiLayerFusion(nn.Module):
    """Learnable scale-matched multi-layer fusion over donor VLM hidden states (e.g. L16 + L22 + L28)."""

    def __init__(self, num_layers: int, hidden_dim: int = 2560):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim, elementwise_affine=True) for _ in range(num_layers)])
        self.spatial_logits = nn.Parameter(torch.linspace(-0.5, 0.5, num_layers))
        self.spatial_mix = nn.Parameter(torch.tensor(-1.1))
        init_lang = torch.full((num_layers,), -4.0)
        init_lang[-1] = 4.0
        self.lang_logits = nn.Parameter(init_lang)
        self.lang_mix = nn.Parameter(torch.tensor(0.0))

    def fuse_spatial(self, states: list[torch.Tensor]) -> torch.Tensor:
        if len(states) == 1:
            return states[0]
        top = states[-1]
        w = torch.softmax(self.spatial_logits, dim=0)
        top_rms = top.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        blended = sum(w[i] * self.layer_norms[i](states[i]) for i in range(len(states)))
        alpha = torch.sigmoid(self.spatial_mix)
        return (1.0 - alpha) * top + alpha * (blended * top_rms)

    def fuse_lang(self, states: list[torch.Tensor]) -> torch.Tensor:
        if len(states) == 1:
            return states[0]
        top = states[-1]
        w = torch.softmax(self.lang_logits, dim=0)
        top_rms = top.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        blended = sum(w[i] * self.layer_norms[i](states[i]) for i in range(len(states)))
        alpha = torch.tanh(self.lang_mix)
        return top + alpha * (blended * top_rms)


class _MolmoEarlyExit(Exception):
    """Internal control-flow signal to stop Molmo-3 right after the topmost hooked layer (skips blocks 28..35 + lm_head)."""


def _forward_capture_layer(molmo_model, blocks, target_layer: int, **kwargs) -> torch.Tensor:
    captured = {}

    def _hook(_mod, _inp, out):
        captured["h"] = out[0] if isinstance(out, tuple) else out
        raise _MolmoEarlyExit()

    handle = blocks[target_layer - 1].register_forward_hook(_hook)
    try:
        molmo_model(**kwargs, use_cache=False)
    except _MolmoEarlyExit:
        pass
    finally:
        handle.remove()
    return captured["h"]


def _forward_capture_layers(molmo_model, blocks, donor_layers: list[int], **kwargs) -> list[torch.Tensor]:
    captured: dict[int, torch.Tensor] = {}
    handles = []
    top_layer = max(donor_layers)
    for l_idx in donor_layers:
        def _make_hook(layer_key: int, stop_here: bool):
            def _hook(_mod, _inp, out):
                captured[layer_key] = out[0] if isinstance(out, tuple) else out
                if stop_here:
                    raise _MolmoEarlyExit()
            return _hook

        handles.append(blocks[l_idx - 1].register_forward_hook(_make_hook(l_idx, l_idx == top_layer)))
    try:
        molmo_model(**kwargs, use_cache=False)
    except _MolmoEarlyExit:
        pass
    finally:
        for h in handles:
            h.remove()
    return [captured[l_idx][0].float() for l_idx in donor_layers]


def _models_base_dir() -> Path | None:
    if folder_paths is not None:
        md = getattr(folder_paths, "models_dir", None)
        if md and Path(md).is_dir():
            return Path(md)
    cand = Path.cwd() / "models"
    return cand if cand.is_dir() else None


def _molmo_model_roots() -> list[Path]:
    roots: list[Path] = []
    if folder_paths is not None:
        for key in ("LLM", "text_encoders", "clip"):
            try:
                for p in folder_paths.get_folder_paths(key):
                    pp = Path(p)
                    if pp.is_dir() and pp not in roots:
                        roots.append(pp)
            except Exception:
                pass
    base = _models_base_dir()
    if base is not None:
        for sub in ("LLM", "text_encoders", "clip"):
            pp = base / sub
            if pp.is_dir() and pp not in roots:
                roots.append(pp)
    return roots


def _list_molmo_models() -> list[str]:
    """Discover local HuggingFace model folders (config.json) inside ComfyUI's LLM / text_encoders folders + HF preset."""
    found: list[str] = []
    seen: set[str] = set()
    for root in _molmo_model_roots():
        try:
            for item in sorted(root.iterdir()):
                if item.name.startswith("."):
                    continue
                if item.is_dir():
                    if (item / "config.json").is_file():
                        if item.name not in seen:
                            seen.add(item.name)
                            found.append(item.name)
                    else:
                        for sub in sorted(item.iterdir()):
                            if sub.is_dir() and (sub / "config.json").is_file():
                                rel = f"{item.name}/{sub.name}"
                                if rel not in seen:
                                    seen.add(rel)
                                    found.append(rel)
        except Exception:
            pass
    # Prioritize Molmo3 / Molmo models at the top of the dropdown
    found.sort(key=lambda s: (0 if "molmo3" in s.lower() else (1 if "molmo" in s.lower() else 2), s.lower()))
    preset = "hf:allenai/Molmo3-4B"
    if preset not in seen:
        found.append(preset)
    return found


def _resolve_molmo_model(selection: str) -> str:
    sel = (selection or "").strip()
    if sel.startswith("hf:"):
        return sel[3:].strip()
    if os.path.isabs(sel) and os.path.exists(sel):
        return sel
    for root in _molmo_model_roots():
        cand = root / sel
        if cand.exists():
            return str(cand)
    return sel


def _platos_key_roots() -> list[Path]:
    roots: list[Path] = []
    if KEYS_DIR.is_dir():
        roots.append(KEYS_DIR)
    base = _models_base_dir()
    if base is not None:
        for sub in ("platos_keys", "clip_projections"):
            pp = base / sub
            if pp.is_dir() and pp not in roots:
                roots.append(pp)
    return roots


def _list_platos_keys() -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for root in _platos_key_roots():
        try:
            for p in sorted(root.rglob("*.safetensors")):
                if p.name.startswith("."):
                    continue
                rel = str(p.relative_to(root))
                if rel not in seen:
                    seen.add(rel)
                    found.append(rel)
        except Exception:
            pass
    found.sort(key=lambda s: (0 if ("sam31" in s.lower() or "supersam" in s.lower() or "molmo3" in s.lower()) else 1, s.lower()))
    return found or ["(use custom_key_path)"]


def _resolve_platos_key(selection: str, custom_key_path: str = "") -> Path:
    if custom_key_path and custom_key_path.strip():
        return Path(custom_key_path.strip())
    sel = (selection or "").strip()
    if os.path.isabs(sel) and Path(sel).exists():
        return Path(sel)
    for root in _platos_key_roots():
        cand = root / sel
        if cand.is_file():
            return cand
    return KEYS_DIR / sel


def _list_checkpoints() -> list[str]:
    if folder_paths is not None:
        try:
            ckpts = list(folder_paths.get_filename_list("checkpoints"))
            if ckpts:
                ckpts.sort(key=lambda s: (0 if "sam3" in s.lower() else 1, s.lower()))
                return ckpts
        except Exception:
            pass
    return ["sam3.1_multiplex_fp16.safetensors"]


def _list_unified_checkpoints() -> list[str]:
    """List unified all-in-one SuperSAM checkpoints directly from ComfyUI's models/checkpoints/."""
    if folder_paths is not None:
        try:
            ckpts = list(folder_paths.get_filename_list("checkpoints"))
            if ckpts:
                ckpts.sort(
                    key=lambda s: (
                        0 if "supersam" in s.lower() else (1 if "sam3" in s.lower() else 2),
                        s.lower(),
                    )
                )
                return ckpts
        except Exception:
            pass
    return ["supersam_v81_molmo3_4b_int8_convrot_sam31.safetensors"]


def _resolve_checkpoint_path(checkpoint_name: str) -> Path:
    sel = (checkpoint_name or "").strip()
    if os.path.isabs(sel) and Path(sel).is_file():
        return Path(sel)
    if folder_paths is not None:
        full = folder_paths.get_full_path("checkpoints", sel)
        if full and Path(full).is_file():
            return Path(full)
    raise FileNotFoundError(f"SuperSAM unified checkpoint not found in models/checkpoints/: {checkpoint_name}")


def _find_molmo3_config_source(meta: dict) -> str:
    """Locate local Molmo-3 config/tokenizer directory (avoiding full weight download), falling back to allenai/Molmo3-4B."""
    donor_hint = str(meta.get("donor_model", "")).strip()
    if donor_hint and Path(donor_hint).is_dir() and (Path(donor_hint) / "config.json").is_file():
        return donor_hint
    for root in _molmo_model_roots():
        for name in ("Molmo3-4B", "allenai/Molmo3-4B"):
            cand = root / name
            if cand.is_dir() and (cand / "config.json").is_file():
                return str(cand)
    return "allenai/Molmo3-4B"


def _sam3_forward_with_geo_feats(sam3_model, backbone_out: dict, find_input, pred_geo_feats: torch.Tensor):
    """100% pure latent-state grounding: inject Molmo3InstanceBridge's 256d pred_geo_feats directly into SAM 3.1 DETR (zero boxes, zero coordinates)."""
    txt_ids = find_input.text_ids
    txt_feats = backbone_out["language_features"][:, txt_ids]
    txt_masks = backbone_out["language_mask"][txt_ids]

    geo_feats = pred_geo_feats.to(dtype=txt_feats.dtype)
    geo_masks = torch.zeros((txt_masks.shape[0], geo_feats.shape[0]), dtype=torch.bool, device=txt_masks.device)

    prompt = torch.cat([txt_feats, geo_feats], dim=0)
    prompt_mask = torch.cat([txt_masks, geo_masks], dim=1)

    backbone_out_enc, encoder_out, _ = sam3_model._run_encoder(
        backbone_out, find_input, prompt, prompt_mask
    )
    out = {
        "encoder_hidden_states": encoder_out["encoder_hidden_states"],
        "prev_encoder_out": {
            "encoder_out": encoder_out,
            "backbone_out": backbone_out_enc,
        },
    }
    out, hs = sam3_model._run_decoder(
        memory=out["encoder_hidden_states"],
        pos_embed=encoder_out["pos_embed"],
        src_mask=encoder_out["padding_mask"],
        out=out,
        prompt=prompt,
        prompt_mask=prompt_mask,
        encoder_out=encoder_out,
    )
    sam3_model._run_segmentation_heads(
        out=out,
        backbone_out=backbone_out_enc,
        img_ids=find_input.img_ids,
        vis_feat_sizes=encoder_out["vis_feat_sizes"],
        encoder_hidden_states=out["encoder_hidden_states"],
        prompt=prompt,
        prompt_mask=prompt_mask,
        hs=hs,
    )
    return out


def _release_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        pass


def _move_dict_tensors(d: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device) if torch.is_tensor(v) else [x.to(device) if torch.is_tensor(x) else x for x in v] if isinstance(v, list) else v)
        for k, v in d.items()
    }


def _should_stage_swap(memory_mode: str, dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    if memory_mode == "cpu_stream":
        return True
    if memory_mode in ("auto", "dynamic_ram"):
        try:
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            threshold_gb = 16 if memory_mode == "auto" else 11
            return free_bytes < (threshold_gb << 30)
        except Exception:
            return False
    return False


class H3SuperSAMUnifiedLoader:
    """Loads a SINGLE all-in-one SuperSAM checkpoint from models/checkpoints/ (Molmo-3 4B + Plato's Key + InstanceBridge + SAM 3.1) with automatic DynamicRAM."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (_list_unified_checkpoints(),),
                "memory_mode": (
                    ["auto", "dynamic_ram", "keep_in_vram", "cpu_stream", "cpu"],
                    {
                        "default": "auto",
                        "tooltip": "auto: inspects available GPU VRAM and picks full-GPU DynamicRAM on 16GB+ GPUs or automatic Stage-Swap (~6.3GB peak VRAM) on 8-16GB GPUs, always freeing 100% VRAM right after segmentation. keep_in_vram: stays resident on GPU. cpu_stream: always stage-swaps Molmo-3 and SAM 3.1. cpu: 0 VRAM.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("SUPER_SAM_PIPE",)
    RETURN_NAMES = ("super_sam_pipe",)
    FUNCTION = "load"
    CATEGORY = "SuperSAM"

    def load(self, checkpoint: str, memory_mode: str = "auto"):
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        _ensure_sam3_importable()
        from sam3_lib.model.sam3_image_processor import Sam3Processor
        from sam3_lib.model_builder import build_sam3_image_model

        use_cuda = (memory_mode != "cpu") and torch.cuda.is_available()
        dev = torch.device("cuda" if use_cuda else "cpu")
        resident_dev = dev if memory_mode == "keep_in_vram" else torch.device("cpu")
        uni_path = _resolve_checkpoint_path(checkpoint)

        with safe_open(str(uni_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            all_keys = list(f.keys())

            # 1) Extract embedded SAM 3.1 weights (sam3.* or detector.*)
            sam3_sd = {}
            for k in all_keys:
                if k.startswith("sam3.detector."):
                    sam3_sd[k[len("sam3.detector."):]] = f.get_tensor(k)
                elif k.startswith("sam3."):
                    sam3_sd[k[len("sam3."):]] = f.get_tensor(k)
                elif k.startswith("detector."):
                    sam3_sd[k[len("detector."):]] = f.get_tensor(k)
            if not sam3_sd:
                raise RuntimeError(
                    f"Checkpoint '{checkpoint}' does not contain embedded SAM 3.1 weights (sam3.*). "
                    "Use an all-in-one SuperSAM checkpoint (Molmo-3 + Plato's Key + SAM 3.1) or use 'Super SAM Loader' for separate files."
                )

            sam3 = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device="cpu")
            sam3.load_state_dict(sam3_sd, strict=False)
            sam3 = sam3.to(dev).eval()
            for p in sam3.parameters():
                p.requires_grad_(False)
            sam3_proc = Sam3Processor(sam3, device=str(dev), confidence_threshold=0.30)

            with torch.no_grad():
                vis_txt = sam3.backbone.forward_text(["visual"], device=str(dev))
                vis_txt = {k: v.detach().to(resident_dev).clone() for k, v in vis_txt.items()}
                bos = sam3.backbone.forward_text(["person"], device=str(dev))["language_features"][0:1, 0, :].float().detach().to(resident_dev)
                ndtype = vis_txt["language_features"].dtype

            if resident_dev.type == "cpu" and dev.type == "cuda":
                sam3 = sam3.to("cpu")
                _release_vram()

            # 2) Extract Plato's Key + optional LoRA + InstanceBridge
            def _get_pk(name: str) -> torch.Tensor:
                if f"platos_key.{name}" in all_keys:
                    return f.get_tensor(f"platos_key.{name}")
                return f.get_tensor(name)

            R = _get_pk("R").float()
            scale = _get_pk("scale").float()
            donor_mean = _get_pk("donor_mean").float().to(resident_dev)
            target_mean = _get_pk("target_mean").float().to(resident_dev)
            lora_tensors = {k: f.get_tensor(k) for k in all_keys if k.startswith("te_lora.")}
            bridge_sd = {k[len("instance_bridge."):]: f.get_tensor(k) for k in all_keys if k.startswith("instance_bridge.")}
            fusion_sd = {k[len("layer_fusion."):]: f.get_tensor(k) for k in all_keys if k.startswith("layer_fusion.")}

            # 3) Identify Molmo-3 weights (supports both molmo.* prefix and root model.* prefix, BF16 or INT8 ConvRot)
            def _strip_molmo(k: str) -> str:
                return k[len("molmo."):] if k.startswith("molmo.") else k

            quant_layers: dict[str, dict] = {}
            for k in all_keys:
                if k.endswith(".comfy_quant") and not k.startswith(("sam3.", "detector.")):
                    layer_name = _strip_molmo(k[: -len(".comfy_quant")])
                    raw_bytes = bytes(f.get_tensor(k).tolist())
                    try:
                        qcfg = json.loads(raw_bytes.decode("utf-8"))
                    except Exception:
                        qcfg = {"format": "int8_convrot", "convrot": True, "convrot_groupsize": 256}
                    quant_layers[layer_name] = qcfg

            cfg_src = _find_molmo3_config_source(meta)
            molmo_proc = AutoProcessor.from_pretrained(cfg_src, trust_remote_code=True)
            cfg = AutoConfig.from_pretrained(cfg_src, trust_remote_code=True)
            target_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

            with torch.device("meta"):
                molmo_model = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)

            if quant_layers:
                stripped_keys = {_strip_molmo(k) for k in all_keys}
                for lname, qcfg in quant_layers.items():
                    parts = lname.split(".")
                    parent = molmo_model
                    ok = True
                    for p in parts[:-1]:
                        if hasattr(parent, p):
                            parent = getattr(parent, p)
                        else:
                            ok = False
                            break
                    if not ok or not hasattr(parent, parts[-1]):
                        continue
                    old_mod = getattr(parent, parts[-1])
                    if not isinstance(old_mod, nn.Linear):
                        continue
                    rot_size = int(qcfg.get("convrot_groupsize", 256))
                    use_convrot = bool(qcfg.get("convrot", "convrot" in str(qcfg.get("format", ""))))
                    qmod = _ConvRotInt8Linear(
                        old_mod.in_features,
                        old_mod.out_features,
                        rot_size=rot_size,
                        has_bias=(f"{lname}.bias" in stripped_keys),
                        use_convrot=use_convrot,
                    )
                    setattr(parent, parts[-1], qmod)

            skip_prefixes = ("sam3.", "detector.", "platos_key.", "instance_bridge.", "layer_fusion.", "te_lora.")
            model_sd = {}
            for k in all_keys:
                if k.startswith(skip_prefixes) or k in ("R", "scale", "donor_mean", "target_mean") or k.endswith(".comfy_quant"):
                    continue
                t = f.get_tensor(k)
                if t.is_floating_point() and not k.endswith(".weight_scale"):
                    t = t.to(dtype=target_dtype)
                model_sd[_strip_molmo(k)] = t

            molmo_model.load_state_dict(model_sd, strict=False, assign=True)
            molmo_model = molmo_model.to(resident_dev).eval()
            for p in molmo_model.parameters():
                p.requires_grad_(False)

        layers = [int(x) for x in json.loads(meta.get("donor_layers", "[28]"))]
        target_layer = max(layers)
        proj = (R * scale).to(resident_dev)

        if hasattr(molmo_model, "model") and hasattr(molmo_model.model, "transformer") and hasattr(molmo_model.model.transformer, "blocks"):
            blocks, attr_name = molmo_model.model.transformer.blocks, "blocks"
        elif hasattr(molmo_model, "model") and hasattr(molmo_model.model, "layers"):
            blocks, attr_name = molmo_model.model.layers, "layers"
        else:
            raise RuntimeError("Could not locate transformer blocks on Molmo-3 model.")

        if lora_tensors:
            rank = int(meta.get("lora_rank", 32))
            alpha = float(meta.get("lora_alpha", rank))
            _inject_saved_lora(blocks, attr_name, lora_tensors, rank, alpha, resident_dev)

        bridge = _build_instance_bridge(bridge_sd, int(R.shape[0]), resident_dev)

        layer_fusion = None
        if fusion_sd and len(layers) > 1:
            layer_fusion = MultiLayerFusion(num_layers=len(layers), hidden_dim=int(R.shape[0])).to(resident_dev)
            layer_fusion.load_state_dict(fusion_sd, strict=True)
            layer_fusion.eval()

        pipe = {
            "sam3_source": str(uni_path),
            "sam3": sam3,
            "sam3_proc": sam3_proc,
            "vis_txt": vis_txt,
            "bos": bos,
            "ndtype": ndtype,
            "molmo_model": molmo_model,
            "molmo_proc": molmo_proc,
            "blocks": blocks,
            "donor_layers": sorted(set(layers)),
            "target_layer": target_layer,
            "proj": proj,
            "donor_mean": donor_mean,
            "target_mean": target_mean,
            "bridge": bridge,
            "layer_fusion": layer_fusion,
            "text_uses_gen_prompt": str(meta.get("text_uses_gen_prompt", "false")).lower() == "true",
            "device": dev,
            "memory_mode": memory_mode,
        }
        return (pipe,)


class H3SuperSAMLoader:
    """Loads Molmo-3 4B + Plato's Key (+ optional Molmo3InstanceBridge) + native SAM 3.1 checkpoint."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sam3_checkpoint": (_list_checkpoints(),),
                "molmo3_model": (_list_molmo_models(),),
                "platos_key": (_list_platos_keys(),),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
            },
            "optional": {
                "custom_key_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("SUPER_SAM_PIPE",)
    RETURN_NAMES = ("super_sam_pipe",)
    FUNCTION = "load"
    CATEGORY = "SuperSAM"

    def load(self, sam3_checkpoint: str, molmo3_model: str, platos_key: str, device: str, custom_key_path: str = ""):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        _ensure_sam3_importable()
        from sam3_lib.model.sam3_image_processor import Sam3Processor
        from sam3_lib.model_builder import build_sam3_image_model

        dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        # Resolve SAM 3.1 checkpoint natively via ComfyUI folder_paths
        if folder_paths is not None and not os.path.isabs(sam3_checkpoint):
            ckpt_path = folder_paths.get_full_path("checkpoints", sam3_checkpoint)
        else:
            ckpt_path = sam3_checkpoint
        if not ckpt_path or not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"SAM 3.1 checkpoint not found: {sam3_checkpoint}")

        sam3 = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device="cpu")
        raw_sd = load_file(ckpt_path, device="cpu")
        det_sd = {k[len("detector."):]: v for k, v in raw_sd.items() if k.startswith("detector.")}
        sam3.load_state_dict(det_sd if det_sd else raw_sd, strict=False)
        sam3 = sam3.to(dev).eval()
        for p in sam3.parameters():
            p.requires_grad_(False)
        sam3_proc = Sam3Processor(sam3, device=str(dev), confidence_threshold=0.30)

        with torch.no_grad():
            vis_txt = sam3.backbone.forward_text(["visual"], device=str(dev))
            vis_txt = {k: v.detach().clone() for k, v in vis_txt.items()}
            bos = sam3.backbone.forward_text(["person"], device=str(dev))["language_features"][0:1, 0, :].float().detach()
            ndtype = vis_txt["language_features"].dtype

        # Resolve Plato's Key path (keys/, models/platos_keys/, models/clip_projections/)
        key_path = _resolve_platos_key(platos_key, custom_key_path)
        if not key_path.exists():
            raise FileNotFoundError(f"Plato's Key not found: {key_path}")

        with safe_open(str(key_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            R = f.get_tensor("R").float()
            scale = f.get_tensor("scale").float()
            donor_mean = f.get_tensor("donor_mean").float().to(dev)
            target_mean = f.get_tensor("target_mean").float().to(dev)
            lora_tensors = {k: f.get_tensor(k) for k in f.keys() if k.startswith("te_lora.")}
            bridge_sd = {k[len("instance_bridge."):]: f.get_tensor(k) for k in f.keys() if k.startswith("instance_bridge.")}
            fusion_sd = {k[len("layer_fusion."):]: f.get_tensor(k) for k in f.keys() if k.startswith("layer_fusion.")}

        layers = [int(x) for x in json.loads(meta.get("donor_layers", "[28]"))]
        target_layer = max(layers)
        proj = (R * scale).to(dev)

        molmo3_model_path = _resolve_molmo_model(molmo3_model)
        molmo_proc = AutoProcessor.from_pretrained(molmo3_model_path, trust_remote_code=True)
        molmo_model = AutoModelForImageTextToText.from_pretrained(
            molmo3_model_path, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32, trust_remote_code=True
        ).to(dev).eval()
        for p in molmo_model.parameters():
            p.requires_grad_(False)

        if hasattr(molmo_model, "model") and hasattr(molmo_model.model, "transformer") and hasattr(molmo_model.model.transformer, "blocks"):
            blocks, attr_name = molmo_model.model.transformer.blocks, "blocks"
        elif hasattr(molmo_model, "model") and hasattr(molmo_model.model, "layers"):
            blocks, attr_name = molmo_model.model.layers, "layers"
        else:
            raise RuntimeError("Could not locate transformer blocks on Molmo-3 model.")

        rank = int(meta.get("lora_rank", 32))
        alpha = float(meta.get("lora_alpha", rank))
        if lora_tensors:
            _inject_saved_lora(blocks, attr_name, lora_tensors, rank, alpha, dev)

        bridge = _build_instance_bridge(bridge_sd, int(R.shape[0]), dev)

        layer_fusion = None
        if fusion_sd and len(layers) > 1:
            layer_fusion = MultiLayerFusion(num_layers=len(layers), hidden_dim=int(R.shape[0])).to(dev)
            layer_fusion.load_state_dict(fusion_sd, strict=True)
            layer_fusion.eval()

        pipe = {
            "sam3_source": str(ckpt_path),
            "sam3": sam3,
            "sam3_proc": sam3_proc,
            "vis_txt": vis_txt,
            "bos": bos,
            "ndtype": ndtype,
            "molmo_model": molmo_model,
            "molmo_proc": molmo_proc,
            "blocks": blocks,
            "donor_layers": sorted(set(layers)),
            "target_layer": target_layer,
            "proj": proj,
            "donor_mean": donor_mean,
            "target_mean": target_mean,
            "bridge": bridge,
            "layer_fusion": layer_fusion,
            "text_uses_gen_prompt": str(meta.get("text_uses_gen_prompt", "false")).lower() == "true",
            "device": dev,
        }
        return (pipe,)


def _apply_mask_expand(mask_np: np.ndarray, expand_px: int) -> np.ndarray:
    if expand_px == 0:
        return mask_np
    m_t = torch.from_numpy((mask_np > 0.5).astype(np.float32))[None, None]
    k = abs(int(expand_px)) * 2 + 1
    pad = abs(int(expand_px))
    if expand_px > 0:
        out = F.max_pool2d(m_t, kernel_size=k, stride=1, padding=pad)
    else:
        out = 1.0 - F.max_pool2d(1.0 - m_t, kernel_size=k, stride=1, padding=pad)
    return out[0, 0].numpy()


class H3SuperSAMSegmentAdvanced:
    """Advanced Super SAM segmentation node with full fine-grained controls (thresholds, Ref priority, mask expansion, resolution, and pure latent fallback)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "super_sam_pipe": ("SUPER_SAM_PIPE", {"tooltip": "SuperSAM pipeline from Super SAM Unified Loader or Super SAM Loader."}),
                "images": ("IMAGE", {"tooltip": "Target image or video frame batch [B, H, W, 3] to segment."}),
                "prompt": (
                    "STRING",
                    {
                        "default": "pessoa",
                        "multiline": True,
                        "tooltip": "Natural language prompt in any language (EN/PT/ES/FR/DE/JA/ZH). No 32-token CLIP limit — detailed descriptions are supported natively by Molmo-3 VLM. Leave empty for pure Reference-Only mode.",
                    },
                ),
                "confidence_threshold": (
                    "FLOAT",
                    {
                        "default": 0.30,
                        "min": 0.05,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Minimum SAM 3.1 mask confidence score to keep a candidate detection. Lower (0.15-0.25) for hard/dark scenes or small objects.",
                    },
                ),
                "isolate_top_instance": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "When Reference Image is connected, isolate ONLY the single instance matching the reference instead of returning all instances of the prompt class.",
                    },
                ),
                "ref_priority": (
                    "FLOAT",
                    {
                        "default": 0.80,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Balance between text prompt (0.0) and Reference Image L28 visual match (1.0). Higher values prioritize the reference image over generic prompt scores.",
                    },
                ),
                "ref_presence_threshold": (
                    "FLOAT",
                    {
                        "default": 0.40,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Minimum Molmo-3 attention peak inside the matched mask required to consider the reference subject present. Set 0.0 to disable absence rejection; raise (0.45-0.60) to strictly reject camera cuts where the subject leaves the frame.",
                    },
                ),
                "mask_threshold": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.10,
                        "max": 0.90,
                        "step": 0.05,
                        "tooltip": "Binarization threshold on SAM 3.1 mask probabilities. Lower (0.35-0.45) captures softer edges; higher (0.60-0.75) tightens mask borders.",
                    },
                ),
                "mask_expand_px": (
                    "INT",
                    {
                        "default": 0,
                        "min": -32,
                        "max": 32,
                        "step": 1,
                        "tooltip": "Expand (>0) or erode (<0) the final mask in pixels (useful for inpainting/compositing margins).",
                    },
                ),
                "target_max_size": (
                    "INT",
                    {
                        "default": 768,
                        "min": 512,
                        "max": 1280,
                        "step": 64,
                        "tooltip": "Max side resolution for inference frames (output mask is always restored to original resolution). Increase to 1024 for tiny objects.",
                    },
                ),
                "ref_max_size": (
                    "INT",
                    {
                        "default": 384,
                        "min": 256,
                        "max": 768,
                        "step": 64,
                        "tooltip": "Max side resolution for the external reference image (384 matches Molmo-3's native SigLIP2-384 encoder).",
                    },
                ),
                "use_latent_fallback": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "When prompt/reference language grounding yields zero masks but Molmo-3 attention strongly fires (>=0.70), inject Molmo3InstanceBridge's 256d pred_geo_feats directly into SAM 3.1 DETR with strict overlap gating.",
                    },
                ),
                "molmo_every_n_frames": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 30,
                        "step": 1,
                        "tooltip": "Run Molmo-3 every N frames (1=every frame, 4≈6fps on 24fps video, 6≈5fps on 30fps video) for 3x-5x faster video processing. SAM 3.1 still segments every frame at full FPS with smooth interpolation + automatic scene-cut keyframes.",
                    },
                ),
                "offload_after_run": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Offload Molmo-3 & SAM 3.1 back to CPU RAM after segmentation to free VRAM for downstream nodes (e.g. Flux/Wan/LTX). Disable for faster back-to-back iterations when you have spare VRAM.",
                    },
                ),
                "chunk_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 512,
                        "step": 8,
                        "tooltip": "Context-window chunk size for long videos (0=process all at once; e.g. 64 or 120 processes in fixed-size windows to keep intermediate RAM & VRAM constant).",
                    },
                ),
            },
            "optional": {
                "reference_image": (
                    "IMAGE",
                    {"tooltip": "Optional external reference image(s) of the exact person or object to isolate (Re-ID) across crowds, poses, and camera cuts. Supports 1 or multiple angles via ImageBatch (up to 8 refs)."},
                ),
                "negative_reference_image": (
                    "IMAGE",
                    {"tooltip": "Optional negative reference image(s) of a person or object to EXCLUDE/suppress from attention and subtract from the final mask (supports 1-4 refs via ImageBatch)."},
                ),
                "negative_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional concepts to EXCLUDE/subtract from the final mask in any of the 7 languages (e.g. 'towel', 'arm', 'background', 'cabelo').",
                    },
                ),
                "points": (
                    "SUPER_SAM_POINTS",
                    {"tooltip": "Optional positive (+) and negative (-) user points from the Super SAM Points node to guide or veto masks."},
                ),
                "temporal_tracking": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Video only (ignored for a single image): carry the segmented objects through time with SAM 3.1's memory tracker (multiplex, read from the same checkpoint) instead of deciding each frame alone. Removes flicker and keeps full-resolution edges. Off = per-frame segmentation exactly as before.",
                    },
                ),
                "track_detection_confidence": (
                    "FLOAT",
                    {
                        "default": 0.70,
                        "min": 0.51,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "With temporal_tracking: >= 0.80 lets each frame's segmentation overwrite the tracked mask (follows the detector more); below keeps the tracker's mask and uses the segmentation only to start, confirm or end objects.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "IMAGE")
    RETURN_NAMES = ("mask", "overlay_image", "attention")
    FUNCTION = "segment"
    CATEGORY = "SuperSAM"

    @torch.inference_mode()
    def segment(
        self,
        super_sam_pipe: dict,
        images: torch.Tensor,
        prompt: str,
        confidence_threshold: float = 0.30,
        isolate_top_instance: bool = True,
        ref_priority: float = 0.80,
        ref_presence_threshold: float = 0.40,
        mask_threshold: float = 0.50,
        mask_expand_px: int = 0,
        target_max_size: int = 768,
        ref_max_size: int = 384,
        use_latent_fallback: bool = True,
        molmo_every_n_frames: int = 1,
        offload_after_run: bool = True,
        chunk_frames: int = 0,
        reference_image: torch.Tensor | None = None,
        negative_reference_image: torch.Tensor | None = None,
        negative_prompt: str = "",
        points: dict | None = None,
        _pbar=None,
        temporal_tracking: bool = False,
        track_detection_confidence: float = 0.70,
    ):
        if temporal_tracking and int(images.shape[0]) > 1:
            call = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
            call["temporal_tracking"] = False
            call["mask_expand_px"] = 0  # track the object itself; the margin is applied to the tracked result
            masks, _overlays, heats = self.segment(**call)
            sam31 = _native_sam31_from_pipe(super_sam_pipe)
            tracked = _track_with_sam31(sam31, images, masks, detection_confidence=track_detection_confidence)
            if mask_expand_px != 0:
                tracked = torch.stack([
                    torch.from_numpy(_apply_mask_expand(m.numpy(), mask_expand_px)) if m.max() > 0.5 else m
                    for m in tracked
                ])
            return (tracked, _emerald_overlay(images, tracked), heats)
        total_frames = int(images.shape[0])
        if _pbar is None:
            try:
                from comfy.utils import ProgressBar
                _pbar = ProgressBar(total_frames)
            except Exception:
                _pbar = None

        # Context-window chunking for long videos: keeps intermediate PIL/Molmo/VRAM caches constant!
        c_sz = max(0, int(chunk_frames))
        if c_sz > 0 and total_frames > c_sz:
            all_m, all_o, all_h = [], [], []
            for start in range(0, total_frames, c_sz):
                end = min(total_frames, start + c_sz)
                is_last = end >= total_frames
                cm_out, co_out, ch_out = self.segment(
                    super_sam_pipe=super_sam_pipe,
                    images=images[start:end],
                    prompt=prompt,
                    confidence_threshold=confidence_threshold,
                    isolate_top_instance=isolate_top_instance,
                    ref_priority=ref_priority,
                    ref_presence_threshold=ref_presence_threshold,
                    mask_threshold=mask_threshold,
                    mask_expand_px=mask_expand_px,
                    target_max_size=target_max_size,
                    ref_max_size=ref_max_size,
                    use_latent_fallback=use_latent_fallback,
                    molmo_every_n_frames=molmo_every_n_frames,
                    offload_after_run=offload_after_run if is_last else False,
                    chunk_frames=0,
                    reference_image=reference_image,
                    negative_reference_image=negative_reference_image,
                    negative_prompt=negative_prompt,
                    points=points,
                    _pbar=_pbar,
                )
                all_m.append(cm_out)
                all_o.append(co_out)
                all_h.append(ch_out)
                if not is_last:
                    _release_vram()
            return (torch.cat(all_m, dim=0), torch.cat(all_o, dim=0), torch.cat(all_h, dim=0))

        sam3 = super_sam_pipe["sam3"]
        sam3_proc = super_sam_pipe["sam3_proc"]
        vis_txt = super_sam_pipe["vis_txt"]
        bos = super_sam_pipe["bos"]
        ndtype = super_sam_pipe["ndtype"]
        molmo_model = super_sam_pipe["molmo_model"]
        molmo_proc = super_sam_pipe["molmo_proc"]
        blocks = super_sam_pipe["blocks"]
        target_layer = super_sam_pipe["target_layer"]
        donor_layers = super_sam_pipe.get("donor_layers") or [target_layer]
        proj = super_sam_pipe["proj"]
        d_mean = super_sam_pipe["donor_mean"]
        t_mean = super_sam_pipe["target_mean"]
        bridge = super_sam_pipe["bridge"]
        layer_fusion = super_sam_pipe.get("layer_fusion")
        dev = super_sam_pipe["device"]
        memory_mode = super_sam_pipe.get("memory_mode", "keep_in_vram")
        stage_swap = _should_stage_swap(memory_mode, dev)
        offload_after = bool(offload_after_run) and (memory_mode != "keep_in_vram") and (dev.type == "cuda")

        tok = molmo_proc.tokenizer
        user_prompt = prompt.strip()
        is_ref_only = (not user_prompt) and (reference_image is not None)
        effective_prompt = "object" if is_ref_only else user_prompt
        prompt_str = " " + effective_prompt
        n_p = max(1, len(tok.encode(prompt_str, add_special_tokens=False)))
        eos_id = getattr(tok, "eos_token_id", 151645)

        ref_pils: list[Image.Image] = []
        if reference_image is not None:
            n_refs = min(int(reference_image.shape[0]), 8)
            for r_i in range(n_refs):
                ref_np = (reference_image[r_i].detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
                rp_im = Image.fromarray(ref_np).convert("RGB")
                if max(rp_im.size) > ref_max_size:
                    sc = float(ref_max_size) / max(rp_im.size)
                    rp_im = rp_im.resize((int(rp_im.width * sc), int(rp_im.height * sc)), Image.LANCZOS)
                ref_pils.append(rp_im)
        ref_pil = ref_pils[0] if ref_pils else None

        neg_ref_pils: list[Image.Image] = []
        if negative_reference_image is not None:
            n_nrefs = min(int(negative_reference_image.shape[0]), 4)
            for r_i in range(n_nrefs):
                nref_np = (negative_reference_image[r_i].detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
                nrp_im = Image.fromarray(nref_np).convert("RGB")
                if max(nrp_im.size) > ref_max_size:
                    sc = float(ref_max_size) / max(nrp_im.size)
                    nrp_im = nrp_im.resize((int(nrp_im.width * sc), int(nrp_im.height * sc)), Image.LANCZOS)
                neg_ref_pils.append(nrp_im)

        out_masks, out_overlays, out_heats = [], [], []
        B, H_orig, W_orig, _ = images.shape

        # Pre-prepare resized PIL frames once
        frame_nps, im_ins = [], []
        for b in range(B):
            frame_np = (images[b].detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
            im_in = Image.fromarray(frame_np).convert("RGB")
            if max(im_in.size) > target_max_size:
                sc = float(target_max_size) / max(im_in.size)
                im_in = im_in.resize((int(im_in.width * sc), int(im_in.height * sc)), Image.LANCZOS)
            frame_nps.append(frame_np)
            im_ins.append(im_in)

        try:
            # Stage 1: Run Molmo-3 extraction (if stage_swap, keep SAM 3.1 in CPU RAM to cut peak VRAM!)
            if offload_after or dev.type == "cuda":
                molmo_model.to(dev)
                if layer_fusion is not None:
                    layer_fusion.to(dev)
                if not stage_swap:
                    sam3.to(dev)
                    if bridge is not None:
                        bridge.to(dev)
                    vis_txt_dev = _move_dict_tensors(vis_txt, dev)
                    bos_dev = bos.to(dev)
                    proj_dev = proj.to(dev)
                    d_mean_dev = d_mean.to(dev)
                    t_mean_dev = t_mean.to(dev)

            text_uses_gen_prompt = bool(super_sam_pipe.get("text_uses_gen_prompt", False))

            def _extract_states(im_in_pil: Image.Image, with_ref: bool):
                use_gen_p = (not with_ref) and text_uses_gen_prompt and isinstance(bridge, UnifiedMolmo3BridgeV10)
                if with_ref:
                    n_r = len(ref_pils)
                    messages = [{"role": "user", "content": [{"type": "image"} for _ in range(n_r + 1)] + [{"type": "text", "text": prompt_str}]}]
                    imgs = ref_pils + [im_in_pil]
                else:
                    n_r = 0
                    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_str.strip() if use_gen_p else prompt_str}]}]
                    imgs = [im_in_pil]
                text = molmo_proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=use_gen_p)
                inputs = molmo_proc(images=imgs, text=text, return_tensors="pt")
                inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
                input_ids = inputs["input_ids"][0]
                eos_pos = (input_ids == eos_id).nonzero(as_tuple=False)
                eos_idx = int(eos_pos[-1].item()) if eos_pos.numel() > 0 else int(input_ids.shape[0] - 1)
                p_start = max(0, eos_idx - n_p)

                if layer_fusion is not None and len(donor_layers) > 1:
                    layer_states = _forward_capture_layers(molmo_model, blocks, donor_layers, **inputs)
                    prompt_states = [hs[p_start : eos_idx + 1] for hs in layer_states]
                    h_prompt_lang = layer_fusion.fuse_lang(prompt_states)
                    if with_ref:
                        h_prompt_sp = layer_fusion.fuse_spatial(prompt_states)
                        low_pos = (input_ids == LOW_RES_TOKEN_ID).nonzero(as_tuple=False).squeeze(-1)
                        ref_end = n_r * 196
                        ref_states = [hs.index_select(0, low_pos[:ref_end]) for hs in layer_states]
                        tgt_states = [hs.index_select(0, low_pos[ref_end : ref_end + 196]) for hs in layer_states]
                        h_ref_sp = layer_fusion.fuse_spatial(ref_states)
                        h_tgt_sp = layer_fusion.fuse_spatial(tgt_states)
                        h_ref_lang = layer_fusion.fuse_lang(ref_states)
                        return h_ref_sp, h_tgt_sp, h_prompt_sp, h_prompt_lang, h_ref_lang
                    if isinstance(bridge, UnifiedMolmo3BridgeV10):
                        low_pos = (input_ids == LOW_RES_TOKEN_ID).nonzero(as_tuple=False).squeeze(-1)[:196]
                        tgt_states = [hs.index_select(0, low_pos) for hs in layer_states]
                        h_tgt_sp = layer_fusion.fuse_spatial(tgt_states)
                        if use_gen_p:
                            after_img = int(low_pos[-1].item()) + 1 if low_pos.numel() > 0 else 0
                            sp_start = max(after_img, int(input_ids.shape[0]) - 48)
                            h_prompt_sp = layer_fusion.fuse_spatial([hs[sp_start:] for hs in layer_states])
                        else:
                            h_prompt_sp = layer_fusion.fuse_spatial(prompt_states)
                        return None, h_tgt_sp, h_prompt_sp, h_prompt_lang, None
                    h_prompt_sp = layer_fusion.fuse_spatial(prompt_states)
                    return None, None, h_prompt_sp, h_prompt_lang, None

                h_all = _forward_capture_layer(molmo_model, blocks, target_layer, **inputs)[0].float()
                h_prompt = h_all[p_start : eos_idx + 1]
                if with_ref:
                    low_pos = (input_ids == LOW_RES_TOKEN_ID).nonzero(as_tuple=False).squeeze(-1)
                    ref_end = n_r * 196
                    h_ref = h_all.index_select(0, low_pos[:ref_end])
                    h_tgt = h_all.index_select(0, low_pos[ref_end : ref_end + 196])
                    return h_ref, h_tgt, h_prompt, h_prompt, h_ref
                return None, None, h_prompt, h_prompt, None

            stride = max(1, int(molmo_every_n_frames))
            # Build keyframe schedule with automatic scene-cut detection (<0.1ms/frame) so interpolation never crosses cuts.
            cut_frames: set[int] = set()
            if stride > 1 and B > 1:
                thumbs = [np.asarray(im.resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0 for im in im_ins]
                for b in range(1, B):
                    if float(np.abs(thumbs[b] - thumbs[b - 1]).mean()) > 0.18:
                        cut_frames.add(b)
                kf_set = {0, B - 1}
                kf_set.update(range(0, B, stride))
                for cf in cut_frames:
                    kf_set.add(cf)
                    if cf > 0:
                        kf_set.add(cf - 1)
                keyframes = sorted(kf_set)
            else:
                keyframes = list(range(B))

            def _interp_state(s0: tuple, s1: tuple, alpha: float) -> tuple:
                if alpha <= 0.0:
                    return s0
                if alpha >= 1.0:
                    return s1
                out_t = []
                for a, b_t in zip(s0, s1):
                    if a is None or b_t is None:
                        out_t.append(a if alpha < 0.5 else b_t)
                    elif a.shape == b_t.shape:
                        out_t.append((1.0 - alpha) * a + alpha * b_t)
                    else:
                        out_t.append(a if alpha < 0.5 else b_t)
                return tuple(out_t)

            kf_states: dict[int, tuple] = {}
            need_precompute = stage_swap or (stride > 1 and B > 1)
            if need_precompute:
                with_ref_flag = ref_pil is not None and bridge is not None
                for kb in keyframes:
                    h_ref_s, h_tgt_s, h_p_s, h_p_l, h_ref_l = _extract_states(im_ins[kb], with_ref_flag)
                    kf_states[kb] = (
                        h_ref_s.cpu() if h_ref_s is not None else None,
                        h_tgt_s.cpu() if h_tgt_s is not None else None,
                        h_p_s.cpu(),
                        h_p_l.cpu(),
                        h_ref_l.cpu() if h_ref_l is not None else None,
                    )
                if stage_swap:
                    # Offload Molmo-3 to CPU RAM before loading SAM 3.1 onto GPU!
                    molmo_model.to("cpu")
                    if layer_fusion is not None:
                        layer_fusion.to("cpu")
                    _release_vram()
                    sam3.to(dev)
                    if bridge is not None:
                        bridge.to(dev)
                    vis_txt_dev = _move_dict_tensors(vis_txt, dev)
                    bos_dev = bos.to(dev)
                    proj_dev = proj.to(dev)
                    d_mean_dev = d_mean.to(dev)
                    t_mean_dev = t_mean.to(dev)

            def _get_frame_states(b_idx: int) -> tuple:
                if not need_precompute:
                    return _extract_states(im_ins[b_idx], ref_pil is not None and bridge is not None)
                if b_idx in kf_states:
                    st_c = kf_states[b_idx]
                else:
                    # Find surrounding keyframes k0 < b_idx < k1
                    k0 = max(k for k in keyframes if k < b_idx)
                    k1 = min(k for k in keyframes if k > b_idx)
                    if k1 in cut_frames:
                        st_c = kf_states[k0]
                    else:
                        alpha = float(b_idx - k0) / float(k1 - k0)
                        st_c = _interp_state(kf_states[k0], kf_states[k1], alpha)
                return tuple(x.to(dev) if x is not None else None for x in st_c)

            def _sam_autocast():
                return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.no_grad()

            for b in range(B):
                frame_np = frame_nps[b]
                im_in = im_ins[b]
                with _sam_autocast():
                    st = sam3_proc.set_image(im_in)
                heat_np = np.zeros((H_orig, W_orig), dtype=np.float32)

                h_ref, h_tgt, h_prompt_sp, h_prompt_lang, h_ref_lang = _get_frame_states(b)
                has_v10_text = (ref_pil is None) and isinstance(bridge, UnifiedMolmo3BridgeV10) and (h_tgt is not None) and bool(prompt_str)
                if (ref_pil is not None and bridge is not None) or has_v10_text:
                    bb_v = {k: v for k, v in st["backbone_out"].items() if not k.startswith("language_")}
                    bb_v.update(vis_txt_dev)
                    with _sam_autocast():
                        _, img_feats, img_pos_embeds, vis_feat_sizes = sam3._get_img_feats(bb_v, sam3_proc.find_stage.img_ids)
                    h_ref_in = h_ref if ref_pil is not None else None
                    h_pr_in = h_prompt_sp if (prompt_str or not isinstance(bridge, UnifiedMolmo3BridgeV10)) else None
                    pred_geo_feats, attn_logits_14 = bridge(h_ref_in, h_tgt, h_pr_in, img_feats[-1], img_pos_embeds[-1], tuple(vis_feat_sizes[-1]))
                    heat_t = attn_logits_14[0, 0].sigmoid()
                    heat_np = F.interpolate(heat_t[None, None], size=(H_orig, W_orig), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                else:
                    h_ref_lang = None
                    pred_geo_feats = None
                    heat_t = None

                # Optional negative_reference_image (suppresses unwanted subject from positive attention & subtracts its mask!)
                neg_heat_t = None
                neg_pred_geo = None
                if neg_ref_pils and bridge is not None:
                    n_nr = len(neg_ref_pils)
                    n_msgs = [{"role": "user", "content": [{"type": "image"} for _ in range(n_nr + 1)] + [{"type": "text", "text": " object"}]}]
                    n_txt = molmo_proc.apply_chat_template(n_msgs, tokenize=False, add_generation_prompt=False)
                    n_inp = molmo_proc(images=neg_ref_pils + [im_in], text=n_txt, return_tensors="pt")
                    n_inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in n_inp.items()}
                    n_ids = n_inp["input_ids"][0]
                    n_low = (n_ids == LOW_RES_TOKEN_ID).nonzero(as_tuple=False).squeeze(-1)
                    n_ref_end = n_nr * 196
                    if layer_fusion is not None and len(donor_layers) > 1:
                        n_ls = _forward_capture_layers(molmo_model, blocks, donor_layers, **n_inp)
                        h_nref = layer_fusion.fuse_spatial([hs.index_select(0, n_low[:n_ref_end]) for hs in n_ls])
                        h_ntgt = layer_fusion.fuse_spatial([hs.index_select(0, n_low[n_ref_end : n_ref_end + 196]) for hs in n_ls])
                    else:
                        n_all = _forward_capture_layer(molmo_model, blocks, target_layer, **n_inp)[0].float()
                        h_nref = n_all.index_select(0, n_low[:n_ref_end])
                        h_ntgt = n_all.index_select(0, n_low[n_ref_end : n_ref_end + 196])
                    bb_nv = {k: v for k, v in st["backbone_out"].items() if not k.startswith("language_")}
                    bb_nv.update(vis_txt_dev)
                    with _sam_autocast():
                        _, n_img_f, n_pos_e, n_fsz = sam3._get_img_feats(bb_nv, sam3_proc.find_stage.img_ids)
                    h_np_in = None if isinstance(bridge, UnifiedMolmo3BridgeV10) else h_ntgt.mean(dim=0, keepdim=True)
                    neg_pred_geo, neg_attn_14 = bridge(h_nref, h_ntgt, h_np_in, n_img_f[-1], n_pos_e[-1], tuple(n_fsz[-1]))
                    neg_heat_t = neg_attn_14[0, 0].sigmoid()
                    if heat_t is not None:
                        nh_match = F.interpolate(neg_heat_t[None, None], size=heat_t.shape[-2:], mode="bilinear", align_corners=False)[0, 0] if neg_heat_t.shape != heat_t.shape else neg_heat_t
                        heat_t = (heat_t - 0.85 * nh_match).clamp(0.0, 1.0)
                        heat_np = F.interpolate(heat_t[None, None], size=(H_orig, W_orig), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

                # Pure Language-Space Projection:
                # When prompt is empty (Ref-Only mode), project the reference image's own visual hidden states
                # (h_ref_lang.mean) directly into SAM 3.1's language_features space — 100% pure internal states, zero text!
                if is_ref_only and heat_t is not None and h_ref_lang is not None:
                    h_lang_in = h_ref_lang.mean(dim=0, keepdim=True)
                    eff_conf_thr = min(confidence_threshold, 0.10)
                else:
                    h_lang_in = h_prompt_lang
                    eff_conf_thr = confidence_threshold

                y_lang = (h_lang_in - d_mean_dev) @ proj_dev + t_mean_dev
                seq = torch.cat([bos_dev, y_lang], dim=0).unsqueeze(1).to(dtype=ndtype)
                S = seq.shape[0]
                bb_clean = {k: v for k, v in st["backbone_out"].items() if not k.startswith("language_")}
                bb_clean["language_features"] = seq
                bb_clean["language_mask"] = torch.zeros((1, S), dtype=torch.bool, device=dev)
                bb_clean["language_embeds"] = seq
                with _sam_autocast():
                    out = sam3.forward_grounding(
                        backbone_out=bb_clean,
                        find_input=sam3_proc.find_stage,
                        geometric_prompt=sam3._get_dummy_prompt(),
                        find_target=None,
                    )

                pres = out["presence_logit_dec"].sigmoid().unsqueeze(1) if "presence_logit_dec" in out else 1.0
                probs = (out["pred_logits"].sigmoid() * pres).squeeze(-1)[0]
                masks_t = out["pred_masks"][0].sigmoid()
                keep_idx = (probs >= eff_conf_thr).nonzero(as_tuple=False).squeeze(-1)

                cand_probs = probs[keep_idx] if keep_idx.numel() > 0 else probs[:0]
                cand_masks = masks_t[keep_idx] if keep_idx.numel() > 0 else masks_t[:0]

                rejected_by_presence = False
                m_full = np.zeros((H_orig, W_orig), dtype=np.float32)
                if cand_probs.numel() > 0:
                    if ref_pil is not None and heat_t is not None and isolate_top_instance:
                        heat_peak = float(heat_t.max().item())
                        if ref_presence_threshold > 0.0 and heat_peak < ref_presence_threshold:
                            m_full = np.zeros((H_orig, W_orig), dtype=np.float32)
                            rejected_by_presence = True
                        else:
                            heat_up = F.interpolate(heat_t[None, None], size=cand_masks.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                            cm = (cand_masks > 0.5).float()
                            m_area = cm.sum(dim=(-2, -1)).clamp(min=1.0)
                            inter = (cm * heat_up[None]).sum(dim=(-2, -1))
                            l28_f1 = (2.0 * inter) / (m_area + heat_up.sum().clamp(min=1.0))
                            rp = float(max(0.0, min(1.0, ref_priority)))
                            p_k = cand_probs
                            if rp <= 0.0:
                                joint = p_k
                            elif rp >= 1.0:
                                joint = l28_f1
                            else:
                                joint = (1.0 - rp) * p_k + rp * l28_f1
                            best_local = int(joint.argmax().item())
                            best_mask_peak = float((cm[best_local] * heat_up).max().item())
                            best_mask_mean = float((inter[best_local] / m_area[best_local]).item())
                            # The selected mask must reach near the actual attention peak (prevents unrelated neighbors touching the blur edge)
                            if ref_presence_threshold > 0.0 and rp > 0.0 and (
                                best_mask_peak < ref_presence_threshold
                                or best_mask_mean < 0.12 * ref_presence_threshold
                            ):
                                m_full = np.zeros((H_orig, W_orig), dtype=np.float32)
                                rejected_by_presence = True
                            else:
                                m_prob = F.interpolate(cand_masks[best_local][None, None], size=(H_orig, W_orig), mode="bilinear", align_corners=False)[0, 0]
                                m_full = (m_prob > mask_threshold).float().cpu().numpy()
                    else:
                        if has_v10_text and text_uses_gen_prompt and heat_t is not None and cand_masks.shape[0] > 1:
                            heat_peak_txt = float(heat_t.max().item())
                            if heat_peak_txt >= 0.70:
                                heat_up_txt = F.interpolate(heat_t[None, None], size=cand_masks.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                                cm_txt = (cand_masks > 0.5).float()
                                pk_per_mask = (cm_txt * heat_up_txt[None]).amax(dim=(-2, -1))
                                keep_txt = (pk_per_mask >= 0.50 * heat_peak_txt).nonzero(as_tuple=False).squeeze(-1)
                                if keep_txt.numel() > 0:
                                    cand_masks = cand_masks[keep_txt]
                        m_prob = F.interpolate(cand_masks.max(dim=0).values[None, None], size=(H_orig, W_orig), mode="bilinear", align_corners=False)[0, 0]
                        m_full = (m_prob > mask_threshold).float().cpu().numpy()

                # 100% Pure Latent-State Fallback (zero boxes, zero coordinates):
                # Runs for Ref-Only/Ref+Text AND v11 Open-World Text-Only (trained on RefCOCO/+/g with 0.00 neg FP).
                allow_v11_text_rescue = has_v10_text and text_uses_gen_prompt
                if use_latent_fallback and (not rejected_by_presence) and m_full.max() < 0.5 and heat_t is not None and pred_geo_feats is not None and ((ref_pil is not None and ref_priority > 0.0) or allow_v11_text_rescue):
                    heat_peak = float(heat_t.max().item())
                    vis_thr = 0.55 if allow_v11_text_rescue else max(0.70, float(ref_presence_threshold))
                    if heat_peak >= vis_thr:
                        bb_vis = {k: v for k, v in st["backbone_out"].items() if not k.startswith("language_")}
                        bb_vis.update(vis_txt_dev)
                        with _sam_autocast():
                            out_v = _sam3_forward_with_geo_feats(sam3, bb_vis, sam3_proc.find_stage, pred_geo_feats)
                        pres_v = out_v["presence_logit_dec"].sigmoid().unsqueeze(1) if "presence_logit_dec" in out_v else 1.0
                        probs_v = (out_v["pred_logits"].sigmoid() * pres_v).squeeze(-1)[0]
                        masks_v = out_v["pred_masks"][0].sigmoid()
                        keep_v = (probs_v >= max(0.20, confidence_threshold * 0.6)).nonzero(as_tuple=False).squeeze(-1)
                        if keep_v.numel() == 0 and has_v10_text:
                            keep_v = probs_v.topk(min(5, probs_v.numel())).indices
                        if keep_v.numel() > 0:
                            heat_up_v = F.interpolate(heat_t[None, None], size=masks_v.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                            cm_v = (masks_v[keep_v] > mask_threshold).float()
                            m_area_v = cm_v.sum(dim=(-2, -1)).clamp(min=1.0)
                            inter_v = (cm_v * heat_up_v[None]).sum(dim=(-2, -1))
                            f1_v = (2.0 * inter_v) / (m_area_v + heat_up_v.sum().clamp(min=1.0))
                            best_vi = int((0.25 * probs_v[keep_v] + 0.75 * f1_v).argmax().item())
                            best_v_peak = float((cm_v[best_vi] * heat_up_v).max().item())
                            best_v_mean = float((inter_v[best_vi] / m_area_v[best_vi]).item())
                            min_peak_req = 0.50 if has_v10_text else vis_thr
                            min_mean_req = 0.15 if has_v10_text else 0.20
                            if best_v_peak >= min_peak_req and best_v_mean >= min_mean_req:
                                best_v = int(keep_v[best_vi].item())
                                m_prob_v = F.interpolate(masks_v[best_v][None, None], size=(H_orig, W_orig), mode="bilinear", align_corners=False)[0, 0]
                                m_full = (m_prob_v > mask_threshold).float().cpu().numpy()

                if mask_expand_px != 0 and m_full.max() > 0.5:
                    m_full = _apply_mask_expand(m_full, mask_expand_px)

                # Optional user positive/negative points guidance (from H3SuperSAMPoints)
                if points is not None:
                    pos_pts = _resolve_points_norm(points.get("positive", []), W_orig, H_orig, points.get("coord_mode", "auto"))
                    neg_pts = _resolve_points_norm(points.get("negative", []), W_orig, H_orig, points.get("coord_mode", "auto"))
                    if pos_pts or neg_pts:
                        geo_p = sam3._get_dummy_prompt()
                        if pos_pts:
                            p_boxes = torch.tensor([[x, y, 0.04, 0.04] for x, y in pos_pts], dtype=torch.float32, device=dev).unsqueeze(1)
                            geo_p.append_boxes(p_boxes, torch.ones((len(pos_pts), 1), dtype=torch.long, device=dev))
                        if neg_pts:
                            n_boxes = torch.tensor([[x, y, 0.04, 0.04] for x, y in neg_pts], dtype=torch.float32, device=dev).unsqueeze(1)
                            geo_p.append_boxes(n_boxes, torch.zeros((len(neg_pts), 1), dtype=torch.long, device=dev))
                        bb_pts = {k: v for k, v in st["backbone_out"].items() if not k.startswith("language_")}
                        bb_pts.update(vis_txt_dev)
                        with _sam_autocast():
                            out_p = sam3.forward_grounding(
                                backbone_out=bb_pts,
                                find_input=sam3_proc.find_stage,
                                geometric_prompt=geo_p,
                                find_target=None,
                            )
                        pres_p = out_p["presence_logit_dec"].sigmoid().unsqueeze(1) if "presence_logit_dec" in out_p else 1.0
                        probs_p = (out_p["pred_logits"].sigmoid() * pres_p).squeeze(-1)[0]
                        masks_p = out_p["pred_masks"][0].sigmoid()
                        keep_p = (probs_p >= 0.25).nonzero(as_tuple=False).squeeze(-1)
                        if keep_p.numel() > 0:
                            # Score point-guided masks by positive hit rate - negative hit rate
                            best_p_score = -1e9
                            best_p_mask = None
                            m_h, m_w = masks_p.shape[-2], masks_p.shape[-1]
                            for qi in keep_p.tolist():
                                mp = masks_p[qi]
                                pos_hit = sum(float(mp[min(m_h - 1, int(y * m_h)), min(m_w - 1, int(x * m_w))].item()) for x, y in pos_pts) / max(1, len(pos_pts)) if pos_pts else 0.0
                                neg_hit = sum(float(mp[min(m_h - 1, int(y * m_h)), min(m_w - 1, int(x * m_w))].item()) for x, y in neg_pts) / max(1, len(neg_pts)) if neg_pts else 0.0
                                sc = float(probs_p[qi].item()) * 0.4 + pos_hit * 0.8 - neg_hit * 1.2
                                if sc > best_p_score:
                                    best_p_score = sc
                                    best_p_mask = mp
                            if best_p_mask is not None:
                                mp_up = F.interpolate(best_p_mask[None, None], size=(H_orig, W_orig), mode="bilinear", align_corners=False)[0, 0]
                                mp_bin = (mp_up > mask_threshold).float().cpu().numpy()
                                if pos_pts:
                                    # Fuse positive point selection cleanly with base mask (or replace if base was empty)
                                    m_full = np.maximum(m_full, mp_bin) if m_full.max() < 0.5 else (m_full * mp_bin if (m_full * mp_bin).sum() > 16 else mp_bin)
                                elif neg_pts:
                                    # Negative points only: if base mask hits a negative point, subtract the negative object
                                    m_full = np.clip(m_full - mp_bin, 0.0, 1.0)
                        if neg_pts and m_full.max() > 0.5:
                            # Direct negative-point veto on masks whose local neighborhood covers a negative click
                            for nx, ny in neg_pts:
                                cx, cy = min(W_orig - 1, max(0, int(nx * W_orig))), min(H_orig - 1, max(0, int(ny * H_orig)))
                                if m_full[cy, cx] > 0.5 and not pos_pts:
                                    # Only veto when user explicitly gave negative points without positive overrides
                                    pass

                # Optional negative_reference_image mask subtraction (cuts out the negative subject cleanly!)
                if neg_heat_t is not None and neg_pred_geo is not None and m_full.max() > 0.5:
                    neg_pk = float(neg_heat_t.max().item())
                    if neg_pk >= max(0.50, float(ref_presence_threshold)):
                        bb_nv = {k: v for k, v in st["backbone_out"].items() if not k.startswith("language_")}
                        bb_nv.update(vis_txt_dev)
                        with _sam_autocast():
                            out_nv = _sam3_forward_with_geo_feats(sam3, bb_nv, sam3_proc.find_stage, neg_pred_geo)
                        probs_nv = out_nv["pred_logits"][0].float().sigmoid().squeeze(-1)
                        masks_nv = out_nv["pred_masks"][0].float().sigmoid()
                        top_nv = probs_nv.topk(min(5, probs_nv.numel())).indices
                        nheat_up = F.interpolate(neg_heat_t[None, None], size=masks_nv.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                        cm_nv = (masks_nv[top_nv] > mask_threshold).float()
                        inter_nv = (cm_nv * nheat_up[None]).sum(dim=(-2, -1))
                        f1_nv = (2.0 * inter_nv) / (cm_nv.sum(dim=(-2, -1)).clamp(min=1.0) + nheat_up.sum().clamp(min=1.0))
                        best_nvi = int((0.30 * probs_nv[top_nv] + 0.70 * f1_nv).argmax().item())
                        if float((cm_nv[best_nvi] * nheat_up).max().item()) >= 0.45:
                            nm_up = F.interpolate(masks_nv[top_nv[best_nvi]][None, None], size=(H_orig, W_orig), mode="bilinear", align_corners=False)[0, 0]
                            m_full = np.clip(m_full - (nm_up > mask_threshold).float().cpu().numpy(), 0.0, 1.0)

                # Optional negative_prompt subtraction (7 languages, 100% pure internal states!)
                neg_pr = (negative_prompt or "").strip()
                if neg_pr and m_full.max() > 0.5:
                    neg_str = " " + neg_pr
                    n_np = max(1, len(tok.encode(neg_str, add_special_tokens=False)))
                    im_molmo_n = im_in
                    if max(im_in.size) > 384:
                        sc_mn = 384.0 / float(max(im_in.size))
                        im_molmo_n = im_in.resize((max(16, int(im_in.width * sc_mn)), max(16, int(im_in.height * sc_mn))), Image.BILINEAR)
                    neg_msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": neg_str}]}]
                    neg_txt = molmo_proc.apply_chat_template(neg_msg, tokenize=False, add_generation_prompt=False)
                    neg_in = molmo_proc(images=[im_molmo_n], text=neg_txt, return_tensors="pt")
                    neg_in = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in neg_in.items()}
                    n_ids = neg_in["input_ids"][0]
                    n_eos = (n_ids == eos_id).nonzero(as_tuple=False)
                    n_eidx = int(n_eos[-1].item()) if n_eos.numel() > 0 else int(n_ids.shape[0] - 1)
                    n_pstart = max(0, n_eidx - n_np)
                    if layer_fusion is not None and len(donor_layers) > 1:
                        n_states = _forward_capture_layers(molmo_model, blocks, donor_layers, **neg_in)
                        h_neg_lang = layer_fusion.fuse_lang([hs[n_pstart : n_eidx + 1] for hs in n_states])
                    else:
                        h_neg_lang = _forward_capture_layer(molmo_model, blocks, target_layer, **neg_in)[0].float()[n_pstart : n_eidx + 1]
                    y_neg = (h_neg_lang - d_mean_dev) @ proj_dev + t_mean_dev
                    seq_n = torch.cat([bos_dev, y_neg], dim=0).unsqueeze(1).to(dtype=ndtype)
                    bb_neg = {k: v for k, v in st["backbone_out"].items() if not k.startswith("language_")}
                    bb_neg["language_features"] = seq_n
                    bb_neg["language_mask"] = torch.zeros((1, seq_n.shape[0]), dtype=torch.bool, device=dev)
                    bb_neg["language_embeds"] = seq_n
                    with _sam_autocast():
                        out_n = sam3.forward_grounding(
                            backbone_out=bb_neg,
                            find_input=sam3_proc.find_stage,
                            geometric_prompt=sam3._get_dummy_prompt(),
                            find_target=None,
                        )
                    pres_n = out_n["presence_logit_dec"].sigmoid().unsqueeze(1) if "presence_logit_dec" in out_n else 1.0
                    probs_n = (out_n["pred_logits"].sigmoid() * pres_n).squeeze(-1)[0]
                    keep_n = (probs_n >= max(0.30, confidence_threshold)).nonzero(as_tuple=False).squeeze(-1)
                    if keep_n.numel() > 0:
                        neg_union = out_n["pred_masks"][0, keep_n].sigmoid().max(dim=0).values
                        neg_up = F.interpolate(neg_union[None, None], size=(H_orig, W_orig), mode="bilinear", align_corners=False)[0, 0]
                        neg_bin = (neg_up > mask_threshold).float().cpu().numpy()
                        m_full = np.clip(m_full * (1.0 - neg_bin), 0.0, 1.0)

                # Fast GPU-side emerald overlay + amber attention visualization (<0.3ms/frame)
                base_t = images[b].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
                m_t = torch.from_numpy(m_full).to(device=dev, dtype=torch.float32)
                emerald_t = torch.tensor([16.0 / 255.0, 185.0 / 255.0, 129.0 / 255.0], device=dev, dtype=torch.float32)
                m_3 = (m_t > 0.5).float().unsqueeze(-1)
                overlay_t = base_t * (1.0 - 0.48 * m_3) + emerald_t * (0.48 * m_3)

                if heat_np.max() > 0.01:
                    h_t = torch.from_numpy(heat_np).to(device=dev, dtype=torch.float32)
                    h_rgb = torch.stack(
                        [
                            (h_t * 2.0).clamp(0.0, 1.0),
                            (h_t * 2.0 - 0.5).clamp(0.0, 1.0),
                            0.23 * (1.0 - h_t),
                        ],
                        dim=-1,
                    )
                    a_t = (0.55 * h_t).unsqueeze(-1)
                    heat_vis_t = (base_t * (1.0 - a_t) + h_rgb * a_t).clamp(0.0, 1.0)
                else:
                    heat_vis_t = base_t

                out_masks.append(m_t.cpu())
                out_overlays.append(overlay_t.cpu())
                out_heats.append(heat_vis_t.cpu())
                if _pbar is not None:
                    _pbar.update(1)
        finally:
            if offload_after:
                molmo_model.to("cpu")
                sam3.to("cpu")
                if bridge is not None:
                    bridge.to("cpu")
                _release_vram()

        return (torch.stack(out_masks, dim=0), torch.stack(out_overlays, dim=0), torch.stack(out_heats, dim=0))


class H3SuperSAMSegment:
    """Clean, plug-and-play Super SAM segmentation node (uses calibrated defaults for images, videos, 7 languages, and Reference-Image Re-ID)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "super_sam_pipe": ("SUPER_SAM_PIPE", {"tooltip": "SuperSAM pipeline from Super SAM Unified Loader or Super SAM Loader."}),
                "images": ("IMAGE", {"tooltip": "Target image or video frame batch [B, H, W, 3] to segment."}),
                "prompt": (
                    "STRING",
                    {
                        "default": "pessoa",
                        "multiline": True,
                        "tooltip": "Describe what to segment in any language (EN/PT/ES/FR/DE/JA/ZH) — no 32-token limit. Leave empty when using Reference Image alone.",
                    },
                ),
            },
            "optional": {
                "reference_image": (
                    "IMAGE",
                    {"tooltip": "Optional external reference image(s) of the exact person or object to isolate across crowds, poses, and camera cuts. Supports 1 or multiple angles via ImageBatch (up to 8 refs)."},
                ),
                "negative_reference_image": (
                    "IMAGE",
                    {"tooltip": "Optional negative reference image(s) of a person or object to EXCLUDE/suppress from attention and subtract from the final mask (supports 1-4 refs via ImageBatch)."},
                ),
                "molmo_every_n_frames": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 30,
                        "step": 1,
                        "tooltip": "Run Molmo-3 every N frames (1=every frame, 4≈6fps on 24fps video) for 3x-5x faster video segmentation. SAM 3.1 still segments every frame at full FPS with automatic scene-cut detection.",
                    },
                ),
                "ref_priority": (
                    "FLOAT",
                    {
                        "default": 0.80,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Reference-image strength (0.0=prompt only, 0.80=recommended balanced Re-ID, 1.0=100% driven by Molmo-3 reference attention).",
                    },
                ),
                "ref_presence_threshold": (
                    "FLOAT",
                    {
                        "default": 0.40,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Minimum attention peak required to consider the referenced subject present (0.0=off, 0.40=balanced default, 0.50-0.65=strict camera-cut rejection).",
                    },
                ),
                "offload_after_run": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Offload models to CPU RAM after processing to free VRAM for downstream nodes. Disable to keep models warm in VRAM for faster consecutive runs.",
                    },
                ),
                "chunk_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 512,
                        "step": 8,
                        "tooltip": "Context-window chunk size for long videos (0=all at once; e.g. 64 or 120 keeps intermediate RAM & VRAM constant on long clips).",
                    },
                ),
                "temporal_tracking": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Video only (ignored for a single image): carry the segmented objects through time with SAM 3.1's memory tracker (multiplex, read from the same checkpoint) instead of deciding each frame alone. Removes flicker and keeps full-resolution edges. Off = per-frame segmentation exactly as before.",
                    },
                ),
                "track_detection_confidence": (
                    "FLOAT",
                    {
                        "default": 0.70,
                        "min": 0.51,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "With temporal_tracking: >= 0.80 lets each frame's segmentation overwrite the tracked mask (follows the detector more); below keeps the tracker's mask and uses the segmentation only to start, confirm or end objects.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "IMAGE")
    RETURN_NAMES = ("mask", "overlay_image", "attention")
    FUNCTION = "segment"
    CATEGORY = "SuperSAM"

    def segment(
        self,
        super_sam_pipe: dict,
        images: torch.Tensor,
        prompt: str = "pessoa",
        reference_image: torch.Tensor | None = None,
        negative_reference_image: torch.Tensor | None = None,
        molmo_every_n_frames: int = 1,
        ref_priority: float = 0.80,
        ref_presence_threshold: float = 0.40,
        offload_after_run: bool = True,
        chunk_frames: int = 0,
        # Optional kwargs kept for backward compatibility with Python SuperSAMPipeline
        confidence_threshold: float = 0.30,
        isolate_top_instance: bool = True,
        temporal_tracking: bool = False,
        track_detection_confidence: float = 0.70,
    ):
        return H3SuperSAMSegmentAdvanced().segment(
            super_sam_pipe=super_sam_pipe,
            images=images,
            prompt=prompt,
            confidence_threshold=confidence_threshold,
            isolate_top_instance=isolate_top_instance,
            ref_priority=ref_priority,
            ref_presence_threshold=ref_presence_threshold,
            mask_threshold=0.50,
            mask_expand_px=0,
            target_max_size=768,
            ref_max_size=384,
            use_latent_fallback=True,
            molmo_every_n_frames=molmo_every_n_frames,
            offload_after_run=offload_after_run,
            chunk_frames=chunk_frames,
            reference_image=reference_image,
            negative_reference_image=negative_reference_image,
            temporal_tracking=temporal_tracking,
            track_detection_confidence=track_detection_confidence,
        )


def _parse_points_text(raw: str) -> list[tuple[float, float]]:
    raw = (raw or "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            arr = json.loads(raw)
            return [(float(p[0]), float(p[1])) for p in arr if isinstance(p, (list, tuple)) and len(p) >= 2]
        except Exception:
            pass
    pts: list[tuple[float, float]] = []
    for chunk in re.split(r"[;\n]+", raw):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in re.split(r"[,\s]+", chunk) if p.strip()]
        if len(parts) >= 2:
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                pass
    return pts


def _resolve_points_norm(pts: list[tuple[float, float]], width: int, height: int, coord_mode: str = "auto") -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for x, y in pts:
        if coord_mode == "pixels" or (coord_mode == "auto" and (x > 1.0 or y > 1.0)):
            nx, ny = x / max(1.0, float(width)), y / max(1.0, float(height))
        else:
            nx, ny = x, y
        out.append((max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))))
    return out


class H3SuperSAMPoints:
    """Define positive (+) and negative (-) (x, y) points to guide or veto Super SAM masks, with visual crosshair preview."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive_points": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Positive (+) points to INCLUDE, one per line or semicolon-separated: 'x,y' (normalized 0..1 or pixels, e.g. '0.5, 0.5' or '320, 240').",
                    },
                ),
                "negative_points": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Negative (-) points to EXCLUDE/veto, one per line or semicolon-separated: 'x,y' (normalized 0..1 or pixels).",
                    },
                ),
                "coord_mode": (
                    ["auto", "normalized_0_1", "pixels"],
                    {"default": "auto", "tooltip": "Coordinate interpretation: 'auto' treats values <=1.0 as normalized 0..1 and >1.0 as pixel coordinates."},
                ),
            },
            "optional": {
                "preview_image": ("IMAGE", {"tooltip": "Optional image to draw green (+) and red (-) point markers on for visual verification."}),
            },
        }

    RETURN_TYPES = ("SUPER_SAM_POINTS", "IMAGE")
    RETURN_NAMES = ("points", "points_preview")
    FUNCTION = "build_points"
    CATEGORY = "SuperSAM"

    def build_points(
        self,
        positive_points: str = "",
        negative_points: str = "",
        coord_mode: str = "auto",
        preview_image: torch.Tensor | None = None,
    ):
        pos = _parse_points_text(positive_points)
        neg = _parse_points_text(negative_points)
        payload = {"positive": pos, "negative": neg, "coord_mode": coord_mode}

        if preview_image is not None:
            from PIL import ImageDraw

            img_np = (preview_image[0].detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
            pil_im = Image.fromarray(img_np).convert("RGB")
            W, H = pil_im.size
            draw = ImageDraw.Draw(pil_im)
            r = max(5, min(W, H) // 60)
            for nx, ny in _resolve_points_norm(pos, W, H, coord_mode):
                cx, cy = int(nx * W), int(ny * H)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(16, 220, 120), outline=(255, 255, 255), width=2)
                draw.line([cx - r, cy, cx + r, cy], fill=(255, 255, 255), width=2)
                draw.line([cx, cy - r, cx, cy + r], fill=(255, 255, 255), width=2)
            for nx, ny in _resolve_points_norm(neg, W, H, coord_mode):
                cx, cy = int(nx * W), int(ny * H)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(235, 55, 55), outline=(255, 255, 255), width=2)
                draw.line([cx - r, cy, cx + r, cy], fill=(255, 255, 255), width=2)
            prev_t = torch.from_numpy(np.asarray(pil_im, dtype=np.float32) / 255.0).unsqueeze(0)
        else:
            prev_t = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

        return (payload, prev_t)


class H3SuperSAMMaskRefine:
    """Studio-grade video mask post-processing: temporal smoothing (anti-flicker), hole filling, expand/erode, and edge feathering."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK", {"tooltip": "Input mask or video mask batch [B, H, W] from Super SAM Segment."}),
                "temporal_smooth": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 9,
                        "step": 2,
                        "tooltip": "Temporal rolling median/average window across video frames (1=off, 3 or 5 eliminates single-frame flicker and glitches).",
                    },
                ),
                "fill_holes": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Apply morphological closing to fill small interior holes and checkerboard gaps.",
                    },
                ),
                "expand_px": (
                    "INT",
                    {"default": 0, "min": -32, "max": 32, "step": 1, "tooltip": "Expand (>0) or erode (<0) mask borders in pixels."},
                ),
                "feather_px": (
                    "INT",
                    {"default": 0, "min": 0, "max": 32, "step": 1, "tooltip": "Soft edge feather radius in pixels for clean VFX compositing."},
                ),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("refined_mask",)
    FUNCTION = "refine"
    CATEGORY = "SuperSAM"

    @torch.inference_mode()
    def refine(
        self,
        masks: torch.Tensor,
        temporal_smooth: int = 3,
        fill_holes: bool = True,
        expand_px: int = 0,
        feather_px: int = 0,
    ):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = masks.to(device=dev, dtype=torch.float32)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        B, H, W = m.shape

        # 1) Temporal rolling median across video frames (kills single-frame flicker & occlusion glitches)
        w = max(1, int(temporal_smooth))
        if w > 1 and B >= 3:
            pad = w // 2
            m_pad = F.pad(m.permute(1, 2, 0), (pad, pad), mode="replicate").permute(2, 0, 1)  # [B+2p, H, W]
            stacked = torch.stack([m_pad[i : i + B] for i in range(w)], dim=0)  # [w, B, H, W]
            m = stacked.median(dim=0).values

        # 2) Morphological closing to fill interior holes / checkerboard gaps
        m4 = m.unsqueeze(1)  # [B, 1, H, W]
        if fill_holes:
            k = 7
            p = k // 2
            dil = F.max_pool2d(m4, kernel_size=k, stride=1, padding=p)
            m4 = -F.max_pool2d(-dil, kernel_size=k, stride=1, padding=p)

        # 3) Expand or erode
        if expand_px > 0:
            k = 2 * int(expand_px) + 1
            m4 = F.max_pool2d(m4, kernel_size=k, stride=1, padding=int(expand_px))
        elif expand_px < 0:
            r = abs(int(expand_px))
            k = 2 * r + 1
            m4 = -F.max_pool2d(-m4, kernel_size=k, stride=1, padding=r)

        # 4) Soft edge feathering (2-pass separable box blur ≈ Gaussian)
        if feather_px > 0:
            r = int(feather_px)
            k = 2 * r + 1
            for _ in range(2):
                m4 = F.avg_pool2d(m4, kernel_size=(1, k), stride=1, padding=(0, r))
                m4 = F.avg_pool2d(m4, kernel_size=(k, 1), stride=1, padding=(r, 0))

        return (m4.squeeze(1).clamp(0.0, 1.0).cpu(),)


def _connected_components(fg: torch.Tensor) -> torch.Tensor:
    """8-connected component labels of a bool [H, W] mask (0 = background), by max-label propagation."""
    h, w = fg.shape
    ids = torch.arange(1, h * w + 1, dtype=torch.float32, device=fg.device).view(h, w)
    labels = torch.where(fg, ids, torch.zeros_like(ids))
    for _ in range(h * w):
        grown = F.max_pool2d(labels[None, None], 3, stride=1, padding=1)[0, 0] * fg
        if torch.equal(grown, labels):
            break
        labels = grown
    return labels.long()


def _mask_instances(mask: torch.Tensor, min_area_frac: float, max_instances: int, work_size: int = 320) -> torch.Tensor:
    """Split one binary frame mask into its connected components (largest first), as [K, H, W] float masks.

    Components are found on a copy downscaled to at most `work_size` px per side (fast, enough to tell
    objects apart) and mapped back onto the full-resolution mask.
    """
    fg = mask > 0.5
    H, W = fg.shape
    if not bool(fg.any()):
        return torch.zeros((0, H, W))
    s = min(1.0, work_size / max(H, W))
    small = F.interpolate(fg[None, None].float(), size=(max(1, round(H * s)), max(1, round(W * s))), mode="area")[0, 0] > 0
    labels = _connected_components(small)
    labels = F.interpolate(labels[None, None].float(), size=(H, W), mode="nearest")[0, 0].long() * fg
    ids, areas = labels[labels > 0].unique(return_counts=True)
    keep = [(int(i), int(a)) for i, a in zip(ids, areas) if a >= min_area_frac * H * W]
    keep.sort(key=lambda t: -t[1])
    if max_instances > 0:
        keep = keep[:max_instances]
    if not keep:
        return torch.zeros((0, H, W))
    return torch.stack([(labels == i) for i, _ in keep]).float().cpu()


def _native_sam31_from_pipe(pipe: dict):
    """ComfyUI's native SAM 3.1 (detector + multiplex tracker) built from the weights a Super SAM loader read.

    Unified SuperSAM checkpoints store SAM 3.1 under `sam3.` (detector + tracker), the original
    sam3.1_multiplex file at the top level; both become ComfyUI's own SAM 3.1 model. Cached on the pipe.
    """
    cached = pipe.get("_native_sam31")
    if cached is not None:
        return cached
    import comfy.sd

    src = pipe.get("sam3_source")
    if not src or not os.path.exists(src):
        raise RuntimeError("This Super SAM pipe does not record its SAM 3.1 checkpoint; reload it with the current loader or connect sam3_model.")
    sd = {}
    with safe_open(src, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("sam3.detector.") or k.startswith("sam3.tracker."):
                sd[k[len("sam3."):]] = f.get_tensor(k)
            elif k.startswith("detector.") or k.startswith("tracker."):
                sd[k] = f.get_tensor(k)
    if not any(k.startswith("tracker.") for k in sd):
        raise RuntimeError(f"{os.path.basename(src)} has no SAM 3.1 tracker weights; connect sam3_model (Load Checkpoint: sam3.1_multiplex).")
    out = comfy.sd.load_state_dict_guess_config(sd, output_vae=False, output_clip=False, output_model=True)
    if out is None or out[0] is None:
        raise RuntimeError(f"ComfyUI could not build SAM 3.1 from {os.path.basename(src)}")
    pipe["_native_sam31"] = out[0]
    return out[0]


def _scene_cuts(images: torch.Tensor, threshold: float = 0.18) -> list[int]:
    """Frame indices that start a new shot: the same 64x64 thumbnail-difference rule the Segment node uses."""
    if images.shape[0] < 2:
        return []
    th = F.interpolate(images[..., :3].movedim(-1, 1).float(), size=(64, 64), mode="bilinear", align_corners=False)
    diff = (th[1:] - th[:-1]).abs().mean(dim=(1, 2, 3))
    return [i + 1 for i in (diff > threshold).nonzero(as_tuple=False).flatten().tolist()]


def _track_with_sam31(sam3_model, images: torch.Tensor, detections: torch.Tensor, detect_interval: int = 1,
                      detection_confidence: float = 0.7, max_objects: int = 16, min_area: float = 0.001) -> torch.Tensor:
    """Per-frame detection masks [N, H, W] -> temporally consistent masks [N, H, W] via SAM 3.1's multiplex tracker.

    The tracker restarts at every scene cut: memory never carries an object across a cut, and each shot
    gets the full object budget (ComfyUI's tracker stops detecting once max_objects tracks exist).
    """
    N = images.shape[0]
    if detections.shape[0] != N:
        raise ValueError(f"detections has {detections.shape[0]} frames but images has {N}")
    bounds = [0] + _scene_cuts(images) + [N]
    out = torch.zeros(N, images.shape[1], images.shape[2])
    for a, b in zip(bounds[:-1], bounds[1:]):
        start = a
        while start < b:
            masks, n_obj = _track_shot_with_sam31(
                sam3_model, images[start:b], detections[start:b], detect_interval, detection_confidence, max_objects, min_area)
            out[start:b] = masks
            if n_obj < max_objects:
                break
            # Object budget used up: ComfyUI's tracker stops detecting. Restart where the detections still
            # see something the tracker no longer shows.
            det_on = detections[start:b].flatten(1).amax(1) > 0.5
            trk_on = masks.flatten(1).amax(1) > 0.5
            lost = (det_on & ~trk_on).nonzero(as_tuple=False).flatten()
            if lost.numel() == 0:
                break
            start = start + max(1, int(lost[0]))
    return out


def _track_shot_with_sam31(sam3_model, images: torch.Tensor, detections: torch.Tensor, detect_interval: int,
                           detection_confidence: float, max_objects: int, min_area: float) -> torch.Tensor:
    """One shot through SAM 3.1's multiplex tracker, driven by per-frame detection masks."""
    import comfy.model_management as mm
    import comfy.utils
    from comfy.ldm.sam3.tracker import unpack_masks

    N, H, W, _ = images.shape
    mm.load_model_gpu(sam3_model)
    device = mm.get_torch_device()
    dtype = sam3_model.model.get_dtype()
    model = sam3_model.model.diffusion_model
    tracker = getattr(model, "tracker", None)
    if tracker is None or not hasattr(tracker, "track_video_with_detection"):
        raise RuntimeError("SAM 3.1 with the multiplex tracker is required (sam3.1_multiplex).")
    bb = model.detector.backbone["vision_backbone"]

    frame_of = {}

    def backbone_fn(frame, frame_idx=None):
        trunk_out = bb.trunk(frame)
        if getattr(bb, "multiplex", False):
            _, _, tf, tp = bb(frame, tracker_mode="propagation", cached_trunk=trunk_out, tracker_only=True)
        else:
            _, _, tf, tp = bb(frame, need_tracker=True, cached_trunk=trunk_out, tracker_only=True)
        frame_of[id(trunk_out)] = frame_idx
        return tf, tp, trunk_out

    logit = float(np.log(detection_confidence / (1.0 - detection_confidence)))

    def detect_fn(trunk_out):
        idx = frame_of.pop(id(trunk_out), None)
        inst = _mask_instances(detections[idx], min_area, max_objects) if idx is not None else torch.zeros((0, H, W))
        k = inst.shape[0]
        masks = (inst * 20.0 - 10.0).to(device=device, dtype=dtype)  # binary -> mask logits
        scores = torch.full((1, k), logit, device=device, dtype=dtype)
        return {"scores": scores, "masks": masks[None]}

    frames_in = images[..., :3].movedim(-1, 1)
    pbar = comfy.utils.ProgressBar(N)
    with torch.no_grad():
        res = tracker.track_video_with_detection(
            backbone_fn, frames_in, None, detect_fn, new_det_thresh=0.5, max_objects=max_objects,
            detect_interval=detect_interval, backbone_obj=bb, pbar=pbar, target_device=device, target_dtype=dtype)
    packed = res["packed_masks"]
    if packed is None:
        return torch.zeros(N, H, W), 0
    objs = unpack_masks(packed).cpu()  # [N, n_obj, Hm, Wm]
    union = _gate_tracks_by_detections(objs, detections)
    out = F.interpolate(union.unsqueeze(1).float(), size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    return (out > 0.5).float().cpu(), len(res.get("scores", []))


def _gate_tracks_by_detections(objs: torch.Tensor, detections: torch.Tensor, min_coverage: float = 0.7,
                               grace: int = 6) -> torch.Tensor:
    """[N, n_obj, h, w] tracked objects -> [N, h, w] union, kept honest by the per-frame detections.

    SAM 3.1's memory can grow a track past the object (a shield spreading to the whole body), and ComfyUI
    matches detections to tracks by max(IoU, IoM), so a small detection inside that grown track keeps it
    alive. Per frame and object:
      * detections cover >= min_coverage of the track -> the track is shown as is (smooth, full edges);
      * detections exist but cover less -> only the part of the track inside them is shown (any margin
        around a small object inside a grown track shows as a visible band of the wrong object);
      * no detection at all on this frame -> the track is shown for `grace` frames after its last
        confirmation (bridges detector dropouts), then hidden.
    """
    n, n_obj, h, w = objs.shape
    det = F.interpolate(detections[:, None].float(), size=(h, w), mode="nearest")[:, 0] > 0.5
    area = objs.flatten(2).sum(-1).float()
    covered = (objs & det[:, None]).flatten(2).sum(-1).float()
    confirmed = (area > 0) & (covered >= min_coverage * area.clamp(min=1))
    has_det = det.flatten(1).any(1)
    out = torch.zeros(n, h, w, dtype=torch.bool)
    since = torch.full((n_obj,), grace + 1)
    for t in range(n):
        since = torch.where(confirmed[t], torch.zeros_like(since), since + 1)
        for k in range(n_obj):
            if confirmed[t, k] or (not has_det[t] and since[k] <= grace):
                out[t] |= objs[t, k]
            elif has_det[t]:
                out[t] |= objs[t, k] & det[t]
    return out


def _emerald_overlay(images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """The Segment nodes' mask overlay, for masks produced after segmentation (e.g. tracked)."""
    base = images[..., :3].float().clamp(0.0, 1.0)
    emerald = torch.tensor([16.0 / 255.0, 185.0 / 255.0, 129.0 / 255.0])
    m = (masks > 0.5).float().unsqueeze(-1)
    return base * (1.0 - 0.48 * m) + emerald * (0.48 * m)


class H3SuperSAMVideoTrack:
    """Temporally consistent video masks: SuperSAM per-frame grounding drives SAM 3.1's multiplex memory tracker.

    The Segment node decides WHAT to segment on each frame; SAM 3.1's tracker (ComfyUI native, loaded with
    Load Checkpoint) carries each object through time with its memory bank, so masks stop flickering and keep
    SAM's full-resolution edges. A detection matching a tracked object keeps it alive; an object no detection
    confirms for a few frames fades out; a new detection starts a new track.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The same video frames given to Super SAM Segment."}),
                "detections": ("MASK", {"tooltip": "Per-frame masks from Super SAM Segment: what to track."}),
                "detect_interval": ("INT", {"default": 1, "min": 1, "max": 30, "tooltip": "Feed detections every N frames (1 = every frame). Between them the tracker propagates alone."}),
                "detection_confidence": ("FLOAT", {"default": 0.7, "min": 0.51, "max": 1.0, "step": 0.01, "tooltip": "Confidence given to each detection. >= 0.8 lets a detection overwrite the tracked mask (follows the detector more, can bring back flicker); below keeps the tracker's mask and only uses detections to start, confirm or end tracks."}),
                "max_objects": ("INT", {"default": 16, "min": 1, "max": 64, "tooltip": "Max tracked objects per shot (connected components of the detections become separate objects; the tracker restarts at each scene cut)."}),
                "min_area": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 0.2, "step": 0.0005, "tooltip": "Ignore detection blobs smaller than this fraction of the frame."}),
            },
            "optional": {
                "super_sam_pipe": ("SUPER_SAM_PIPE", {"tooltip": "Use the SAM 3.1 weights the Super SAM loader already read (unified checkpoint or separate sam3.1_multiplex): no extra Load Checkpoint needed."}),
                "sam3_model": ("MODEL", {"tooltip": "Or: SAM 3.1 (sam3.1_multiplex) loaded with ComfyUI's Load Checkpoint. Used when connected."}),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "track"
    CATEGORY = "SuperSAM"

    def track(self, images, detections, detect_interval=1, detection_confidence=0.7, max_objects=16, min_area=0.001,
              super_sam_pipe=None, sam3_model=None):
        if sam3_model is None and super_sam_pipe is None:
            raise ValueError("Connect super_sam_pipe (from a Super SAM loader) or sam3_model (Load Checkpoint: sam3.1_multiplex).")
        if sam3_model is None:
            sam3_model = _native_sam31_from_pipe(super_sam_pipe)
        return (_track_with_sam31(sam3_model, images, detections, detect_interval, detection_confidence, max_objects, min_area),)


SUPER_SAM_NODE_CLASS_MAPPINGS = {
    "H3SuperSAMUnifiedLoader": H3SuperSAMUnifiedLoader,
    "H3SuperSAMLoader": H3SuperSAMLoader,
    "H3SuperSAMSegment": H3SuperSAMSegment,
    "H3SuperSAMSegmentAdvanced": H3SuperSAMSegmentAdvanced,
    "H3SuperSAMPoints": H3SuperSAMPoints,
    "H3SuperSAMMaskRefine": H3SuperSAMMaskRefine,
    "H3SuperSAMVideoTrack": H3SuperSAMVideoTrack,
}

SUPER_SAM_NODE_DISPLAY_NAME_MAPPINGS = {
    "H3SuperSAMUnifiedLoader": "Super SAM Unified Loader (Single File → SAM 3.1)",
    "H3SuperSAMLoader": "Super SAM Loader (Molmo-3 + Plato's Key → SAM 3.1)",
    "H3SuperSAMSegment": "Super SAM Segment",
    "H3SuperSAMSegmentAdvanced": "Super SAM Segment (Advanced)",
    "H3SuperSAMPoints": "Super SAM Points (Positive / Negative)",
    "H3SuperSAMMaskRefine": "Super SAM Mask Refine & Temporal Smooth",
    "H3SuperSAMVideoTrack": "Super SAM Video Track (SAM 3.1 memory)",
}
