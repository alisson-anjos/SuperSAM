"""CPU unit tests for text-only attention selection and the video-track detection helpers (no models needed)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from comfyui_nodes import (  # noqa: E402
    SUPER_SAM_NODE_CLASS_MAPPINGS,
    H3SuperSAMVideoTrack,
    _connected_components,
    _mask_instances,
    _select_by_attention,
)


def _box(h, w, y0, y1, x0, x1):
    m = torch.zeros(h, w)
    m[y0:y1, x0:x1] = 1.0
    return m


def test_select_by_attention_picks_attended_instance_over_higher_score():
    # Two candidates; SAM prefers the left one, Molmo-3 attention sits on the right one.
    left, right = _box(32, 32, 4, 28, 2, 14), _box(32, 32, 4, 28, 18, 30)
    masks = torch.stack([left, right])
    probs = torch.tensor([0.95, 0.60])
    heat = _box(32, 32, 6, 26, 19, 29) * 0.9
    out = _select_by_attention(masks, probs, heat)
    assert out.shape[0] == 1
    assert torch.equal(out[0], right)


def test_select_by_attention_keeps_every_equally_attended_instance():
    # Plural prompts: attention covers both instances evenly, so both stay.
    a, b = _box(32, 32, 4, 28, 2, 14), _box(32, 32, 4, 28, 18, 30)
    masks = torch.stack([a, b])
    heat = (a + b) * 0.8
    out = _select_by_attention(masks, torch.tensor([0.7, 0.6]), heat)
    assert out.shape[0] == 2


def test_select_by_attention_handles_coarser_heatmap():
    a, b = _box(64, 64, 8, 56, 4, 28), _box(64, 64, 8, 56, 36, 60)
    heat14 = torch.zeros(14, 14)
    heat14[2:12, 8:13] = 1.0
    out = _select_by_attention(torch.stack([a, b]), torch.tensor([0.9, 0.5]), heat14)
    assert out.shape[0] == 1 and torch.equal(out[0], b)


def test_connected_components_separates_diagonal_and_split_blobs():
    fg = torch.zeros(10, 10, dtype=torch.bool)
    fg[1:3, 1:3] = True
    fg[3, 3] = True  # diagonal neighbour: same 8-connected component
    fg[6:9, 6:9] = True
    labels = _connected_components(fg)
    assert labels[0, 0] == 0
    assert labels[1, 1] == labels[3, 3]
    assert labels[1, 1] != labels[7, 7]
    assert len(labels[labels > 0].unique()) == 2


def test_mask_instances_orders_by_area_filters_small_and_caps():
    m = _box(100, 100, 0, 50, 0, 50) + _box(100, 100, 60, 80, 60, 80) + _box(100, 100, 95, 96, 95, 96)
    inst = _mask_instances(m, min_area_frac=0.001, max_instances=8)
    assert inst.shape == (2, 100, 100)  # 1-px blob dropped
    assert inst[0].sum() == 2500 and inst[1].sum() == 400
    assert torch.equal(inst.sum(0).clamp(max=1), (m > 0.5).float() * (inst.sum(0) > 0))
    assert _mask_instances(m, 0.001, 1).shape[0] == 1


def test_mask_instances_full_resolution_and_empty():
    m = _box(720, 1280, 100, 600, 200, 900)
    inst = _mask_instances(m, 0.001, 4)
    assert inst.shape == (1, 720, 1280)
    assert torch.equal(inst[0], m)  # maps back exactly onto the full-res mask
    assert _mask_instances(torch.zeros(64, 64), 0.001, 4).shape == (0, 64, 64)


def test_video_track_node_is_registered_with_expected_inputs():
    assert SUPER_SAM_NODE_CLASS_MAPPINGS["H3SuperSAMVideoTrack"] is H3SuperSAMVideoTrack
    req = H3SuperSAMVideoTrack.INPUT_TYPES()["required"]
    assert {"sam3_model", "images", "detections", "detect_interval", "detection_confidence", "max_objects", "min_area"} <= set(req)
    assert req["sam3_model"][0] == "MODEL" and req["detections"][0] == "MASK"
    assert H3SuperSAMVideoTrack.RETURN_TYPES == ("MASK",)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
