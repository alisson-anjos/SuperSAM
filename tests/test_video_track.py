"""CPU unit tests for the Video Track node helpers (no models needed)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from comfyui_nodes import (  # noqa: E402
    SUPER_SAM_NODE_CLASS_MAPPINGS,
    H3SuperSAMVideoTrack,
    _connected_components,
    _mask_instances,
)


def _box(h, w, y0, y1, x0, x1):
    m = torch.zeros(h, w)
    m[y0:y1, x0:x1] = 1.0
    return m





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


def test_video_track_requires_a_sam_source():
    import pytest

    with pytest.raises(ValueError, match="super_sam_pipe"):
        H3SuperSAMVideoTrack().track(torch.zeros(2, 8, 8, 3), torch.zeros(2, 8, 8))


def test_mask_instances_full_resolution_and_empty():
    m = _box(720, 1280, 100, 600, 200, 900)
    inst = _mask_instances(m, 0.001, 4)
    assert inst.shape == (1, 720, 1280)
    assert torch.equal(inst[0], m)  # maps back exactly onto the full-res mask
    assert _mask_instances(torch.zeros(64, 64), 0.001, 4).shape == (0, 64, 64)


def test_video_track_node_is_registered_with_expected_inputs():
    assert SUPER_SAM_NODE_CLASS_MAPPINGS["H3SuperSAMVideoTrack"] is H3SuperSAMVideoTrack
    types_ = H3SuperSAMVideoTrack.INPUT_TYPES()
    req, opt = types_["required"], types_["optional"]
    assert {"images", "detections", "detect_interval", "detection_confidence", "max_objects", "min_area"} <= set(req)
    assert req["detections"][0] == "MASK"
    assert opt["super_sam_pipe"][0] == "SUPER_SAM_PIPE" and opt["sam3_model"][0] == "MODEL"
    assert H3SuperSAMVideoTrack.RETURN_TYPES == ("MASK",)


def test_segment_nodes_track_by_default_in_comfyui_only():
    import inspect

    from comfyui_nodes import H3SuperSAMSegment, H3SuperSAMSegmentAdvanced

    for node in (H3SuperSAMSegment, H3SuperSAMSegmentAdvanced):
        opt = node.INPUT_TYPES()["optional"]
        assert list(opt)[-2:] == ["temporal_tracking", "track_detection_confidence"]  # last widgets: old workflows keep their values
        assert opt["temporal_tracking"][1]["default"] is True  # ComfyUI widget: on
        # direct Python callers (SuperSAMPipeline, scripts) have no ComfyUI tracker: off
        assert inspect.signature(node.segment).parameters["temporal_tracking"].default is False


def test_scene_cuts_find_hard_cuts_not_motion():
    import comfyui_nodes as cn

    v = torch.zeros(12, 32, 32, 3)
    v[:, :, :, 0] = torch.linspace(0, 0.3, 12)[:, None, None]  # slow drift: not a cut
    v[6:] = 0.9  # hard cut at frame 6
    assert cn._scene_cuts(v) == [6]
    assert cn._scene_cuts(v[:1]) == []


def test_tracker_restarts_per_shot_and_when_budget_is_exhausted(monkeypatch):
    import comfyui_nodes as cn

    calls = []

    def fake_shot(model, images, detections, *args):
        calls.append(images.shape[0])
        masks = detections.clone()
        if len(calls) == 2:  # second segment: budget used up, tracker loses everything after 3 frames
            masks[3:] = 0
            return masks, args[2]
        return masks, 1

    monkeypatch.setattr(cn, "_track_shot_with_sam31", fake_shot)
    images = torch.zeros(20, 16, 16, 3)
    images[8:] = 1.0  # one cut at frame 8
    dets = torch.ones(20, 16, 16)
    out = cn._track_with_sam31(None, images, dets, max_objects=4)
    assert calls == [8, 12, 9]  # shot 1, shot 2, then shot 2 restarted at its frame 3
    assert torch.equal(out, dets)


def test_gate_clips_grown_track_and_bridges_detector_gaps():
    import comfyui_nodes as cn

    n = 10
    body = torch.zeros(n, 40, 40, dtype=torch.bool); body[:, 4:36, 10:30] = True   # track grew to the body
    shield = torch.zeros(n, 40, 40, dtype=torch.bool); shield[:, 16:24, 16:24] = True
    dets = shield.float().clone()
    dets[4:6] = 0  # detector dropout
    out = cn._gate_tracks_by_detections(body[:, None], dets, grace=3, dilate_frac=0.0)
    assert torch.equal(out[0], shield[0])           # clipped to what the detector sees
    assert not out[4].any()                          # never confirmed: nothing to bridge
    out = cn._gate_tracks_by_detections(shield[:, None], dets, grace=3, dilate_frac=0.0)
    assert out.all(dim=0)[16:24, 16:24].all()        # confirmed track bridges the dropout
    dets[2:] = 0
    out = cn._gate_tracks_by_detections(shield[:, None], dets, grace=3, dilate_frac=0.0)
    assert out[:5].flatten(1).any(1).all() and not out[5:].any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
