"""Data augmentation for the mitral valve project (training only, never on validation or test).

Usage (from a notebook in a sibling folder):

    import sys; sys.path.append("../augmentation")
    from augment import augment, rect_mask

    frame, valve, box = augment(frame, valve, box)   # valve U-Net: full frame, before cropping
    frame, box = augment(frame, box)                 # box U-Net: 256×256 frame
    box = rect_mask(box)                             # back to an axis-aligned rectangle

Rules:
    - Frames are float32 (C, H, W) in 0–1, BEFORE normalisation. Normalise afterwards.
    - Masks are (1, H, W) with values 0/1. Pass at least one mask.
    - Every call draws new random settings, shared by the frame and all its masks.

Settings (visual check: augment.ipynb):
    step                       probability   setting
    skip everything            0.1           frame returned untouched, like test frames
    affine                     0.8           rotation ±15°, shift ≤10%, zoom 0.9–1.1, shear ±5°
    deformation grid           0.5           random shifts on a 6×6 grid, std 2% of the frame size
    depth gain                 0.5           brightness ramp top → bottom, ±30%
    gain / gamma               0.8           gain ×0.9–1.1, gamma 0.85–1.15
    No flips: a left–right flip puts the valve where the tricuspid valve is.
"""

import torch
import torch.nn.functional as nnf
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2

_affine = v2.RandomApply([v2.RandomAffine(
    degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5,
    interpolation=InterpolationMode.BILINEAR,   # frames; masks always use nearest, so they stay 0/1
)], p=0.8)


def _u(lo, hi):
    """Random number in [lo, hi]."""
    return torch.empty(1).uniform_(lo, hi).item()


def grid_deform(frame, *masks, strength=0.02, points=6):
    """Smooth random warp: random shifts on a points×points grid (std = strength × frame size),
    interpolated over the whole frame. Relative to the frame size, so it acts the same on
    112×112 amateur and 600×800 expert frames. Frame: bilinear; masks: nearest."""
    H, W = frame.shape[-2:]
    shifts = torch.randn(1, 2, points, points) * strength * 2          # ×2: the frame spans [-1, 1]
    flow = nnf.interpolate(shifts, size=(H, W), mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    grid = torch.stack([xs, ys], dim=-1)[None] + flow                    # (1, H, W, 2), x first

    def warp(x, mode):
        return nnf.grid_sample(x[None].float(), grid, mode=mode, align_corners=True)[0]

    return (warp(frame, "bilinear"), *[warp(m, "nearest") for m in masks])


def depth_gain(f, s):
    """Brightness ramp: ×(1 − s) at the top to ×(1 + s) at the bottom. Black (0) stays black."""
    return f * torch.linspace(1 - s, 1 + s, f.shape[-2]).view(1, -1, 1)


def gain_gamma(f, a, g):
    """Gain ×a, then gamma g, kept in 0–1. Black (0) stays black, so no cone mask is needed."""
    return (f * a).clamp(0, 1) ** g


def augment(frame, *masks):
    """One random augmentation for a frame and its masks.

    frame: (C, H, W) float32 in 0–1, before normalisation. masks: (1, H, W), values 0/1.
    Returns plain tensors with the same shapes, the frame still in 0–1.
    """
    assert masks, "pass at least one mask, e.g. augment(frame, box)"
    if torch.rand(1) < 0.1:                                              # 10%: untouched
        return (frame, *masks)
    frame, *masks = _affine(tv_tensors.Image(frame), *map(tv_tensors.Mask, masks))
    if torch.rand(1) < 0.5:
        frame, *masks = grid_deform(frame, *masks, strength=0.02)
    if torch.rand(1) < 0.5:
        frame = depth_gain(frame, _u(-0.3, 0.3))
    if torch.rand(1) < 0.8:
        frame = gain_gamma(frame, _u(0.9, 1.1), _u(0.85, 1.15))
    return tuple(x.as_subclass(torch.Tensor) for x in (frame.clamp(0, 1), *masks))


def rect_mask(m):
    """Filled axis-aligned rectangle around a (tilted/bent) box mask, same shape (1, H, W).

    Use it on the box after `augment`: it is the box U-Net's target and the area the valve crop
    is taken from, because the real boxes are always axis-aligned rectangles.
    """
    r, c = torch.where(m[0] > 0.5)
    out = torch.zeros(m.shape)
    out[0, r.min():r.max() + 1, c.min():c.max() + 1] = 1
    return out
