"""Valve U-Net steps shared by valve_unet.ipynb (training, validation) and submission.ipynb (test).

One copy of the crop and paste-back code, so the submission always crops exactly like training and validation.
See ARCHITECTURE.md, "Valve U-Net input, step by step" and "The way back".

Usage (from a notebook in eth-aml-2026-project-2/):

    import sys; sys.path += ["augmentation", "preprocessing", "B_ROI_detection", "valve"]
    from valve_steps import frame_stack, crop_rect, crop_resize, paste_back, segment_video, remove_small_blobs

Settings that change the geometry (CROP_HW, MARGIN, JITTER) live here and nowhere else.
N_FRAMES (1 frame or frames t-1, t, t+1 as input) is set in valve_unet.ipynb, cell 1, and stored in the weights
(the model's input channels): segment_video reads it from the model, so the submission always matches training.
Each run saves its weights and tuned settings (threshold, cleanup; valve_unet.ipynb, section 13) to
data/valve_output/frames<N_FRAMES>/.
"""

import numpy as np
import torch
import torch.nn.functional as nnf
from scipy import ndimage

from preprocessing import normalise, prepare_full_size

CROP_HW = (160, 224)   # valve U-Net input (height, width)
MARGIN = 0.2           # added on each side of the box
JITTER = 0.1           # training only: box moved / resized by up to ±10%
THRESHOLD = 0.5        # default; the tuned value is in data/valve_output/frames<N>/settings.json


def frame_stack(video, t, n_frames):
    """Frames t - n_frames//2 ... t + n_frames//2 of an (H, W, T) uint8 video, as an (n_frames, H, W) float tensor in 0-1.

    n_frames = 1 gives frame t alone; 3 gives t-1, t, t+1 so the U-Net can see what moves. At the start and end of the
    video the missing neighbours repeat the first or last frame. The middle channel (n_frames // 2) is always frame t,
    the frame the mask belongs to.
    """
    k = n_frames // 2
    idx = np.clip(np.arange(t - k, t + k + 1), 0, video.shape[2] - 1)
    return torch.from_numpy(video[:, :, idx].transpose(2, 0, 1) / 255).float()


def box_from_mask(m):
    """(top, left, height, width) of the axis-aligned rectangle around a (1, H, W) box mask."""
    r, c = torch.where(m[0] > 0.5)
    top, left = r.min().item(), c.min().item()
    return top, left, r.max().item() - top + 1, c.max().item() - left + 1


def jitter_box(box, j=JITTER):
    """Move the box centre by up to ±j of its size, scale height and width by 1 ± j."""
    top, left, h, w = box
    u = lambda: torch.empty(1).uniform_(-j, j).item()
    cy, cx = top + h / 2 + u() * h, left + w / 2 + u() * w
    h, w = h * (1 + u()), w * (1 + u())
    return cy - h / 2, cx - w / 2, h, w


def crop_rect(box, frame_hw, margin=MARGIN):
    """Box + margin on each side, clipped to the frame -> (top, left, height, width) in pixels."""
    top, left, h, w = box
    H, W = frame_hw
    t0, l0 = max(0, round(top - margin * h)), max(0, round(left - margin * w))
    t1, l1 = min(H, round(top + h + margin * h)), min(W, round(left + w + margin * w))
    return t0, l0, t1 - t0, l1 - l0


def crop_resize(x, rect, mode):
    """Cut rect out of a (C, H, W) tensor, resize to 160×224. Frames: bilinear, masks: nearest."""
    top, left, h, w = rect
    x = x[None, :, top:top + h, left:left + w].float()
    return nnf.interpolate(x, size=CROP_HW, mode=mode, antialias=(mode == "bilinear"))[0]


def paste_back(prob, rect, cone):
    """(160, 224) map -> (H, W) map at the original size: resized into rect, 0 elsewhere and outside the cone."""
    top, left, h, w = rect
    full = torch.zeros(cone.shape)
    full[top:top + h, left:left + w] = nnf.interpolate(prob[None, None], size=(h, w), mode="bilinear")[0, 0]
    return full * torch.from_numpy(cone)


def iou(pred, true):
    """IoU of two boolean masks (NumPy arrays or PyTorch tensors)."""
    union = (pred | true).sum().item()
    return (pred & true).sum().item() / union if union else 1.0


@torch.no_grad()
def segment_video(model, item, box, batch_size=16):
    """P(valve) for every frame of a video at the original size, shape (H, W, T).

    item: a train.pkl or test.pkl video; box: (top, left, height, width) without margin, e.g. rois.json[name].
    """
    model.eval()
    device = next(model.parameters()).device
    n_frames = model.down[0][0].in_channels             # input frames the model was trained with (1 or 3)
    cone, stats = prepare_full_size(item)
    video = item["video"]
    H, W, T = video.shape
    rect = crop_rect(box, (H, W))
    cone_crop = crop_resize(torch.from_numpy(cone.astype(np.float32))[None], rect, "nearest")
    probs = np.zeros((H, W, T), dtype=np.float32)
    for start in range(0, T, batch_size):
        frames = [frame_stack(video, t, n_frames) for t in range(start, min(start + batch_size, T))]
        x = torch.stack([normalise(crop_resize(f, rect, "bilinear"), stats, cone_crop) for f in frames])
        p = torch.sigmoid(model(x.to(device))).cpu()                      # (B, 160, 224)
        for k in range(len(p)):
            probs[:, :, start + k] = paste_back(p[k], rect, cone).numpy()
    return probs


def remove_small_blobs(mask, min_frac):
    """Keep the connected regions of a 2-D 0/1 mask that are at least min_frac × the largest one.

    Removes isolated spots without shrinking the valve (unlike erosion). min_frac = 0 keeps everything.
    """
    mask = np.asarray(mask, dtype=bool)
    if min_frac <= 0 or not mask.any():
        return mask
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))       # 8-connected regions
    sizes = np.bincount(labels.ravel())[1:]
    keep = np.flatnonzero(sizes >= min_frac * sizes.max()) + 1
    return np.isin(labels, keep)


def keep_largest_patches(mask, max_patches):
    """Keep only the max_patches largest connected regions of a 2-D 0/1 mask (0 keeps everything).

    The mitral valve has 2 leaflets, and every expert label has 1 or 2 pieces, so max_patches = 2 removes separate
    false patches (chordae, papillary muscle, wall) even when the model is confident about them.
    """
    mask = np.asarray(mask, dtype=bool)
    if max_patches <= 0:
        return mask
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))       # 8-connected regions
    if n <= max_patches:
        return mask
    sizes = np.bincount(labels.ravel())[1:]
    return np.isin(labels, np.argsort(sizes)[::-1][:max_patches] + 1)


def postprocess(mask, min_frac=0.0, max_patches=0):
    """The cleanup after the threshold, per frame: remove small spots, then keep the largest patches.
    The values come from settings.json (valve_unet.ipynb, section 13); 0 switches a step off."""
    return keep_largest_patches(remove_small_blobs(mask, min_frac), max_patches)
