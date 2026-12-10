"""ROI detection with a U-Net, using the raw frame + the sparse signal S_hat as input.

Piece 5: UNet         -- the network (paper Appendix D)
Piece 6: train_unet   -- training on expert ROI masks (1 inside the ROI rectangle, 0 outside)
Piece 7: predict_roi  -- video -> S_hat -> U-Net -> one fixed-size ROI per video

Helpers:
    make_inputs   -- builds the U-Net input per frame: channel 0 = raw frame, channel 1 = S_hat
    masks_to_roi  -- U-Net probability maps -> one ROI window (as in paper Appendix D)
    crop_to_roi   -- cuts the ROI out of a video, for the valve-detection part

Videos arrive already preprocessed (and augmented, for training) from the preprocessing part.
Split your data BY PATIENT into train / validation / test before calling train_unet.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ======================================================================================
# Piece 5: the network
# ======================================================================================
class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions, each followed by ReLU."""

    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """U-Net as in Appendix D: 18 3x3 conv layers, 4 max-poolings, 2x2 up-convolutions,
    and a final 1x1 convolution. Outputs logits; apply a sigmoid to get probabilities.

    Image height and width must be divisible by 16 (4 poolings of factor 2).
    """

    def __init__(self, in_channels=2, base_channels=16):
        super().__init__()
        c = [base_channels * 2 ** i for i in range(5)]       # e.g. 16, 32, 64, 128, 256

        # Encoder: 4 levels (8 conv layers), each followed by 2x2 max pooling
        self.down = nn.ModuleList([ConvBlock(in_channels, c[0])] +
                                  [ConvBlock(c[i], c[i + 1]) for i in range(3)])
        self.pool = nn.MaxPool2d(2)

        # Bottleneck (2 conv layers)
        self.bottleneck = ConvBlock(c[3], c[4])

        # Decoder: 4 levels of up-convolution + conv block (8 conv layers)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], kernel_size=2, stride=2)
                                 for i in reversed(range(4))])
        self.dec = nn.ModuleList([ConvBlock(2 * c[i], c[i]) for i in reversed(range(4))])

        # Output: 1x1 convolution to one channel (inside ROI vs outside)
        self.out = nn.Conv2d(c[0], 1, kernel_size=1)

    def forward(self, x):
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)              # saved for the skip connection
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))
        return self.out(x).squeeze(1)    # (batch, H, W) logits


# ======================================================================================
# Helper: build the U-Net inputs
# ======================================================================================
def make_inputs(video, S_video):
    """Stack raw frames and S_hat frames as channels.

    video, S_video : arrays of shape (T, H, W), values in [0, 1]
    returns        : float32 array of shape (T, 2, H, W)
    """
    video = np.asarray(video, dtype=np.float32)
    if video.max() > 1.0:
        video = video / 255.0
    return np.stack([video, np.asarray(S_video, dtype=np.float32)], axis=1)


# ======================================================================================
# Piece 6: training
# ======================================================================================
class _FrameDataset(Dataset):
    """(input, mask) pairs, served as tensors."""

    def __init__(self, images, masks):
        self.images = torch.from_numpy(images.astype(np.float32))   # (M, C, H, W)
        self.masks = torch.from_numpy(masks.astype(np.float32))     # (M, H, W), values 0 or 1

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i], self.masks[i]


def _dice(logits, masks, eps=1e-6):
    pred = (torch.sigmoid(logits) > 0.5).float()
    inter = (pred * masks).sum()
    return ((2 * inter + eps) / (pred.sum() + masks.sum() + eps)).item()


def train_unet(train_images, train_masks, val_images, val_masks,
               epochs=200, patience=15, batch_size=16, lr=1e-3, device="cpu", verbose=True):
    """Train the U-Net with binary cross-entropy, Adam and early stopping (Appendix D).

    train_images, val_images : arrays (M, C, H, W), e.g. from make_inputs
                               (already augmented in preprocessing, if wanted)
    train_masks,  val_masks  : arrays (M, H, W) with 1 = inside the expert ROI, 0 = outside
    Returns the model with the weights of the best validation epoch.
    """
    train_loader = DataLoader(_FrameDataset(train_images, train_masks),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_FrameDataset(val_images, val_masks), batch_size=batch_size)

    model = UNet(in_channels=train_images.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    loss_fn = nn.BCEWithLogitsLoss()                     # sigmoid + binary cross-entropy

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(epochs):
        # --- training
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

        # --- validation
        model.eval()
        val_loss, val_dice = 0.0, 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += loss_fn(logits, y).item() * len(x)
                val_dice += _dice(logits, y) * len(x)
        val_loss /= len(val_loader.dataset)
        val_dice /= len(val_loader.dataset)
        if verbose:
            print(f"[U-Net] epoch {epoch + 1:3d}  val loss {val_loss:.4f}  val Dice {val_dice:.3f}")

        # --- early stopping: keep the best weights, stop after `patience` bad epochs
        if val_loss < best_loss:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    return model


# ======================================================================================
# Piece 7: inference -> one ROI per video
# ======================================================================================
def masks_to_roi(prob_maps, roi_size=(60, 80)):
    """Turn per-frame ROI probability maps into one fixed-size window (paper Appendix D).

    Average the maps over all frames, take the centre of mass of the average, and place a
    window of fixed size roi_size = (height, width) around it, kept inside the image.

    prob_maps : array (T, H, W) with values in [0, 1]
    returns   : (top, left, height, width) in pixels
    """
    mean_map = prob_maps.mean(axis=0)
    H, W = mean_map.shape
    h, w = roi_size
    total = mean_map.sum()
    if total == 0:                                   # nothing detected: fall back to the centre
        cy, cx = (H - 1) / 2, (W - 1) / 2
    else:
        rows, cols = np.indices(mean_map.shape)
        cy, cx = (rows * mean_map).sum() / total, (cols * mean_map).sum() / total
    top = int(np.clip(round(cy - h / 2), 0, H - h))
    left = int(np.clip(round(cx - w / 2), 0, W - w))
    return top, left, h, w


def crop_to_roi(video, roi):
    """Cut the ROI out of every frame: (T, H, W) -> (T, height, width)."""
    top, left, h, w = roi
    return video[:, top:top + h, left:left + w]


def predict_roi(model, video, S_video=None, roi_size=(60, 80), device="cpu", batch_size=16):
    """Detect the ROI of one video.

    video   : array (T, H, W), already preprocessed
    S_video : the sparse signal for this video; computed here if not given (slow)
    returns : roi = (top, left, height, width), and the per-frame probability maps (T, H, W)
    """
    if S_video is None:
        # Imported here so this module still loads while roi_factorization is unfinished
        from roi_factorization import compute_sparse_signal
        S_video, _, _ = compute_sparse_signal(video, device=device)
    inputs = torch.from_numpy(make_inputs(video, S_video))

    model.eval().to(device)
    probs = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            logits = model(inputs[start:start + batch_size].to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
    prob_maps = np.concatenate(probs)
    return masks_to_roi(prob_maps, roi_size), prob_maps


if __name__ == "__main__":
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # Check 1: the U-Net keeps the image size and has 18 + 1 conv layers
    model = UNet(in_channels=2)
    out = model(torch.rand(3, 2, 64, 64))
    assert out.shape == (3, 64, 64)
    n_conv3 = sum(1 for m in model.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3))
    print("3x3 conv layers:", n_conv3)
    assert n_conv3 == 18

    # Check 2: a tiny training run on random data with rectangular ROI masks (2 epochs)
    images = rng.random((8, 2, 32, 32)).astype(np.float32)
    masks = np.zeros((8, 32, 32), dtype=np.float32)
    masks[:, 10:18, 12:24] = 1
    model = train_unet(images[:6], masks[:6], images[6:], masks[6:],
                        epochs=2, batch_size=4, verbose=False)

    # Check 3: masks_to_roi finds the centre of a known rectangle
    roi = masks_to_roi(masks, roi_size=(8, 12))
    print("ROI from the expert masks:", roi)
    assert roi == (10, 12, 8, 12)

    # Check 4: predict_roi returns a window inside the image, and crop_to_roi its pixels
    video, S_video = images[:, 0], images[:, 1]
    roi, prob_maps = predict_roi(model, video, S_video, roi_size=(8, 12))
    assert prob_maps.shape == (8, 32, 32)
    assert crop_to_roi(video, roi).shape == (8, 8, 12)
    print("All checks passed.")