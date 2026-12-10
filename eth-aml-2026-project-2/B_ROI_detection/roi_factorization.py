"""Factorization stage of NN-MitralSeg (paper Section 2.1).

Piece 3: NeuMF            -- the model, Eq. (1)
Piece 4: compute_sparse_signal -- trains NeuMF (Eq. 3) and the threshold net (Eq. 4), returns S_hat

NeuMF:
    X_hat[n, t] = f_LD( u_gmf[n] * v_gmf[t] ,  u_mlp[n], v_mlp[t] )

Each pixel n and each frame t gets two small embedding vectors:
    GMF  vectors (size k)      -> multiplied element-wise (the "old" NMF-like part)
    MLP  vectors (size k_mlp)  -> concatenated and passed through a small MLP (the non-linear part)
The two results are concatenated and a final small network outputs X_hat in [0, 1].

Hyperparameters follow Appendix C: k = 2, k_mlp = 1, 10 hidden units, softplus for
non-negative embeddings, Gaussian embedding init with mean 0.5 and std 0.01, Xavier init.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from roi_video_matrix import video_to_matrix, matrix_to_video


def make_mlp(in_dim, hidden_dim, out_dim, n_layers, final_activation=None):
    """Small fully connected network: n_layers Linear layers, ReLU in between.

    final_activation: None, nn.Sigmoid(), nn.Softplus(), ... applied after the last layer.
    """
    layers = []
    dim = in_dim
    for _ in range(n_layers - 1):
        layers += [nn.Linear(dim, hidden_dim), nn.ReLU()]
        dim = hidden_dim
    layers.append(nn.Linear(dim, out_dim))
    if final_activation is not None:
        layers.append(final_activation)
    return nn.Sequential(*layers)


class NeuMF(nn.Module):
    """Neural matrix factorization of the echo matrix X (N pixels x T frames)."""

    def __init__(self, n_pixels, n_frames, k=2, k_mlp=1, hidden_dim=10):
        super().__init__()
        self.k = k

        # --- Embeddings (one row per pixel / per frame) -------------------------
        # We store "raw" values; softplus(raw) gives the non-negative embedding.
        self.u_gmf = nn.Embedding(n_pixels, k)
        self.v_gmf = nn.Embedding(n_frames, k)
        self.u_mlp = nn.Embedding(n_pixels, k_mlp)
        self.v_mlp = nn.Embedding(n_frames, k_mlp)

        # --- Networks -------------------------------------------------------------
        # MLP branch: [u_mlp, v_mlp] (2 * k_mlp numbers) -> hidden vector (hidden_dim)
        self.mlp_branch = make_mlp(2 * k_mlp, hidden_dim, hidden_dim, n_layers=2,
                                   final_activation=nn.ReLU())
        # Output head: [gmf product (k), mlp output (hidden_dim)] -> X_hat in [0, 1]
        self.head = make_mlp(k + hidden_dim, hidden_dim, 1, n_layers=3,
                             final_activation=nn.Sigmoid())

        self._init_weights()

    # ------------------------------------------------------------------------------
    def _init_weights(self):
        # Embeddings: we want softplus(raw) ~ N(0.5, 0.01), so we set raw to the
        # inverse softplus of 0.5 (log(e^0.5 - 1) ~ -0.43) plus small Gaussian noise.
        raw_mean = math.log(math.exp(0.5) - 1.0)
        for emb in (self.u_gmf, self.v_gmf, self.u_mlp, self.v_mlp):
            nn.init.normal_(emb.weight, mean=raw_mean, std=0.01)
        # Linear layers: Xavier with gain 1, zero bias
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)

    def embeddings(self, pixel_idx, frame_idx):
        """Non-negative embeddings for a batch of (pixel, frame) pairs."""
        return (F.softplus(self.u_gmf(pixel_idx)), F.softplus(self.v_gmf(frame_idx)),
                F.softplus(self.u_mlp(pixel_idx)), F.softplus(self.v_mlp(frame_idx)))

    def forward(self, pixel_idx, frame_idx):
        """Predict X_hat[n, t] for a batch of indices.

        pixel_idx, frame_idx : LongTensor of shape (batch,)
        returns              : FloatTensor of shape (batch,), values in [0, 1]
        """
        u_gmf, v_gmf, u_mlp, v_mlp = self.embeddings(pixel_idx, frame_idx)

        gmf_out = u_gmf * v_gmf                                       # (batch, k)
        mlp_out = self.mlp_branch(torch.cat([u_mlp, v_mlp], dim=1))   # (batch, hidden)
        x_hat = self.head(torch.cat([gmf_out, mlp_out], dim=1))       # (batch, 1)
        return x_hat.squeeze(1)

    def regularization(self, pixel_idx, frame_idx):
        """Squared L2 norm of the embeddings in the batch: the beta-term of Eq. (3)."""
        return sum((e ** 2).sum() for e in self.embeddings(pixel_idx, frame_idx))

    # Parameter groups for the alternating optimization of Eq. (3)
    def embedding_parameters(self):
        return [self.u_gmf.weight, self.v_gmf.weight, self.u_mlp.weight, self.v_mlp.weight]

    def network_parameters(self):
        return list(self.mlp_branch.parameters()) + list(self.head.parameters())


def _predict_all(model, n_pixels, n_frames, device, chunk=100_000):
    """X_hat for every (pixel, frame) entry, returned as an (N, T) tensor."""
    out = []
    with torch.no_grad():
        for start in range(0, n_pixels * n_frames, chunk):
            idx = torch.arange(start, min(start + chunk, n_pixels * n_frames), device=device)
            out.append(model(idx // n_frames, idx % n_frames))
    return torch.cat(out).reshape(n_pixels, n_frames)


def compute_sparse_signal(video, epochs=15, threshold_epochs=15, batch_size=10_000,
                          lr=0.005, beta=0.1, lam=0.3, device="cpu", verbose=True):
    """Piece 4: run the whole factorization stage on one video.

    1. Train NeuMF to reconstruct X (Eq. 3), alternating network and embedding updates.
    2. Train the threshold network on the remainder X - X_hat (Eq. 4), NeuMF frozen.
    3. Return the sparse signal S_hat (and X_hat) as videos of shape (T, h, w).

    Returns
    -------
    S_video, X_hat_video : np.ndarray, shape (T, h, w)
    model                : the trained NeuMF (its frame embeddings are useful later)
    """
    # --- Data: video -> X (N x T), flattened so entry i = (pixel i // T, frame i % T)
    X_np, frame_shape = video_to_matrix(video)
    N, T = X_np.shape
    X = torch.from_numpy(X_np).to(device)
    x_flat = X.reshape(-1)
    n_entries = N * T

    # --- Step 1: NeuMF, Eq. (3) ----------------------------------------------------
    model = NeuMF(N, T).to(device)
    opt_net = torch.optim.Adam(model.network_parameters(), lr=lr)
    opt_emb = torch.optim.Adam(model.embedding_parameters(), lr=lr)

    def reconstruction_loss(idx):
        p, f = idx // T, idx % T
        err = ((x_flat[idx] - model(p, f)) ** 2).sum()
        return (err + beta * model.regularization(p, f)) / len(idx)

    for epoch in range(epochs):
        perm = torch.randperm(n_entries, device=device)
        total = 0.0
        for start in range(0, n_entries, batch_size):
            idx = perm[start:start + batch_size]
            # (a) update the networks, embeddings frozen
            opt_net.zero_grad()
            reconstruction_loss(idx).backward()
            opt_net.step()
            # (b) update the embeddings, networks frozen
            opt_emb.zero_grad()
            loss = reconstruction_loss(idx)
            loss.backward()
            opt_emb.step()
            total += loss.item() * len(idx)
        if verbose:
            print(f"[NeuMF]     epoch {epoch + 1:2d}/{epochs}  loss {total / n_entries:.5f}")

    # --- Step 2: threshold network, Eq. (4) ----------------------------------------
    X_hat = _predict_all(model, N, T, device)
    residual = (X - X_hat).reshape(-1, 1)                      # each entry is one input

    threshold_net = make_mlp(1, 10, 1, n_layers=3, final_activation=nn.Softplus()).to(device)
    opt_thr = torch.optim.Adam(threshold_net.parameters(), lr=lr)

    for epoch in range(threshold_epochs):
        perm = torch.randperm(n_entries, device=device)
        total = 0.0
        for start in range(0, n_entries, batch_size):
            r = residual[perm[start:start + batch_size]]
            s = threshold_net(r)
            loss = (((r - s) ** 2).sum() + lam * s.abs().sum()) / len(r)
            opt_thr.zero_grad()
            loss.backward()
            opt_thr.step()
            total += loss.item() * len(r)
        if verbose:
            print(f"[Threshold] epoch {epoch + 1:2d}/{threshold_epochs}  loss {total / n_entries:.5f}")

    # --- Step 3: back to videos -------------------------------------------------------
    with torch.no_grad():
        S_hat = threshold_net(residual).reshape(N, T)
    S_video = matrix_to_video(S_hat.cpu().numpy(), frame_shape)
    X_hat_video = matrix_to_video(X_hat.cpu().numpy(), frame_shape)
    return S_video, X_hat_video, model


if __name__ == "__main__":
    # Quick self-test with a tiny "video": 6 pixels x 4 frames
    torch.manual_seed(0)
    model = NeuMF(n_pixels=6, n_frames=4)

    pixel_idx = torch.tensor([0, 1, 5, 3])
    frame_idx = torch.tensor([0, 3, 2, 1])
    x_hat = model(pixel_idx, frame_idx)

    print("X_hat for 4 (pixel, frame) pairs:", x_hat.detach().numpy())
    assert x_hat.shape == (4,)
    assert ((x_hat >= 0) & (x_hat <= 1)).all()

    u_gmf = model.embeddings(pixel_idx, frame_idx)[0]
    print("mean GMF pixel embedding (should be ~0.5):", u_gmf.mean().item())
    assert (u_gmf >= 0).all()

    n_emb = sum(p.numel() for p in model.embedding_parameters())
    n_net = sum(p.numel() for p in model.network_parameters())
    print(f"embedding parameters: {n_emb}, network parameters: {n_net}")

    # Tiny end-to-end run of compute_sparse_signal on a random 8x8 video, 10 frames
    video = np.random.rand(10, 8, 8).astype(np.float32)
    S_video, X_hat_video, _ = compute_sparse_signal(video, epochs=2, threshold_epochs=2,
                                                    batch_size=64, verbose=False)
    assert S_video.shape == video.shape and X_hat_video.shape == video.shape
    assert (S_video >= 0).all()
    print("All checks passed.")
