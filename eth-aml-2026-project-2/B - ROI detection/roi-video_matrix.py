"""ROI detection, step 1: reshape an echo video into the matrix X (N x T) and back.

The input video is assumed to be already preprocessed (and augmented, for training)
by the separate preprocessing part of the project.

Convention used throughout the project:
    video  : NumPy array of shape (T, h, w)  -- T frames of h x w pixels
    X      : NumPy array of shape (N, T)     -- N = h * w pixels (rows), T frames (columns)

Pixel (i, j) of a frame becomes row n = i * w + j of X (row-major / "C" order).
"""

import numpy as np


def video_to_matrix(video):
    """Turn a video into the matrix X used for the factorization.

    Parameters
    ----------
    video : np.ndarray
        Shape (T, h, w) for grayscale or (T, h, w, 3) for colour.
        Integer videos (e.g. uint8, 0-255) are scaled to [0, 1].

    Returns
    -------
    X : np.ndarray, shape (N, T), float32, values in [0, 1]
        Column t is frame t flattened; row n is the time series of pixel n.
    frame_shape : tuple (h, w)
        Needed by matrix_to_video to undo the reshape.
    """
    video = np.asarray(video)

    # 1. Colour -> grayscale (echo videos are gray, often stored as RGB)
    if video.ndim == 4:
        video = video.mean(axis=-1)
    if video.ndim != 3:
        raise ValueError(f"Expected shape (T, h, w) or (T, h, w, 3), got {video.shape}")

    # 2. Scale to [0, 1] (the network's sigmoid output lives in [0, 1])
    if np.issubdtype(video.dtype, np.integer):
        video = video / 255.0
    video = video.astype(np.float32)

    # 3. Core reshape: (T, h, w) -> (T, N) -> (N, T)
    T, h, w = video.shape
    X = video.reshape(T, h * w).T

    return X, (h, w)


def matrix_to_video(X, frame_shape):
    """Inverse of video_to_matrix: turn an (N, T) matrix back into a (T, h, w) video.

    Use it to look at the reconstruction X_hat or the sparse signal S_hat as images.
    """
    h, w = frame_shape
    N, T = X.shape
    if N != h * w:
        raise ValueError(f"X has {N} rows but frame_shape gives h*w = {h * w}")

    # Undo step 3: (N, T) -> (T, N) -> (T, h, w), same row-major order
    return X.T.reshape(T, h, w)


if __name__ == "__main__":
    # Tiny test video: T=4 frames of h=2 x w=3, every value unique and readable
    video = np.arange(4 * 2 * 3).reshape(4, 2, 3).astype(np.float32)
    X, frame_shape = video_to_matrix(video)

    print("video shape:", video.shape)
    print("X shape    :", X.shape)
    print("X =\n", X)

    # Check 1: shape is (N, T) = (6, 4)
    assert X.shape == (6, 4)

    # Check 2: column t of X, reshaped, is frame t
    for t in range(4):
        assert np.array_equal(X[:, t].reshape(frame_shape), video[t])

    # Check 3: round trip gives back the original video
    assert np.array_equal(matrix_to_video(X, frame_shape), video)

    # Check 4: uint8 input is scaled to [0, 1]
    X8, _ = video_to_matrix(np.full((2, 2, 2), 255, dtype=np.uint8))
    assert X8.max() == 1.0

    print("All checks passed.")