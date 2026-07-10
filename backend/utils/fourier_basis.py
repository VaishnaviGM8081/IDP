"""
Fourier Temporal Basis Functions
==================================
Verified from training notebook (Modelling_IDP.ipynb, Cell 100 & 108).

EXACT implementation from notebook:

    t_max = time_df["Time_s"].max()   # = 1.99 s
    time_df["time_norm"] = time_df["Time_s"] / t_max

    for k in [1, 2, 3, 4, 5]:
        time_df[f"sin_t{k}"] = np.sin(2 * np.pi * k * time_df["time_norm"])
        time_df[f"cos_t{k}"] = np.cos(2 * np.pi * k * time_df["time_norm"])

The 10 Fourier features are always provided TOGETHER with Time_s and time_norm,
making 12 temporal features total (features 6-17 of the 18-feature input vector).
"""

import numpy as np

# ── Physical time axis ────────────────────────────────────────────────────────
N_TIMESTEPS = 200
T_MAX       = 1.99                                        # max Time_s in dataset
TIMES       = np.array([t * 0.01 for t in range(200)])   # [0.00, 0.01, ..., 1.99]
TIME_NORMS  = TIMES / T_MAX                               # [0.0, ..., 1.0]
HARMONICS   = [1, 2, 3, 4, 5]                             # k values used in training


def compute_temporal_features(time_s: float) -> np.ndarray:
    """
    Compute the 12-dimensional temporal feature vector for a given time value.

    Matches the exact feature engineering from the training notebook:
        [Time_s, time_norm, sin_t1, cos_t1, sin_t2, cos_t2,
                            sin_t3, cos_t3, sin_t4, cos_t4,
                            sin_t5, cos_t5]

    Parameters
    ----------
    time_s : float
        Physical time in seconds (0.00 to 1.99).

    Returns
    -------
    np.ndarray of shape (12,)
    """
    time_norm = time_s / T_MAX
    features = [time_s, time_norm]
    for k in HARMONICS:
        features.append(np.sin(2 * np.pi * k * time_norm))
        features.append(np.cos(2 * np.pi * k * time_norm))
    return np.array(features, dtype=np.float32)   # shape (12,)


def compute_temporal_features_by_index(timestep_index: int) -> np.ndarray:
    """
    Compute temporal features for a given timestep index (0-based).

    Parameters
    ----------
    timestep_index : int
        Index into the 200-step simulation (0 → time=0.00 s, 199 → time=1.99 s).

    Returns
    -------
    np.ndarray of shape (12,)
    """
    time_s = TIMES[timestep_index]
    return compute_temporal_features(time_s)


def build_temporal_feature_matrix() -> np.ndarray:
    """
    Pre-compute the full temporal feature matrix for all 200 timesteps.

    Returns
    -------
    np.ndarray of shape (200, 12)
        Row i = temporal features at timestep i.
        Columns: [Time_s, time_norm, sin_t1, cos_t1, sin_t2, cos_t2,
                  sin_t3, cos_t3, sin_t4, cos_t4, sin_t5, cos_t5]
    """
    return np.stack([
        compute_temporal_features(t) for t in TIMES
    ])


# Pre-computed matrix for efficient batch inference
TEMPORAL_FEATURE_MATRIX = build_temporal_feature_matrix()   # shape (200, 12)

TEMPORAL_FEATURE_NAMES = [
    "Time_s", "time_norm",
    "sin_t1", "cos_t1",
    "sin_t2", "cos_t2",
    "sin_t3", "cos_t3",
    "sin_t4", "cos_t4",
    "sin_t5", "cos_t5",
]


# ── Validation ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    mat = TEMPORAL_FEATURE_MATRIX
    print(f"Temporal feature matrix shape : {mat.shape}")
    print(f"Time_s    range : {mat[:,0].min():.2f} -> {mat[:,0].max():.2f}")
    print(f"time_norm range : {mat[:,1].min():.4f} -> {mat[:,1].max():.4f}")
    print()
    print(f"{'Feature':<12}  {'mean':>8}  {'std':>8}  {'min':>8}  {'max':>8}")
    print("-" * 55)
    for i, name in enumerate(TEMPORAL_FEATURE_NAMES):
        col = mat[:, i]
        print(f"{name:<12}  {col.mean():8.4f}  {col.std():8.4f}  {col.min():8.4f}  {col.max():8.4f}")

    # sin/cos features should have std ≈ 0.707 and mean ≈ 0
    sin_cos = mat[:, 2:]
    assert np.allclose(sin_cos.std(axis=0), 0.707, atol=0.05), \
        "sin/cos std mismatch — check harmonic computation"
    print("\nAll sin/cos stds within 0.05 of 0.707 ✓")
