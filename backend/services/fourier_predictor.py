"""
Fourier Predictor (Step 2)
===========================
Predicts the full 200-point q_local_Pa time-series at a given port.

EXACT feature engineering from notebook Cell 100:

    t_max = 1.99
    time_norm = Time_s / t_max
    for k in [1, 2, 3, 4, 5]:
        sin_tk = sin(2π·k·time_norm)
        cos_tk = cos(2π·k·time_norm)

    feature_cols_time_qsteady = [
        "Velocity_m_s", "Alpha_deg", "x/c", "y_mm", "surface_flag",
        "q_steady_Pa",
        "Time_s", "time_norm",
        "sin_t1", "cos_t1", "sin_t2", "cos_t2",
        "sin_t3", "cos_t3", "sin_t4", "cos_t4",
        "sin_t5", "cos_t5",
    ]
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.model_loader import ModelLoader
from utils.fourier_basis import TEMPORAL_FEATURE_MATRIX, TIMES


def predict_pressure_curve(
    velocity:     float,   # m/s
    aoa:          float,   # degrees
    x_c:          float,   # normalised chord (x/c)
    y_mm:         float,   # mm
    surface_flag: int,     # upper=0, lower=1
    q_steady:     float,   # Pa — Step 1 output
) -> np.ndarray:
    """
    Predict the full 200-point q_local_Pa pressure-vs-time curve.

    Uses vectorised batch inference for efficiency: builds a (200, 18) input
    matrix and calls model.predict once instead of 200 separate calls.

    Returns
    -------
    np.ndarray of shape (200,)
        q_local_Pa values at each of the 200 timesteps (0.00–1.99 s).
    """
    loader = ModelLoader.get()

    # TEMPORAL_FEATURE_MATRIX: shape (200, 12)
    # Columns: [Time_s, time_norm, sin_t1, cos_t1, ... sin_t5, cos_t5]
    n_steps = TEMPORAL_FEATURE_MATRIX.shape[0]   # 200

    # Static condition features — broadcast across all timesteps
    condition = np.array(
        [[velocity, aoa, x_c, y_mm, surface_flag, q_steady]] * n_steps,
        dtype="float32"
    )  # shape (200, 6)

    # Concatenate: [velocity, aoa, x/c, y_mm, surface_flag, q_steady | Time_s, time_norm, sin_t1..5, cos_t1..5]
    X = np.concatenate([condition, TEMPORAL_FEATURE_MATRIX], axis=1)  # shape (200, 18)

    # Scale, predict, inverse-scale
    X_scaled  = loader.fourier_in_scaler.transform(X)
    y_norm    = loader.fourier_model.predict(X_scaled, verbose=0).flatten()   # shape (200,)
    q_local   = loader.fourier_out_scaler.inverse_transform(
        y_norm.reshape(-1, 1)
    ).flatten()   # shape (200,)

    return q_local


def compute_pressure_stats(q_curve: np.ndarray, times: np.ndarray = TIMES) -> dict:
    """
    Compute summary statistics for a predicted pressure curve.

    Returns
    -------
    dict with keys: peak, minimum, mean, pressure_range, time_of_peak
    """
    return {
        "peak":           float(q_curve.max()),
        "minimum":        float(q_curve.min()),
        "mean":           float(q_curve.mean()),
        "pressure_range": float(q_curve.max() - q_curve.min()),
        "time_of_peak":   float(times[int(q_curve.argmax())]),
        "time_of_min":    float(times[int(q_curve.argmin())]),
    }
