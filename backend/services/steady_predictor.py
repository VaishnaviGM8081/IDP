"""
Steady Predictor (Step 1)
==========================
Predicts q_steady_Pa from [Velocity, AOA, x/c, y_mm, surface_flag].

Verified feature order from notebook Cell 19:
    feature_cols = ["Velocity_m_s", "Alpha_deg", "x/c", "y_mm", "surface_flag"]
    target_col   = "q_steady_Pa"
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.model_loader import ModelLoader
from config.settings import STEADY_INPUT_FEATURES, VELOCITY_MIN, VELOCITY_MAX, AOA_MIN, AOA_MAX


def predict_q_steady(
    velocity: float,    # m/s,    range 20–50
    aoa: float,         # degrees, range −5 to 20
    x_c: float,         # normalised chord, range 0–0.75  (column "x/c")
    y_mm: float,        # mm, range −12 to +12
    surface_flag: int,  # upper=0, lower=1  (notebook Cell 18)
) -> float:
    """
    Predict the steady-state local dynamic pressure at a given port location.

    Returns
    -------
    float
        q_steady_Pa — predicted steady pressure in Pascals (raw, not normalised).
    """
    loader = ModelLoader.get()

    # Build input array in exact feature order matching the scaler
    # [Velocity_m_s, Alpha_deg, x/c, y_mm, surface_flag]
    X = np.array([[velocity, aoa, x_c, y_mm, surface_flag]], dtype="float32")
    X_scaled = loader.steady_scaler.transform(X)
    q_steady = float(loader.steady_model.predict(X_scaled, verbose=0)[0][0])
    return q_steady
