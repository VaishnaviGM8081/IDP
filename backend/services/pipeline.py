"""
Full Prediction Pipeline
=========================
Orchestrates Step 1 (q_steady) → Step 2 (pressure curve) → statistics.

Usage:
    from backend.services.pipeline import predict_for_point
    result = predict_for_point(velocity=30, aoa=5, point_id="P7")
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.steady_predictor   import predict_q_steady
from services.fourier_predictor  import predict_pressure_curve, compute_pressure_stats
from utils.point_selector        import get_point, AirfoilPoint
from utils.fourier_basis         import TIMES


def predict_for_point(
    velocity: float,    # m/s,     range 20–50
    aoa:      float,    # degrees, range −5 to 20
    point_id: str,      # e.g. "P7", "M_3_4"
) -> dict:
    """
    Full end-to-end prediction for a given operating condition and port location.

    Parameters
    ----------
    velocity : float — freestream velocity in m/s
    aoa      : float — angle of attack in degrees
    point_id : str  — port or midpoint ID (see point_selector.py)

    Returns
    -------
    dict:
        point        : point metadata
        q_steady     : Step 1 result (Pa)
        time         : list of 200 time values (s)
        q_local      : list of 200 predicted q_local_Pa values
        stats        : peak, min, mean, range, time_of_peak, time_of_min
    """
    # Resolve port geometry
    point: AirfoilPoint = get_point(point_id)

    # STEP 1 — Predict q_steady
    q_steady = predict_q_steady(
        velocity=velocity,
        aoa=aoa,
        x_c=point.x_c,
        y_mm=point.y_mm,
        surface_flag=point.surface_flag,
    )

    # STEP 2 — Predict 200-point pressure curve
    q_curve = predict_pressure_curve(
        velocity=velocity,
        aoa=aoa,
        x_c=point.x_c,
        y_mm=point.y_mm,
        surface_flag=point.surface_flag,
        q_steady=q_steady,
    )

    # Statistics
    stats = compute_pressure_stats(q_curve, TIMES)

    return {
        "point": {
            "id":              point.id,
            "label":           point.label,
            "port_no":         point.port_no,
            "x_c":             point.x_c,
            "x_mm":            point.x_mm,
            "y_mm":            point.y_mm,
            "surface":         point.surface,
            "surface_flag":    point.surface_flag,
            "is_interpolated": point.is_interpolated,
        },
        "inputs": {
            "velocity_m_s": velocity,
            "alpha_deg":    aoa,
        },
        "q_steady": q_steady,
        "time":     TIMES.tolist(),
        "q_local":  q_curve.tolist(),
        "stats":    stats,
    }
