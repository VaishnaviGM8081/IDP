"""
CFD Pressure Prediction Dashboard — Flask API
==============================================
Serves both the REST endpoints and the static frontend.

Endpoints:
    GET  /                    → serve frontend/index.html
    GET  /api/ports           → list all 43 selectable points
    GET  /api/model-info      → model architecture metadata
    POST /api/predict         → full prediction pipeline
    GET  /api/health          → health check

Usage:
    python backend/api/app.py
"""

import sys, os, json, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify, send_from_directory

# ── Manual CORS (no flask-cors needed) ────────────────────────────────────────
app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(__file__), "..", "..", "frontend"),
    static_url_path="",
)

@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    frontend_dir = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
    target = os.path.join(frontend_dir, path)
    if path and os.path.isfile(target):
        return send_from_directory(frontend_dir, path)
    return send_from_directory(frontend_dir, "index.html")

# ── Lazy model loader ─────────────────────────────────────────────────────────
_pipeline_ready = False
_pipeline_error  = None

def _ensure_pipeline():
    global _pipeline_ready, _pipeline_error
    if _pipeline_ready:
        return True
    try:
        from services.model_loader import ModelLoader
        ModelLoader.get()
        _pipeline_ready = True
        return True
    except Exception as e:
        _pipeline_error = str(e)
        return False

# ── Import utilities (no TF needed) ───────────────────────────────────────────
from utils.point_selector import list_all_points, get_point, ORIGINAL_PORTS
from utils.fourier_basis  import TIMES, N_TIMESTEPS, T_MAX, HARMONICS
from config.settings      import (
    STEADY_INPUT_FEATURES, FOURIER_INPUT_FEATURES,
    VELOCITY_MIN, VELOCITY_MAX, VELOCITY_TRAIN,
    AOA_MIN, AOA_MAX, AOA_TRAIN,
    N_ORIGINAL_PORTS, N_MIDPOINTS, N_TOTAL_POINTS,
)

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/health")
def health():
    return jsonify({
        "status":         "ok",
        "pipeline_ready": _pipeline_ready,
        "pipeline_error": _pipeline_error,
        "n_timesteps":    N_TIMESTEPS,
        "t_max_s":        T_MAX,
    })


@app.route("/api/ports")
def get_ports():
    """Return all 43 selectable points."""
    return jsonify({
        "total": N_TOTAL_POINTS,
        "n_original": N_ORIGINAL_PORTS,
        "n_midpoints": N_MIDPOINTS,
        "points": list_all_points(),
    })


@app.route("/api/model-info")
def model_info():
    """Return model architecture metadata (no TF needed)."""
    return jsonify({
        "steady_model": {
            "name": "q_steady MLP",
            "file": "steady_model.keras",
            "architecture": "Sequential",
            "layers": [
                {"type": "Input",  "shape": [5]},
                {"type": "Dense",  "units": 128, "activation": "relu"},
                {"type": "Dense",  "units": 128, "activation": "relu"},
                {"type": "Dense",  "units":  64, "activation": "relu"},
                {"type": "Dense",  "units":   1, "activation": "linear"},
            ],
            "n_inputs":  5,
            "n_outputs": 1,
            "input_features": STEADY_INPUT_FEATURES,
            "output": "q_steady_Pa (raw Pa, no output scaler)",
            "scaler": "StandardScaler on 5 features",
        },
        "fourier_model": {
            "name": "Fourier Time-MLP",
            "file": "final_fourier_qsteady_model.keras",
            "architecture": "Sequential",
            "layers": [
                {"type": "Input",  "shape": [18]},
                {"type": "Dense",  "units": 256, "activation": "relu"},
                {"type": "Dense",  "units": 256, "activation": "relu"},
                {"type": "Dense",  "units": 128, "activation": "relu"},
                {"type": "Dense",  "units":  64, "activation": "relu"},
                {"type": "Dense",  "units":   1, "activation": "linear"},
            ],
            "n_inputs":  18,
            "n_outputs": 1,
            "input_features": FOURIER_INPUT_FEATURES,
            "output": "q_local_Pa (normalised; inverse_transform applied)",
            "input_scaler":  "StandardScaler on 18 features",
            "output_scaler": "StandardScaler on 1 feature (mean=364.18, std=166.26)",
            "timesteps": N_TIMESTEPS,
            "harmonics": HARMONICS,
            "t_max_s":   T_MAX,
        },
        "pipeline": {
            "step1": "Predict q_steady from [velocity, aoa, x/c, y_mm, surface_flag]",
            "step2": "Predict 200-pt curve from [step1 + Time_s/time_norm/sin/cos features]",
            "inference": "Vectorised batch (200×18 matrix → single model.predict call)",
        },
    })


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    """
    Full prediction pipeline.

    Request body (JSON):
        {
            "velocity":  30.0,   // m/s, 20–50
            "aoa":        5.0,   // degrees, -5 to 20
            "point_id":  "P7"   // port or midpoint ID
        }

    Response:
        {
            "point":    { ...port metadata... },
            "inputs":   { "velocity_m_s": 30, "alpha_deg": 5 },
            "q_steady": 1234.5,
            "time":     [0.00, 0.01, ..., 1.99],
            "q_local":  [...200 values...],
            "stats":    { "peak": ..., "minimum": ..., "mean": ..., ... }
        }
    """
    if request.method == "OPTIONS":
        return jsonify({}), 200

    body = request.get_json(force=True)
    velocity  = float(body.get("velocity", 30))
    aoa       = float(body.get("aoa", 5))
    point_id  = str(body.get("point_id", "P7"))

    # Validate ranges
    if not (VELOCITY_MIN <= velocity <= VELOCITY_MAX):
        return jsonify({"error": f"velocity must be {VELOCITY_MIN}–{VELOCITY_MAX} m/s"}), 400
    if not (AOA_MIN <= aoa <= AOA_MAX):
        return jsonify({"error": f"aoa must be {AOA_MIN}–{AOA_MAX} degrees"}), 400

    # Ensure models are loaded
    if not _ensure_pipeline():
        return jsonify({"error": f"Models not loaded: {_pipeline_error}"}), 503

    try:
        from services.pipeline import predict_for_point
        result = predict_for_point(velocity=velocity, aoa=aoa, point_id=point_id)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/range-info")
def range_info():
    """Return valid slider ranges and training values for the frontend."""
    return jsonify({
        "velocity": {"min": VELOCITY_MIN, "max": VELOCITY_MAX,
                     "train_values": VELOCITY_TRAIN, "unit": "m/s"},
        "aoa":      {"min": AOA_MIN,      "max": AOA_MAX,
                     "train_values": AOA_TRAIN,     "unit": "degrees"},
        "surface_flag": {"upper": 0, "lower": 1},
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  CFD Pressure Prediction Dashboard — API Server")
    print("=" * 60)
    print(f"  Frontend : http://127.0.0.1:5000")
    print(f"  API docs : http://127.0.0.1:5000/api/health")
    print()
    print("  Pre-loading models...")
    _ensure_pipeline()
    if _pipeline_ready:
        print("  ✓ Models loaded successfully")
    else:
        print(f"  ✗ Model load failed: {_pipeline_error}")
        print("  Running in degraded mode — prediction endpoint will return 503")
    print()
    app.run(host="127.0.0.1", port=5000, debug=False)
