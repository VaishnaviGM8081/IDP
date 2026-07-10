"""
Backend Configuration Settings
================================
Central configuration for the CFD Pressure Prediction pipeline.
Verified from training notebook: Modelling_IDP.ipynb
"""

import os

# ── Project Root ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Model Paths ───────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(BASE_DIR, "..", "saved_models")

STEADY_MODEL_PATH  = os.path.join(MODELS_DIR, "base_mlp_for_q_steady_pred",    "steady_model.keras")
STEADY_SCALER_PATH = os.path.join(MODELS_DIR, "base_mlp_for_q_steady_pred",    "steady_input_scaler.pkl")

FOURIER_MODEL_PATH      = os.path.join(MODELS_DIR, "fourier - without holdout", "final_fourier_qsteady_model.keras")
FOURIER_IN_SCALER_PATH  = os.path.join(MODELS_DIR, "fourier - without holdout", "final_fourier_qsteady_input_scaler.pkl")
FOURIER_OUT_SCALER_PATH = os.path.join(MODELS_DIR, "fourier - without holdout", "final_fourier_qsteady_output_scaler.pkl")

# ── Data Paths ────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(BASE_DIR, "..", "saved_models")

CURVE_LEVEL_DATASET    = os.path.join(DATA_DIR, "fsi_curve_level_dataset.csv")
TRANSIENT_STEADY_DATA  = os.path.join(DATA_DIR, "fsi_merged_transient_steady.csv")
CURVE_METADATA         = os.path.join(DATA_DIR, "curve_metadata.csv")

# ── Input Feature Definitions ─────────────────────────────────────────────────
# Verified from training notebook: Modelling_IDP.ipynb
# Steady model source: Cell 19  |  Fourier model source: Cell 100

# q_steady model — 5 input features (exact order, exact column names)
STEADY_INPUT_FEATURES = [
    "Velocity_m_s",   # float, m/s,       range: 20–50
    "Alpha_deg",      # float, degrees,   range: −5 to 20
    "x/c",            # float, norm,      range: 0–0.75  (column name is "x/c")
    "y_mm",           # float, mm,        range: −12 to +12
    "surface_flag",   # int,   upper=0 / lower=1
]
STEADY_OUTPUT = "q_steady_Pa"   # scalar, Pa (raw, no output scaler)

# Fourier model — 18 input features (exact order, exact column names)
# Source: feature_cols_time_qsteady in Cell 100
FOURIER_INPUT_FEATURES = [
    "Velocity_m_s",   # [0]  float, m/s
    "Alpha_deg",      # [1]  float, degrees
    "x/c",            # [2]  float, normalised chord (column name is "x/c")
    "y_mm",           # [3]  float, mm
    "surface_flag",   # [4]  int,   upper=0 / lower=1
    "q_steady_Pa",    # [5]  float, Pa  — Step 1 output
    "Time_s",         # [6]  float, physical time 0.00–1.99 s
    "time_norm",      # [7]  float, Time_s / T_MAX (= Time_s / 1.99)
    "sin_t1",         # [8]  sin(2π·1·time_norm)
    "cos_t1",         # [9]  cos(2π·1·time_norm)
    "sin_t2",         # [10] sin(2π·2·time_norm)
    "cos_t2",         # [11] cos(2π·2·time_norm)
    "sin_t3",         # [12] sin(2π·3·time_norm)
    "cos_t3",         # [13] cos(2π·3·time_norm)
    "sin_t4",         # [14] sin(2π·4·time_norm)
    "cos_t4",         # [15] cos(2π·4·time_norm)
    "sin_t5",         # [16] sin(2π·5·time_norm)
    "cos_t5",         # [17] cos(2π·5·time_norm)
]
FOURIER_OUTPUT = "q_local_Pa"  # scalar per timestep, Pa

# ── surface_flag encoding (Verified from notebook Cell 18) ───────────────────
#   steady_df["surface_flag"] = steady_df["Surface"].map({"upper": 0, "lower": 1})
SURFACE_FLAG_MAP = {"upper": 0, "lower": 1}

# ── Simulation Parameters ─────────────────────────────────────────────────────
N_TIMESTEPS = 200          # total timesteps per curve
TIME_STEP   = 0.01         # seconds per step
T_MAX       = 1.99         # seconds (max Time_s in dataset, verified)

# ── Slider / UI Ranges ────────────────────────────────────────────────────────
VELOCITY_MIN   = 20    # m/s
VELOCITY_MAX   = 50    # m/s
VELOCITY_STEP  = 1     # m/s (UI step — model accepts continuous values)
VELOCITY_TRAIN = [20, 25, 30, 35, 40, 45, 50]  # exact training values

AOA_MIN   = -5     # degrees
AOA_MAX   = 20     # degrees
AOA_STEP  = 1      # degrees
AOA_TRAIN = [-5, 0, 5, 10, 15, 20]   # exact training values

# ── Point Selector ────────────────────────────────────────────────────────────
N_ORIGINAL_PORTS  = 22
N_MIDPOINTS       = 21
N_TOTAL_POINTS    = 43   # 22 + 21
