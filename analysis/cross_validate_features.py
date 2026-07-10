import numpy as np, sys
sys.path.insert(0, r'c:\Users\vaish\OneDrive\Desktop\IDP\backend')
from utils.fourier_basis import TEMPORAL_FEATURE_MATRIX, TEMPORAL_FEATURE_NAMES
import joblib

sc = joblib.load(r'c:\Users\vaish\OneDrive\Desktop\IDP\saved_models\fourier - without holdout\final_fourier_qsteady_input_scaler.pkl')

print("Fourier scaler: 18 features")
labels = [
    "Velocity_m_s", "Alpha_deg", "x/c", "y_mm", "surface_flag", "q_steady_Pa",
    "Time_s", "time_norm",
    "sin_t1", "cos_t1", "sin_t2", "cos_t2",
    "sin_t3", "cos_t3", "sin_t4", "cos_t4",
    "sin_t5", "cos_t5",
]
for i in range(18):
    print(f"  [{i:2d}] {labels[i]:<16} mean={sc.mean_[i]:10.4f}  std={sc.scale_[i]:8.4f}")

print()
print("Temporal feature matrix cross-check (features 6-17):")
mat = TEMPORAL_FEATURE_MATRIX
all_ok = True
for j, name in enumerate(TEMPORAL_FEATURE_NAMES):
    scaler_idx = j + 6
    m_mean = mat[:, j].mean()
    m_std  = mat[:, j].std()
    s_mean = sc.mean_[scaler_idx]
    s_std  = sc.scale_[scaler_idx]
    ok = abs(m_mean - s_mean) < 0.1 and abs(m_std - s_std) < 0.1
    if not ok: all_ok = False
    status = "OK" if ok else "MISMATCH"
    print(f"  [{scaler_idx:2d}] {name:<12}  matrix({m_mean:.4f},{m_std:.4f})  scaler({s_mean:.4f},{s_std:.4f})  {status}")

print()
print("All temporal features match scaler:", all_ok)
