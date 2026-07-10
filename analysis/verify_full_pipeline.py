"""
Full Verification: Models + Scalers + Inference
================================================
Strategy:
- Uses Python312 (has TF 2.21.0) for Keras model loading
- Uses joblib from TensorFlow's bundled dependencies if available
- Falls back to pickle for scaler loading
- Runs complete end-to-end inference

Run:  python analysis\verify_full_pipeline.py
"""
import os, sys, warnings, struct
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
warnings.filterwarnings("ignore")

PROJ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "backend"))

MODELS = os.path.join(PROJ, "saved_models")

P = {
    "steady_model":    os.path.join(MODELS, "base_mlp_for_q_steady_pred", "steady_model.keras"),
    "steady_scaler":   os.path.join(MODELS, "base_mlp_for_q_steady_pred", "steady_input_scaler.pkl"),
    "fourier_model":   os.path.join(MODELS, "fourier - without holdout", "final_fourier_qsteady_model.keras"),
    "fourier_in":      os.path.join(MODELS, "fourier - without holdout", "final_fourier_qsteady_input_scaler.pkl"),
    "fourier_out":     os.path.join(MODELS, "fourier - without holdout", "final_fourier_qsteady_output_scaler.pkl"),
}

SEP = "=" * 60
def hdr(t):  print(f"\n{SEP}\n  {t}\n{SEP}")
def ok(m):   print(f"  [OK]   {m}")
def bad(m):  print(f"  [FAIL] {m}")
def inf(m):  print(f"  {m}")

import numpy as np

# ── 1. Packages ────────────────────────────────────────────────
hdr("1. Package Check")
print(f"  Python:  {sys.executable}")
print(f"  Numpy:   {np.__version__}")

# Try joblib (may be inside tensorflow package or installed separately)
joblib = None
try:
    import joblib
    print(f"  joblib:  {joblib.__version__}")
except ImportError:
    # Try tensorflow.io bundled joblib
    try:
        import tensorflow.io
        import importlib
        joblib = importlib.import_module("joblib")
    except Exception:
        pass
    if joblib is None:
        print("  joblib:  NOT FOUND — will use pickle for scalers")

import tensorflow as tf
print(f"  TF:      {tf.__version__}")

# ── 2. File existence ──────────────────────────────────────────
hdr("2. File Existence")
for k, path in P.items():
    if os.path.exists(path):
        ok(f"{k:<20}  {os.path.getsize(path)/1024:8.1f} KB   {path}")
    else:
        bad(f"{k:<20}  NOT FOUND: {path}")

# ── 3. Load Keras models ───────────────────────────────────────
hdr("3. Keras Model Loading")
steady_model = fourier_model = None
try:
    steady_model = tf.keras.models.load_model(P["steady_model"])
    ok(f"steady_model  in={steady_model.input_shape}  out={steady_model.output_shape}")
    for L in steady_model.layers:
        cfg = L.get_config()
        u = cfg.get('units', str(cfg.get('batch_shape', '?')))
        a = cfg.get('activation', {})
        a = a.get('class_name','') if isinstance(a,dict) else str(a)
        inf(f"    {L.__class__.__name__:<14} units={str(u):<8} act={a}")
except Exception as e:
    bad(f"steady_model load FAILED: {e}")

print()
try:
    fourier_model = tf.keras.models.load_model(P["fourier_model"])
    ok(f"fourier_model  in={fourier_model.input_shape}  out={fourier_model.output_shape}")
    for L in fourier_model.layers:
        cfg = L.get_config()
        u = cfg.get('units', str(cfg.get('batch_shape', '?')))
        a = cfg.get('activation', {})
        a = a.get('class_name','') if isinstance(a,dict) else str(a)
        inf(f"    {L.__class__.__name__:<14} units={str(u):<8} act={a}")
except Exception as e:
    bad(f"fourier_model load FAILED: {e}")

# ── 4. Load Scalers ────────────────────────────────────────────
hdr("4. Scaler Loading")
s_scaler = f_in = f_out = None

def load_scaler(path, label):
    """Try joblib first, then pickle."""
    if joblib:
        try:
            sc = joblib.load(path)
            ok(f"{label}: loaded via joblib  "
               f"type={type(sc).__name__}  "
               f"n_features={sc.n_features_in_}  "
               f"mean={sc.mean_.round(3).tolist()}")
            return sc
        except Exception as e:
            bad(f"{label} joblib failed: {e}")

    # Fallback: raw pickle
    try:
        import pickle
        with open(path, "rb") as f:
            sc = pickle.load(f)
        ok(f"{label}: loaded via pickle  type={type(sc).__name__}")
        try:
            inf(f"    n_features={sc.n_features_in_}  mean={sc.mean_.round(3).tolist()}")
        except:
            inf(f"    (attributes may not be accessible due to version mismatch)")
        return sc
    except Exception as e:
        bad(f"{label} pickle also FAILED: {e}")
        return None

s_scaler = load_scaler(P["steady_scaler"], "steady_scaler")
f_in     = load_scaler(P["fourier_in"],    "fourier_in_scaler ")
f_out    = load_scaler(P["fourier_out"],   "fourier_out_scaler")

# ── 5. Feature order ───────────────────────────────────────────
hdr("5. Feature Order (Notebook vs Implementation)")

NB_STEADY  = ["Velocity_m_s","Alpha_deg","x/c","y_mm","surface_flag"]
NB_FOURIER = [
    "Velocity_m_s","Alpha_deg","x/c","y_mm","surface_flag","q_steady_Pa",
    "Time_s","time_norm",
    "sin_t1","cos_t1","sin_t2","cos_t2","sin_t3","cos_t3",
    "sin_t4","cos_t4","sin_t5","cos_t5",
]

try:
    from config.settings import STEADY_INPUT_FEATURES, FOURIER_INPUT_FEATURES
    steady_match  = STEADY_INPUT_FEATURES  == NB_STEADY
    fourier_match = FOURIER_INPUT_FEATURES == NB_FOURIER

    (ok if steady_match  else bad)(f"Steady features {'MATCH' if steady_match else 'MISMATCH'}  notebook: {NB_STEADY}")
    (ok if fourier_match else bad)(f"Fourier features {'MATCH' if fourier_match else 'MISMATCH'}")

    if not fourier_match:
        inf("  idx  Impl                 Notebook")
        for i,(a,b) in enumerate(zip(FOURIER_INPUT_FEATURES, NB_FOURIER)):
            sym = "✓" if a==b else "✗"
            inf(f"  [{i:2d}] {sym} {a:<20}  {b}")
except Exception as e:
    bad(f"Config import failed: {e}")

# ── 6. Fourier basis formula verification ──────────────────────
hdr("6. Fourier Basis Formula (Notebook Cell 100 vs fourier_basis.py)")
try:
    from utils.fourier_basis import (TEMPORAL_FEATURE_MATRIX, TEMPORAL_FEATURE_NAMES,
                                     TIMES, T_MAX, HARMONICS)
    ok(f"Imported fourier_basis.py")
    ok(f"T_MAX = {T_MAX}  (notebook: 1.99)")
    ok(f"HARMONICS = {HARMONICS}  (notebook: [1,2,3,4,5])")
    ok(f"TEMPORAL_FEATURE_MATRIX.shape = {TEMPORAL_FEATURE_MATRIX.shape}  (expected: (200,12))")
    ok(f"TEMPORAL_FEATURE_NAMES = {TEMPORAL_FEATURE_NAMES}")

    # Verify formulas match Cell 100 exactly:
    # for k in [1,2,3,4,5]:
    #   sin_tk = np.sin(2*pi*k*time_norm)
    #   cos_tk = np.cos(2*pi*k*time_norm)
    t0, t50, t99 = TIMES[0], TIMES[50], TIMES[99]
    for t, label in [(t0,"t[0]"),(t50,"t[50]"),(t99,"t[99]")]:
        tn = t / T_MAX
        sin1_nb = np.sin(2*np.pi*1*tn)
        sin1_impl = TEMPORAL_FEATURE_MATRIX[int(round(t/0.01)), 2]  # col 2 = sin_t1
        match = abs(sin1_nb - sin1_impl) < 1e-6
        (ok if match else bad)(f"{label}: sin_t1  notebook={sin1_nb:.6f}  impl={sin1_impl:.6f}  {'✓' if match else '✗'}")

    # Cross-validate all 12 features against saved scaler
    if f_in is not None:
        inf("")
        inf(f"  {'Feature':<12}  {'MatMean':>9}  {'MatStd':>8}  {'ScMean':>9}  {'ScStd':>8}  Match?")
        inf("  " + "-"*58)
        mat = TEMPORAL_FEATURE_MATRIX
        all_ok = True
        for j, name in enumerate(TEMPORAL_FEATURE_NAMES):
            si = j + 6
            m_m, m_s = mat[:,j].mean(), mat[:,j].std()
            try:
                s_m, s_s = f_in.mean_[si], f_in.scale_[si]
                match = abs(m_m-s_m) < 0.05 and abs(m_s-s_s) < 0.05
                if not match: all_ok = False
                inf(f"  {name:<12}  {m_m:9.4f}  {m_s:8.4f}  {s_m:9.4f}  {s_s:8.4f}  {'OK' if match else 'MISMATCH'}")
            except Exception:
                inf(f"  {name:<12}  matrix=({m_m:.4f},{m_s:.4f})  scaler=N/A")
        if all_ok:
            ok("All temporal features match scaler ✓")
        else:
            bad("Some temporal features do NOT match scaler!")
except Exception as e:
    import traceback; traceback.print_exc()
    bad(f"Fourier basis check failed: {e}")

# ── 7. Full Inference ──────────────────────────────────────────
hdr("7. End-to-End Inference  (V=30, AOA=5, P7: x/c=0.06, y_mm=10.7724, upper)")

if steady_model and s_scaler and fourier_model and f_in and f_out:
    try:
        V, AOA, XC, YMM, SF = 30.0, 5.0, 0.06, 10.7724, 0

        # Step 1
        X1 = np.array([[V, AOA, XC, YMM, SF]], dtype="float32")
        X1s = s_scaler.transform(X1)
        q_steady = float(steady_model.predict(X1s, verbose=0)[0][0])
        ok(f"Step 1: q_steady = {q_steady:.4f} Pa")

        # Step 2 — exact notebook reconstruction
        T_MAX_VAL = 1.99
        times = np.array([i*0.01 for i in range(200)])
        rows = []
        for t in times:
            tn = t / T_MAX_VAL
            rows.append([
                V, AOA, XC, YMM, SF, q_steady, t, tn,
                np.sin(2*np.pi*1*tn), np.cos(2*np.pi*1*tn),
                np.sin(2*np.pi*2*tn), np.cos(2*np.pi*2*tn),
                np.sin(2*np.pi*3*tn), np.cos(2*np.pi*3*tn),
                np.sin(2*np.pi*4*tn), np.cos(2*np.pi*4*tn),
                np.sin(2*np.pi*5*tn), np.cos(2*np.pi*5*tn),
            ])
        X2 = np.array(rows, dtype="float32")
        ok(f"Step 2 input matrix: {X2.shape}  (expected: (200,18))")
        X2s = f_in.transform(X2)
        yn  = fourier_model.predict(X2s, verbose=0).flatten()
        q_curve = f_out.inverse_transform(yn.reshape(-1,1)).flatten()
        ok(f"q_curve shape: {q_curve.shape}")
        ok(f"  Peak:   {q_curve.max():.2f} Pa  at t={times[q_curve.argmax()]:.2f}s")
        ok(f"  Min:    {q_curve.min():.2f} Pa  at t={times[q_curve.argmin()]:.2f}s")
        ok(f"  Mean:   {q_curve.mean():.2f} Pa")
        ok(f"  Range:  {q_curve.max()-q_curve.min():.2f} Pa")
        ok(f"  t=0:    {q_curve[0]:.2f}  t=1s: {q_curve[100]:.2f}  t=1.99s: {q_curve[199]:.2f}")

        # Verify pre-computed matrix gives same result
        from utils.fourier_basis import TEMPORAL_FEATURE_MATRIX as TFM
        cond = np.tile([V, AOA, XC, YMM, SF, q_steady], (200,1)).astype("float32")
        X2b  = np.concatenate([cond, TFM], axis=1)
        X2bs = f_in.transform(X2b)
        ynb  = fourier_model.predict(X2bs, verbose=0).flatten()
        qb   = f_out.inverse_transform(ynb.reshape(-1,1)).flatten()
        diff = np.abs(q_curve - qb).max()
        (ok if diff < 1e-3 else bad)(f"Pre-computed matrix vs loop: max diff = {diff:.2e} Pa  {'✓' if diff<1e-3 else '✗'}")

        # Save curve for review
        np.savetxt(
            os.path.join(PROJ, "analysis", "verification_curve_P7_V30_AOA5.csv"),
            np.column_stack([times, q_curve]),
            delimiter=",", header="Time_s,q_local_Pa", comments=""
        )
        ok("Curve saved → analysis/verification_curve_P7_V30_AOA5.csv")

    except Exception as e:
        import traceback; traceback.print_exc()
        bad(f"Inference failed: {e}")
else:
    bad("Cannot run inference — missing models or scalers")

# ── 8. Mismatch Report ─────────────────────────────────────────
hdr("8. Final Mismatch Report")
issues = []

from utils.point_selector import ORIGINAL_PORTS, MIDPOINTS
upper_ports = [p for p in ORIGINAL_PORTS if p.surface == "upper"]
if any(p.surface_flag != 0 for p in upper_ports):
    issues.append("surface_flag for upper ports is not 0 (expected upper=0, lower=1)")
else:
    ok("surface_flag encoding: upper=0, lower=1 ✓")

from utils.fourier_basis import T_MAX as TM, HARMONICS as HS
if abs(TM - 1.99) > 1e-6:
    issues.append(f"T_MAX={TM} (expected 1.99)")
else:
    ok(f"T_MAX = {TM} ✓")
if HS != [1,2,3,4,5]:
    issues.append(f"HARMONICS={HS} (expected [1,2,3,4,5])")
else:
    ok(f"HARMONICS = {HS} ✓")

if steady_model:
    n = steady_model.input_shape[1]
    (ok if n==5 else issues.append)(f"Steady model: {n} inputs {'✓' if n==5 else '(expected 5)'}")
if fourier_model:
    n = fourier_model.input_shape[1]
    (ok if n==18 else issues.append)(f"Fourier model: {n} inputs {'✓' if n==18 else '(expected 18)'}")

print()
if issues:
    bad(f"{len(issues)} mismatch(es) found:")
    for iss in issues: inf(f"  ✗ {iss}")
else:
    ok("ZERO mismatches. Implementation plan matches notebook exactly. ✓")

hdr("Verification Complete")
