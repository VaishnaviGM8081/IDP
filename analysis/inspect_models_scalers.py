"""
Inspect .pkl scalers using binary inspection + joblib fallback,
and parse Keras model configs from .keras zip files.
"""
import os, sys, json, zipfile, struct
import numpy as np

BASE = r"c:\Users\vaish\OneDrive\Desktop\IDP\saved_models"
OUT  = r"c:\Users\vaish\OneDrive\Desktop\IDP\analysis"
os.makedirs(OUT, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# Try joblib for scalers first
# ─────────────────────────────────────────────────────────────
try:
    import joblib
    print("joblib available")
    JOBLIB = True
except ImportError:
    print("joblib not available, trying pickle")
    JOBLIB = False

import pickle

scaler_paths = {
    "steady_input_scaler": os.path.join(BASE, "base_mlp_for_q_steady_pred", "steady_input_scaler.pkl"),
    "fourier_input_scaler": os.path.join(BASE, "fourier - without holdout", "final_fourier_qsteady_input_scaler.pkl"),
    "fourier_output_scaler": os.path.join(BASE, "fourier - without holdout", "final_fourier_qsteady_output_scaler.pkl"),
}

scaler_results = {}

for name, path in scaler_paths.items():
    print(f"\n=== {name} ===")
    size = os.path.getsize(path)
    print(f"  File size: {size} bytes")

    # Try joblib first
    sc = None
    if JOBLIB:
        try:
            sc = joblib.load(path)
            print(f"  Loaded with joblib: {type(sc).__name__}")
        except Exception as e:
            print(f"  joblib failed: {e}")

    # Try pickle with different protocols
    if sc is None:
        for protocol in range(6):
            try:
                with open(path, "rb") as f:
                    sc = pickle.load(f)
                print(f"  Loaded with pickle: {type(sc).__name__}")
                break
            except Exception as e:
                continue

    if sc is not None:
        info = {"type": type(sc).__name__, "module": type(sc).__module__}
        for attr in ["feature_names_in_", "n_features_in_", "scale_", "mean_",
                     "var_", "data_min_", "data_max_", "data_range_", "center_"]:
            if hasattr(sc, attr):
                val = getattr(sc, attr)
                if isinstance(val, np.ndarray):
                    info[attr] = val.tolist()
                else:
                    try:
                        info[attr] = list(val)
                    except:
                        info[attr] = str(val)
                print(f"  {attr}: {getattr(sc, attr)}")
        scaler_results[name] = info
    else:
        # Read raw bytes to understand structure
        print(f"  Could not load as pickle/joblib, reading hex header:")
        with open(path, "rb") as f:
            header = f.read(min(64, size))
        print(f"  Hex: {header.hex()}")
        print(f"  ASCII: {[chr(b) if 32 <= b < 127 else f'\\x{b:02x}' for b in header]}")
        scaler_results[name] = {"error": "could not load", "size_bytes": size}

# ─────────────────────────────────────────────────────────────
# Keras Model JSON Config Extraction
# ─────────────────────────────────────────────────────────────
print("\n\n=== KERAS MODEL CONFIG ANALYSIS ===\n")

model_paths = {
    "steady_model": os.path.join(BASE, "base_mlp_for_q_steady_pred", "steady_model.keras"),
    "fourier_model": os.path.join(BASE, "fourier - without holdout", "final_fourier_qsteady_model.keras"),
}

model_configs = {}

def extract_layer_info(config_dict, indent=0):
    """Recursively extract layer info from Keras config dict"""
    layers_info = []
    if isinstance(config_dict, dict):
        cls = config_dict.get("class_name", "")
        cfg = config_dict.get("config", {})

        # Check for layer list
        sublayers = cfg.get("layers", [])
        if sublayers:
            for l in sublayers:
                layers_info.extend(extract_layer_info(l, indent+1))
        elif cls and cls not in ["Sequential", "Functional"]:
            layer = {
                "class": cls,
                "name": cfg.get("name",""),
                "units": cfg.get("units", None),
                "activation": None,
                "rate": cfg.get("rate", None),
                "batch_input_shape": cfg.get("batch_input_shape", None),
                "dtype": cfg.get("dtype", None),
            }
            # Handle activation
            act = cfg.get("activation", None)
            if isinstance(act, dict):
                layer["activation"] = act.get("class_name", act)
            elif isinstance(act, str):
                layer["activation"] = act
            layers_info.append(layer)
    return layers_info

for name, path in model_paths.items():
    print(f"\n--- {name} ({os.path.getsize(path)//1024} KB) ---")
    try:
        with zipfile.ZipFile(path, "r") as z:
            files = z.namelist()
            print(f"  Archive contents: {files}")

            # Find and read config
            config_data = None
            for fname in files:
                if fname == "config.json" or fname.endswith("/config.json"):
                    with z.open(fname) as f:
                        config_data = json.load(f)
                    print(f"  Found config in: {fname}")
                    break

            if config_data is None:
                # Try to read any JSON file
                for fname in files:
                    if fname.endswith(".json"):
                        with z.open(fname) as f:
                            content = f.read().decode("utf-8")
                        print(f"  JSON file {fname}: {content[:500]}")

            if config_data:
                cls_name = config_data.get("class_name", "?")
                print(f"  Model type: {cls_name}")

                # Pretty print top-level config keys
                cfg = config_data.get("config", {})
                print(f"  Config keys: {list(cfg.keys())}")

                layers = extract_layer_info(config_data)
                print(f"\n  LAYERS ({len(layers)} total):")
                for i, l in enumerate(layers):
                    act = l.get("activation") or ""
                    units = l.get("units") or ""
                    rate = l.get("rate") or ""
                    bshape = l.get("batch_input_shape") or ""
                    print(f"    [{i:2d}] {l['class']:20s} | name={l['name']:30s} | units={units:6} | act={act:15} | rate={rate} | input_shape={bshape}")

                model_configs[name] = {
                    "class_name": cls_name,
                    "layers": layers,
                    "raw_config_keys": list(cfg.keys()),
                }

                # Save full config to file
                cfg_out = os.path.join(OUT, f"{name}_config.json")
                with open(cfg_out, "w") as f:
                    json.dump(config_data, f, indent=2)
                print(f"\n  Full config saved to: {cfg_out}")

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()

# Save summary
summary = {"scalers": scaler_results, "model_configs": model_configs}
out_file = os.path.join(OUT, "scaler_and_model_analysis.json")
with open(out_file, "w") as f:
    json.dump(summary, f, indent=2, default=lambda o: str(o))
print(f"\nSummary saved to: {out_file}")
print("\nDONE")
