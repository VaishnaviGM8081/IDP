"""
CFD Dataset + Scaler Analysis (no TensorFlow required).
Analyzes all CSV datasets and pickle scalers.
"""
import os, json, pickle, zipfile
import numpy as np
import pandas as pd

BASE = r"c:\Users\vaish\OneDrive\Desktop\IDP\saved_models"
OUT  = r"c:\Users\vaish\OneDrive\Desktop\IDP\analysis"
os.makedirs(OUT, exist_ok=True)

results = {}

# ─────────────────────────────────────────────────────────────
# 1. DATASETS
# ─────────────────────────────────────────────────────────────
datasets = {
    "fsi_curve_level_dataset.csv":    os.path.join(BASE, "fsi_curve_level_dataset.csv"),
    "fsi_merged_transient_steady.csv": os.path.join(BASE, "fsi_merged_transient_steady.csv"),
    "curve_metadata.csv":             os.path.join(BASE, "curve_metadata.csv"),
}

def analyze_df(name, path):
    df = pd.read_csv(path)
    info = {
        "path": path,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "nulls":  {c: int(df[c].isnull().sum()) for c in df.columns},
        "column_details": {},
    }
    for col in df.columns:
        nuniq = int(df[col].nunique())
        if nuniq <= 50:
            vals = sorted([float(v) if isinstance(v, (np.floating, float)) else v
                           for v in df[col].dropna().unique().tolist()])
            info["column_details"][col] = {"n_unique": nuniq, "values": vals}
        else:
            sample = df[col].dropna().head(5).tolist()
            mn = float(df[col].min()) if df[col].dtype in [np.float64, np.float32, np.int64, np.int32] else None
            mx = float(df[col].max()) if df[col].dtype in [np.float64, np.float32, np.int64, np.int32] else None
            info["column_details"][col] = {
                "n_unique": nuniq, "sample": sample, "min": mn, "max": mx
            }
    return info, df

print("=" * 60)
print("DATASET ANALYSIS")
print("=" * 60)
dataset_results = {}
dfs = {}
for name, path in datasets.items():
    print(f"\n▶ {name}")
    info, df = analyze_df(name, path)
    dfs[name] = df
    dataset_results[name] = info
    print(f"  Shape: {info['rows']} rows × {info['cols']} cols")
    print(f"  Columns: {info['columns']}")
    for col, cd in info["column_details"].items():
        if cd["n_unique"] <= 50:
            print(f"    {col:40s} → {cd['n_unique']:3d} unique: {cd['values']}")
        else:
            print(f"    {col:40s} → {cd['n_unique']:3d} unique, range [{cd.get('min','?')} → {cd.get('max','?')}]")

results["datasets"] = dataset_results

# ─────────────────────────────────────────────────────────────
# 2. SCALERS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SCALER ANALYSIS")
print("=" * 60)

scalers = {
    "steady_input_scaler": os.path.join(BASE, "base_mlp_for_q_steady_pred", "steady_input_scaler.pkl"),
    "fourier_input_scaler": os.path.join(BASE, "fourier - without holdout", "final_fourier_qsteady_input_scaler.pkl"),
    "fourier_output_scaler": os.path.join(BASE, "fourier - without holdout", "final_fourier_qsteady_output_scaler.pkl"),
}

scaler_results = {}
for name, path in scalers.items():
    print(f"\n▶ {name}")
    with open(path, "rb") as f:
        sc = pickle.load(f)
    info = {
        "type": type(sc).__name__,
        "module": type(sc).__module__,
    }
    attrs = ["feature_names_in_", "n_features_in_", "scale_", "mean_",
             "var_", "data_min_", "data_max_", "data_range_",
             "center_", "n_samples_seen_"]
    for attr in attrs:
        if hasattr(sc, attr):
            val = getattr(sc, attr)
            if isinstance(val, np.ndarray):
                info[attr] = val.tolist()
            else:
                info[attr] = val
            print(f"  {attr}: {val}")
    scaler_results[name] = info
    print(f"  → Type: {info['type']}")

results["scalers"] = scaler_results

# ─────────────────────────────────────────────────────────────
# 3. MODEL CONFIG FROM KERAS ZIP
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL CONFIG ANALYSIS (from .keras zip files)")
print("=" * 60)

model_files = {
    "steady_model": os.path.join(BASE, "base_mlp_for_q_steady_pred", "steady_model.keras"),
    "fourier_model": os.path.join(BASE, "fourier - without holdout", "final_fourier_qsteady_model.keras"),
}

model_results = {}
for name, path in model_files.items():
    print(f"\n▶ {name} ({os.path.getsize(path)//1024} KB)")
    info = {}
    try:
        with zipfile.ZipFile(path, "r") as z:
            namelist = z.namelist()
            info["zip_contents"] = namelist
            print(f"  Files in archive: {namelist}")

            # Read config.json
            config_file = None
            for f in namelist:
                if f.endswith("config.json") or f == "config.json":
                    config_file = f
                    break
            if config_file:
                with z.open(config_file) as cf:
                    config = json.load(cf)
                info["config"] = config
                # Extract layer info
                layers = []
                def extract_layers(config_dict, depth=0):
                    if isinstance(config_dict, dict):
                        cls = config_dict.get("class_name", "")
                        cfg = config_dict.get("config", {})
                        if cls and cls not in ["Sequential", "Functional", "InputLayer"]:
                            layer_info = {
                                "class": cls,
                                "name": cfg.get("name",""),
                                "units": cfg.get("units", None),
                                "activation": cfg.get("activation", None),
                                "rate": cfg.get("rate", None),  # Dropout
                                "batch_input_shape": cfg.get("batch_input_shape", None),
                            }
                            layers.append(layer_info)
                        if "layers" in cfg:
                            for l in cfg["layers"]:
                                extract_layers(l, depth+1)
                        elif "module" in config_dict:
                            pass
                extract_layers(config)
                info["layers_extracted"] = layers

                # Print layers
                print(f"  Config class_name: {config.get('class_name','?')}")
                print(f"  Layers:")
                for l in layers:
                    print(f"    [{l['class']}] {l['name']} | units={l['units']} | activation={l['activation']} | rate={l['rate']}")

            # Try to read model.weights.h5 or similar for shapes
            weight_files = [f for f in namelist if ".weights" in f or "weights" in f]
            info["weight_files"] = weight_files
            print(f"  Weight files: {weight_files}")

    except Exception as e:
        print(f"  ERROR: {e}")
        info["error"] = str(e)

    model_results[name] = info

results["models"] = model_results

# ─────────────────────────────────────────────────────────────
# 4. SAVE RESULTS
# ─────────────────────────────────────────────────────────────
def convert(obj):
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    raise TypeError(f"Not serializable: {type(obj)}")

out_path = os.path.join(OUT, "analysis_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=convert)
print(f"\n\nResults saved to: {out_path}")
print("DONE")
