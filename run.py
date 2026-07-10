"""
run.py — Dashboard Launcher
============================
Launch from the IDP project root:

    python run.py

Opens the dashboard at http://127.0.0.1:5000
"""
import sys, os

# Add backend to path so imports resolve
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from api.app import app, _ensure_pipeline

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║   CFD Pressure Prediction Dashboard — NACA 0012     ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()
    print("  Pre-loading ML models (this may take 10–30 s)…")
    _ensure_pipeline()
    from api.app import _pipeline_ready, _pipeline_error
    if _pipeline_ready:
        print("  ✓ Models loaded successfully")
    else:
        print(f"  ✗ Model load failed: {_pipeline_error}")
        print("    The dashboard UI will still work; predictions will return 503.")
    print()
    print("  Dashboard → http://127.0.0.1:5000")
    print("  API docs  → http://127.0.0.1:5000/api/health")
    print()
    print("  Press Ctrl+C to stop")
    print()
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
