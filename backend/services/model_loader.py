"""
Model Loader — Singleton pattern.
Loads and caches both Keras models and all three scalers on first access.
Verified paths from backend/config/settings.py.
"""
import os
import sys
import joblib
import numpy as np

# Add project root to path if running standalone
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    STEADY_MODEL_PATH, STEADY_SCALER_PATH,
    FOURIER_MODEL_PATH, FOURIER_IN_SCALER_PATH, FOURIER_OUT_SCALER_PATH,
)


class ModelLoader:
    """
    Loads all models and scalers exactly once and reuses them across requests.
    Thread-safe for single-process deployments.
    """
    _instance = None
    _loaded   = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(self):
        if self._loaded:
            return self
        import tensorflow as tf

        print("[ModelLoader] Loading steady model...")
        self.steady_model  = tf.keras.models.load_model(STEADY_MODEL_PATH)
        self.steady_scaler = joblib.load(STEADY_SCALER_PATH)

        print("[ModelLoader] Loading Fourier model...")
        self.fourier_model     = tf.keras.models.load_model(FOURIER_MODEL_PATH)
        self.fourier_in_scaler = joblib.load(FOURIER_IN_SCALER_PATH)
        self.fourier_out_scaler= joblib.load(FOURIER_OUT_SCALER_PATH)

        self._loaded = True
        print("[ModelLoader] All models loaded.")
        return self

    @classmethod
    def get(cls) -> "ModelLoader":
        return cls().load()
