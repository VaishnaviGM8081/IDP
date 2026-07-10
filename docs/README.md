# CFD Pressure Prediction Dashboard — Project Overview

## System Architecture

```
Velocity + AOA + Port Location
       │
       ▼
┌─────────────────────────────────┐
│  STEP 1: q_steady Predictor     │  MLP: [5] → [128,128,64] → [1]
│  Input:  Velocity, AOA, x/c,    │
│          y_mm, surface_flag     │  Scaler: StandardScaler (5 features)
│  Output: q_steady_Pa            │
└─────────────────┬───────────────┘
                  │ q_steady_Pa
                  ▼
┌─────────────────────────────────┐
│  STEP 2: Fourier Time-MLP       │  MLP: [18] → [256,256,128,64] → [1]
│  Input:  [Vel, AOA, x/c, y_mm,  │
│           surf_flag, q_steady,  │  Input Scaler : StandardScaler (18)
│           Time_s, time_norm,    │  Output Scaler: StandardScaler (1)
│           sin/cos_t1..5]        │
│  Output: q_local_Pa (per step)  │  × 200 timesteps (vectorised)
└─────────────────┬───────────────┘
                  │ q_local_Pa[0..199]
                  ▼
       Pressure-vs-Time Curve
```

## Key Verified Constants (from Modelling_IDP.ipynb)

| Parameter | Value | Source |
|-----------|-------|--------|
| surface_flag: upper | 0 | Cell 18 |
| surface_flag: lower | 1 | Cell 18 |
| Chord column name | `x/c` | Cells 19, 100 |
| T_max | 1.99 s | Cell 100 |
| time_norm | Time_s / 1.99 | Cell 100 |
| Harmonics k | 1, 2, 3, 4, 5 | Cell 100 |
| N timesteps | 200 | Dataset |

## Files Created in Phase 1

| File | Purpose | Status |
|------|---------|--------|
| `backend/config/settings.py` | All constants, feature names, paths | ✅ Verified |
| `backend/utils/fourier_basis.py` | Temporal feature computation | ✅ Cross-validated vs scaler |
| `backend/utils/point_selector.py` | 43-point geometry definitions | ✅ Validated |
| `backend/services/model_loader.py` | Singleton model/scaler loader | ✅ Ready |
| `backend/services/steady_predictor.py` | Step 1 inference | ✅ Ready |
| `backend/services/fourier_predictor.py` | Step 2 vectorised inference | ✅ Ready |
| `backend/services/pipeline.py` | End-to-end orchestration | ✅ Ready |

## Next Phase: API + Frontend

See `implementation_plan.md` for the full Phase 2 plan.
