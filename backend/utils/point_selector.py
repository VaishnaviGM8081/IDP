"""
Point Selection Logic for CFD Airfoil Pressure Prediction Dashboard.

Defines the 22 original CFD pressure ports and generates 21 midpoints between
every adjacent pair, yielding 43 total selectable points.

This module is shared between the backend prediction pipeline and the
frontend airfoil visualization component.

Verified from training notebook (Modelling_IDP.ipynb):
    surface_flag mapping (Cell 18):
        "upper" → 0
        "lower" → 1

    Steady model feature column name is "x/c" (not "x_c").
    Fourier model feature column name is "x/c" (not "x_c").
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AirfoilPoint:
    """Represents a selectable point on the airfoil — either an original CFD
    port or a linearly interpolated midpoint."""

    id: str                     # e.g. "P1", "P2", ..., "M_1_2", "M_2_3"
    label: str                  # Display label: "P1", "M1-2", etc.
    port_no: Optional[int]      # Original port number (1–22), None for midpoints
    x_c: float                  # Normalised chord position [0, 0.75]
    x_mm: float                 # Physical chordwise position in mm
    y_mm: float                 # Lateral coordinate in mm
    surface: str                # "upper" or "lower"
    surface_flag: int           # 0 = upper, 1 = lower  (verified: notebook Cell 18)
    is_interpolated: bool       # True for midpoints


# ─────────────────────────────────────────────────────────────────────────────
# ORIGINAL 22 CFD PRESSURE PORTS
# Source: fsi_merged_transient_steady.csv / curve_metadata.csv
# Ordered by Port_No (1 → 22) as they appear in the dataset.
# surface_flag: upper=0, lower=1  (verified from notebook Cell 18)
# ─────────────────────────────────────────────────────────────────────────────
ORIGINAL_PORTS: list[AirfoilPoint] = [
    # surface_flag: upper=0, lower=1
    AirfoilPoint(id="P1",  label="P1",  port_no=1,  x_c=0.0,    x_mm=0.0,   y_mm=0.0,      surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P2",  label="P2",  port_no=2,  x_c=0.0075, x_mm=1.5,   y_mm=12.001,   surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P3",  label="P3",  port_no=3,  x_c=0.015,  x_mm=3.0,   y_mm=11.6774,  surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P4",  label="P4",  port_no=4,  x_c=0.015,  x_mm=3.0,   y_mm=-12.001,  surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P5",  label="P5",  port_no=5,  x_c=0.03,   x_mm=6.0,   y_mm=11.5035,  surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P6",  label="P6",  port_no=6,  x_c=0.03,   x_mm=6.0,   y_mm=-11.6774, surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P7",  label="P7",  port_no=7,  x_c=0.06,   x_mm=12.0,  y_mm=10.7724,  surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P8",  label="P8",  port_no=8,  x_c=0.06,   x_mm=12.0,  y_mm=-11.5035, surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P9",  label="P9",  port_no=9,  x_c=0.1125, x_mm=22.5,  y_mm=9.7616,   surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P10", label="P10", port_no=10, x_c=0.1125, x_mm=22.5,  y_mm=-10.7724, surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P11", label="P11", port_no=11, x_c=0.2025, x_mm=40.5,  y_mm=9.3694,   surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P12", label="P12", port_no=12, x_c=0.2025, x_mm=40.5,  y_mm=-9.7616,  surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P13", label="P13", port_no=13, x_c=0.2925, x_mm=58.5,  y_mm=7.8054,   surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P14", label="P14", port_no=14, x_c=0.2925, x_mm=58.5,  y_mm=-9.3694,  surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P15", label="P15", port_no=15, x_c=0.39,   x_mm=78.0,  y_mm=7.6752,   surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P16", label="P16", port_no=16, x_c=0.39,   x_mm=78.0,  y_mm=-7.8054,  surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P17", label="P17", port_no=17, x_c=0.485,  x_mm=97.0,  y_mm=5.6803,   surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P18", label="P18", port_no=18, x_c=0.485,  x_mm=97.0,  y_mm=-7.6752,  surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P19", label="P19", port_no=19, x_c=0.585,  x_mm=117.0, y_mm=6.3206,   surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P20", label="P20", port_no=20, x_c=0.585,  x_mm=117.0, y_mm=-5.6803,  surface="lower", surface_flag=1, is_interpolated=False),
    AirfoilPoint(id="P21", label="P21", port_no=21, x_c=0.675,  x_mm=135.0, y_mm=7.6752,   surface="upper", surface_flag=0, is_interpolated=False),
    AirfoilPoint(id="P22", label="P22", port_no=22, x_c=0.75,   x_mm=150.0, y_mm=7.8054,   surface="upper", surface_flag=0, is_interpolated=False),
]


def _lerp(a: float, b: float) -> float:
    """Linear midpoint between a and b."""
    return (a + b) / 2.0


def generate_midpoints(ports: list[AirfoilPoint]) -> list[AirfoilPoint]:
    """
    Generate exactly one interpolated midpoint between every adjacent pair
    of original ports (ordered by port_no).

    For 22 original ports → 21 midpoints generated.

    Geometry interpolation:
        x_c    = midpoint of p1.x_c and p2.x_c
        x_mm   = midpoint of p1.x_mm and p2.x_mm
        y_mm   = midpoint of p1.y_mm and p2.y_mm
        surface = inherited from the downstream port (p2)
    """
    midpoints: list[AirfoilPoint] = []
    for i in range(len(ports) - 1):
        p1, p2 = ports[i], ports[i + 1]
        mid = AirfoilPoint(
            id=f"M_{p1.port_no}_{p2.port_no}",
            label=f"M{p1.port_no}-{p2.port_no}",
            port_no=None,
            x_c=_lerp(p1.x_c, p2.x_c),
            x_mm=_lerp(p1.x_mm, p2.x_mm),
            y_mm=_lerp(p1.y_mm, p2.y_mm),
            surface=p2.surface,
            surface_flag=p2.surface_flag,
            is_interpolated=True,
        )
        midpoints.append(mid)
    return midpoints


# ─────────────────────────────────────────────────────────────────────────────
# COMPLETE 43-POINT SELECTABLE SET
# Interleaved: P1, M1-2, P2, M2-3, P3, ..., M21-22, P22
# ─────────────────────────────────────────────────────────────────────────────
MIDPOINTS: list[AirfoilPoint] = generate_midpoints(ORIGINAL_PORTS)

ALL_POINTS: list[AirfoilPoint] = []
for i, port in enumerate(ORIGINAL_PORTS):
    ALL_POINTS.append(port)
    if i < len(MIDPOINTS):
        ALL_POINTS.append(MIDPOINTS[i])

# Index for fast lookup
_POINT_INDEX: dict[str, AirfoilPoint] = {pt.id: pt for pt in ALL_POINTS}


def get_point(point_id: str) -> AirfoilPoint:
    """Retrieve a point by its ID (e.g. 'P1', 'M_1_2')."""
    if point_id not in _POINT_INDEX:
        raise KeyError(f"Unknown point ID: {point_id!r}. "
                       f"Valid IDs: {list(_POINT_INDEX.keys())}")
    return _POINT_INDEX[point_id]


def list_all_points() -> list[dict]:
    """Return all 43 points as serialisable dicts (for API / frontend)."""
    return [
        {
            "id": pt.id,
            "label": pt.label,
            "port_no": pt.port_no,
            "x_c": pt.x_c,
            "x_mm": pt.x_mm,
            "y_mm": pt.y_mm,
            "surface": pt.surface,
            "surface_flag": pt.surface_flag,
            "is_interpolated": pt.is_interpolated,
        }
        for pt in ALL_POINTS
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Validation (run as script to verify)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Original ports : {len(ORIGINAL_PORTS)}")
    print(f"Midpoints      : {len(MIDPOINTS)}")
    print(f"Total points   : {len(ALL_POINTS)}")
    print()
    print(f"{'ID':<12} {'Label':<12} {'x/c':>7} {'x_mm':>7} {'y_mm':>8} {'Surface':<8} {'Interp'}")
    print("-" * 72)
    for pt in ALL_POINTS:
        interp = "[MID]" if pt.is_interpolated else ""
        print(f"{pt.id:<12} {pt.label:<12} {pt.x_c:7.4f} {pt.x_mm:7.2f} {pt.y_mm:8.4f} {pt.surface:<8} {interp}")
