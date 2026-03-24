#!/usr/bin/env python3
"""
velocity_model_nmsz.py
======================
Defines and builds the 1D velocity model for the New Madrid Seismic Zone (NMSZ)
and surrounding central U.S. region (S33–N41, W94.5–E85).

Model basis
-----------
The layer table is synthesised from three sources:

  1. Park, J., Lee, J. M., Chiu, J.-M., Kim, W., & Kim, W.-Y. (2015).
     Relocation of Earthquakes in the New Madrid Seismic Zone: Estimation of
     1D Velocity Structure and Geometry of a Seismogenic Fault.
     *Bull. Seismol. Soc. Am.*, 105(2A), 873–888.
     https://doi.org/10.1785/0120130303
     → Eight 2-km layers (0–16 km), genetic algorithm inversion of 502
       PANDA events.  Forms the primary crustal structure backbone.

  2. Chiu, J. M., Johnston, A. C., & Yang, Y. T. (1992).
     Imaging the active faults of the central New Madrid Seismic Zone using
     PANDA array data.  *Seismol. Res. Lett.*, 63(3), 375–393.
     → PANDA homogeneous-layer model: the reference 1D model used by CERI/
       University of Memphis for routine NMSZ earthquake locations since 1992.
       Provides the thin surface sediment layer (Vp ≈ 2.0 km/s) and the
       upper-crustal section used in Park et al. (2015) as the starting model.

  3. Ramírez-Guzmán, L., Boyd, O. S., Hartzell, S. H., & Williams, R. A.
     (2012). Seismic velocity model of the central United States (Version 1):
     Description and simulation of the 18 April 2008 Mt. Carmel, Illinois,
     earthquake.  *Bull. Seismol. Soc. Am.*, 102(6), 2622–2645.
     https://doi.org/10.1785/0120110327
     (CUSVM v1.3 — USGS Open-File Report)
     → Conrad (~17 km) and Moho (~42 km) discontinuity depths; lower-crust
       and upper-mantle velocities for the broader cratonic region.

The resulting model captures:
  - A thin low-velocity alluvial/embayment sediment layer (0–2 km)
  - Eight 2-km upper-crustal layers from Park et al. 2015 (2–18 km)
  - Mid-crust and Conrad discontinuity from CUSVM / Chiu (18–35 km)
  - Lower crust (35–42 km) and Moho from CUSVM
  - Upper mantle (42+ km) consistent with cratonic North America

Usage
-----
Build the binary travel-time table (only needed once):

    python velocity_model_nmsz.py --build

Then in your association script:

    from velocity_model_nmsz import load_velocity_model
    vm = load_velocity_model("path/to/nmsz_model.bin", tolerance=1.5)

Alternatively, use the raw DataFrame for your own PyOcto setup:

    from velocity_model_nmsz import NMSZ_MODEL_DF
    print(NMSZ_MODEL_DF)

Author: Grant Clark
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1D velocity model table
# ---------------------------------------------------------------------------
# Columns: depth (km, top of layer), vp (km/s), vs (km/s)
# The last row is the half-space (velocities hold for all greater depths).
#
# Vp/Vs rationale per zone:
#   Sediments (0–2 km):      high Vp/Vs ≈ 2.1  (fluid-saturated sediments,
#                             consistent with Chiu et al. 1997 and Chen et al.
#                             1996 shear-wave velocity measurements in the
#                             Upper Mississippi Embayment)
#   Upper crust (2–18 km):   Vp/Vs from Park et al. 2015 Table 1 —
#                             CGF arm ≈ 1.73, RF arm ≈ 1.74; we use 1.73
#                             as the regional average for the seismogenic zone.
#   Mid crust (18–35 km):    Vp/Vs ≈ 1.76 from CUSVM and regional receiver
#                             function studies (McGlannan & Gilbert, 2016;
#                             Hansen et al., 2015) — slightly higher Poisson
#                             ratio in the thicker crust below Conrad.
#   Lower crust (35–42 km):  Vp/Vs ≈ 1.80, mafic lower crust / rift pillow
#                             (Powell et al. 2010; Vlahovic et al. 2001)
#   Upper mantle (42+ km):   Vp/Vs ≈ 1.77, standard cratonic mantle lithosphere

_MODEL_DATA = [
    # depth   vp      vs       # source / notes
    (0.0,    2.00,   0.95),   # Chiu 1992/Chen 1996: alluvial sediment cap
    (2.0,    5.36,   3.10),   # Park+2015 Layer 1 (2–4 km)
    (4.0,    5.67,   3.28),   # Park+2015 Layer 2 (4–6 km)
    (6.0,    5.89,   3.40),   # Park+2015 Layer 3 (6–8 km)
    (8.0,    6.07,   3.51),   # Park+2015 Layer 4 (8–10 km)
    (10.0,   6.24,   3.61),   # Park+2015 Layer 5 (10–12 km)
    (12.0,   6.40,   3.70),   # Park+2015 Layer 6 (12–14 km)
    (14.0,   6.57,   3.80),   # Park+2015 Layer 7 (14–16 km)
    (16.0,   6.70,   3.87),   # Park+2015 Layer 8 / near Conrad
    (18.0,   6.50,   3.69),   # CUSVM mid-crust (slight gradient, Conrad ~17 km)
    (25.0,   6.65,   3.78),   # CUSVM mid-to-lower crust
    (35.0,   6.90,   3.83),   # CUSVM lower crust onset
    (42.0,   8.15,   4.60),   # Moho / upper mantle (cratonic)
    (60.0,   8.20,   4.63),   # Half-space (PREM/IASP91 consistent)
]

NMSZ_MODEL_DF = pd.DataFrame(
    _MODEL_DATA,
    columns=["depth", "vp", "vs"],
)

# Grid parameters for VelocityModel1D.create_model()
#   delta  : 1 km grid spacing — fine enough for < 1 km location error
#   xdist  : ~1100 km covers the full station aperture (W94.5°→E85° ≈ 950 km)
#             plus margin; set to 1200 km so the TT table covers any ray path
#             across the network.
#   zdist  : 65 km — deeper than any expected NMSZ event (max ~25 km) but
#             enough to contain the Moho for correct refraction head-wave
#             travel times.
GRID_DELTA  = 1.0    # km
GRID_XDIST  = 1200.0 # km  (horizontal max distance)
GRID_ZDIST  = 65.0   # km  (vertical max depth)

# Surface velocities for elevation correction (Chiu 1992 sediment cap)
SURFACE_VP  = 2.00   # km/s
SURFACE_VS  = 0.95   # km/s


def build_velocity_model(output_path: str | Path) -> Path:
    """Compile the binary travel-time table for VelocityModel1D.

    This step uses PyOcto's eikonal solver (pyrocko dependency) to pre-compute
    P and S travel times on a 2-D (x, z) grid.  The result is saved to a
    binary ``.bin`` file that VelocityModel1D reads at association time.

    The build step only needs to be run **once** per output directory.  If the
    file already exists, the function skips the build and returns immediately.

    Parameters
    ----------
    output_path : str or Path
        Destination path for the binary travel-time table (e.g.
        ``"models/nmsz_model.bin"``).

    Returns
    -------
    Path
        The resolved path to the model file.
    """
    try:
        from pyocto import VelocityModel1D
    except ImportError as exc:
        raise ImportError(
            "pyocto is required to build the velocity model. "
            "Install with: pip install pyocto"
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        print(f"Velocity model already built: {output_path}")
        return output_path

    print(f"Building 1D travel-time table → {output_path}")
    print(f"  Grid: delta={GRID_DELTA} km, xdist={GRID_XDIST} km, zdist={GRID_ZDIST} km")
    print(f"  Layers: {len(NMSZ_MODEL_DF)}")
    print(NMSZ_MODEL_DF.to_string(index=False))

    VelocityModel1D.create_model(
        model=NMSZ_MODEL_DF,
        delta=GRID_DELTA,
        xdist=GRID_XDIST,
        zdist=GRID_ZDIST,
        path=output_path,
    )
    print(f"Model built successfully: {output_path}")
    return output_path


def load_velocity_model(
    model_path: str | Path,
    tolerance: float = 1.5,
    association_cutoff_distance: float | None = 600.0,
    location_cutoff_distance: float | None = 600.0,
) -> "VelocityModel1D":
    """Load a pre-built VelocityModel1D for use with OctoAssociator.

    Parameters
    ----------
    model_path : str or Path
        Path to the binary travel-time table built by :func:`build_velocity_model`.
    tolerance : float
        Acceptable residual between observed and theoretical travel time in
        seconds.  PyOcto docs recommend starting around 1.5–2.0 s for regional
        networks.  Reduce to tighten association (fewer false positives, fewer
        missed events).
    association_cutoff_distance : float or None
        Maximum station–event distance (km) used in the space-partitioning
        search.  600 km covers the full network aperture; reduce for the NMSZ
        core to improve speed and reduce false associations.
    location_cutoff_distance : float or None
        Maximum station–event distance (km) used for location refinement.
        Same recommendation as association_cutoff_distance.

    Returns
    -------
    VelocityModel1D
    """
    try:
        from pyocto import VelocityModel1D
    except ImportError as exc:
        raise ImportError(
            "pyocto is required to load the velocity model. "
            "Install with: pip install pyocto"
        ) from exc

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Velocity model file not found: {model_path}\n"
            f"Build it first with: python velocity_model_nmsz.py --build"
        )

    return VelocityModel1D(
        path=model_path,
        tolerance=tolerance,
        association_cutoff_distance=association_cutoff_distance,
        location_cutoff_distance=location_cutoff_distance,
        surface_p_velocity=SURFACE_VP,
        surface_s_velocity=SURFACE_VS,
    )


def print_model_summary() -> None:
    """Print a human-readable table of the velocity model."""
    print("=" * 65)
    print("  NMSZ 1D Velocity Model (PyOcto format)")
    print("=" * 65)
    print(f"{'Depth (km)':>12}  {'Vp (km/s)':>10}  {'Vs (km/s)':>10}  {'Vp/Vs':>7}")
    print("-" * 65)
    for _, row in NMSZ_MODEL_DF.iterrows():
        vpvs = row["vp"] / row["vs"]
        print(f"{row['depth']:>12.1f}  {row['vp']:>10.2f}  {row['vs']:>10.2f}  {vpvs:>7.3f}")
    print("=" * 65)
    print()
    print("Model sources:")
    print("  Primary:     Park et al. 2015 (BSSA 105(2A):873-888)")
    print("  Surface:     Chiu et al. 1992 (SRL 63:375-393)")
    print("  Lower crust: Ramírez-Guzmán et al. 2012 (BSSA 102(6):2622-2645)")
    print()
    print("Grid parameters for VelocityModel1D:")
    print(f"  delta  = {GRID_DELTA} km")
    print(f"  xdist  = {GRID_XDIST} km")
    print(f"  zdist  = {GRID_ZDIST} km")


# ---------------------------------------------------------------------------
# CLI: python velocity_model_nmsz.py [--build] [--output PATH]
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NMSZ 1D velocity model builder for PyOcto",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Print the velocity model table
  python velocity_model_nmsz.py

  # Build the binary travel-time table (required before association)
  python velocity_model_nmsz.py --build

  # Build to a custom path
  python velocity_model_nmsz.py --build --output /path/to/models/nmsz.bin
        """,
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Compile the binary travel-time table (requires pyrocko)",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        default="./models/nmsz_velocity_model.bin",
        help="Output path for the binary model (default: ./models/nmsz_velocity_model.bin)",
    )
    args = parser.parse_args()

    print_model_summary()

    if args.build:
        print()
        build_velocity_model(args.output)
    else:
        print("\nRun with --build to compile the travel-time table.")
