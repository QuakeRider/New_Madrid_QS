#!/usr/bin/env python3
"""
velocity_model_cus.py
=====================
Defines and builds the 1D regional velocity model for the broader Central
U.S. study region (NMSZ + St. Genevieve Fault Zone + Wabash Valley Seismic
Zone, ~34–40°N, 94–85°W) for use with PyOcto phase association.

This model is a CRUST1.0-derived regional average, computed by sampling
all 1-degree tiles within the study bounding box and averaging Vp and Vs
at a set of depth nodes. It is intentionally simpler than a zone-specific
model — its purpose is to support accurate pick grouping in PyOcto, not
precise absolute location. The 3D CRUST1.0 model is used for the subsequent
NLL location step.

Model basis
-----------
Laske, G., Masters, G., Ma, Z. and Pasyanos, M. (2013).
Update on CRUST1.0 — A 1-degree Global Model of Earth's Crust.
Geophys. Res. Abstracts, 15, EGU2013-2658.
https://igppweb.ucsd.edu/~gabi/crust1.html

Usage
-----
Build the binary travel-time table (one-time step):

    python velocity_model_cus.py --build

Use in association script:

    from velocity_model_cus import load_velocity_model
    vm = load_velocity_model("models/cus_velocity_model.bin", tolerance=2.0)

Author: Grant Clark
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Study region bounding box
# ---------------------------------------------------------------------------
# Covers NMSZ + St. Genevieve Fault Zone + Wabash Valley Seismic Zone.
# Must match the region used in associate_config.yaml.

REGION_LAT_MIN = 34.0
REGION_LAT_MAX = 40.0
REGION_LON_MIN = -94.0
REGION_LON_MAX = -85.0

# Depth nodes at which the CRUST1.0 average is sampled (km, positive down).
# Chosen to capture key discontinuities: sediment base, Conrad, Moho.
DEPTH_NODES_KM = [0, 1, 2, 4, 6, 8, 10, 15, 20, 25, 30, 35, 40, 45]

# Grid parameters for VelocityModel1D.create_model()
#   delta  : 1 km — fine enough for sub-km location error
#   xdist  : 800 km covers the full 600×600 km network + margin
#   zdist  : 50 km — deeper than the 45 km depth cap with margin
GRID_DELTA = 1.0
GRID_XDIST = 800.0
GRID_ZDIST = 50.0


def _build_model_from_crust1(data_dir: Path) -> pd.DataFrame:
    """Derive a regional-average 1D model from CRUST1.0.

    Returns a DataFrame with columns [depth, vp, vs] suitable for
    VelocityModel1D.create_model().
    """
    from crust1_reader import Crust1, download_crust1

    download_crust1(data_dir)
    crust = Crust1(data_dir)

    layers = crust.get_regional_average(
        lat_min=REGION_LAT_MIN,
        lat_max=REGION_LAT_MAX,
        lon_min=REGION_LON_MIN,
        lon_max=REGION_LON_MAX,
        depth_nodes_km=DEPTH_NODES_KM,
    )

    return pd.DataFrame(layers, columns=["depth", "vp", "vs"])


def build_velocity_model(
    output_path: str | Path = "./models/cus_velocity_model.bin",
    crust1_data_dir: str | Path = "./crust1_data",
) -> Path:
    """Build the binary PyOcto travel-time table from a CRUST1.0 average.

    Downloads CRUST1.0 data if not already present.  Skips the build if
    the output file already exists.

    Parameters
    ----------
    output_path : str or Path
        Destination for the binary travel-time table.
    crust1_data_dir : str or Path
        Directory containing (or to receive) the CRUST1.0 data files.

    Returns
    -------
    Path
        Resolved path to the model file.
    """
    try:
        from pyocto import VelocityModel1D
    except ImportError as exc:
        raise ImportError(
            "pyocto is required to build the velocity model. "
            "Install with: pip install pyocto"
        ) from exc

    output_path     = Path(output_path)
    crust1_data_dir = Path(crust1_data_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        print(f"Velocity model already built: {output_path}")
        return output_path

    print("Deriving regional 1D model from CRUST1.0 ...")
    model_df = _build_model_from_crust1(crust1_data_dir)

    print("\nRegional average model (CUS, PyOcto format):")
    print(model_df.to_string(index=False))

    print(f"\nBuilding binary travel-time table → {output_path}")
    print(f"  Grid: delta={GRID_DELTA} km, xdist={GRID_XDIST} km, zdist={GRID_ZDIST} km")

    VelocityModel1D.create_model(
        model=model_df,
        delta=GRID_DELTA,
        xdist=GRID_XDIST,
        zdist=GRID_ZDIST,
        path=output_path,
    )
    print(f"Model built: {output_path}")
    return output_path


def load_velocity_model(
    model_path: str | Path,
    tolerance: float = 2.0,
    association_cutoff_distance: float | None = 600.0,
    location_cutoff_distance: float | None = 600.0,
) -> "VelocityModel1D":
    """Load a pre-built VelocityModel1D for use with OctoAssociator.

    Parameters
    ----------
    model_path : str or Path
        Path to the binary table built by :func:`build_velocity_model`.
    tolerance : float
        Travel-time residual tolerance in seconds.  2.0 s is appropriate for
        a regional average model over a heterogeneous area; tighten to 1.5 s
        if residuals are consistently small after reviewing associations.
    association_cutoff_distance : float or None
        Maximum station–event distance (km) for association.
    location_cutoff_distance : float or None
        Maximum station–event distance (km) for location refinement.

    Returns
    -------
    VelocityModel1D
    """
    try:
        from pyocto import VelocityModel1D
    except ImportError as exc:
        raise ImportError(
            "pyocto is required. Install with: pip install pyocto"
        ) from exc

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Velocity model not found: {model_path}\n"
            "Build it first with: python velocity_model_cus.py --build"
        )

    # Surface velocity: CRUST1.0 upper sediment average for the CUS region.
    # These are used for elevation correction of near-surface rays.
    # Approximate values for the CUS mixed sediment/Paleozoic surface.
    surface_vp = 3.0   # km/s — conservative average over sediment & bedrock
    surface_vs = 1.5   # km/s

    return VelocityModel1D(
        path=model_path,
        tolerance=tolerance,
        association_cutoff_distance=association_cutoff_distance,
        location_cutoff_distance=location_cutoff_distance,
        surface_p_velocity=surface_vp,
        surface_s_velocity=surface_vs,
    )


def print_model_summary(crust1_data_dir: str | Path = "./crust1_data") -> None:
    """Print the regional average velocity model."""
    from crust1_reader import Crust1, download_crust1

    download_crust1(crust1_data_dir)
    crust = Crust1(crust1_data_dir)

    layers = crust.get_regional_average(
        lat_min=REGION_LAT_MIN,
        lat_max=REGION_LAT_MAX,
        lon_min=REGION_LON_MIN,
        lon_max=REGION_LON_MAX,
        depth_nodes_km=DEPTH_NODES_KM,
    )

    print("=" * 65)
    print("  CUS Regional 1D Velocity Model (CRUST1.0 average)")
    print(f"  Region: {REGION_LAT_MIN}–{REGION_LAT_MAX}°N, "
          f"{REGION_LON_MIN}–{REGION_LON_MAX}°E")
    print("=" * 65)
    print(f"{'Depth (km)':>12}  {'Vp (km/s)':>10}  {'Vs (km/s)':>10}  {'Vp/Vs':>7}")
    print("-" * 45)
    for depth, vp, vs in layers:
        vpvs = vp / vs if vs > 0 else float("nan")
        print(f"{depth:>12.1f}  {vp:>10.3f}  {vs:>10.3f}  {vpvs:>7.3f}")
    print("=" * 65)
    print()
    print("Source: CRUST1.0 (Laske et al. 2013), regional average")
    print(f"  Tiles averaged: {REGION_LAT_MIN}–{REGION_LAT_MAX}°N, "
          f"{REGION_LON_MIN}–{REGION_LON_MAX}°E")
    print(f"  Depth nodes: {DEPTH_NODES_KM}")
    print()
    print("Grid parameters:")
    print(f"  delta  = {GRID_DELTA} km")
    print(f"  xdist  = {GRID_XDIST} km")
    print(f"  zdist  = {GRID_ZDIST} km")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CUS regional 1D velocity model builder for PyOcto",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Print the regional average velocity model
  python velocity_model_cus.py

  # Build the binary travel-time table
  python velocity_model_cus.py --build

  # Build to a custom path
  python velocity_model_cus.py --build --output /path/to/models/cus.bin

  # Specify a custom CRUST1.0 data directory
  python velocity_model_cus.py --build --crust1-dir /data/crust1
        """,
    )
    parser.add_argument("--build", action="store_true",
                        help="Build the binary travel-time table")
    parser.add_argument("--output", default="./models/cus_velocity_model.bin",
                        help="Output path for the binary model")
    parser.add_argument("--crust1-dir", default="./crust1_data",
                        help="Directory for CRUST1.0 data files")
    args = parser.parse_args()

    print_model_summary(args.crust1_dir)

    if args.build:
        print()
        build_velocity_model(args.output, args.crust1_dir)
    else:
        print("Run with --build to compile the travel-time table.")
