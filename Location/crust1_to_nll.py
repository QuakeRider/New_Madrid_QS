#!/usr/bin/env python3
"""
crust1_to_nll.py
================
Build NonLinLoc 3D velocity grids (SLOW_LEN format) from CRUST1.0 for use
with Grid2Time.

This script:
  1. Downloads CRUST1.0 data files if not already present.
  2. Samples Vp and Vs from CRUST1.0 at every node of a regular 3D Cartesian
     grid defined in the NLL coordinate system (km, flat-Earth projection).
  3. Writes the result as a pair of NLL grid files (.hdr + .buf) in SLOW_LEN
     format (slowness × grid spacing), one for P and one for S.

The output grids are then fed directly to Grid2Time — no Vel2Grid step
needed because we're bypassing NLL's built-in 1D model and providing the
3D structure directly.

NLL coordinate system
---------------------
Flat-Earth, rectangular, left-handed:
  +X = East   (km from origin)
  +Y = North  (km from origin)
  +Z = Down   (km, positive = deeper)
Origin set by TRANS SDC lat/lon in the NLL control file.

SLOW_LEN format
---------------
nllgrid requires grid type SLOW_LEN:
  value = slowness (s/km) × grid_spacing (km)
So for a node with velocity V km/s and grid spacing dx km:
  buf_value = (1.0 / V) * dx

References
----------
Laske et al. (2013) CRUST1.0
Lomax et al. (2000) NonLinLoc

Author: Grant Clark
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Defaults — override via CLI or import and call build_nll_grids() directly
# ---------------------------------------------------------------------------

# NLL grid origin (must match TRANS SDC in nll_locate_config.yaml)
DEFAULT_ORIG_LAT  =  37.5   # °N
DEFAULT_ORIG_LON  = -90.5   # °E (negative = west)

# Velocity grid extent and spacing (km)
# These define the vel_grid in nll_locate_config.yaml.
# Must be large enough to contain all stations.
DEFAULT_VEL_NX    = 501     # nodes in X (East–West)
DEFAULT_VEL_NY    = 501     # nodes in Y (North–South)
DEFAULT_VEL_NZ    =  51     # nodes in Z (depth, 0–50 km)
DEFAULT_VEL_DX    =   2.0   # km
DEFAULT_VEL_DY    =   2.0   # km
DEFAULT_VEL_DZ    =   1.0   # km
DEFAULT_VEL_ORIG_X = -500.0  # km from grid origin (West edge)
DEFAULT_VEL_ORIG_Y = -500.0  # km from grid origin (South edge)
DEFAULT_VEL_ORIG_Z =    0.0  # km (surface)

DEFAULT_CRUST1_DIR = "./crust1_data"
DEFAULT_OUTPUT_DIR = "./nll_grids"


# ---------------------------------------------------------------------------
# Coordinate conversion: NLL km → geographic lat/lon
# ---------------------------------------------------------------------------

def _km_to_latlon(
    x_km: np.ndarray,
    y_km: np.ndarray,
    orig_lat: float,
    orig_lon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert NLL Cartesian offsets (km) to geographic lat/lon.

    Uses the Simple Double Cosine (SDC) approximation that NLL itself uses,
    so the coordinate system is self-consistent.

    Parameters
    ----------
    x_km, y_km : array-like
        East (+X) and North (+Y) offsets from the grid origin, in km.
    orig_lat, orig_lon : float
        Geographic coordinates of the NLL grid origin (degrees).

    Returns
    -------
    lat, lon : ndarray
        Geographic coordinates in decimal degrees.
    """
    # WGS-84 approximate: 1 degree lat ≈ 111.195 km
    KM_PER_DEG_LAT = 111.195
    # 1 degree lon ≈ 111.195 × cos(lat) km
    cos_lat = np.cos(np.radians(orig_lat))
    KM_PER_DEG_LON = KM_PER_DEG_LAT * cos_lat

    lat = orig_lat + np.asarray(y_km) / KM_PER_DEG_LAT
    lon = orig_lon + np.asarray(x_km) / KM_PER_DEG_LON

    return lat, lon


# ---------------------------------------------------------------------------
# Core grid builder
# ---------------------------------------------------------------------------

def build_nll_grids(
    orig_lat: float = DEFAULT_ORIG_LAT,
    orig_lon: float = DEFAULT_ORIG_LON,
    nx: int    = DEFAULT_VEL_NX,
    ny: int    = DEFAULT_VEL_NY,
    nz: int    = DEFAULT_VEL_NZ,
    dx: float  = DEFAULT_VEL_DX,
    dy: float  = DEFAULT_VEL_DY,
    dz: float  = DEFAULT_VEL_DZ,
    orig_x: float = DEFAULT_VEL_ORIG_X,
    orig_y: float = DEFAULT_VEL_ORIG_Y,
    orig_z: float = DEFAULT_VEL_ORIG_Z,
    crust1_data_dir: str | Path = DEFAULT_CRUST1_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    grid_name: str = "cus_crust1",
) -> tuple[Path, Path]:
    """Build P and S SLOW_LEN grids from CRUST1.0 for NLL Grid2Time.

    Parameters
    ----------
    orig_lat, orig_lon : float
        Geographic coordinates of the NLL coordinate system origin.
        Must match TRANS SDC in the NLL control file.
    nx, ny, nz : int
        Number of grid nodes in X (East), Y (North), Z (down).
    dx, dy, dz : float
        Grid spacing in km.
    orig_x, orig_y, orig_z : float
        Coordinates of the SW–surface corner of the grid in km from the
        NLL origin.  Typically negative (west/south of origin) and zero (surface).
    crust1_data_dir : str or Path
        Directory containing CRUST1.0 files (downloaded if absent).
    output_dir : str or Path
        Directory to write the output .hdr and .buf files.
    grid_name : str
        Base name for output files.  Files will be:
            {output_dir}/{grid_name}.P.mod.hdr / .buf
            {output_dir}/{grid_name}.S.mod.hdr / .buf

    Returns
    -------
    (p_hdr_path, s_hdr_path) : tuple of Path
    """
    try:
        from nllgrid import NLLGrid
    except ImportError as exc:
        raise ImportError(
            "nllgrid is required: pip install nllgrid"
        ) from exc

    from crust1_reader import Crust1, download_crust1

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load CRUST1.0 ────────────────────────────────────────────────────────
    download_crust1(crust1_data_dir)
    crust = Crust1(crust1_data_dir)

    # ── Build coordinate arrays ───────────────────────────────────────────────
    # NLL node coordinates (km from origin)
    x_nodes = orig_x + np.arange(nx) * dx   # East–West
    y_nodes = orig_y + np.arange(ny) * dy   # North–South
    z_nodes = orig_z + np.arange(nz) * dz   # Depth (positive down)

    # For SLOW_LEN, each phase needs its own array (float32)
    vp_grid = np.zeros((nx, ny, nz), dtype=np.float32)
    vs_grid = np.zeros((nx, ny, nz), dtype=np.float32)

    print(f"Building 3D velocity grid: {nx}×{ny}×{nz} nodes "
          f"({nx*dx:.0f}×{ny*dy:.0f}×{nz*dz:.0f} km), spacing={dx}/{dy}/{dz} km")
    print(f"Querying CRUST1.0 at {nx * ny} horizontal positions ...")

    # ── Sample CRUST1.0 ───────────────────────────────────────────────────────
    # Build lat/lon arrays for all (x, y) pairs via broadcasting
    X2D, Y2D = np.meshgrid(x_nodes, y_nodes, indexing="ij")  # shape (nx, ny)
    LAT2D, LON2D = _km_to_latlon(X2D, Y2D, orig_lat, orig_lon)

    for iz, depth in enumerate(z_nodes):
        if iz % 10 == 0:
            print(f"  Depth layer {iz+1}/{nz}: {depth:.1f} km", flush=True)
        for ix in range(nx):
            for iy in range(ny):
                lat = float(LAT2D[ix, iy])
                lon = float(LON2D[ix, iy])
                vp, vs = crust.get_velocity_at_depth(lat, lon, float(depth))
                vp_grid[ix, iy, iz] = vp
                vs_grid[ix, iy, iz] = vs

    print("Velocity sampling complete.")

    # ── Convert to SLOW_LEN: value = slowness × grid_step ────────────────────
    # NLL requires a single representative spacing for SLOW_LEN.
    # When dx == dy, use dx; otherwise use the mean of dx, dy.
    # Grid2Time only needs approximate cell size for the eikonal solver.
    # NOTE: Z spacing (dz) is used for the vertical dimension.
    # nllgrid writes a single grid_step to the header; we follow convention
    # and use dx (horizontal spacing). The SLOW_LEN value for each node is:
    #   slow_len = (1/V) * grid_step
    # where grid_step = dx = dy (we enforce dx==dy for simplicity; warn if not).
    if abs(dx - dy) > 1e-6:
        import warnings
        warnings.warn(
            f"dx ({dx} km) ≠ dy ({dy} km). nllgrid uses a single grid_step; "
            f"using dx={dx} km for SLOW_LEN conversion. This is an approximation.",
            UserWarning,
        )
    grid_step = dx

    # Guard against zero velocities (undefined sediment cells in CRUST1.0)
    vp_grid = np.where(vp_grid > 0.1, vp_grid, 2.0)   # fallback: 2 km/s
    vs_grid = np.where(vs_grid > 0.1, vs_grid, 1.0)   # fallback: 1 km/s

    slow_p = (1.0 / vp_grid) * grid_step
    slow_s = (1.0 / vs_grid) * grid_step

    # ── Write NLL grid files ──────────────────────────────────────────────────
    def _write_grid(slow_arr: np.ndarray, phase: str) -> Path:
        grid_basename = output_dir / f"{grid_name}.{phase}.mod"
        g = NLLGrid(
            nx=nx, ny=ny, nz=nz,
            x_orig=orig_x, y_orig=orig_y, z_orig=orig_z,
            dx=dx, dy=dy, dz=dz,
        )
        g.array    = slow_arr
        g.type     = "SLOW_LEN"
        g.orig_lat = orig_lat
        g.orig_lon = orig_lon
        g.write_hdr_file(str(grid_basename))
        g.write_buf_file(str(grid_basename))
        print(f"  Wrote {phase} grid: {grid_basename}.hdr / .buf")
        return Path(f"{grid_basename}.hdr")

    print(f"\nWriting grids to {output_dir} ...")
    p_hdr = _write_grid(slow_p, "P")
    s_hdr = _write_grid(slow_s, "S")

    _print_summary(
        orig_lat, orig_lon, nx, ny, nz, dx, dy, dz,
        orig_x, orig_y, orig_z, vp_grid, vs_grid, output_dir, grid_name,
    )

    return p_hdr, s_hdr


def _print_summary(
    orig_lat, orig_lon, nx, ny, nz, dx, dy, dz,
    orig_x, orig_y, orig_z, vp_grid, vs_grid, output_dir, grid_name,
) -> None:
    print()
    print("=" * 65)
    print("  NLL 3D velocity grid build complete")
    print("=" * 65)
    print(f"  Grid origin (NLL): {orig_lat:.2f}°N, {orig_lon:.2f}°E")
    print(f"  Nodes:  {nx} × {ny} × {nz}  (X × Y × Z)")
    print(f"  Spacing: {dx} km (EW) × {dy} km (NS) × {dz} km (depth)")
    print(f"  Coverage: "
          f"{orig_x:.0f}–{orig_x + (nx-1)*dx:.0f} km (EW), "
          f"{orig_y:.0f}–{orig_y + (ny-1)*dy:.0f} km (NS), "
          f"{orig_z:.0f}–{orig_z + (nz-1)*dz:.0f} km depth")
    print(f"  Vp range: {vp_grid.min():.2f}–{vp_grid.max():.2f} km/s")
    print(f"  Vs range: {vs_grid.min():.2f}–{vs_grid.max():.2f} km/s")
    print(f"  Output: {output_dir}/{grid_name}.[P|S].mod.[hdr|buf]")
    print("=" * 65)
    print()
    print("Next steps:")
    print("  1. Add the grid path to nll_locate_config.yaml under vel_grid_p/s_path")
    print("  2. Run: python nll_locate.py --config nll_locate_config.yaml")
    print("     (Grid2Time will run first to compute travel-time tables)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build NLL 3D SLOW_LEN grids from CRUST1.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build grids with default settings (CUS region)
  python crust1_to_nll.py

  # Build with custom origin and output directory
  python crust1_to_nll.py --orig-lat 37.5 --orig-lon -90.5 --output-dir ./nll_grids

  # Use a smaller grid for testing (faster)
  python crust1_to_nll.py --nx 51 --ny 51 --nz 26 --dx 10 --dy 10 --dz 2
        """,
    )
    parser.add_argument("--orig-lat",  type=float, default=DEFAULT_ORIG_LAT)
    parser.add_argument("--orig-lon",  type=float, default=DEFAULT_ORIG_LON)
    parser.add_argument("--nx",        type=int,   default=DEFAULT_VEL_NX)
    parser.add_argument("--ny",        type=int,   default=DEFAULT_VEL_NY)
    parser.add_argument("--nz",        type=int,   default=DEFAULT_VEL_NZ)
    parser.add_argument("--dx",        type=float, default=DEFAULT_VEL_DX)
    parser.add_argument("--dy",        type=float, default=DEFAULT_VEL_DY)
    parser.add_argument("--dz",        type=float, default=DEFAULT_VEL_DZ)
    parser.add_argument("--orig-x",    type=float, default=DEFAULT_VEL_ORIG_X)
    parser.add_argument("--orig-y",    type=float, default=DEFAULT_VEL_ORIG_Y)
    parser.add_argument("--orig-z",    type=float, default=DEFAULT_VEL_ORIG_Z)
    parser.add_argument("--crust1-dir", default=DEFAULT_CRUST1_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--name",       default="cus_crust1",
                        help="Base name for output grid files")
    args = parser.parse_args()

    build_nll_grids(
        orig_lat=args.orig_lat,
        orig_lon=args.orig_lon,
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        dx=args.dx,
        dy=args.dy,
        dz=args.dz,
        orig_x=args.orig_x,
        orig_y=args.orig_y,
        orig_z=args.orig_z,
        crust1_data_dir=args.crust1_dir,
        output_dir=args.output_dir,
        grid_name=args.name,
    )
