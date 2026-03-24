#!/usr/bin/env python3
"""
crust1_reader.py
================
Download and parse CRUST1.0 (Laske et al. 2013) model files.

CRUST1.0 is a 1-degree global model with 9 layers per cell:
    0: water
    1: ice
    2: upper sediments
    3: middle sediments
    4: lower sediments
    5: upper crystalline crust
    6: middle crystalline crust
    7: lower crystalline crust
    8: mantle (sub-Moho)

Files
-----
crust1.bnds  : layer boundary depths (km, negative = below sea level)
crust1.vp    : P-wave velocity (km/s) per layer
crust1.vs    : S-wave velocity (km/s) per layer
crust1.rho   : density (g/cm³) per layer

Format: 64800 lines (360 lon × 180 lat), starting at 89.5°N / 179.5°W.
Each line contains 9 values, one per layer.

Reference
---------
Laske, G., Masters, G., Ma, Z. and Pasyanos, M. (2013).
Update on CRUST1.0 — A 1-degree Global Model of Earth's Crust.
Geophys. Res. Abstracts, 15, EGU2013-2658.
https://igppweb.ucsd.edu/~gabi/crust1.html

Author: Grant Clark
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

CRUST1_URL  = "https://igppweb.ucsd.edu/~gabi/crust1/crust1.0.tar.gz"
CRUST1_FILES = ["crust1.bnds", "crust1.vp", "crust1.vs", "crust1.rho"]

LAYER_NAMES = [
    "water", "ice",
    "upper_sediments", "middle_sediments", "lower_sediments",
    "upper_crust", "middle_crust", "lower_crust",
    "mantle",
]


def download_crust1(data_dir: str | Path = "./crust1_data") -> Path:
    """Download and extract CRUST1.0 data files if not already present.

    Parameters
    ----------
    data_dir : str or Path
        Directory to store the CRUST1.0 files.

    Returns
    -------
    Path
        The resolved data directory containing the model files.
    """
    import tarfile

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Check if all files already present
    if all((data_dir / f).exists() for f in CRUST1_FILES):
        print(f"CRUST1.0 files already present in {data_dir}")
        return data_dir

    tar_path = data_dir / "crust1.0.tar.gz"
    if not tar_path.exists():
        print(f"Downloading CRUST1.0 from {CRUST1_URL} ...")
        urllib.request.urlretrieve(CRUST1_URL, tar_path)
        print(f"  Saved → {tar_path}")

    print("Extracting ...")
    with tarfile.open(tar_path) as tf:
        for member in tf.getmembers():
            fname = Path(member.name).name
            if fname in CRUST1_FILES:
                member.name = fname  # strip any subdirectory
                tf.extract(member, path=data_dir)
                print(f"  Extracted {fname}")

    missing = [f for f in CRUST1_FILES if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"After extraction, these files are missing: {missing}\n"
            f"Check the archive structure at {CRUST1_URL}"
        )

    print(f"CRUST1.0 ready in {data_dir}")
    return data_dir


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class Crust1:
    """Read and query the CRUST1.0 model.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing crust1.bnds, crust1.vp, crust1.vs, crust1.rho.
        Use :func:`download_crust1` to obtain these files.

    Examples
    --------
    >>> crust = Crust1("./crust1_data")
    >>> profile = crust.get_profile(lat=36.5, lon=-89.5)
    >>> print(profile)
    """

    N_LAT   = 180
    N_LON   = 360
    N_LAYER =   9

    def __init__(self, data_dir: str | Path = "./crust1_data"):
        data_dir = Path(data_dir)
        for fname in CRUST1_FILES:
            if not (data_dir / fname).exists():
                raise FileNotFoundError(
                    f"{fname} not found in {data_dir}. "
                    "Run download_crust1() first."
                )

        # Shape after reshape: (180_lat, 360_lon, 9_layers)
        # Row 0 = 89.5°N, col 0 = 179.5°W
        def _load(fname):
            return (
                np.loadtxt(data_dir / fname)
                .reshape(self.N_LAT, self.N_LON, self.N_LAYER)
            )

        self.bnds = _load("crust1.bnds")  # layer top depths (km, negative down)
        self.vp   = _load("crust1.vp")
        self.vs   = _load("crust1.vs")
        self.rho  = _load("crust1.rho")
        self.layer_names = LAYER_NAMES

    def _indices(self, lat: float, lon: float) -> tuple[int, int]:
        """Convert lat/lon to array indices (nearest cell centre)."""
        # Clamp to valid range
        lat = max(-89.5, min(89.5, lat))
        lon = ((lon + 180) % 360) - 180  # normalise to [-180, 180)
        # Row 0 = 89.5°N → ilat = round((89.5 - lat))
        ilat = int(round(89.5 - lat))
        ilon = int(round(lon + 179.5))
        ilat = max(0, min(self.N_LAT - 1, ilat))
        ilon = max(0, min(self.N_LON - 1, ilon))
        return ilat, ilon

    def get_profile(self, lat: float, lon: float) -> dict:
        """Return the full 9-layer profile at (lat, lon).

        Parameters
        ----------
        lat, lon : float
            Geographic coordinates in decimal degrees.

        Returns
        -------
        dict with keys:
            'lat', 'lon'           : coordinates used (cell centre)
            'layer_names'          : list of 9 layer name strings
            'top_depth_km'         : (9,) array, top depth of each layer (km positive down)
            'thickness_km'         : (9,) array, layer thickness (km)
            'vp_km_s'              : (9,) array
            'vs_km_s'              : (9,) array
            'rho_g_cm3'            : (9,) array
        """
        ilat, ilon = self._indices(lat, lon)
        # Cell centre coordinates
        cell_lat =  89.5 - ilat
        cell_lon = -179.5 + ilon

        # bnds gives the TOP of each layer in km (negative = below sea level).
        # Convert to positive-down depth from surface.
        # Surface elevation = bnds[0] (top of water / topography).
        # For land cells water layer is absent; bnds[0] is the topographic elevation.
        top_elev = self.bnds[ilat, ilon, :]   # km, negative = below sea level

        # Depth below surface = elevation_of_surface - elevation_of_layer_top
        # Surface = top_elev[0]
        surface_km = top_elev[0]
        top_depth  = surface_km - top_elev    # positive down from surface

        # Thickness: difference between successive layer tops
        # Last layer (mantle) is a half-space; assign 0 thickness
        thickness = np.zeros(self.N_LAYER)
        for i in range(self.N_LAYER - 1):
            thickness[i] = max(0.0, top_depth[i + 1] - top_depth[i])
        # Mantle is half-space
        thickness[-1] = 0.0

        return {
            "lat":          cell_lat,
            "lon":          cell_lon,
            "layer_names":  self.layer_names,
            "top_depth_km": top_depth,
            "thickness_km": thickness,
            "vp_km_s":      self.vp[ilat, ilon, :].copy(),
            "vs_km_s":      self.vs[ilat, ilon, :].copy(),
            "rho_g_cm3":    self.rho[ilat, ilon, :].copy(),
        }

    def get_velocity_at_depth(
        self,
        lat: float,
        lon: float,
        depth_km: float,
    ) -> tuple[float, float]:
        """Return (Vp, Vs) in km/s at a given depth below the surface.

        Parameters
        ----------
        lat, lon    : float  Geographic coordinates.
        depth_km    : float  Depth below surface (positive down, km).

        Returns
        -------
        (vp, vs) : tuple of float
        """
        profile = self.get_profile(lat, lon)
        tops    = profile["top_depth_km"]
        vp_arr  = profile["vp_km_s"]
        vs_arr  = profile["vs_km_s"]

        # Find the layer containing depth_km
        # Layers are in order; mantle (index 8) is the half-space
        layer = 8  # default to mantle
        for i in range(self.N_LAYER - 1):
            if depth_km < tops[i + 1]:
                layer = i
                break

        vp = float(vp_arr[layer])
        vs = float(vs_arr[layer])

        # Handle undefined sediment velocities (CRUST1.0 uses 0.0 as sentinel)
        if vp <= 0.0 or vs <= 0.0:
            # Fall back to nearest non-zero layer
            for j in range(self.N_LAYER):
                if vp_arr[j] > 0.0 and vs_arr[j] > 0.0:
                    vp, vs = float(vp_arr[j]), float(vs_arr[j])
                    break

        return vp, vs

    def get_regional_average(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        depth_nodes_km: list[float] | None = None,
    ) -> list[tuple[float, float, float]]:
        """Compute an area-averaged 1D velocity profile for PyOcto.

        Averages Vp and Vs over all CRUST1.0 tiles within the bounding box
        at a series of depth nodes, then collapses to a minimal layered model
        by grouping depths with similar velocities.

        Parameters
        ----------
        lat_min, lat_max, lon_min, lon_max : float
            Bounding box of the study region.
        depth_nodes_km : list of float or None
            Depths at which to sample the average velocity.
            Defaults to [0, 1, 2, 4, 6, 8, 10, 15, 20, 25, 30, 35, 40, 45].

        Returns
        -------
        list of (depth_km, vp_km_s, vs_km_s)
            Layered model suitable for PyOcto VelocityModel1D.
        """
        if depth_nodes_km is None:
            depth_nodes_km = [0, 1, 2, 4, 6, 8, 10, 15, 20, 25, 30, 35, 40, 45]

        # Collect all tile centres within the bounding box
        lats = np.arange(lat_min + 0.5, lat_max, 1.0)
        lons = np.arange(lon_min + 0.5, lon_max, 1.0)

        if len(lats) == 0 or len(lons) == 0:
            raise ValueError(
                f"No CRUST1.0 tiles found in bounding box "
                f"({lat_min}–{lat_max}°N, {lon_min}–{lon_max}°E). "
                "Check that lat/lon extents span at least 1 degree."
            )

        vp_sum = np.zeros(len(depth_nodes_km))
        vs_sum = np.zeros(len(depth_nodes_km))
        n      = 0

        for lat in lats:
            for lon in lons:
                for k, depth in enumerate(depth_nodes_km):
                    vp, vs = self.get_velocity_at_depth(lat, lon, depth)
                    vp_sum[k] += vp
                    vs_sum[k] += vs
                n += 1

        vp_avg = vp_sum / n
        vs_avg = vs_sum / n

        # Build layered model: one layer per depth node
        layers = []
        for k, depth in enumerate(depth_nodes_km):
            layers.append((float(depth), float(vp_avg[k]), float(vs_avg[k])))

        return layers


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download and query CRUST1.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download CRUST1.0 data files
  python crust1_reader.py --download

  # Print a profile at a specific location
  python crust1_reader.py --profile --lat 36.5 --lon -89.5

  # Print regional average for the CUS study region
  python crust1_reader.py --average
        """,
    )
    parser.add_argument("--download", action="store_true",
                        help="Download CRUST1.0 data files")
    parser.add_argument("--profile", action="store_true",
                        help="Print velocity profile at --lat / --lon")
    parser.add_argument("--average", action="store_true",
                        help="Print regional average 1D model for CUS")
    parser.add_argument("--lat",  type=float, default=36.5)
    parser.add_argument("--lon",  type=float, default=-89.5)
    parser.add_argument("--data-dir", default="./crust1_data",
                        help="Directory for CRUST1.0 files")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    if args.download:
        download_crust1(data_dir)

    if args.profile or args.average:
        crust = Crust1(data_dir)

    if args.profile:
        p = crust.get_profile(args.lat, args.lon)
        print(f"\nCRUST1.0 profile at {p['lat']:.1f}°N, {p['lon']:.1f}°E")
        print(f"{'Layer':<22} {'Top (km)':>10} {'Thick (km)':>12} "
              f"{'Vp (km/s)':>10} {'Vs (km/s)':>10}")
        print("-" * 66)
        for i, name in enumerate(p["layer_names"]):
            print(f"{name:<22} {p['top_depth_km'][i]:>10.2f} "
                  f"{p['thickness_km'][i]:>12.2f} "
                  f"{p['vp_km_s'][i]:>10.3f} {p['vs_km_s'][i]:>10.3f}")

    if args.average:
        # CUS study region: NMSZ + St. Gen + Wabash
        layers = crust.get_regional_average(
            lat_min=34.0, lat_max=40.0,
            lon_min=-94.0, lon_max=-85.0,
        )
        print("\nRegional average 1D model (CUS, 34–40°N, 94–85°W):")
        print(f"{'Depth (km)':>12} {'Vp (km/s)':>12} {'Vs (km/s)':>12}")
        print("-" * 38)
        for depth, vp, vs in layers:
            print(f"{depth:>12.1f} {vp:>12.3f} {vs:>12.3f}")
