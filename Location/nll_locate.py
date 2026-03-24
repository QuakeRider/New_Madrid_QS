#!/usr/bin/env python3
"""
nll_locate.py
=============
Run NonLinLoc (NLL) earthquake location on the catalog.obs file produced by
the PyOcto phase association workflow (associate.py).

Two velocity model modes are supported:

  velocity_mode: "3d_crust1"  (recommended)
    Uses pre-built 3D SLOW_LEN velocity grids from CRUST1.0 (produced by
    crust1_to_nll.py).  Skips Vel2Grid entirely; Grid2Time reads the 3D
    grids directly.  Captures lateral velocity variation across the CUS region.

    Workflow:
      1. python crust1_to_nll.py            # one-time, builds .hdr/.buf grids
      2. python nll_locate.py --config ...  # runs Grid2Time then NLLoc
      3. python nll_locate.py --config ... --skip-grids  # re-run NLLoc only

  velocity_mode: "1d"  (legacy / fallback)
    Generates a 1D layered velocity model via Vel2Grid, then runs Grid2Time
    and NLLoc.  Faster to set up but ignores lateral heterogeneity.

    Workflow:
      1. python nll_locate.py --config ...  # runs Vel2Grid, Grid2Time, NLLoc
      2. python nll_locate.py --config ... --skip-grids  # re-run NLLoc only

Additional flags:
  --only-tt   Run Grid2Time only (skip Vel2Grid and NLLoc).
              Use this when station set changes but velocity grids are current.

Output
------
nll_output/
├── ctrl/          — NLL control files
├── grids/         — Vel2Grid output (1d mode only)
├── tt/            — Grid2Time travel-time tables
├── loc/           — NLLoc .hyp files
└── located_catalog.csv  — parsed location catalog

Author: Grant Clark
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> dict:
    """Load and validate the YAML config file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(p) as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        cfg = {}
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: dict) -> None:
    always_required = [
        "obs_path", "stations_path", "output_dir",
        "loc_grid", "trans_orig_lat", "trans_orig_lon",
    ]
    missing = [k for k in always_required if not cfg.get(k)]
    if missing:
        raise ValueError(f"Missing required config fields: {', '.join(missing)}")

    mode = cfg.get("velocity_mode", "1d").lower()

    if mode == "3d_crust1":
        for key in ("vel_grid_p_path", "vel_grid_s_path"):
            if not cfg.get(key):
                raise ValueError(
                    f"velocity_mode='3d_crust1' requires '{key}' in config."
                )
    elif mode == "1d":
        for key in ("velocity_model", "vel_grid"):
            if not cfg.get(key):
                raise ValueError(
                    f"velocity_mode='1d' requires '{key}' in config."
                )
        for i, row in enumerate(cfg["velocity_model"]):
            if len(row) != 3:
                raise ValueError(
                    f"velocity_model entry {i} must be [depth_km, vp, vs], got: {row}"
                )
        for sub in ("x_num", "y_num", "z_num", "dx", "dy", "dz",
                    "x_orig", "y_orig", "z_orig"):
            if sub not in cfg["vel_grid"]:
                raise ValueError(f"Missing '{sub}' under 'vel_grid' in config")
    else:
        raise ValueError(
            f"Unknown velocity_mode '{mode}'. Use '3d_crust1' or '1d'."
        )

    for sub in ("x_num", "y_num", "z_num", "dx", "dy", "dz",
                "x_orig", "y_orig", "z_orig"):
        if sub not in cfg["loc_grid"]:
            raise ValueError(f"Missing '{sub}' under 'loc_grid' in config")


# ---------------------------------------------------------------------------
# Station → GTSRCE lines
# ---------------------------------------------------------------------------

def _station_lines(stations_df: pd.DataFrame, crs_info: dict | None) -> list[str]:
    """Convert projected stations (x, y km) → lat/lon GTSRCE lines for NLL."""
    lines = []
    try:
        from pyproj import Transformer, CRS, Proj

        proj4 = crs_info.get("crs_proj4") if crs_info else None
        wkt   = crs_info.get("crs_wkt")   if crs_info else None

        if wkt:
            try:
                src_crs = CRS.from_wkt(wkt)
                transformer = Transformer.from_crs(
                    src_crs, CRS.from_epsg(4326), always_xy=True
                )
            except Exception:
                transformer = Transformer.from_proj(
                    Proj(proj4), Proj("epsg:4326"), always_xy=True
                )
        elif proj4:
            transformer = Transformer.from_proj(
                Proj(proj4), Proj("epsg:4326"), always_xy=True
            )
        else:
            raise ValueError("No CRS info available — need crs_proj4 or crs_wkt")

        for _, row in stations_df.iterrows():
            lon, lat = transformer.transform(row["x"], row["y"])
            elev_km  = -float(row["z"])   # PyOcto z = depth (down+); NLL = up+
            lines.append(
                f"GTSRCE  {row['station']}  LATLON  "
                f"{lat:.5f}  {lon:.5f}  0.0  {elev_km:.3f}"
            )

    except Exception as exc:
        logger.error(
            f"Could not back-project stations to lat/lon: {exc}\n"
            "Falling back to XY km format — verify TRANS origin matches."
        )
        for _, row in stations_df.iterrows():
            lines.append(
                f"GTSRCE  {row['station']}  XYZ  "
                f"{row['x']:.3f}  {row['y']:.3f}  0.0  {-float(row['z']):.3f}"
            )

    return lines


# ---------------------------------------------------------------------------
# Control file writers — 1D mode
# ---------------------------------------------------------------------------

def write_vel2grid_ctrl(cfg: dict, ctrl_dir: Path, grid_dir: Path) -> Path:
    """Write the Vel2Grid control file (1d mode only)."""
    orig_lat = cfg["trans_orig_lat"]
    orig_lon = cfg["trans_orig_lon"]
    vg = cfg["vel_grid"]

    lines = [
        "# Vel2Grid control file — generated by nll_locate.py",
        "CONTROL 1 54321",
        f"TRANS SDC {orig_lat:.4f} {orig_lon:.4f} 0.0",
        "",
        "# Velocity model",
    ]
    for depth, vp, vs in cfg["velocity_model"]:
        rho = 2.35 + 0.036 * (vp - 3.0) ** 2
        rho = round(max(2.0, min(rho, 3.4)), 3)
        lines.append(f"LAYER  {depth:.1f}  {vp:.3f} 0.0  {vs:.3f} 0.0  {rho:.3f} 0.0")

    grid_root = grid_dir / "layer"
    grid_spec = (
        f"{vg['x_num']} {vg['y_num']} {vg['z_num']}  "
        f"{vg['x_orig']:.1f} {vg['y_orig']:.1f} {vg['z_orig']:.1f}  "
        f"{vg['dx']:.2f} {vg['dy']:.2f} {vg['dz']:.2f}  SLOW_LEN"
    )
    lines += [
        "",
        f"VGOUT {grid_root}",
        "VGTYPE P",
        f"VGGRID  {grid_spec}",
        "",
        f"VGOUT {grid_root}",
        "VGTYPE S",
        f"VGGRID  {grid_spec}",
    ]

    ctrl_path = ctrl_dir / "vel2grid.conf"
    ctrl_path.write_text("\n".join(lines) + "\n")
    logger.info(f"Wrote Vel2Grid control → {ctrl_path}")
    return ctrl_path


# ---------------------------------------------------------------------------
# Control file writers — Grid2Time (both modes)
# ---------------------------------------------------------------------------

def write_grid2time_ctrl_1d(
    cfg: dict,
    ctrl_dir: Path,
    grid_dir: Path,
    tt_dir: Path,
    stations_df: pd.DataFrame,
    crs_info: dict | None,
) -> Path:
    """Write Grid2Time control file pointing at Vel2Grid output (1d mode)."""
    orig_lat  = cfg["trans_orig_lat"]
    orig_lon  = cfg["trans_orig_lon"]
    grid_root = grid_dir / "layer"
    tt_root  = tt_dir.resolve()  / "time"

    lines = [
        "# Grid2Time control file (1D model) — generated by nll_locate.py",
        "CONTROL 1 54321",
        f"TRANS SDC {orig_lat:.4f} {orig_lon:.4f} 0.0",
        "",
        f"GTFILES  {grid_root}  {tt_root}  P",
        "GTMODE GRID2D  ANGLES_NO",
        "",
        f"GTFILES  {grid_root}  {tt_root}  S",
        "GTMODE GRID2D  ANGLES_NO",
        "",
        "GT_PLFD  1.0e-3  0",
        "",
        "# Station list",
    ]
    lines += _station_lines(stations_df, crs_info)

    ctrl_path = ctrl_dir / "grid2time.conf"
    ctrl_path.write_text("\n".join(lines) + "\n")
    logger.info(f"Wrote Grid2Time control (1d) → {ctrl_path}")
    return ctrl_path


def write_grid2time_ctrl_3d(
    cfg: dict,
    ctrl_dir: Path,
    tt_dir: Path,
    stations_df: pd.DataFrame,
    crs_info: dict | None,
) -> tuple[Path, Path]:
    """Write separate Grid2Time control files for P and S phases.

    Grid2Time processes exactly one phase per invocation  a single control
    file with both GTFILES blocks causes it to silently skip the first phase.
    Two control files are written (grid2time_P.conf, grid2time_S.conf) and
    Grid2Time must be called twice, once per file.

    All paths written as absolute to avoid working-directory ambiguity.
    """
    orig_lat = cfg["trans_orig_lat"]
    orig_lon = cfg["trans_orig_lon"]
    tt_root  = str(tt_dir.resolve() / "time")

    def _grid_root(hdr_path_str: str) -> str:
        # Strip suffixes down to the bare root that Grid2Time expects.
        # crust1_to_nll.py writes e.g. cus_crust1.P.mod.hdr
        # Grid2Time appends the phase/type suffix itself, so we need the
        # part before .P.mod / .S.mod  strip .hdr, .mod, then .P/.S.
        p = Path(hdr_path_str)
        for _ in range(3):
            if p.suffix in (".hdr", ".mod", ".P", ".S"):
                p = p.with_suffix("")
            else:
                break
        return str(p.resolve())

    def _make_ctrl(phase: str, grid_path: str) -> Path:
        station_lines = _station_lines(stations_df, crs_info)
        lines = [
            f"# Grid2Time control file (3D CRUST1.0, {phase})  generated by nll_locate.py",
            "CONTROL 1 54321",
            f"TRANS SDC {orig_lat:.4f} {orig_lon:.4f} 0.0",
            "",
            f"GTFILES  {_grid_root(grid_path)}  {tt_root}  {phase}",
            "GTMODE GRID3D  ANGLES_NO",
            "GT_PLFD  1.0e-3  0",
            "",
            "# Station list",
        ]
        lines += station_lines
        ctrl_path = ctrl_dir / f"grid2time_{phase}.conf"
        ctrl_path.write_text("\n".join(lines) + "\n")
        logger.info(f"Wrote Grid2Time control (3D CRUST1.0, {phase})  {ctrl_path}")
        return ctrl_path

    p_ctrl = _make_ctrl("P", cfg["vel_grid_p_path"])
    s_ctrl = _make_ctrl("S", cfg["vel_grid_s_path"])
    return p_ctrl, s_ctrl


# ---------------------------------------------------------------------------
# Control file writer — NLLoc
# ---------------------------------------------------------------------------

def write_nlloc_ctrl(
    cfg: dict,
    ctrl_dir: Path,
    tt_dir: Path,
    obs_path: Path,
    loc_dir: Path,
    stations_df: pd.DataFrame,
    crs_info: dict | None,
) -> Path:
    """Write the NLLoc control file."""
    orig_lat = cfg["trans_orig_lat"]
    orig_lon = cfg["trans_orig_lon"]
    lg       = cfg["loc_grid"]
    tt_root  = tt_dir.resolve()  / "time"
    loc_root = loc_dir.resolve() / "loc"

    loc_grid_line = (
        f"{lg['x_num']} {lg['y_num']} {lg['z_num']}  "
        f"{lg['x_orig']:.1f} {lg['y_orig']:.1f} {lg['z_orig']:.1f}  "
        f"{lg['dx']:.2f} {lg['dy']:.2f} {lg['dz']:.2f}  PROB_DENSITY  SAVE"
    )
    locqual = "  ".join(
        str(v) for v in cfg.get("locqual2err", [0.5, 1.0, 2.0, 4.0, 9999.0])
    )

    lines = [
        "# NLLoc control file — generated by nll_locate.py",
        "CONTROL 1 54321",
        f"TRANS SDC {orig_lat:.4f} {orig_lon:.4f} 0.0",
        "",
        f"LOCFILES  {obs_path}  NLLOC_OBS  {tt_root}  {loc_root}",
        "",
        f"LOCSEARCH  {cfg.get('locsearch', 'OCT  10 10 4  0.1  75000  0  1  0')}",
        "",
        f"LOCMETH  {cfg.get('locmeth', 'EDT_OT_WT  9999.0  4  -1  -1  -1  6  1')}",
        "",
        f"LOCGAU  {cfg.get('locgau_sigma', 0.05):.4f}  {cfg.get('locgau_corr', 0.0):.1f}",
        (f"LOCGAU2  {cfg.get('locgau2_sigma0', 0.01):.4f}  "
         f"{cfg.get('locgau2_coeff', 0.05):.4f}  "
         f"{cfg.get('locgau2_exp', 2.0):.1f}"),
        "",
        f"LOCQUAL2ERR  {locqual}",
        "",
        f"LOCGRID  {loc_grid_line}",
        "",
        f"LOCPHASEID  {cfg.get('phase_id_p', 'P  P p Pg Pb Pn P1 P2')}",
        f"LOCPHASEID  {cfg.get('phase_id_s', 'S  S s Sg Sb Sn S1 S2')}",
        "",
        f"LOCHYPOUT  {cfg.get('lochypout', 'SAVE_NLLOC_SUM')}",
        "",
        "# Station list",
    ]
    lines += _station_lines(stations_df, crs_info)

    ctrl_path = ctrl_dir / "nlloc.conf"
    ctrl_path.write_text("\n".join(lines) + "\n")
    logger.info(f"Wrote NLLoc control → {ctrl_path}")
    return ctrl_path


# ---------------------------------------------------------------------------
# Run NLL executables
# ---------------------------------------------------------------------------

def check_nll_executables(need_vel2grid: bool = True) -> None:
    """Check that required NLL binaries are on PATH."""
    exes = ["Grid2Time", "NLLoc"]
    if need_vel2grid:
        exes.insert(0, "Vel2Grid")
    for exe in exes:
        if shutil.which(exe) is None:
            raise EnvironmentError(
                f"'{exe}' not found on PATH. "
                "Install NonLinLoc and add its bin directory to PATH, "
                "or set nll_bin_dir in the config."
            )


def _run(cmd: list[str]) -> None:
    """Run a subprocess, streaming output to the logger."""
    logger.info(f"  $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.stdout:
        for line in result.stdout.splitlines():
            logger.debug(f"    {line}")
    if result.returncode != 0:
        logger.error(result.stdout[-4000:] if result.stdout else "(no output)")
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(str(c) for c in cmd)}"
        )


# ---------------------------------------------------------------------------
# Parse .hyp output
# ---------------------------------------------------------------------------

_GEOGLINE_RE = re.compile(
    r"^GEOGRAPHIC\s+OT\s+(?P<year>\d{4})\s+(?P<mon>\d{2})\s+(?P<day>\d{2})\s+"
    r"(?P<hr>\d{2})\s+(?P<min>\d{2})\s+(?P<sec>[\d.]+)\s+"
    r"Lat\s+(?P<lat>[\d.eE+\-]+)\s+Long\s+(?P<lon>[\d.eE+\-]+)\s+"
    r"Depth\s+(?P<dep>[\d.eE+\-]+)"
)
_QUALLINE_RE = re.compile(
    r"^QUALITY\s+Pmax\s+(?P<pmax>[\d.eE+\-]+)\s+"
    r"MFmin\s+[\d.eE+\-]+\s+MFmax\s+[\d.eE+\-]+\s+"
    r"RMS\s+(?P<rms>[\d.eE+\-]+)\s+"
    r"Nphs\s+(?P<nphs>\d+)\s+"
    r"Gap\s+(?P<gap>[\d.eE+\-]+)\s+"
    r"Dist\s+(?P<dist>[\d.eE+\-]+)"
)
_STATLINE_RE = re.compile(
    r"^STATISTICS\s+.*?"
    r"CovXX\s+(?P<cxx>[\d.eE+\-]+)\s+CovXY\s+[\d.eE+\-]+\s+"
    r"CovXZ\s+[\d.eE+\-]+\s+CovYY\s+(?P<cyy>[\d.eE+\-]+)\s+"
    r"CovYZ\s+[\d.eE+\-]+\s+CovZZ\s+(?P<czz>[\d.eE+\-]+)",
    re.DOTALL,
)


def parse_hyp_file(hyp_path: Path) -> list[dict]:
    """Parse a NLL .hyp file; return one dict per event."""
    events: list[dict] = []
    current: dict = {}

    with open(hyp_path) as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "END_NLLOC":
                if current:
                    events.append(current)
                    current = {}
                continue
            m = _GEOGLINE_RE.match(line)
            if m:
                g = m.groupdict()
                current["origin_time"] = (
                    f"{g['year']}-{g['mon']}-{g['day']}T"
                    f"{g['hr']}:{g['min']}:{float(g['sec']):06.3f}"
                )
                current["latitude"]  = float(g["lat"])
                current["longitude"] = float(g["lon"])
                current["depth_km"]  = float(g["dep"])
                continue
            m = _QUALLINE_RE.match(line)
            if m:
                g = m.groupdict()
                current["rms_s"]    = float(g["rms"])
                current["n_phases"] = int(g["nphs"])
                current["gap_deg"]  = float(g["gap"])
                current["dist_km"]  = float(g["dist"])
                continue
            m = _STATLINE_RE.match(line)
            if m:
                g = m.groupdict()
                current["err_x_km"] = float(g["cxx"]) ** 0.5
                current["err_y_km"] = float(g["cyy"]) ** 0.5
                current["err_z_km"] = float(g["czz"]) ** 0.5
                continue

    return events


def collect_hyp_results(loc_dir: Path) -> pd.DataFrame:
    """Parse all .hyp files in loc_dir into a single DataFrame."""
    hyp_files = sorted(loc_dir.glob("*.hyp"))
    if not hyp_files:
        logger.warning(f"No .hyp files found in {loc_dir}")
        return pd.DataFrame()

    all_events: list[dict] = []
    for hf in hyp_files:
        try:
            evs = parse_hyp_file(hf)
            for ev in evs:
                ev["hyp_file"] = hf.name
            all_events.extend(evs)
        except Exception as exc:
            logger.warning(f"Could not parse {hf.name}: {exc}")

    if not all_events:
        return pd.DataFrame()

    df = pd.DataFrame(all_events)
    col_order = [
        "origin_time", "latitude", "longitude", "depth_km",
        "rms_s", "n_phases", "gap_deg", "dist_km",
        "err_x_km", "err_y_km", "err_z_km", "hyp_file",
    ]
    existing = [c for c in col_order if c in df.columns]
    return df[existing].sort_values("origin_time").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(cfg: dict, skip_grids: bool = False, only_tt: bool = False) -> None:
    """Execute the NLL location pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    nll_bin = cfg.get("nll_bin_dir")
    if nll_bin:
        os.environ["PATH"] = str(nll_bin) + os.pathsep + os.environ.get("PATH", "")

    mode = cfg.get("velocity_mode", "1d").lower()
    check_nll_executables(need_vel2grid=(mode == "1d" and not skip_grids))

    # ── Load stations ──────────────────────────────────────────────────────
    stations_path = Path(cfg["stations_path"])
    if not stations_path.exists():
        raise FileNotFoundError(f"Stations file not found: {stations_path}")
    stations_df = pd.read_csv(stations_path)
    logger.info(f"Loaded {len(stations_df)} station(s)")

    crs_info: dict | None = None
    crs_path = cfg.get("crs_path")
    if crs_path and Path(crs_path).exists():
        with open(crs_path) as f:
            crs_info = json.load(f)

    # ── Directory layout ───────────────────────────────────────────────────
    output_dir = Path(cfg["output_dir"])
    ctrl_dir   = output_dir / "ctrl"
    grid_dir   = output_dir / "grids"
    tt_dir     = output_dir / "tt"
    loc_dir    = output_dir / "loc"

    for d in (ctrl_dir, grid_dir, tt_dir, loc_dir):
        d.mkdir(parents=True, exist_ok=True)

    obs_path = Path(cfg["obs_path"])

    # ── Write control files ────────────────────────────────────────────────
    if mode == "3d_crust1":
        for key in ("vel_grid_p_path", "vel_grid_s_path"):
            hdr = Path(cfg[key])
            if not hdr.exists():
                raise FileNotFoundError(
                    f"Pre-built velocity grid not found: {hdr}\n"
                    "Build it first with: python crust1_to_nll.py"
                )
            buf = hdr.with_suffix(".buf")
            if not buf.exists():
                raise FileNotFoundError(
                    f"Pre-built velocity grid .buf not found: {buf}"
                )
        g2t_p_ctrl, g2t_s_ctrl = write_grid2time_ctrl_3d(
            cfg, ctrl_dir, tt_dir, stations_df, crs_info
        )
    else:
        v2g_ctrl = write_vel2grid_ctrl(cfg, ctrl_dir, grid_dir)
        g2t_ctrl = write_grid2time_ctrl_1d(
            cfg, ctrl_dir, grid_dir, tt_dir, stations_df, crs_info
        )

    nll_ctrl = write_nlloc_ctrl(
        cfg, ctrl_dir, tt_dir, obs_path, loc_dir, stations_df, crs_info
    )

    # ── Grid building ──────────────────────────────────────────────────────
    if skip_grids:
        logger.info("Skipping grid building (--skip-grids).")
        if not any(tt_dir.glob("time.*.P.buf")):
            logger.warning(
                "No P travel-time grids found in tt/. "
                "NLLoc will likely fail — omit --skip-grids for a fresh run."
            )
    else:
        if mode == "1d":
            logger.info("Running Vel2Grid ...")
            _run(["Vel2Grid", str(v2g_ctrl)])
            logger.info("Vel2Grid complete.")

        logger.info(
            f"Running Grid2Time ({mode} mode, {len(stations_df)} stations) ..."
        )
        logger.info(
            "  This is the slow step. Expect several minutes to hours "
            "depending on grid size and number of stations."
        )
        if mode == "3d_crust1":
            _run(["Grid2Time", str(g2t_p_ctrl)])
            logger.info("Grid2Time P complete.")
            _run(["Grid2Time", str(g2t_s_ctrl)])
            logger.info("Grid2Time S complete.")
        else:
            _run(["Grid2Time", str(g2t_ctrl)])
        logger.info("Grid2Time complete.")

    if only_tt:
        logger.info("--only-tt: stopping after Grid2Time.")
        print(f"\nGrid2Time complete. Travel-time tables in: {tt_dir}")
        return

    # ── NLLoc ──────────────────────────────────────────────────────────────
    if not obs_path.exists():
        raise FileNotFoundError(f"OBS file not found: {obs_path}")

    logger.info("Running NLLoc ...")
    _run(["NLLoc", str(nll_ctrl)])
    logger.info("NLLoc complete.")

    # ── Parse results ───────────────────────────────────────────────────────
    logger.info("Parsing .hyp files ...")
    df = collect_hyp_results(loc_dir)

    out_csv = output_dir / "located_catalog.csv"
    if df.empty:
        logger.warning(
            "No located events found. Check: obs file has events, "
            "min_phases threshold is not too strict, loc_grid covers events."
        )
    else:
        df.to_csv(out_csv, index=False)
        logger.info(f"Located {len(df)} event(s) → {out_csv}")

    print()
    print("=" * 70)
    print("  NLL location complete!")
    print("=" * 70)
    print(f"  Velocity mode    : {mode}")
    print(f"  Output directory : {output_dir}")
    if not df.empty:
        print(f"  Located events   : {len(df)}  →  {out_csv}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NonLinLoc on catalog.obs produced by associate.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full run (Grid2Time + NLLoc)
  python nll_locate.py --config nll_locate_config.yaml

  # Reuse existing travel-time grids (NLLoc only)
  python nll_locate.py --config nll_locate_config.yaml --skip-grids

  # Rebuild travel-time tables only (stations changed)
  python nll_locate.py --config nll_locate_config.yaml --only-tt
        """,
    )
    parser.add_argument("--config", required=True, metavar="CONFIG_FILE")
    parser.add_argument(
        "--skip-grids", action="store_true",
        help="Skip Vel2Grid and Grid2Time; reuse existing travel-time grids.",
    )
    parser.add_argument(
        "--only-tt", action="store_true",
        help="Run Grid2Time only, then exit.",
    )
    args = parser.parse_args()

    if args.skip_grids and args.only_tt:
        parser.error("--skip-grids and --only-tt are mutually exclusive.")

    cfg = load_config(args.config)
    run(cfg, skip_grids=args.skip_grids, only_tt=args.only_tt)


if __name__ == "__main__":
    main()
