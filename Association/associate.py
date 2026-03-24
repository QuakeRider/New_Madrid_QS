#!/usr/bin/env python3
"""
associate.py
============
Run PyOcto phase association on picks downloaded by QuakeScope (ScopetoOcto).

Features
--------
- Configurable time-chunk size (days, weeks, months) for both memory control
  and meaningful progress checkpoints.
- Day-boundary overlap: picks from the end of the previous chunk and the start
  of the next are loaded alongside each chunk so events near chunk boundaries
  are not missed.
- Full resumability: completed chunks are recorded in
  ``association_progress.json``; interrupted runs restart from the last
  incomplete chunk without re-processing.
- Outputs a single combined catalog (``catalog.csv``) and a single NonLinLoc
  ``.obs`` file (``catalog.obs``) that grow incrementally as each chunk
  completes.
- Modular velocity model interface: supply any VelocityModel object; the
  NMSZ model is used by default.

Usage
-----
Build the velocity model first (one-time step):

    python velocity_model_nmsz.py --build

Then run association:

    python associate.py --config associate_config.yaml

Resume an interrupted run:

    python associate.py --resume ./association_output

See associate_config.yaml for all available options.

Output layout
-------------
association_output/
├── association_progress.json   — chunk-level progress tracker
├── run_config.json             — saved parameters for --resume
├── catalog.csv                 — combined event catalog (grows per chunk)
├── catalog.obs                 — combined NLL obs file (grows per chunk)
└── chunks/
    └── YYYY-MM-DD_YYYY-MM-DD/  — per-chunk intermediate files (optional)

Author: Grant Clark
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# HPC / conda PROJ database fix
# On HPC clusters pyproj's C extension initialises the PROJ context before
# Python-level env vars (PROJ_DATA / PROJ_LIB) can take effect.  The only
# reliable fix is to call pyproj.datadir.set_data_dir() after importing pyproj
# but before any CRS object is created.
# ---------------------------------------------------------------------------
import importlib.util as _ilu
import sysconfig as _sc

def _fix_proj_data() -> None:
    """Force pyproj to use the correct PROJ database directory."""
    candidates: list[Path] = []
    spec = _ilu.find_spec("pyproj")
    if spec and spec.origin:
        pkg = Path(spec.origin).parent
        candidates += [
            pkg / "proj_dir" / "share" / "proj",
            pkg / "proj_dir",
            pkg / "data",
        ]
    candidates.append(Path(sys.exec_prefix) / "share" / "proj")
    sp = _sc.get_path("purelib")
    if sp:
        candidates.append(Path(sp).parent.parent.parent / "share" / "proj")

    proj_dir: Path | None = None
    for c in candidates:
        if (c / "proj.db").exists():
            proj_dir = c
            break
    if proj_dir is None:
        return

    os.environ["PROJ_DATA"] = str(proj_dir)
    os.environ["PROJ_LIB"] = str(proj_dir)
    try:
        import pyproj.datadir
        pyproj.datadir.set_data_dir(str(proj_dir))
    except Exception:
        pass

import pyproj as _pyproj  # noqa: E402 — import before fix call so set_data_dir works
_fix_proj_data()
# ---------------------------------------------------------------------------

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chunk helpers
# ---------------------------------------------------------------------------

def _parse_date(s: str) -> date:
    """Parse 'YYYY-MM-DD' or ISO datetime to a date."""
    return datetime.fromisoformat(s.replace("Z", "+00:00")).date()


def generate_chunks(
    start_date: date,
    end_date: date,
    chunk_size: str,
) -> List[Tuple[date, date]]:
    """Return a list of (chunk_start, chunk_end) date pairs.

    Each pair is a half-open interval [chunk_start, chunk_end).

    Parameters
    ----------
    start_date, end_date : date
        Inclusive start and exclusive end of the full time range.
    chunk_size : str
        ``'day'``, ``'week'``, ``'month'``, or ``'year'``.

    Returns
    -------
    list of (date, date)
    """
    chunks: List[Tuple[date, date]] = []
    current = start_date

    while current < end_date:
        if chunk_size == "day":
            nxt = current + timedelta(days=1)
        elif chunk_size == "week":
            nxt = current + timedelta(weeks=1)
        elif chunk_size == "month":
            # Advance by one calendar month
            if current.month == 12:
                nxt = date(current.year + 1, 1, 1)
            else:
                nxt = date(current.year, current.month + 1, 1)
        elif chunk_size == "year":
            nxt = date(current.year + 1, 1, 1)
        else:
            raise ValueError(
                f"Invalid chunk_size '{chunk_size}'. "
                "Must be 'day', 'week', 'month', or 'year'."
            )

        chunks.append((current, min(nxt, end_date)))
        current = nxt

    return chunks


def chunk_key(start: date, end: date) -> str:
    """Unique string key for a chunk used in progress tracking."""
    return f"{start}_{end}"


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------

class ProgressTracker:
    """Persist per-chunk completion status to disk for resumability."""

    def __init__(self, output_dir: Path):
        self._path = output_dir / "association_progress.json"
        self._data: Dict = self._load()

    def _load(self) -> Dict:
        if self._path.exists():
            try:
                with open(self._path) as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not read progress file: {e}")
        return {"completed_chunks": {}, "total_events": 0, "last_updated": None}

    def _save(self) -> None:
        self._data["last_updated"] = datetime.utcnow().isoformat()
        with open(self._path, "w") as f:
            json.dump(self._data, f, indent=2)

    def is_complete(self, start: date, end: date) -> bool:
        return chunk_key(start, end) in self._data["completed_chunks"]

    def mark_complete(self, start: date, end: date, n_events: int) -> None:
        key = chunk_key(start, end)
        self._data["completed_chunks"][key] = {
            "n_events": n_events,
            "completed_at": datetime.utcnow().isoformat(),
        }
        self._data["total_events"] = sum(
            v["n_events"] for v in self._data["completed_chunks"].values()
        )
        self._save()

    @property
    def total_events(self) -> int:
        return self._data.get("total_events", 0)

    @property
    def n_complete(self) -> int:
        return len(self._data["completed_chunks"])

    def summary(self) -> str:
        return (
            f"{self.n_complete} chunk(s) complete, "
            f"{self.total_events} event(s) associated so far"
        )


# ---------------------------------------------------------------------------
# Pick loading
# ---------------------------------------------------------------------------

def load_picks_for_window(
    picks_dir: Path,
    window_start: date,
    window_end: date,
) -> pd.DataFrame:
    """Load all picks from the day directories that overlap [window_start, window_end).

    Parameters
    ----------
    picks_dir : Path
        Root picks directory (contains YYYY-MM-DD subdirs).
    window_start, window_end : date
        Inclusive start, exclusive end of the window to load.

    Returns
    -------
    pd.DataFrame
        Combined picks with columns: station, time, phase, probability,
        amplitude.  Empty DataFrame if no picks found.
    """
    chunks: List[pd.DataFrame] = []
    current = window_start
    while current < window_end:
        day_dir = picks_dir / str(current)
        if day_dir.is_dir():
            for fp in sorted(day_dir.glob("*__picks.csv")):
                try:
                    df = pd.read_csv(fp)
                    if not df.empty:
                        chunks.append(df)
                except Exception as exc:
                    logger.warning(f"Skipping {fp}: {exc}")
        current += timedelta(days=1)

    if not chunks:
        return pd.DataFrame(columns=["station", "time", "phase", "probability", "amplitude"])

    combined = pd.concat(chunks, ignore_index=True)

    # Drop any extra columns PyOcto does not need
    keep = ["station", "time", "phase", "probability", "amplitude"]
    combined = combined[[c for c in keep if c in combined.columns]]

    # PyOcto requires these columns; amplitude is optional but keep for NLL output
    required = ["station", "time", "phase", "probability"]
    missing = [c for c in required if c not in combined.columns]
    if missing:
        raise ValueError(f"Pick files are missing required columns: {missing}")

    combined = combined.dropna(subset=required)
    return combined.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Station loading / projection
# ---------------------------------------------------------------------------

def load_stations(output_dir: Path) -> Tuple[pd.DataFrame, object]:
    """Load pyocto_stations.csv and crs_info.json from the ScopetoOcto output.

    Returns
    -------
    tuple of (stations_df, crs)
        stations_df has columns: station, x, y, z
        crs is a pyproj.CRS object (or None if not available)
    """
    stations_file = output_dir / "pyocto_stations.csv"
    crs_file = output_dir / "crs_info.json"

    if not stations_file.exists():
        raise FileNotFoundError(
            f"pyocto_stations.csv not found in {output_dir}. "
            "Run the ScopetoOcto download first."
        )

    stations_df = pd.read_csv(stations_file)
    required = {"station", "x", "y", "z"}
    if not required.issubset(stations_df.columns):
        raise ValueError(
            f"pyocto_stations.csv is missing columns: {required - set(stations_df.columns)}"
        )

    crs = None
    proj4 = None
    if crs_file.exists():
        try:
            with open(crs_file) as f:
                crs_info = json.load(f)
            proj4 = crs_info.get("crs_proj4")
            # Try loading CRS — this may fail on HPC clusters where pyproj
            # cannot access the EPSG database.  We fall back to proj4.
            try:
                from pyproj import CRS
                crs = CRS.from_wkt(crs_info["crs_wkt"])
            except Exception as exc:
                logger.warning(
                    f"Could not build CRS from WKT ({exc}). "
                    "Will use proj4 string for back-projection instead."
                )
        except Exception as exc:
            logger.warning(f"Could not load CRS from {crs_file}: {exc}")

    return stations_df, crs, proj4


# ---------------------------------------------------------------------------
# Associator construction
# ---------------------------------------------------------------------------

def build_associator(
    stations_df: pd.DataFrame,
    velocity_model,
    crs,
    config: dict,
    proj4: str | None = None,
):
    """Construct and return an OctoAssociator instance.

    Parameters
    ----------
    stations_df : pd.DataFrame
        Stations with columns: station, x, y, z  (km, projected).
    velocity_model : VelocityModel
        Pre-built velocity model (VelocityModel0D or VelocityModel1D).
    crs : pyproj.CRS or None
        Coordinate reference system matching the station projection.
    config : dict
        Association configuration dict (loaded from YAML).

    Returns
    -------
    OctoAssociator
    """
    try:
        from pyocto import OctoAssociator
    except ImportError as exc:
        raise ImportError("pyocto required: pip install pyocto") from exc

    # Determine x/y limits from station distribution
    x_pad = config.get("xy_padding_km", 50.0)
    y_pad = config.get("xy_padding_km", 50.0)
    xlim = (
        float(stations_df["x"].min()) - x_pad,
        float(stations_df["x"].max()) + x_pad,
    )
    ylim = (
        float(stations_df["y"].min()) - y_pad,
        float(stations_df["y"].max()) + y_pad,
    )
    zlim = tuple(config.get("zlim_km", [0, 35]))

    # time_before: overlap between consecutive PyOcto internal time slices.
    # Should be >= max expected S-wave travel time from event to network edge.
    # For NMSZ network aperture ~950 km and Vs ~3.5 km/s → ~270 s.
    # Default 300 s is conservative; reduce if runtime is a concern.
    time_before = config.get("time_before_s", 300.0)

    associator = OctoAssociator(
        xlim=xlim,
        ylim=ylim,
        zlim=zlim,
        velocity_model=velocity_model,
        time_before=time_before,
        # Pick quality / quantity thresholds
        n_picks=config.get("n_picks", 8),
        n_p_picks=config.get("n_p_picks", 3),
        n_s_picks=config.get("n_s_picks", 2),
        n_p_and_s_picks=config.get("n_p_and_s_picks", 3),
        # Matching tolerance (already encoded in velocity model tolerance,
        # but pick_match_tolerance is used for the pick refinement step)
        pick_match_tolerance=config.get("pick_match_tolerance", 1.5),
        min_interevent_time=config.get("min_interevent_time_s", 3.0),
        # Location refinement
        min_node_size=config.get("min_node_size_km", 10.0),
        min_node_size_location=config.get("min_node_size_location_km", 1.5),
        refinement_iterations=config.get("refinement_iterations", 3),
        location_split_depth=config.get("location_split_depth", 6),
        location_split_return=config.get("location_split_return", 4),
        min_pick_fraction=config.get("min_pick_fraction", 0.25),
        # PyOcto internal time-slicing (its own internal chunking, independent
        # of our outer chunk loop)
        time_slicing=config.get("pyocto_time_slicing_s", 1200.0),
        # Threading: None = auto (all available cores)
        n_threads=config.get("n_threads", None),
        # Pass crs=None: on HPC clusters pyproj cannot reach the EPSG database
        # so we do coordinate back-transformation manually after association.
        crs=None,
    )
    # Stash proj4 on the associator so associate_chunk can use it
    associator._fallback_proj4 = proj4
    associator._original_crs = crs

    return associator


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _append_catalog_csv(events_df: pd.DataFrame, path: Path) -> None:
    """Append events to the running catalog CSV, writing header only once."""
    if events_df.empty:
        return
    write_header = not path.exists()
    events_df.to_csv(path, mode="a", header=write_header, index=False)


def _append_nll_obs(assignments_df: pd.DataFrame, path: Path, pick_std: float) -> None:
    """Append picks to the running NLL .obs file using PyOcto's to_nonlinloc().

    PyOcto's to_nonlinloc() overwrites the file, so we write to a temp file
    and append its contents to the master obs file.
    """
    if assignments_df.empty:
        return

    import tempfile

    try:
        from pyocto import OctoAssociator
    except ImportError:
        logger.warning("Cannot write NLL .obs: pyocto not installed.")
        return

    with tempfile.NamedTemporaryFile(
        suffix=".obs", delete=False, mode="w"
    ) as tmp:
        tmp_path = Path(tmp.name)

    try:
        OctoAssociator.to_nonlinloc(assignments_df, tmp_path, pick_std=pick_std)
        chunk_text = tmp_path.read_text()
        if chunk_text.strip():
            with open(path, "a") as master:
                master.write(chunk_text)
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Per-chunk association
# ---------------------------------------------------------------------------

def associate_chunk(
    chunk_start: date,
    chunk_end: date,
    overlap_s: float,
    picks_dir: Path,
    stations_df: pd.DataFrame,
    associator,
    output_dir: Path,
    pick_std: float,
    catalog_path: Path,
    obs_path: Path,
    save_chunk_files: bool = False,
) -> int:
    """Run PyOcto on one time chunk and append results to the running outputs.

    Parameters
    ----------
    chunk_start, chunk_end : date
        The half-open date interval for this chunk [start, end).
    overlap_s : float
        Seconds of overlap to load from each side of the chunk boundary.
        This ensures events near midnight are not split.
    picks_dir : Path
        Root picks directory.
    stations_df : pd.DataFrame
        Stations in PyOcto format.
    associator : OctoAssociator
        Pre-configured associator instance.
    output_dir : Path
        Root output directory.
    pick_std : float
        Gaussian pick uncertainty in seconds for NLL .obs output.
    catalog_path : Path
        Path to the running catalog.csv.
    obs_path : Path
        Path to the running catalog.obs.
    save_chunk_files : bool
        If True, save per-chunk events and assignments to
        output_dir/chunks/CHUNK_KEY/.

    Returns
    -------
    int
        Number of events associated in this chunk.
    """
    overlap_days = int(np.ceil(overlap_s / 86400)) + 1

    # Expand window by overlap on both sides
    load_start = chunk_start - timedelta(days=overlap_days)
    load_end = chunk_end + timedelta(days=overlap_days)

    logger.info(
        f"  Loading picks: {load_start} → {load_end} "
        f"(core: {chunk_start} → {chunk_end}, "
        f"overlap: ±{overlap_days} day(s))"
    )

    picks = load_picks_for_window(picks_dir, load_start, load_end)
    if picks.empty:
        logger.info("  No picks in window — skipping.")
        return 0

    logger.info(f"  Loaded {len(picks):,} picks from {picks['station'].nunique()} station(s)")

    # Filter to stations in the associator (inner join on station id)
    valid_stations = set(stations_df["station"])
    n_before = len(picks)
    picks = picks[picks["station"].isin(valid_stations)].reset_index(drop=True)
    if len(picks) < n_before:
        logger.debug(
            f"  Dropped {n_before - len(picks):,} picks from unknown stations"
        )

    if picks.empty:
        logger.info("  No picks remain after station filter — skipping.")
        return 0

    # Run association
    # PyOcto's _convert_stations expects column "id"; our CSV uses "station".
    # Picks use "station" to match against stations "id" — that mapping is correct.
    logger.info("  Running PyOcto association…")
    try:
        stations_for_assoc = stations_df.rename(columns={"station": "id"})
        events, assignments = associator.associate(picks, stations_for_assoc)
    except Exception as exc:
        logger.error(f"  PyOcto association failed: {exc}")
        raise

    if events.empty:
        logger.info("  No events found in this chunk.")
        return 0

    # Back-transform x/y (km, projected) → lat/lon
    # We do this manually using the proj4 string to avoid pyproj EPSG database
    # issues on HPC clusters.  associator.crs is None so to_geographic() would
    # be a no-op anyway.
    proj4 = getattr(associator, "_fallback_proj4", None)
    original_crs = getattr(associator, "_original_crs", None)
    if not events.empty and "x" in events.columns and "y" in events.columns:
        try:
            from pyproj import Transformer, CRS, Proj
            if original_crs is not None:
                # CRS object was built successfully — use it directly
                global_crs = CRS.from_epsg(4326)
                transformer = Transformer.from_crs(original_crs, global_crs, always_xy=True)
            elif proj4 is not None:
                # Fall back to proj4 string — does NOT require EPSG database
                transformer = Transformer.from_proj(
                    Proj(proj4),
                    Proj("epsg:4326"),
                    always_xy=True,
                )
            else:
                transformer = None

            if transformer is not None:
                lons, lats = transformer.transform(
                    events["x"].values, events["y"].values
                )
                events = events.copy()
                events["longitude"] = lons
                events["latitude"] = lats
                events["depth"] = events["z"]
        except Exception as exc:
            logger.debug(f"  Could not convert to geographic coordinates: {exc}")

    # ── Filter events to those whose origin time falls within the core chunk ─
    # This prevents the same event being written twice when overlapping chunks
    # both detect it.  We keep only events with origin time in [chunk_start,
    # chunk_end) to ensure each event is credited to exactly one chunk.
    chunk_start_ts = datetime(
        chunk_start.year, chunk_start.month, chunk_start.day
    ).timestamp()
    chunk_end_ts = datetime(
        chunk_end.year, chunk_end.month, chunk_end.day
    ).timestamp()

    # PyOcto stores origin time in the 'time' column (Unix timestamp)
    if "time" in events.columns:
        mask = (events["time"] >= chunk_start_ts) & (events["time"] < chunk_end_ts)
        events_core = events[mask].copy()
        # Keep assignments only for events in the core window
        core_event_ids = set(events_core.index)
        assignments_core = assignments[
            assignments["event_idx"].isin(core_event_ids)
        ].copy() if not assignments.empty else pd.DataFrame()
    else:
        # If no time column, keep all (shouldn't happen but be defensive)
        events_core = events.copy()
        assignments_core = assignments.copy()

    n_events = len(events_core)
    logger.info(f"  → {n_events} event(s) in core window")

    if n_events == 0:
        return 0

    # Add chunk metadata columns
    events_core["chunk_start"] = str(chunk_start)
    events_core["chunk_end"] = str(chunk_end)

    # Append to running catalog CSV
    _append_catalog_csv(events_core, catalog_path)

    # Append to running NLL .obs file
    if not assignments_core.empty:
        _append_nll_obs(assignments_core, obs_path, pick_std=pick_std)

    # Optionally save per-chunk files for debugging
    if save_chunk_files:
        chunk_dir = output_dir / "chunks" / chunk_key(chunk_start, chunk_end)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        events_core.to_csv(chunk_dir / "events.csv", index=False)
        if not assignments_core.empty:
            assignments_core.to_csv(chunk_dir / "assignments.csv", index=False)
        logger.debug(f"  Saved chunk files to {chunk_dir}")

    return n_events


# ---------------------------------------------------------------------------
# Main association runner
# ---------------------------------------------------------------------------

def run_association(config: dict, resume: bool = False) -> None:
    """Execute the full association pipeline.

    Parameters
    ----------
    config : dict
        Loaded configuration dictionary.
    resume : bool
        If True, skip completed chunks and continue from where the run left off.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Save run config for --resume
    # ------------------------------------------------------------------
    if not resume:
        with open(output_dir / "run_config.json", "w") as f:
            json.dump(config, f, indent=2)
        logger.info(f"Saved run config → {output_dir / 'run_config.json'}")

    # ------------------------------------------------------------------
    # Load stations and CRS from the ScopetoOcto output
    # ------------------------------------------------------------------
    scopeto_dir = Path(config["scopetoocto_output_dir"])
    logger.info(f"Loading stations from {scopeto_dir}")
    stations_df, crs, proj4 = load_stations(scopeto_dir)
    logger.info(f"Loaded {len(stations_df)} station(s)")

    picks_dir = scopeto_dir / "picks"
    if not picks_dir.exists():
        raise FileNotFoundError(f"Picks directory not found: {picks_dir}")

    # ------------------------------------------------------------------
    # Build or load velocity model
    # ------------------------------------------------------------------
    vm_type = config.get("velocity_model_type", "nmsz_1d").lower()
    vm_path = config.get("velocity_model_path", "./models/nmsz_velocity_model.bin")

    if vm_type in ("nmsz_1d", "1d"):
        try:
            from velocity_model_nmsz import build_velocity_model, load_velocity_model
        except ImportError:
            raise ImportError(
                "velocity_model_nmsz.py must be in the same directory as associate.py"
            )
        vm_path = build_velocity_model(vm_path)
        velocity_model = load_velocity_model(
            vm_path,
            tolerance=config.get("vm_tolerance_s", 1.5),
            association_cutoff_distance=config.get("association_cutoff_distance_km", 600.0),
            location_cutoff_distance=config.get("location_cutoff_distance_km", 600.0),
        )
        logger.info(f"Loaded NMSZ 1D velocity model from {vm_path}")
    elif vm_type == "cus_1d":
        try:
            from velocity_model_cus import build_velocity_model, load_velocity_model
        except ImportError:
            raise ImportError(
                "velocity_model_cus.py must be in the same directory as associate.py"
            )
        vm_path = build_velocity_model(
            vm_path,
            crust1_data_dir=config.get("crust1_data_dir", "./crust1_data"),
        )
        velocity_model = load_velocity_model(
            vm_path,
            tolerance=config.get("vm_tolerance_s", 2.0),
            association_cutoff_distance=config.get("association_cutoff_distance_km", 600.0),
            location_cutoff_distance=config.get("location_cutoff_distance_km", 600.0),
        )
        logger.info(f"Loaded CUS 1D velocity model from {vm_path}")
    elif vm_type == "homogeneous":
        from pyocto import VelocityModel0D
        velocity_model = VelocityModel0D(
            p_velocity=config.get("vp", 6.2),
            s_velocity=config.get("vs", 3.6),
            tolerance=config.get("vm_tolerance_s", 1.5),
            association_cutoff_distance=config.get("association_cutoff_distance_km", 600.0),
            location_cutoff_distance=config.get("location_cutoff_distance_km", 600.0),
        )
        logger.info(
            f"Using homogeneous model: Vp={config.get('vp', 6.2)}, "
            f"Vs={config.get('vs', 3.6)}"
        )
    else:
        raise ValueError(
            f"Unknown velocity_model_type '{vm_type}'. "
            "Use 'nmsz_1d', 'cus_1d', or 'homogeneous'."
        )

    # ------------------------------------------------------------------
    # Build associator (constructed once; reused across all chunks)
    # ------------------------------------------------------------------
    logger.info("Building OctoAssociator…")
    associator = build_associator(stations_df, velocity_model, crs, config, proj4=proj4)
    logger.info("Associator ready.")

    # ------------------------------------------------------------------
    # Generate chunks
    # ------------------------------------------------------------------
    start_date = _parse_date(config["start"])
    end_date = _parse_date(config["end"])
    chunk_size = config.get("chunk_size", "month")
    overlap_s = config.get("boundary_overlap_s", 300.0)

    chunks = generate_chunks(start_date, end_date, chunk_size)
    logger.info(
        f"Date range: {start_date} → {end_date} | "
        f"Chunk size: {chunk_size} | "
        f"Total chunks: {len(chunks)} | "
        f"Boundary overlap: {overlap_s} s"
    )

    # ------------------------------------------------------------------
    # Progress tracker
    # ------------------------------------------------------------------
    progress = ProgressTracker(output_dir)
    if resume:
        logger.info(f"Resuming: {progress.summary()}")

    # ------------------------------------------------------------------
    # Output file paths
    # ------------------------------------------------------------------
    catalog_path = output_dir / "catalog.csv"
    obs_path = output_dir / "catalog.obs"
    pick_std = config.get("nll_pick_std_s", 0.05)
    save_chunks = config.get("save_chunk_files", False)

    # ------------------------------------------------------------------
    # Main chunk loop
    # ------------------------------------------------------------------
    total_events = progress.total_events
    n_skipped = 0

    print("=" * 80)
    print(f"  PyOcto Phase Association — NMSZ  ({start_date} → {end_date})")
    print("=" * 80)

    for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
        # Check if already done
        if progress.is_complete(chunk_start, chunk_end):
            n_skipped += 1
            continue

        print(
            f"\n[{i}/{len(chunks)}] {chunk_start} → {chunk_end}"
            f"  ({n_skipped} skipped, {total_events} events so far)"
        )

        try:
            n_new = associate_chunk(
                chunk_start=chunk_start,
                chunk_end=chunk_end,
                overlap_s=overlap_s,
                picks_dir=picks_dir,
                stations_df=stations_df,
                associator=associator,
                output_dir=output_dir,
                pick_std=pick_std,
                catalog_path=catalog_path,
                obs_path=obs_path,
                save_chunk_files=save_chunks,
            )
        except Exception as exc:
            logger.error(
                f"FAILED chunk {chunk_start} → {chunk_end}: {exc}. "
                "Skipping — will be retried on next --resume."
            )
            continue

        progress.mark_complete(chunk_start, chunk_end, n_new)
        total_events += n_new

        logger.info(
            f"  Chunk complete: {n_new} new event(s). "
            f"Running total: {total_events}"
        )

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print()
    print("=" * 80)
    print("  Association complete!")
    print("=" * 80)
    print(f"  Output directory : {output_dir}")
    print(f"  Catalog CSV      : {catalog_path}")
    print(f"  NLL .obs file    : {obs_path}")
    print(f"  Total events     : {total_events}")
    print(
        f"  Chunks complete  : {progress.n_complete}/{len(chunks)} "
        f"({len(chunks) - progress.n_complete} remaining)"
    )
    print("=" * 80)


# ---------------------------------------------------------------------------
# Config loading helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    """Load and validate a YAML association config file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(p) as f:
        config = yaml.safe_load(f)
    if config is None:
        config = {}
    _validate_config(config)
    return config


def _validate_config(config: dict) -> None:
    required = ["scopetoocto_output_dir", "output_dir", "start", "end"]
    missing = [k for k in required if not config.get(k)]
    if missing:
        raise ValueError(
            f"Missing required config fields: {', '.join(missing)}"
        )


def load_run_config(output_dir: Path) -> dict:
    """Load a previously saved run config for --resume."""
    p = output_dir / "run_config.json"
    if not p.exists():
        raise FileNotFoundError(
            f"No run_config.json found in {output_dir}. "
            "Cannot resume: start a fresh run with --config instead."
        )
    with open(p) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PyOcto phase association on QuakeScope picks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fresh run from a config file
  python associate.py --config associate_config.yaml

  # Resume an interrupted run
  python associate.py --resume ./association_output

Notes:
  Build the velocity model before the first run:
    python velocity_model_nmsz.py --build
        """,
    )
    parser.add_argument(
        "--config",
        metavar="CONFIG_FILE",
        help="Path to YAML configuration file (required for a fresh run).",
    )
    parser.add_argument(
        "--resume",
        metavar="OUTPUT_DIR",
        help=(
            "Resume an interrupted run.  Pass the output directory used in "
            "the original run.  Parameters are read from run_config.json."
        ),
    )
    args = parser.parse_args()

    modes = [m for m in ("config", "resume") if getattr(args, m)]
    if len(modes) != 1:
        parser.error("Specify exactly one of --config or --resume.")

    if args.resume:
        resume_dir = Path(args.resume)
        config = load_run_config(resume_dir)
        run_association(config, resume=True)
    else:
        config = load_config(args.config)
        run_association(config, resume=False)


if __name__ == "__main__":
    main()
