from herbie import Herbie
import numpy as np
from datetime import datetime, timedelta, timezone
from pathlib import Path

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
# Folder "Forecasts" in the same directory as this grib.py file
FORECASTS_DIR = Path(__file__).parent / "Forecasts"

# TODO: change this to your actual Kalshi bot project folder
KALSHI_BOT_DIR = Path("C:\KalshiBot\Forecasts")


# Central Park coordinates
LAT_CP = 40.7812
LON_CP = -73.9665  # west = negative


# ---------------------------------------------------------
# 1. Use HRRR cycle from the previous hour (stable & complete)
# ---------------------------------------------------------
def stable_hrrr_cycle():
    """
    Always use the HRRR run from the previous UTC hour.
    Example: if now = 17:32 UTC, use cycle = 16:00 UTC.

    NOTE: For real-time use, replace the hard-coded 'now' with:
        now = datetime.now(timezone.utc)
    """
    now = datetime.now(timezone.utc)
    # now = datetime(2026, 2, 15, 17, 37, tzinfo=timezone.utc)


    cycle = now - timedelta(hours=1)
    cycle = cycle.replace(minute=0, second=0, microsecond=0)
    return cycle


# ---------------------------------------------------------
# 2. Subset-only: get 2 m temperature (TMP:2 m) or return None
# ---------------------------------------------------------
def get_t2m(cycle_str, fxx, quiet=False):
    """
    Fetch only the 2 m temperature field for the given cycle and forecast hour.
    Uses index-based subsetting (TMP:2 m). If no index / variable, returns None
    and does NOT download the full GRIB.
    """
    H = Herbie(
        cycle_str,
        model="hrrr",
        product="sfc",
        fxx=fxx,
    )

    try:
        ds = H.xarray("TMP:2 m")
    except Exception:
        # No printing; just fail silently for this forecast hour
        return None

    if "t2m" in ds:
        t2m = ds["t2m"]
    else:
        # fallback: first data variable
        t2m = list(ds.data_vars.values())[0]

    return t2m


# ---------------------------------------------------------
# 3. Find 4 nearest grid points once (indices only)
# ---------------------------------------------------------
def find_nearest_indices(lat, lon, lon_cp_grid):
    dist2 = (lat - LAT_CP) ** 2 + (lon - lon_cp_grid) ** 2

    ny, nx = dist2.shape
    flat_idx = dist2.values.reshape(-1).argsort()[:4]

    j_idx = flat_idx // nx
    i_idx = flat_idx % nx

    return j_idx, i_idx


# ---------------------------------------------------------
# 4. Bilinear interpolation using precomputed indices
# ---------------------------------------------------------
def bilinear_interp(t2m, lat, lon, j_idx, i_idx, lon_cp_grid):
    """
    True bilinear interpolation for Central Park using a 2x2 cell
    around the nearest HRRR grid point.

    We still accept j_idx/i_idx so the code can use the 4
    nearest grid points as before, but for interpolation we construct
    a clean 2x2 cell near the nearest point and blend its 4 corners.
    """
    # Dimensions of the HRRR grid
    ny, nx = t2m.shape

    # Take the nearest grid point (first in the nearest list)
    j_c = int(j_idx[0])
    i_c = int(i_idx[0])

    # Build a 2x2 cell that stays inside the domain.
    # j0/j1 are two adjacent rows, i0/i1 two adjacent columns.
    j0 = max(min(j_c, ny - 2), 0)
    j1 = j0 + 1
    i0 = max(min(i_c, nx - 2), 0)
    i1 = i0 + 1

    # Corner coordinates
    lat00 = float(lat.values[j0, i0])
    lat10 = float(lat.values[j1, i0])
    lon00 = float(lon.values[j0, i0])
    lon01 = float(lon.values[j0, i1])

    # y-fraction (between j0 and j1) using latitude
    dy = lat10 - lat00
    if abs(dy) < 1e-9:
        fy = 0.5
    else:
        fy = (LAT_CP - lat00) / dy
    fy = max(0.0, min(1.0, fy))

    # x-fraction (between i0 and i1) using longitude
    dx = lon01 - lon00
    if abs(dx) < 1e-9:
        fx = 0.5
    else:
        fx = (lon_cp_grid - lon00) / dx
    fx = max(0.0, min(1.0, fx))

    # Corner temperatures in Kelvin
    T00 = float(t2m.values[j0, i0])
    T01 = float(t2m.values[j0, i1])
    T10 = float(t2m.values[j1, i0])
    T11 = float(t2m.values[j1, i1])

    # Bilinear blend
    tempK = (
        (1 - fy) * (1 - fx) * T00 +
        (1 - fy) * fx       * T01 +
        fy       * (1 - fx) * T10 +
        fy       * fx       * T11
    )

    return tempK, "bilinear"


# ---------------------------------------------------------
# 5. Run HRRR, build strings, and write txt files
# ---------------------------------------------------------
def run_hrrr_and_save(kalshi_bot_dir: Path | None = None):
    """
    Runs the HRRR previous-hour cycle, computes:
      - raw temps at 4 nearest grid points
      - bilinear-interpolated Central Park temps for F00/F01/F02

    Writes:
      1) A detailed text file in ./Forecasts/ with all info that
         used to be printed.
      2) A minimal text file in your Kalshi bot project folder with
         only "timestamp temp" lines (UTC and °F).
    """
    # Resolve paths and ensure directories exist
    forecasts_dir = FORECASTS_DIR
    forecasts_dir.mkdir(exist_ok=True)

    if kalshi_bot_dir is None:
        kalshi_bot_dir = KALSHI_BOT_DIR
    kalshi_bot_dir = Path(kalshi_bot_dir)
    kalshi_bot_dir.mkdir(parents=True, exist_ok=True)

    # Use the HRRR run from the previous hour
    cycle_dt = stable_hrrr_cycle()
    cycle_str = cycle_dt.strftime("%Y-%m-%d %H:%M")

    created_at = datetime.now(timezone.utc)

    # We always use F00 (hour before), F01 (current), F02 (hour after)
    # Valid times = cycle_dt + fxx hours
    f_list = [
        ("Hour After", 1),  
        ("2 Hours After", 2),  
        ("3 Hours After",  3),  
        ("4 Hours After", 4),
        ("5 Hours After", 5),
        ("6 Hours After", 6),

    ]

    # --- Find a base hour we CAN load, to get coords + nearest indices ---
    base_t2m = None
    base_fxx = None
    base_label = None

    for label, fxx in f_list:
        t2m_candidate = get_t2m(cycle_str, fxx, quiet=True)
        if t2m_candidate is not None:
            base_t2m = t2m_candidate
            base_fxx = fxx
            base_label = label
            break

    if base_t2m is None:
        # Nothing available; do not write files
        return None, None

    # Coord lookup
    lat = base_t2m.coords.get("latitude")
    if lat is None:
        lat = base_t2m.coords.get("lat")

    lon = base_t2m.coords.get("longitude")
    if lon is None:
        lon = base_t2m.coords.get("lon")

    if (lat is None) or (lon is None):
        raise RuntimeError(
            f"Could not find latitude/longitude coords. "
            f"Available coords: {list(base_t2m.coords.keys())}"
        )

    # Lon convention handling
    lon_vals = lon.values
    if lon_vals.min() >= 0 and lon_vals.max() > 180:
        lon_cp_grid = (LON_CP + 360.0) % 360.0
    else:
        lon_cp_grid = LON_CP

    # Nearest indices (j/i) to Central Park (fixed across hours)
    j_idx, i_idx = find_nearest_indices(lat, lon, lon_cp_grid)

    # --- Build the detailed log text (what used to be printed) ---
    detailed_lines: list[str] = []
    simple_lines: list[str] = []

    detailed_lines.append(f"HRRR cycle (previous hour): {cycle_str} UTC")
    detailed_lines.append(f"[INFO] Using {base_label} (F{base_fxx:02d}) "
                          f"to define nearest grid cells.\n")

    # Loop through hour before / current / after
    for label, fxx in f_list:
        valid_time = cycle_dt + timedelta(hours=fxx)
        t2m = get_t2m(cycle_str, fxx, quiet=False)

        if t2m is None:
            # Skip this hour if data unavailable
            continue

        detailed_lines.append("=" * 70)
        detailed_lines.append(
            f"{label}  |  F{fxx:02d}  |  Valid: {valid_time.strftime('%Y-%m-%d %H:%M')} UTC"
        )
        detailed_lines.append("-" * 70)

        # Raw temps at the 4 nearest grid points
        detailed_lines.append("Raw temperatures at 4 nearest grid points:")
        for j, i in zip(j_idx, i_idx):
            raw_lon = float(t2m.coords[lon.name].values[j, i])
            disp_lon = ((raw_lon + 180.0) % 360.0) - 180.0
            this_lat = float(t2m.coords[lat.name].values[j, i])

            tempK = float(t2m.values[j, i])
            tempC = tempK - 273.15
            tempF = tempC * 9.0 / 5.0 + 32.0

            detailed_lines.append(
                f"(j={j}, i={i})  lat={this_lat:.4f}, lon={disp_lon:.4f}  "
                f"-> {tempF:.2f} °F"
            )

        # Interpolated Central Park temp
        tempK_interp, method = bilinear_interp(t2m, lat, lon, j_idx, i_idx, lon_cp_grid)
        tempC_interp = tempK_interp - 273.15
        tempF_interp = tempC_interp * 9.0 / 5.0 + 32.0

        detailed_lines.append("")
        detailed_lines.append(
            f"Interpolated Central Park temperature ({method}): {tempF_interp:.2f} °F"
        )
        detailed_lines.append("")

        # Simple line for Kalshi bot file: timestamp + temp
        simple_lines.append(
            f"{valid_time.strftime('%Y-%m-%d %H:%M')} UTC {tempF_interp:.2f} °F"
        )

    detailed_lines.append("=" * 70)
    detailed_lines.append(f"Done. File created at {created_at.strftime('%Y-%m-%d %H:%M:%S')} UTC")

    # ----------------------------------------------------------------
    # Write detailed file in ./Forecasts/
    # ----------------------------------------------------------------
    detailed_filename = (
        f"HRRR_{cycle_dt.strftime('%Y%m%d_%H')}.txt"
    )
    detailed_path = forecasts_dir / detailed_filename
    detailed_path.write_text("\n".join(detailed_lines), encoding="utf-8")

    # ----------------------------------------------------------------
    # Write minimal file in Kalshi bot project folder
    # ----------------------------------------------------------------
    kalshi_filename = (
        f"kalshi_forecast_{cycle_dt.strftime('%Y%m%d_%H')}Z.txt"
    )
    kalshi_path = kalshi_bot_dir / kalshi_filename
    kalshi_path.write_text("\n".join(simple_lines), encoding="utf-8")

    return detailed_path, kalshi_path


# ---------------------------------------------------------
# 6. Entry point
# ---------------------------------------------------------
def main():
    # Just run and save; no printing
    run_hrrr_and_save()


if __name__ == "__main__":
    main()
