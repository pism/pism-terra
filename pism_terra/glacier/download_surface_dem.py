#!/usr/bin/env python
"""
Download a surface DEM around the domain of a PISM file, for rendering.

Takes the grid of a PISM spatial file, adds a buffer on all sides, downloads the
DEM over it (Copernicus GLO-30 by default) and writes it to ``surface.nc``, in the
CRS of the PISM file. ``blender_export.py export --surface-dem`` drapes the model
results over it, which shows more relief than the model grid has.

The downloaded mosaic is kept beside it (``glo_30.nc``), and used again as long as
it covers the area, for example to write another resolution.

Examples
--------
    python download_surface_dem.py spatial.nc -o dem
    python download_surface_dem.py spatial.nc -o dem --buffer 10000 --resolution 60
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer

from pism_terra.domain import create_domain
from pism_terra.glacier.dem import prepare_surface
from pism_terra.workflow import check_xr_lazy, dataset_crs


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("infile", help="PISM file whose grid sets the area.")
    p.add_argument("-o", "--outdir", required=True, help="Directory to write surface.nc and the download to.")
    p.add_argument("--buffer", type=float, default=20000.0, help="Width added on every side, m (default 20000).")
    p.add_argument("--resolution", type=float, default=30.0, help="Grid spacing of surface.nc, m (default 30).")
    p.add_argument("--dataset", choices=["glo_30", "arcticdem"], default="glo_30", help="DEM (default glo_30).")
    p.add_argument("--crs", default=None, help="CRS of the grid (default: read from the file).")
    p.add_argument("--force-overwrite", action="store_true", help="Download again, even if the mosaic is there.")
    return p.parse_args()


def buffered_grid(x: np.ndarray, y: np.ndarray, crs: str, buffer: float, resolution: float) -> xr.Dataset:
    """
    Make a finer grid that covers another one and a buffer around it.

    Parameters
    ----------
    x, y : numpy.ndarray
        Cell-center coordinates of the grid to cover, evenly spaced, in either order.
    crs : str
        Its CRS.
    buffer : float
        Width to add on every side, m.
    resolution : float
        Spacing of the new grid, m.

    Returns
    -------
    xarray.Dataset
        The grid; its upper ends are rounded up to whole cells.
    """
    bounds = []
    for v in (x, y):
        half = 0.5 * abs(float(v[1] - v[0]))
        low, high = float(np.min(v)) - half - buffer, float(np.max(v)) + half + buffer
        bounds.append([low, low + math.ceil((high - low) / resolution) * resolution])
    return create_domain(bounds[0], bounds[1], resolution=resolution, crs=crs)


def mosaic_covers(mosaic: Path, grid: xr.Dataset, crs: str) -> bool:
    """
    Check whether a downloaded mosaic covers a grid.

    The mosaic is named after its source alone, so one of another area could
    otherwise be used, leaving zeros where it has no data.

    Parameters
    ----------
    mosaic : Path
        The mosaic, in degrees.
    grid : xarray.Dataset
        The grid, with ``x_bnds`` and ``y_bnds``.
    crs : str
        CRS of the grid.

    Returns
    -------
    bool
        Whether it covers the grid, to within a few of its own pixels. Always
        false for a grid across the antimeridian, which has two mosaics.
    """
    if not check_xr_lazy(mosaic, verbose=False):
        return False
    xb, yb = grid["x_bnds"].values, grid["y_bnds"].values
    to_degrees = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    west, south, east, north = to_degrees.transform_bounds(xb.min(), yb.min(), xb.max(), yb.max())
    if west > east:
        return False
    margin = 0.002
    with xr.open_dataset(mosaic) as ds:
        lon, lat = ds["x"].values, ds["y"].values
    return bool(
        lon.min() <= west + margin
        and lon.max() >= east - margin
        and lat.min() <= south + margin
        and lat.max() >= north - margin
    )


def main() -> None:
    """Download the DEM and write it on the buffered grid."""
    args = parse_args()
    if args.buffer < 0 or args.resolution <= 0:
        raise SystemExit("--buffer must not be negative, and --resolution must be positive.")
    outdir = Path(args.outdir).expanduser()
    with xr.open_dataset(Path(args.infile).expanduser(), decode_coords="all") as ds:
        try:
            crs = dataset_crs(ds, args.crs)
        except ValueError as err:
            raise SystemExit(str(err)) from err
        grid = buffered_grid(ds["x"].values, ds["y"].values, crs, args.buffer, args.resolution)
    print(f"{grid.sizes['x']} x {grid.sizes['y']} cells of {args.resolution:g} m")
    keep = not args.force_overwrite and mosaic_covers(outdir / f"{args.dataset}.nc", grid, crs)
    print("Using the mosaic already there" if keep else f"Downloading {args.dataset}", flush=True)
    surface = prepare_surface(grid, args.dataset, path=outdir, force_overwrite=not keep)
    print(f"Elevations {float(surface.min()):.0f} to {float(surface.max()):.0f} m")
    print(f"Wrote {outdir / 'surface.nc'}")


if __name__ == "__main__":
    main()
