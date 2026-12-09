# Copyright (C) 2026 Andy Aschwanden
#
# This file is part of pism-terra.
#
# PISM-TERRA is free software; you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation; either version 3 of the License, or (at your option) any later
# version.
#
# PISM-TERRA is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License
# along with PISM; if not, write to the Free Software

"""
Build an Icechunk repository of monthly CARRA2 fields from the CDS year files.

A test of Icechunk as a store for CARRA2: the monthly 2 m temperature and snow
depth, on the full 2869 x 2869 pan-Arctic grid, are copied out of the yearly
NetCDF files into one repository, a variable per commit. Each chunk holds the
whole record of 256 x 256 cells, as in pism-terra's monthly ``carra2.zarr``.

Example
-------
    python benchmarks/icechunk/build_carra2_monthly.py /mnt/pism-smb/terra/s4f-data/carra2/monthly carra2_monthly

Needs icechunk >= 2, zarr >= 3, xarray, rioxarray and netCDF4.
"""

import argparse
import time as clock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import icechunk
import numpy as np
import rioxarray  # noqa: F401  pylint: disable=unused-import
import xarray as xr
import zarr
from icechunk.xarray import to_icechunk

# The CARRA2 grid, as in snow4flow_db.drivers.carra2.
GRID_SPACING = 2500.0
GRID_ORIGIN = -3585000.0
GRID_SIZE = 2869
PROJ = "+proj=stere +lat_0=90 +lat_ts=90 +lon_0=-30 +x_0=172840.374543307 +y_0=645049.059394855 +R=6371229 +units=m +no_defs"

# Store name: (folder of the year files, name in the files, attributes).
FIELDS = {
    "air_temp_2m": ("2m_temperature", "t2m", {"standard_name": "air_temperature", "long_name": "2 metre temperature"}),
    "snow_depth": ("snow_depth", "sde", {"standard_name": "surface_snow_thickness", "long_name": "snow depth"}),
}
CHUNK = 256
TIME_ENCODING = {"dtype": "int64", "units": "hours since 1850-01-01 00:00:00", "calendar": "standard"}


def read_year(path: Path, short: str, window: tuple[slice, slice]) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Read one year file.

    Parameters
    ----------
    path : pathlib.Path
        A CDS year file.
    short : str
        The field's name in the file.
    window : tuple of slice
        Rows and columns to keep.

    Returns
    -------
    tuple
        Valid times, values as (time, y, x) and the field's attributes.
    """
    with xr.open_dataset(path) as ds:
        # Snow fields come on 2880 x 2880 cells with the same origin; the
        # first 2869 rows and columns are the grid of the others.
        field = ds[short].isel(y=slice(0, GRID_SIZE), x=slice(0, GRID_SIZE)).isel(y=window[0], x=window[1])
        return ds["valid_time"].values, field.values, dict(field.attrs)


def assemble(source: Path, name: str, years: range, window: tuple[slice, slice], workers: int) -> xr.Dataset:
    """
    Put a field's year files together on the projected grid.

    Parameters
    ----------
    source : pathlib.Path
        Folder holding one folder of year files per CDS variable.
    name : str
        Key of ``FIELDS``.
    years : range
        Years to read.
    window : tuple of slice
        Rows and columns to keep.
    workers : int
        Files read at a time.

    Returns
    -------
    xarray.Dataset
        The field in memory, with time, x, y, latitude, longitude and the CRS.
    """
    folder, short, attrs = FIELDS[name]
    paths = []
    for year in years:
        found = sorted((source / folder).glob(f"*_{year}.nc"))
        if len(found) != 1:
            raise FileNotFoundError(f"expected one file for {folder} {year}, found {len(found)}")
        paths.append(found[0])
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(lambda p: read_year(p, short, window), paths))
    times = np.concatenate([p[0] for p in parts]).astype("datetime64[ns]")
    if not (np.diff(times) > np.timedelta64(0, "ns")).all():
        raise ValueError(f"{name}: times are not increasing")
    values = np.concatenate([p[1] for p in parts], axis=0)
    axis = GRID_ORIGIN + GRID_SPACING * np.arange(GRID_SIZE)
    with xr.open_dataset(paths[0]) as first:
        lat = first["latitude"].isel(y=slice(0, GRID_SIZE), x=slice(0, GRID_SIZE)).isel(y=window[0], x=window[1]).values
        lon = (
            first["longitude"].isel(y=slice(0, GRID_SIZE), x=slice(0, GRID_SIZE)).isel(y=window[0], x=window[1]).values
        )
    ds = xr.Dataset(
        {name: (("time", "y", "x"), values, {"units": parts[0][2].get("units", ""), **attrs})},
        coords={
            "time": ("time", times),
            "y": ("y", axis[window[0]], {"units": "m", "standard_name": "projection_y_coordinate"}),
            "x": ("x", axis[window[1]], {"units": "m", "standard_name": "projection_x_coordinate"}),
            "latitude": (("y", "x"), lat, {"units": "degrees_north"}),
            "longitude": (("y", "x"), lon, {"units": "degrees_east"}),
        },
        attrs={"title": "CARRA2 monthly means", "source": "Copernicus CDS reanalysis-pan-carra-means"},
    )
    return ds.rio.write_crs(PROJ)


def main() -> None:
    """
    Run the build from the command line.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Folder with one folder of year files per CDS variable.")
    parser.add_argument("repo", type=Path, help="Icechunk repository to create (must not exist).")
    parser.add_argument("--years", nargs=2, type=int, default=(1985, 2025), metavar=("FIRST", "LAST"))
    parser.add_argument("--fields", nargs="+", default=list(FIELDS), choices=list(FIELDS))
    parser.add_argument("--cells", type=int, default=None, help="Keep only this many rows and columns (for a trial).")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    window = (slice(0, args.cells), slice(0, args.cells))
    years = range(args.years[0], args.years[1] + 1)
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(args.repo)))
    for number, name in enumerate(args.fields):
        start = clock.time()
        ds = assemble(args.source, name, years, window, args.workers)
        read = clock.time() - start
        chunks = (ds.sizes["time"], min(CHUNK, ds.sizes["y"]), min(CHUNK, ds.sizes["x"]))
        encoding = (
            {name: {"chunks": chunks}, "time": dict(TIME_ENCODING)} if number == 0 else {name: {"chunks": chunks}}
        )
        session = repo.writable_session("main")
        # Later fields bring the same coordinates; only the field is added.
        to_icechunk(
            ds if number == 0 else ds[[name]].drop_vars(["latitude", "longitude", "spatial_ref"]),
            session,
            mode="w" if number == 0 else "a",
            encoding=encoding,
        )
        # xarray leaves these out when the CRS and the 2-D coordinates are
        # not written in the same call.
        zarr.open_group(session.store, mode="a")[name].attrs.update(
            {"grid_mapping": "spatial_ref", "coordinates": "latitude longitude"}
        )
        first, last = (str(ds["time"].values[i])[:7] for i in (0, -1))
        snapshot = session.commit(f"Add {name}, {first} to {last} ({ds.sizes['time']} months)")
        print(
            f"{name}: {ds.sizes['time']} months {first}..{last}, read {read:.0f} s, "
            f"written {clock.time() - start - read:.0f} s, snapshot {snapshot}",
            flush=True,
        )


if __name__ == "__main__":
    main()
