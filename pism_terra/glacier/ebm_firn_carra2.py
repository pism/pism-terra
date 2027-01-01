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
Cut daily CARRA2 out around glaciers, for EBM-Firn.

``pism-download`` keeps the daily CARRA2 fields as one pan-Arctic file per
field and year, 4 to 13 GB each. This cuts out of them what a surface
energy balance model needs over the domain of a glacier complex, and writes
one small NetCDF per complex: the 2 m air temperature and relative
humidity, the surface pressure, the 10 m wind speed, the precipitation, and
the incoming shortwave and longwave radiation, with CARRA2's orography.
The fields kept to compare with (snowfall, specific humidity, skin
temperature, the turbulent fluxes) come along for the years they are there.

The domain is the one ``pism-glacier-stage`` gives the complex: the outline
buffered by 5 km, and around that box the margin of CARRA2 cells the staged
forcing has (:func:`pism_terra.glacier.climate.carra2_cutout`). Nothing is
reprojected: the file is on CARRA2's grid and carries its projection.

Every step is put on the day it covers, which for the forecast fields is
not the day of the forecast's start (:func:`pism_terra.reanalysis.step_dates`).
The accumulated fields are day totals: energy becomes a mean flux in
W m^-2, and mass a rate in kg m^-2 day^-1.

Run it where the downloads are, so that only the cut-outs travel.
"""

from __future__ import annotations

import calendar
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401  pylint: disable=unused-import
import xarray as xr
from tqdm.auto import tqdm

from pism_terra import reanalysis
from pism_terra.domain import create_domain, get_bounds_from_geometry
from pism_terra.glacier.climate import CARRA2_PROJ, carra2_cutout
from pism_terra.glacier.s4f_carra2 import load_outline

#: RGI7 complexes of the glaciers EBM-Firn is run at: Gulkana, Wolverine and Storglaciären.
RGI_IDS = ("RGI2000-v7.0-C-01-04024", "RGI2000-v7.0-C-01-05881", "RGI2000-v7.0-C-08-00658")

#: Fields the model cannot run without, by name here: the request of
#: :func:`pism_terra.reanalysis.requests` and the name in its file, or None
#: where the file has one field.
REQUIRED: dict[str, tuple[str, str | None]] = {
    "air_temp": ("surface_temperature", "t2m"),
    "relative_humidity": ("relative_humidity", None),
    "surface_pressure": ("surface_pressure", None),
    "wind_speed": ("wind_speed", None),
    "precipitation": ("precipitation", "tp"),
    "shortwave_down": ("precipitation", "ssrd"),
    "shortwave_net": ("precipitation", "ssr"),
    "longwave_down": ("longwave_down", None),
}

#: Fields to compare the model with, cut out if every year asked for is there.
OPTIONAL: dict[str, tuple[str, str | None]] = {
    "snowfall": ("snowfall", None),
    "specific_humidity": ("specific_humidity", None),
    "skin_temperature": ("skin_temperature", None),
    "sensible_heat_flux": ("sensible_heat_flux", None),
    "latent_heat_evaporation": ("latent_heat_evaporation", None),
    "latent_heat_sublimation": ("latent_heat_sublimation", None),
}

#: Seconds of a day: a day's total energy over it is the mean flux.
DAY = 86400.0

#: Units of the files' day totals, and what they become: a factor and the new units.
TOTALS = {"J m**-2": (1.0 / DAY, "W m-2"), "kg m**-2": (1.0, "kg m-2 day-1")}

#: Buffer around the outline and its rounding, m, as in :func:`pism_terra.glacier.stage.stage_glacier`.
STAGE_BUFFER, STAGE_ROUNDING = 5_000.0, 1_000.0


def carra2_axis() -> np.ndarray:
    """
    Return the projected coordinate of CARRA2's rows, and columns.

    Returns
    -------
    numpy.ndarray
        Cell centres, m; the grid is square and the two axes are the same.
    """
    return reanalysis.CARRA2_ORIGIN + reanalysis.CARRA2_SPACING * np.arange(reanalysis.CARRA2_SIZE)


def domain_box(rgi_id: str, rgi_file: Path | str | None = None, cache_path: Path | str = ".") -> tuple[slice, slice]:
    """
    Find the CARRA2 cells the staged forcing of a glacier complex covers.

    Parameters
    ----------
    rgi_id : str
        RGI7 id of the complex.
    rgi_file : pathlib.Path or str or None, optional
        Outlines with an ``rgi_id`` column; the region is fetched from NSIDC when None.
    cache_path : pathlib.Path or str, optional
        Where a fetched region is kept.

    Returns
    -------
    tuple of slice
        Rows (``y``) and columns (``x``) of CARRA2's grid.
    """
    outline = load_outline(rgi_id, rgi_file, cache_path)
    crs = outline["crs"].values[0] if "crs" in outline.columns else outline.estimate_utm_crs()
    geometry = outline.to_crs(crs).geometry
    x_bnds, y_bnds = get_bounds_from_geometry(geometry, buffer_dist=STAGE_BUFFER, dx=STAGE_ROUNDING)
    grid = create_domain(x_bnds, y_bnds, resolution=STAGE_ROUNDING, crs=str(crs))
    axis = carra2_axis()
    lattice = xr.Dataset(coords={"x": ("x", axis), "y": ("y", axis)}).rio.write_crs(CARRA2_PROJ)
    cut = carra2_cutout(lattice, grid)
    rows = np.searchsorted(axis, cut["y"].values[[0, -1]])
    columns = np.searchsorted(axis, cut["x"].values[[0, -1]])
    return slice(int(rows[0]), int(rows[1]) + 1), slice(int(columns[0]), int(columns[1]) + 1)


def available(source: Path, years: Sequence[int]) -> tuple[dict[str, tuple[str, str | None]], list[str]]:
    """
    Pick the fields whose files of every year are there.

    Parameters
    ----------
    source : pathlib.Path
        Directory given to ``pism-download`` for the daily CARRA2.
    years : sequence of int
        Years asked for.

    Returns
    -------
    fields : dict
        The fields of :data:`REQUIRED` and those of :data:`OPTIONAL` that are complete.
    left_out : list of str
        Fields of :data:`OPTIONAL` with a year missing.

    Raises
    ------
    SystemExit
        If a file of a field of :data:`REQUIRED`, or the orography, is missing.
    """
    by_name = {request.name: request for request in reanalysis.requests("carra2", "daily")}
    missing = [] if by_name["orography"].path(source, reanalysis.STATIC_YEAR).exists() else ["orography"]
    fields, left_out = {}, []
    for name, (request, short) in {**REQUIRED, **OPTIONAL}.items():
        absent = [year for year in years if not by_name[request].path(source, year).exists()]
        if not absent:
            fields[name] = (request, short)
        elif name in REQUIRED:
            missing.append(f"{name} {', '.join(str(year) for year in absent)}")
        else:
            left_out.append(name)
    if missing:
        raise SystemExit(f"missing under {source}: {'; '.join(missing)}. Download them with pism-download.")
    return fields, left_out


def _field(ds: xr.Dataset, short: str | None, path: Path) -> xr.DataArray:
    """
    Pick a field of a CDS file.

    Parameters
    ----------
    ds : xarray.Dataset
        The file.
    short : str or None
        Its name, or None for the only field with time, rows and columns.
    path : pathlib.Path
        The file's path, for the error.

    Returns
    -------
    xarray.DataArray
        The field.

    Raises
    ------
    ValueError
        If the name is not there, or None stands for several fields.
    """
    if short is not None:
        if short not in ds.data_vars:
            raise ValueError(f"{path} has no {short} among {list(ds.data_vars)}")
        return ds[short]
    names = [name for name, da in ds.data_vars.items() if da.ndim == 3]
    if len(names) != 1:
        raise ValueError(f"{path} should hold one field, not {names}")
    return ds[names[0]]


def read_year(
    path: Path, shorts: dict[str, str | None], boxes: dict[str, tuple[slice, slice]], dating: str, year: int
) -> dict[str, xr.Dataset]:
    """
    Read the boxes of one file.

    Parameters
    ----------
    path : pathlib.Path
        A year of one request.
    shorts : dict
        Name to give each field, to its name in the file or None.
    boxes : dict
        Rows and columns, by glacier.
    dating : str
        The request's dating, for :func:`pism_terra.reanalysis.step_dates`.
    year : int
        The year.

    Returns
    -------
    dict
        By glacier, the fields on ``(time, y, x)`` with every step on its
        day, day totals as rates.

    Raises
    ------
    ValueError
        If the file does not hold every day of the year once, or a field is
        not on time, rows and columns.
    """
    days = 366 if calendar.isleap(year) else 365
    out = {}
    with xr.open_dataset(path) as ds:
        dates = reanalysis.step_dates(ds, dating)
        if len(dates) != days or not dates.is_unique or set(dates.year) != {year}:
            raise ValueError(f"{path} holds {len(dates)} steps, not the {days} days of {year}")
        for glacier, (rows, columns) in boxes.items():
            cut = xr.Dataset()
            for name, short in shorts.items():
                da = _field(ds, short, path)
                if da.dims[1:] != ("y", "x"):
                    raise ValueError(f"{path}: {short or name} is on {da.dims}")
                da = da.isel(y=rows, x=columns).load()
                attrs = {key: da.attrs[key] for key in ("long_name", "standard_name") if key in da.attrs}
                factor, units = TOTALS.get(da.attrs.get("units", ""), (1.0, da.attrs.get("units", "")))
                values = (da.values * factor).astype("float32")
                cut[name] = (("time", "y", "x"), values, {**attrs, "units": units})
            out[glacier] = cut.assign_coords(time=("time", dates)).sortby("time")
    return out


def cut_out(
    source: Path | str, years: Sequence[int], boxes: dict[str, tuple[slice, slice]], progress: bool = False
) -> dict[str, xr.Dataset]:
    """
    Cut the daily fields out for each glacier.

    Parameters
    ----------
    source : pathlib.Path or str
        Directory given to ``pism-download`` for the daily CARRA2.
    years : sequence of int
        Years to cut out.
    boxes : dict
        Rows and columns of CARRA2's grid, by glacier.
    progress : bool, optional
        Show a bar over the files.

    Returns
    -------
    dict
        By glacier, the fields on ``(time, y, x)`` with ``orography``,
        ``latitude`` and ``longitude`` on ``(y, x)`` and CARRA2's projection.
    """
    source = Path(source).expanduser()
    years = sorted(int(year) for year in years)
    fields, left_out = available(source, years)
    if left_out:
        print(f"left out, not there for every year: {', '.join(left_out)}")
    by_name = {request.name: request for request in reanalysis.requests("carra2", "daily")}
    by_request: dict[str, dict[str, str | None]] = {}
    for name, (request, short) in fields.items():
        by_request.setdefault(request, {})[name] = short

    parts: dict[str, dict[str, list[xr.Dataset]]] = {glacier: {} for glacier in boxes}
    jobs = [(request, year) for request in by_request for year in years]
    for request, year in tqdm(jobs, desc="CARRA2 files", disable=not progress):
        path = by_name[request].path(source, year)
        for glacier, cut in read_year(path, by_request[request], boxes, by_name[request].dating, year).items():
            parts[glacier].setdefault(request, []).append(cut)

    axis = carra2_axis()
    coordinate = {"units": "m", "long_name": "{} coordinate of projection", "standard_name": "projection_{}_coordinate"}
    out = {}
    with xr.open_dataset(by_name["orography"].path(source, reanalysis.STATIC_YEAR)) as static:
        for glacier, (rows, columns) in boxes.items():
            # The years of a request one after the other, then the requests side by side.
            whole = [xr.concat(of_request, dim="time") for of_request in parts[glacier].values()]
            ds = xr.merge(whole, join="exact", combine_attrs="drop_conflicts")
            here = static.isel(y=rows, x=columns).load()
            ds["orography"] = (
                ("y", "x"),
                here["orog"].squeeze().values.astype("float32"),
                {"units": "m", "long_name": "surface altitude", "standard_name": "surface_altitude"},
            )
            ds = ds.assign_coords(
                x=("x", axis[columns], {key: value.format("x") for key, value in coordinate.items()}),
                y=("y", axis[rows], {key: value.format("y") for key, value in coordinate.items()}),
                latitude=(("y", "x"), here["latitude"].values, {"units": "degrees_north", "standard_name": "latitude"}),
                longitude=(
                    ("y", "x"),
                    (here["longitude"].values + 180.0) % 360.0 - 180.0,
                    {"units": "degrees_east", "standard_name": "longitude"},
                ),
            )
            ds = ds.rio.write_crs(CARRA2_PROJ)
            ds.attrs.update(
                title=f"Daily CARRA2 around {glacier}",
                source=f"CDS {reanalysis.CARRA2_DATASET}, daily means, as pism-download keeps them",
                rgi_id=glacier,
                Conventions="CF-1.8",
                comment="Every step is the day it covers. Day totals of energy are mean fluxes, those of mass rates.",
            )
            out[glacier] = ds
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """
    Cut daily CARRA2 out around glaciers and write one file each.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the program name.
    """
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.description = "Cut the daily CARRA2 fields EBM-Firn needs out around RGI7 glacier complexes."
    parser.add_argument("--years", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"), help="Inclusive.")
    parser.add_argument("--rgi-ids", nargs="+", default=list(RGI_IDS), help="RGI7 complexes.")
    parser.add_argument(
        "--rgi-file", type=Path, default=None, help="Outlines with an rgi_id column; fetched from NSIDC if omitted."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("carra2_daily"))
    parser.add_argument("--dry-run", action="store_true", help="Only list the boxes and the fields that are there.")
    parser.add_argument("--no-progress", action="store_true", help="Show no progress bar.")
    parser.add_argument("source", type=Path, help="Directory given to pism-download, e.g. .../carra2/daily")
    args = parser.parse_args(list(argv) if argv is not None else None)

    years = list(range(args.years[0], args.years[1] + 1))
    source = args.source.expanduser()
    fields, left_out = available(source, years)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    boxes = {rgi_id: domain_box(rgi_id, args.rgi_file, args.output_dir) for rgi_id in args.rgi_ids}
    axis = carra2_axis()
    for rgi_id, (rows, columns) in boxes.items():
        print(
            f"{rgi_id}: {rows.stop - rows.start} x {columns.stop - columns.start} cells, "
            f"x {axis[columns][0]:.0f} to {axis[columns][-1]:.0f} m, y {axis[rows][0]:.0f} to {axis[rows][-1]:.0f} m"
        )
    if args.dry_run:
        print(f"fields for {years[0]}-{years[-1]}: {', '.join(fields)}")
        print(f"not there for every year: {', '.join(left_out) or 'none'}")
        return

    for rgi_id, ds in cut_out(source, years, boxes, progress=not args.no_progress).items():
        path = args.output_dir / f"carra2_daily_{rgi_id}_{years[0]}_{years[-1]}.nc"
        for name in ds.data_vars:
            # Added to the encoding, which names the grid mapping; one passed to to_netcdf would replace it.
            ds[name].encoding.update(zlib=True, complevel=2, shuffle=True)
        ds.to_netcdf(path, unlimited_dims=["time"])
        print(f"{path}: {ds.sizes['time']} days, {', '.join(str(name) for name in ds.data_vars)}")


if __name__ == "__main__":
    main()
