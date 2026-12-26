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

# pylint: disable=too-many-positional-arguments,too-many-instance-attributes
"""
Download single-level reanalysis fields, and copy them into Icechunk repositories.

Three data sets, each daily or monthly:

* ``carra2``: CARRA2 means (``reanalysis-pan-carra-means``) on the 2.5 km
  pan-Arctic grid. The 2 m temperature and precipitation requests are the ones
  :mod:`pism_terra.glacier.s4f_carra2` (daily) and snow4flow (monthly) make, so
  the files already downloaded are reused; snowfall is a request of its own.
  The daily data also has what a surface energy balance needs, a request per
  variable (:data:`CARRA2_NEAR_SURFACE`, :data:`CARRA2_SURFACE_FLUXES`): the
  state to compute the turbulent fluxes from, and CARRA2's own fluxes to
  compare them with.
* ``era5``: ERA5 daily statistics (2 m temperature as the daily mean,
  precipitation and snowfall as daily sums, a request each: the CDS caps a
  daily-statistics request at 400 variable-days) or monthly means, over
  :data:`ARCTIC_AREA`, the box around the CARRA2 domain.
* ``era5-land``: as ERA5, but the CDS daily statistics of ERA5-Land leave out
  the accumulated fields. Precipitation and snowfall are the hourly field at
  00 UTC instead, which holds the total of the day before.

:func:`download` puts one file per request and year where pism-terra's CDS
cache puts it, ``<dest>/<variables>/_cds_<dataset>_<variables>_<digest>_<year>.nc``.
The orography (CARRA2's from ``reanalysis-pan-carra``, ERA5's and ERA5-Land's
surface geopotential) does not change, so it is one file in ``static`` beside
``<dest>``, shared by the daily and monthly data, and goes into each group as
``orog`` in metres without a time dimension.
:func:`ingest` copies years of those files into an Icechunk repository, one
group per frequency. The repository's time axis starts on 1 January of
``first_year`` and is a plain calendar, every day or month, whether or not it
has been filled. A year goes into its slot, so years can be added in any order,
and each (request, year) is a commit of its own.
"""

from __future__ import annotations

import argparse
import calendar
import json
import logging
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm

from pism_terra.download import _cds_year_cache_path

logger = logging.getLogger(__name__)

DATA_SETS = ("carra2", "era5", "era5-land")
FREQUENCIES = ("daily", "monthly")
LEVELS = ("single",)

#: First year of CARRA2, and the default start of a repository's time axis.
FIRST_YEAR = 1985

#: [North, West, South, East] of the ERA5 and ERA5-Land requests: every
#: longitude north of the southernmost CARRA2 cell (42.11 N).
ARCTIC_AREA = [90, -180, 42, 180]

MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS = [f"{d:02d}" for d in range(1, 32)]

CARRA2_DATASET = "reanalysis-pan-carra-means"
CARRA2_SNOWFALL = "time_integral_of_total_solid_precipitation_flux"
CARRA2_ANALYSES = "reanalysis-pan-carra"

#: Daily means of the analyses a surface energy balance is driven with, by
#: request name: the state the turbulent fluxes are computed from (with the
#: 2 m temperature). Both humidities: the daily mean of the relative humidity
#: is not the relative humidity of the daily means.
CARRA2_NEAR_SURFACE = {
    "wind_speed": "10m_wind_speed",
    "relative_humidity": "2m_relative_humidity",
    "specific_humidity": "2m_specific_humidity",
    "surface_pressure": "surface_pressure",
    "skin_temperature": "skin_temperature",
}

#: Daily forecast fields, by request name: the incoming longwave radiation,
#: and CARRA2's own turbulent fluxes to compare the computed ones with. The
#: latent heat flux comes in two parts, over liquid water and over snow and ice.
CARRA2_SURFACE_FLUXES = {
    "longwave_down": "thermal_surface_radiation_downwards",
    "sensible_heat_flux": "surface_sensible_heat_flux",
    "latent_heat_evaporation": "time_integral_of_surface_latent_heat_evaporation_flux",
    "latent_heat_sublimation": "time_integral_of_surface_latent_heat_sublimation_flux",
}
ERA5_DAILY = "derived-era5-single-levels-daily-statistics"
ERA5_HOURLY = "reanalysis-era5-single-levels"
ERA5_MONTHLY = "reanalysis-era5-single-levels-monthly-means"
ERA5_LAND_DAILY = "derived-era5-land-daily-statistics"
ERA5_LAND_HOURLY = "reanalysis-era5-land"
ERA5_LAND_MONTHLY = "reanalysis-era5-land-monthly-means"

#: Year in the name of a static field's file. The field does not change, and
#: CARRA2's orography was first downloaded for this year.
STATIC_YEAR = 2000

#: Standard gravity, m s^-2: ERA5's surface geopotential over it is the orography.
GRAVITY = 9.80665

#: CARRA2's grid (``pism_terra/grids/carra2.txt``): both axes start at the
#: same coordinate and increase with the index.
CARRA2_SIZE = 2869
CARRA2_ORIGIN = -3585000.0
CARRA2_SPACING = 2500.0

#: Time steps per chunk.
TIME_CHUNKS = {"daily": 92, "monthly": 120}
#: Cells along each horizontal side of a chunk.
SPACE_CHUNK = 128

GRID_MAPPING = "spatial_ref"

#: Bytes of a field read and written at a time, before compression.
WRITE_BYTES = 1 << 30

#: How a request's time stamps become the day or month a step covers.
#: ``day``: the day of the stamp (CARRA2 daily forecast fields are stamped at
#: 06:00 of their day, everything else at 00:00). ``previous_day``: the day
#: before (ERA5-Land accumulations at 00 UTC). ``month``: the month of the
#: stamp. ``month_after_shift``: the month of the stamp plus one day (CARRA2
#: monthly forecast fields are stamped at 12:00 on the last day of the month
#: before; see snow4flow's ``carra2.month_starts``). ``static``: no time; the
#: field (the orography) is one file in ``<dest>/../static``, shared by both
#: frequencies.
DATINGS = ("day", "previous_day", "month", "month_after_shift", "static")


@dataclass(frozen=True)
class Request:
    """
    One CDS request, downloaded as one file per year.

    Attributes
    ----------
    name : str
        Short name.
    dataset : str
        CDS dataset.
    body : dict
        The request without its year.
    dating : str
        One of :data:`DATINGS`.
    keep : tuple of str or None
        Fields of the file to copy into a repository; None for all of them.
    """

    name: str
    dataset: str
    body: dict[str, Any] = field(hash=False)
    dating: str = "day"
    keep: tuple[str, ...] | None = None

    @property
    def static(self) -> bool:
        """
        Return whether the request is for a field without time.

        Returns
        -------
        bool
            True if dated ``static``.
        """
        return self.dating == "static"

    @property
    def variables(self) -> list[str]:
        """
        Return the requested CDS variables.

        Returns
        -------
        list of str
            In request order.
        """
        return list(self.body["variable"])

    def folder(self, dest: Path) -> Path:
        """
        Return the folder the files go to.

        Parameters
        ----------
        dest : pathlib.Path
            The data set's directory for one frequency.

        Returns
        -------
        pathlib.Path
            ``dest`` and the variables joined in request order, as
            :func:`pism_terra.download.carra_download_request` names it; for
            a static field ``static`` beside ``dest`` instead of ``dest``.
        """
        return (dest.parent / "static" if self.static else dest) / "_".join(self.variables)

    def path(self, dest: Path, year: int) -> Path:
        """
        Return the file of a year.

        Parameters
        ----------
        dest : pathlib.Path
            The data set's directory for one frequency.
        year : int
            The year; :data:`STATIC_YEAR` whatever is given for a static field.

        Returns
        -------
        pathlib.Path
            The cache path pism-terra's CDS download gives it.
        """
        year = STATIC_YEAR if self.static else year
        return _cds_year_cache_path(self.dataset, self.body, str(year), self.folder(dest))

    @property
    def edge(self) -> Request | None:
        """
        Return the request for the first day of a year alone.

        A ``previous_day`` request's file of year Y holds 31 December of Y-1
        to 30 December of Y, so the last day of a year comes from the first
        step of the next year's file, or failing that from this request.

        Returns
        -------
        Request or None
            None unless the request is dated ``previous_day``.
        """
        if self.dating != "previous_day":
            return None
        return replace(self, name=f"{self.name}_edge", body={**self.body, "month": ["01"], "day": ["01"]})


def _carra2_requests(frequency: str) -> list[Request]:
    """
    Return the CARRA2 requests.

    Parameters
    ----------
    frequency : str
        ``"daily"`` or ``"monthly"``.

    Returns
    -------
    list of Request
        Orography, 2 m temperature, precipitation (with the solar radiation
        it was always requested with) and snowfall; for the daily data also
        one request for each of :data:`CARRA2_NEAR_SURFACE` and
        :data:`CARRA2_SURFACE_FLUXES`, last, so that the fields a repository
        already holds are copied before a missing file of these stops a run.
    """
    energy_balance: list[Request] = []
    if frequency == "daily":
        # Unchanged from s4f_carra2, so the files pism-s4f-carra2 downloaded are reused.
        from pism_terra.glacier.s4f_carra2 import (  # pylint: disable=import-outside-toplevel
            build_requests,
        )

        bodies = {k: {**v} for k, v in build_requests([FIRST_YEAR]).items()}
        for body in bodies.values():
            body.pop("year", None)
        temperature, forecast = bodies["surface_temperature"], bodies["forecast"]
        dating = "day"
        # One variable per request: a year of one of them can be fetched, or
        # fail, without the others.
        energy_balance = [
            Request(name, CARRA2_DATASET, {**temperature, "variable": [variable]}, dating)
            for name, variable in CARRA2_NEAR_SURFACE.items()
        ] + [
            Request(name, CARRA2_DATASET, {**forecast, "variable": [variable]}, dating)
            for name, variable in CARRA2_SURFACE_FLUXES.items()
        ]
    else:
        # Unchanged from snow4flow's ``carra2.request_sets``, for the same reason.
        base = {"time_aggregation": "monthly", "month": list(MONTHS), "data_format": "netcdf"}
        temperature = {
            **base,
            "level_type": "single_levels",
            "product_type": "analysis_based",
            "variable": ["2m_temperature"],
        }
        forecast = {
            **base,
            "level_type": "single_levels",
            "product_type": "forecast_based",
            "variable": ["total_precipitation", "surface_net_solar_radiation", "surface_solar_radiation_downwards"],
        }
        dating = "month_after_shift"
    snowfall = {**forecast, "variable": [CARRA2_SNOWFALL]}
    from pism_terra.glacier.s4f_carra2 import build_requests as s4f_requests  # pylint: disable=import-outside-toplevel

    # The request pism-s4f-carra2 makes, so its file is reused.
    orography = s4f_requests([STATIC_YEAR])["orography"]
    return [
        Request("orography", CARRA2_ANALYSES, orography, "static", ("orog",)),
        Request("surface_temperature", CARRA2_DATASET, temperature, dating, ("t2m",)),
        Request("precipitation", CARRA2_DATASET, forecast, dating, ("tp",)),
        Request("snowfall", CARRA2_DATASET, snowfall, dating),
        *energy_balance,
    ]


def _daily_statistics(dataset: str, name: str, variable: str, statistic: str) -> Request:
    """
    Return a request for ERA5 or ERA5-Land daily statistics in UTC.

    One variable per request: the CDS caps a daily-statistics request at
    400 variable-days, and a year of one variable is 365 or 366.

    Parameters
    ----------
    dataset : str
        :data:`ERA5_DAILY` or :data:`ERA5_LAND_DAILY`.
    name : str
        Short name of the request.
    variable : str
        CDS variable.
    statistic : str
        ``"daily_mean"`` or ``"daily_sum"``.

    Returns
    -------
    Request
        Over :data:`ARCTIC_AREA`, from hourly data.
    """
    body: dict[str, Any] = {
        "variable": [variable],
        "month": list(MONTHS),
        "day": list(DAYS),
        "daily_statistic": statistic,
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": list(ARCTIC_AREA),
    }
    if dataset == ERA5_DAILY:
        body["product_type"] = "reanalysis"
    return Request(name, dataset, body, "day")


def _monthly_means(dataset: str) -> Request:
    """
    Return a request for ERA5 or ERA5-Land monthly means.

    Parameters
    ----------
    dataset : str
        :data:`ERA5_MONTHLY` or :data:`ERA5_LAND_MONTHLY`.

    Returns
    -------
    Request
        2 m temperature, precipitation and snowfall over :data:`ARCTIC_AREA`.
    """
    body = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["2m_temperature", "total_precipitation", "snowfall"],
        "month": list(MONTHS),
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": list(ARCTIC_AREA),
    }
    return Request("monthly_means", dataset, body, "month")


def _geopotential(dataset: str) -> Request:
    """
    Return a request for the surface geopotential of ERA5 or ERA5-Land.

    Parameters
    ----------
    dataset : str
        :data:`ERA5_HOURLY` or :data:`ERA5_LAND_HOURLY`.

    Returns
    -------
    Request
        Over :data:`ARCTIC_AREA`. ERA5's is one analysis time;
        ERA5-Land's is time-invariant and takes no date at all.
    """
    body: dict[str, Any] = {
        "variable": ["geopotential"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": list(ARCTIC_AREA),
    }
    if dataset == ERA5_HOURLY:
        body = {
            "product_type": ["reanalysis"],
            **body,
            "year": [str(STATIC_YEAR)],
            "month": ["01"],
            "day": ["01"],
            "time": ["00:00"],
        }
    return Request("orography", dataset, body, "static", ("z",))


def requests(data_set: str, frequency: str, levels: str = "single") -> list[Request]:
    """
    Return the requests of a data set.

    Parameters
    ----------
    data_set : str
        One of :data:`DATA_SETS`.
    frequency : str
        ``"daily"`` or ``"monthly"``.
    levels : str, default ``"single"``
        Only single-level fields so far.

    Returns
    -------
    list of Request
        The orography first, then 2 m temperature, precipitation and
        snowfall, in as many requests as the CDS needs; daily CARRA2 also
        has the fields of a surface energy balance.
    """
    if levels not in LEVELS:
        raise ValueError(f"levels {levels!r} is not supported; choose from {LEVELS}")
    if frequency not in FREQUENCIES:
        raise ValueError(f"frequency {frequency!r} is not one of {FREQUENCIES}")
    if data_set == "carra2":
        return _carra2_requests(frequency)
    if data_set == "era5":
        if frequency == "monthly":
            return [_geopotential(ERA5_HOURLY), _monthly_means(ERA5_MONTHLY)]
        return [
            _geopotential(ERA5_HOURLY),
            _daily_statistics(ERA5_DAILY, "surface_temperature", "2m_temperature", "daily_mean"),
            _daily_statistics(ERA5_DAILY, "precipitation", "total_precipitation", "daily_sum"),
            _daily_statistics(ERA5_DAILY, "snowfall", "snowfall", "daily_sum"),
        ]
    if data_set == "era5-land":
        if frequency == "monthly":
            return [_geopotential(ERA5_LAND_HOURLY), _monthly_means(ERA5_LAND_MONTHLY)]
        accumulated = {
            "variable": ["total_precipitation", "snowfall"],
            "month": list(MONTHS),
            "day": list(DAYS),
            "time": ["00:00"],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": list(ARCTIC_AREA),
        }
        return [
            _geopotential(ERA5_LAND_HOURLY),
            _daily_statistics(ERA5_LAND_DAILY, "surface_temperature", "2m_temperature", "daily_mean"),
            Request("precipitation", ERA5_LAND_HOURLY, accumulated, "previous_day"),
        ]
    raise ValueError(f"data set {data_set!r} is not one of {DATA_SETS}")


@dataclass
class Job:
    """
    The years of one request still to download.

    Attributes
    ----------
    request : Request
        The request.
    years : list of int
        Years without a file.
    cached : list of int
        Years with one.
    """

    request: Request
    years: list[int]
    cached: list[int]


def plan(data_set: str, frequency: str, years: Sequence[int], dest: Path | str, levels: str = "single") -> list[Job]:
    """
    Work out which files are missing.

    Parameters
    ----------
    data_set : str
        One of :data:`DATA_SETS`.
    frequency : str
        ``"daily"`` or ``"monthly"``.
    years : sequence of int
        Years wanted.
    dest : pathlib.Path or str
        The data set's directory for this frequency.
    levels : str, default ``"single"``
        Level type.

    Returns
    -------
    list of Job
        One per request, and for a ``previous_day`` request one more for the
        first day of the year after the last, unless the file of that year is
        there. A static field's job is for :data:`STATIC_YEAR` alone.
    """
    dest = Path(dest).expanduser()
    jobs = []
    for request in requests(data_set, frequency, levels):
        if request.static:
            there = request.path(dest, STATIC_YEAR).exists()
            jobs.append(Job(request, [] if there else [STATIC_YEAR], [STATIC_YEAR] if there else []))
            continue
        have = [y for y in years if request.path(dest, y).exists()]
        jobs.append(Job(request, [y for y in years if y not in have], have))
        edge = request.edge
        if edge is not None and years:
            after = max(years) + 1
            if not request.path(dest, after).exists():
                there = edge.path(dest, after).exists()
                jobs.append(Job(edge, [] if there else [after], [after] if there else []))
    return jobs


def download(
    data_set: str,
    frequency: str,
    years: Sequence[int],
    dest: Path | str,
    levels: str = "single",
    max_workers: int = 5,
    dry_run: bool = False,
) -> list[Job]:
    """
    Download the missing files of a data set.

    Every request is submitted at once, each year a CDS job of its own; a
    year already on disk is not asked for again.

    Parameters
    ----------
    data_set : str
        One of :data:`DATA_SETS`.
    frequency : str
        ``"daily"`` or ``"monthly"``.
    years : sequence of int
        Years wanted.
    dest : pathlib.Path or str
        The data set's directory for this frequency.
    levels : str, default ``"single"``
        Level type.
    max_workers : int, default 5
        Years of one request downloaded at a time.
    dry_run : bool, default False
        Only report what would be downloaded.

    Returns
    -------
    list of Job
        The plan.

    Raises
    ------
    RuntimeError
        If any request failed, once all the others have finished.
    """
    dest = Path(dest).expanduser()
    jobs = plan(data_set, frequency, years, dest, levels)
    for job in jobs:
        print(
            f"{data_set} {frequency} {job.request.name:20s} {job.request.dataset:44s} "
            f"cached {_span(job.cached):12s} to download {_span(job.years)}"
        )
    todo = [job for job in jobs if job.years]
    if dry_run or not todo:
        return jobs

    from pism_terra.download import (  # pylint: disable=import-outside-toplevel
        _cds_download_years,
        _DatastoresClient,
    )

    def run(job: Job) -> list[Path]:
        """
        Download the years of one job.

        Parameters
        ----------
        job : Job
            The job.

        Returns
        -------
        list of pathlib.Path
            The files.
        """
        folder = job.request.folder(dest)
        folder.mkdir(parents=True, exist_ok=True)
        if job.request.static:
            # One retrieve: the shared helper adds a ``year``, which
            # ERA5-Land's time-invariant geopotential does not take.
            target = job.request.path(dest, STATIC_YEAR)
            part = target.with_name(target.name + ".part")
            _DatastoresClient(progress=False).retrieve(job.request.dataset, dict(job.request.body), str(part))
            part.rename(target)
            return [target]
        return _cds_download_years(
            _DatastoresClient(progress=False),
            job.request.dataset,
            dict(job.request.body),
            [str(y) for y in job.years],
            folder,
            max_workers=max_workers,
            desc=f"{data_set} {job.request.name}",
        )

    failed = {}
    with ThreadPoolExecutor(max_workers=len(todo)) as pool:
        futures = {job.request.name: pool.submit(run, job) for job in todo}
        for name, future in futures.items():
            try:
                future.result()
            except Exception as error:  # pylint: disable=broad-exception-caught
                failed[name] = str(error)
    if failed:
        raise RuntimeError(
            f"{data_set} {frequency}: {len(failed)} request(s) failed: "
            + "; ".join(f"{k}: {v}" for k, v in failed.items())
            + ". The years that did arrive are kept, so running this again asks only for the rest."
        )
    return jobs


def _span(years: Sequence[int]) -> str:
    """
    Write a list of years compactly.

    Parameters
    ----------
    years : sequence of int
        Years.

    Returns
    -------
    str
        For example ``2000-2003,2005``, or ``-`` for none.
    """
    if not years:
        return "-"
    runs: list[list[int]] = []
    for y in sorted(set(years)):
        if runs and y == runs[-1][-1] + 1:
            runs[-1].append(y)
        else:
            runs.append([y])
    return ",".join(str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in runs)


# --------------------------------------------------------------------------- #
# Icechunk
# --------------------------------------------------------------------------- #


def _time_dim(ds: xr.Dataset) -> str:
    """
    Return the name of a CDS file's time dimension.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.

    Returns
    -------
    str
        ``"valid_time"`` (ERA5) or ``"time"`` (CARRA2).
    """
    for name in ("valid_time", "time"):
        if name in ds.dims:
            return name
    raise ValueError(f"no time dimension among {tuple(ds.dims)}")


def step_dates(ds: xr.Dataset, dating: str) -> pd.DatetimeIndex:
    """
    Return the day or month each step of a CDS file covers.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.
    dating : str
        One of :data:`DATINGS`.

    Returns
    -------
    pandas.DatetimeIndex
        Midnight of the day, or of the first of the month.
    """
    dim = _time_dim(ds)
    stamps = ds["valid_time"] if "valid_time" in ds.variables and ds["valid_time"].dims == (dim,) else ds[dim]
    times = pd.DatetimeIndex(stamps.values)
    if dating == "day":
        return times.floor("D")  # pylint: disable=no-member
    if dating == "previous_day":
        return times.floor("D") - pd.Timedelta(days=1)  # pylint: disable=no-member
    if dating == "month":
        return times.to_period("M").to_timestamp()
    if dating == "month_after_shift":
        return (times + pd.Timedelta(days=1)).to_period("M").to_timestamp()
    raise ValueError(f"dating {dating!r} is not one of {DATINGS}")


def time_axis(frequency: str, first_year: int, last_year: int) -> pd.DatetimeIndex:
    """
    Return a repository's time axis.

    Parameters
    ----------
    frequency : str
        ``"daily"`` or ``"monthly"``.
    first_year, last_year : int
        Years it spans, both whole.

    Returns
    -------
    pandas.DatetimeIndex
        Every day, or the first of every month.
    """
    return pd.date_range(f"{first_year}-01-01", f"{last_year}-12-31", freq="D" if frequency == "daily" else "MS")


def chunk_blocks(start: int, stop: int, chunk: int) -> Iterator[tuple[int, int]]:
    """
    Split a run of indices at chunk boundaries.

    Parameters
    ----------
    start, stop : int
        The run, ``stop`` excluded.
    chunk : int
        Chunk length.

    Yields
    ------
    tuple of int
        ``(a, b)`` within one chunk each.
    """
    a = start
    while a < stop:
        b = min(stop, (a // chunk + 1) * chunk)
        yield a, b
        a = b


def _horizontal(ds: xr.Dataset, data_set: str) -> xr.Dataset:
    """
    Put a CDS file on the grid the repository keeps.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.
    data_set : str
        One of :data:`DATA_SETS`.

    Returns
    -------
    xarray.Dataset
        CARRA2 on its first :data:`CARRA2_SIZE` rows and columns (snow fields
        come on 2880), with projected ``x`` and ``y``; ERA5 with latitudes increasing.
    """
    if data_set == "carra2":
        ds = ds.isel(y=slice(0, CARRA2_SIZE), x=slice(0, CARRA2_SIZE))
        axis = CARRA2_ORIGIN + CARRA2_SPACING * np.arange(CARRA2_SIZE)
        return ds.assign_coords(x=("x", axis), y=("y", axis))
    return ds.sortby("latitude")


def _crs_attributes(data_set: str) -> dict[str, Any]:
    """
    Return the attributes of the grid-mapping variable.

    Parameters
    ----------
    data_set : str
        One of :data:`DATA_SETS`.

    Returns
    -------
    dict
        CF grid mapping, with ``crs_wkt`` and ``spatial_ref`` for rioxarray and GDAL.
    """
    from pyproj import CRS  # pylint: disable=import-outside-toplevel

    if data_set == "carra2":
        from pism_terra.glacier.climate import (  # pylint: disable=import-outside-toplevel
            CARRA2_PROJ,
        )

        crs = CRS.from_proj4(CARRA2_PROJ)
    else:
        crs = CRS.from_epsg(4326)
    attrs = crs.to_cf()
    attrs["spatial_ref"] = attrs["crs_wkt"]
    return attrs


def _field_attributes(da: xr.DataArray) -> dict[str, Any]:
    """
    Pick a field's attributes worth keeping.

    Parameters
    ----------
    da : xarray.DataArray
        A field of a CDS file.

    Returns
    -------
    dict
        Units, names and the GRIB step type.
    """
    keep = ("units", "long_name", "standard_name", "cell_methods", "GRIB_stepType", "GRIB_paramId")
    out = {}
    for key in keep:
        if key in da.attrs:
            value = da.attrs[key]
            out[key] = value.item() if isinstance(value, np.generic) else value
    return out


class Store:
    """
    One frequency of a data set in an Icechunk repository.

    Parameters
    ----------
    session : icechunk.Session
        A writable session.
    data_set : str
        One of :data:`DATA_SETS`.
    frequency : str
        ``"daily"`` or ``"monthly"``; also the group's name.
    first_year : int
        Start of the time axis, used only when the group is created.
    time_chunk : int
        Time steps per chunk, used only when a field is created.
    space_chunk : int
        Cells per horizontal chunk side, likewise.
    """

    def __init__(self, session: Any, data_set: str, frequency: str, first_year: int, time_chunk: int, space_chunk: int):
        """
        Open or create the group.

        Parameters
        ----------
        session : icechunk.Session
            A writable session.
        data_set : str
            One of :data:`DATA_SETS`.
        frequency : str
            ``"daily"`` or ``"monthly"``.
        first_year : int
            Start of the time axis of a new group.
        time_chunk : int
            Time steps per chunk.
        space_chunk : int
            Cells per horizontal chunk side.
        """
        import zarr  # pylint: disable=import-outside-toplevel

        self.data_set = data_set
        self.frequency = frequency
        self.time_chunk = time_chunk
        self.space_chunk = space_chunk
        self.root = zarr.open_group(session.store, mode="a")
        self.group = self.root.require_group(frequency)
        self.dims = ("y", "x") if data_set == "carra2" else ("latitude", "longitude")
        if "time" in self.group:
            self.start = pd.Timestamp(self.group["time"].attrs["units"].split("since", 1)[1].strip())
        else:
            self.start = pd.Timestamp(f"{first_year}-01-01")

    @property
    def axis(self) -> pd.DatetimeIndex:
        """
        Return the time axis as it stands.

        Returns
        -------
        pandas.DatetimeIndex
            Empty before the first field is written.
        """
        if "time" not in self.group:
            return pd.DatetimeIndex([])
        days = self.group["time"][:]
        return pd.DatetimeIndex(self.start + pd.to_timedelta(days, unit="D"))

    def _create_grid(self, ds: xr.Dataset) -> None:
        """
        Write the horizontal coordinates and the grid mapping.

        Parameters
        ----------
        ds : xarray.Dataset
            A CDS file, on the repository's grid.
        """
        group = self.group
        for dim in self.dims:
            values = ds[dim].values.astype("float64")
            attrs = (
                {"units": "m", "standard_name": f"projection_{dim}_coordinate", "axis": dim.upper()}
                if self.data_set == "carra2"
                else {
                    "units": "degrees_north" if dim == "latitude" else "degrees_east",
                    "standard_name": dim,
                    "axis": "Y" if dim == "latitude" else "X",
                }
            )
            array = group.create_array(
                dim, shape=values.shape, chunks=values.shape, dtype="float64", dimension_names=[dim], attributes=attrs
            )
            array[:] = values
        if self.data_set == "carra2":
            for name, units in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
                values = ds[name].values.astype("float64")
                array = group.create_array(
                    name,
                    shape=values.shape,
                    chunks=(self.space_chunk * 4, self.space_chunk * 4),
                    dtype="float64",
                    dimension_names=list(self.dims),
                    attributes={"units": units, "standard_name": name},
                )
                array[:] = values
        crs = group.create_array(
            GRID_MAPPING, shape=(), dtype="int32", dimension_names=[], attributes=_crs_attributes(self.data_set)
        )
        crs[()] = 0
        group.attrs.update(
            {
                "Conventions": "CF-1.8",
                "data_set": self.data_set,
                "frequency": self.frequency,
                "title": f"{self.data_set} {self.frequency} single-level fields",
                "source": "Copernicus Climate Data Store",
            }
        )

    def check_grid(self, ds: xr.Dataset) -> None:
        """
        Make sure a file is on the repository's grid, writing the grid if there is none.

        Parameters
        ----------
        ds : xarray.Dataset
            A CDS file, on the repository's grid.

        Raises
        ------
        ValueError
            If the grid differs.
        """
        if self.dims[0] not in self.group:
            self._create_grid(ds)
            return
        for dim in self.dims:
            have = self.group[dim][:]
            new = ds[dim].values
            if have.shape != new.shape or not np.allclose(have, new, atol=1e-6):
                raise ValueError(
                    f"{self.data_set} {self.frequency}: {dim} of the file ({new.size} values from {new[0]} to "
                    f"{new[-1]}) differs from the repository's ({have.size} from {have[0]} to {have[-1]})"
                )

    def cover(self, dates: pd.DatetimeIndex) -> None:
        """
        Make the time axis reach the end of the year of the last date.

        Parameters
        ----------
        dates : pandas.DatetimeIndex
            Dates about to be written.

        Raises
        ------
        ValueError
            If a date is before the start of the axis.
        """
        if dates.min() < self.start:
            raise ValueError(
                f"{self.data_set} {self.frequency}: {dates.min():%Y-%m-%d} is before the repository's time axis, "
                f"which starts on {self.start:%Y-%m-%d}; it cannot be extended backwards"
            )
        axis = self.axis
        wanted = time_axis(self.frequency, self.start.year, int(dates.max().year))
        if len(axis) >= len(wanted):
            return
        days = (wanted - self.start).days.to_numpy().astype("int32")
        if "time" not in self.group:
            self.group.create_array(
                "time",
                shape=days.shape,
                chunks=(4096,),
                dtype="int32",
                dimension_names=["time"],
                attributes={
                    "units": f"days since {self.start:%Y-%m-%d}",
                    "calendar": "proleptic_gregorian",
                    "standard_name": "time",
                    "axis": "T",
                },
            )
        for _, array in self.group.arrays():
            if array.metadata.dimension_names and array.metadata.dimension_names[0] == "time":
                array.resize((len(wanted),) + array.shape[1:])
        self.group["time"][:] = days

    def field(self, name: str, source: xr.DataArray, request: Request) -> Any:
        """
        Return a field's array, creating it empty if it is not there.

        Parameters
        ----------
        name : str
            Field name.
        source : xarray.DataArray
            The field in a CDS file, for its attributes.
        request : Request
            Where it comes from.

        Returns
        -------
        zarr.Array
            Float32, NaN where nothing has been written.
        """
        if name in self.group:
            return self.group[name]
        shape = (len(self.axis),) + tuple(self.group[d].shape[0] for d in self.dims)
        attrs = {
            **_field_attributes(source),
            "grid_mapping": GRID_MAPPING,
            "cds_dataset": request.dataset,
            "cds_request": json.dumps(request.body, sort_keys=True),
            "years": [],
        }
        # Listed so that xarray reads the grid mapping (and CARRA2's 2-D
        # latitudes and longitudes) as coordinates, as rioxarray writes them.
        attrs["coordinates"] = f"latitude longitude {GRID_MAPPING}" if self.data_set == "carra2" else GRID_MAPPING
        return self.group.create_array(
            name,
            shape=shape,
            chunks=(self.time_chunk, min(self.space_chunk, shape[1]), min(self.space_chunk, shape[2])),
            dtype="float32",
            fill_value=np.nan,
            dimension_names=["time", *self.dims],
            attributes=attrs,
        )

    def write_static(self, name: str, da: xr.DataArray, request: Request) -> None:
        """
        Write a field without time, replacing it if it is there.

        Parameters
        ----------
        name : str
            Field name.
        da : xarray.DataArray
            The field, on the horizontal grid.
        request : Request
            Where it comes from.
        """
        if name in self.group:
            del self.group[name]
        shape = tuple(self.group[d].shape[0] for d in self.dims)
        attrs = {
            **_field_attributes(da),
            "grid_mapping": GRID_MAPPING,
            "cds_dataset": request.dataset,
            "cds_request": json.dumps(request.body, sort_keys=True),
            "coordinates": f"latitude longitude {GRID_MAPPING}" if self.data_set == "carra2" else GRID_MAPPING,
        }
        array = self.group.create_array(
            name,
            shape=shape,
            chunks=tuple(min(self.space_chunk, n) for n in shape),
            dtype="float32",
            fill_value=np.nan,
            dimension_names=list(self.dims),
            attributes=attrs,
        )
        array[:] = da.transpose(*self.dims).values.astype("float32")

    def write(self, name: str, da: xr.DataArray, dates: pd.DatetimeIndex, progress: Any = None) -> None:
        """
        Write consecutive steps of a field into their slots.

        The steps are written a chunk of time and a band of chunk rows at a
        time, the band as tall as :data:`WRITE_BYTES` allows, so memory stays
        bounded whatever the grid.

        Parameters
        ----------
        name : str
            Field name; the array must exist.
        da : xarray.DataArray
            The steps, along its first dimension.
        dates : pandas.DatetimeIndex
            The day or month of each step.
        progress : tqdm.tqdm, optional
            Bar advanced by one per block written; its total is set here.
        """
        index = self.axis.get_indexer(dates)
        if (index < 0).any():
            raise ValueError(f"{name}: dates not on the time axis: {list(dates[index < 0][:3])}")
        start = int(index[0])
        if not np.array_equal(index, np.arange(start, start + len(index))):
            raise ValueError(f"{name}: the steps are not consecutive")
        array = self.group[name]
        da = da.transpose(da.dims[0], *self.dims)
        rows, columns = array.shape[1], array.shape[2]
        row_chunk = array.chunks[1]
        band = max(row_chunk, WRITE_BYTES // (4 * self.time_chunk * columns) // row_chunk * row_chunk)
        blocks = list(chunk_blocks(start, start + len(index), self.time_chunk))
        if progress is not None:
            progress.reset(total=len(blocks) * -(-rows // band))
            progress.set_description(name)
        for a, b in blocks:
            for r0 in range(0, rows, band):
                r1 = min(rows, r0 + band)
                values = da.isel({da.dims[0]: slice(a - start, b - start), self.dims[0]: slice(r0, r1)}).values
                array[a:b, r0:r1] = values.astype("float32")
                if progress is not None:
                    progress.update()


def _fields(ds: xr.Dataset, request: Request, dims: Sequence[str]) -> list[str]:
    """
    Return the fields of a CDS file to copy.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.
    request : Request
        Its request.
    dims : sequence of str
        Horizontal dimensions.

    Returns
    -------
    list of str
        Time-varying fields on the horizontal grid, limited to ``request.keep``.
    """
    dim = _time_dim(ds)
    names = [n for n, v in ds.data_vars.items() if dim in v.dims and set(dims) <= set(v.dims) and v.ndim == 3]
    if request.keep is not None:
        missing = [k for k in request.keep if k not in names]
        if missing:
            raise ValueError(f"{request.name}: fields {missing} not found; the file has {names}")
        names = list(request.keep)
    return names


def _static_field(path: Path, request: Request, data_set: str) -> tuple[xr.Dataset, str, xr.DataArray]:
    """
    Read the orography from a static file.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    request : Request
        Its request.
    data_set : str
        One of :data:`DATA_SETS`.

    Returns
    -------
    tuple
        The file on the repository's grid, without time; the field's name
        in the repository, ``orog``; and the field in metres. ERA5's
        geopotential is divided by :data:`GRAVITY`.
    """
    ds = _horizontal(xr.open_dataset(path, decode_timedelta=True), data_set)
    for dim in ("valid_time", "time"):
        if dim in ds.dims:
            ds = ds.isel({dim: 0})
    (source,) = request.keep or ("orog",)
    if source not in ds:
        raise ValueError(f"{request.name}: field {source!r} not found in {path}; it has {list(ds.data_vars)}")
    da = ds[source]
    if source == "z":
        attrs = _field_attributes(da)
        da = da / GRAVITY
        da.attrs = {
            **attrs,
            "units": "m",
            "standard_name": "surface_altitude",
            "long_name": f"Surface geopotential divided by {GRAVITY} m s-2",
        }
    return ds, "orog", da


def _year_sources(request: Request, source: Path, year: int) -> list[Path]:
    """
    Return the files a year of a request is read from.

    Parameters
    ----------
    request : Request
        The request.
    source : pathlib.Path
        The data set's directory for this frequency.
    year : int
        The year.

    Returns
    -------
    list of pathlib.Path
        The year's file, and for a ``previous_day`` request the file holding
        the first day of the next year.

    Raises
    ------
    FileNotFoundError
        If one of them is missing.
    """
    paths = [request.path(source, year)]
    edge = request.edge
    if edge is not None:
        after = request.path(source, year + 1)
        paths.append(after if after.exists() else edge.path(source, year + 1))
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{request.name} {year}: missing {', '.join(str(p) for p in missing)}; download it with pism-download"
        )
    return paths


def _expected_steps(frequency: str, year: int) -> int:
    """
    Count the steps of a whole year.

    Parameters
    ----------
    frequency : str
        ``"daily"`` or ``"monthly"``.
    year : int
        The year.

    Returns
    -------
    int
        Days or 12.
    """
    return (366 if calendar.isleap(year) else 365) if frequency == "daily" else 12


def open_repository(path: Path | str) -> Any:
    """
    Open a local Icechunk repository, creating it if there is none.

    Parameters
    ----------
    path : pathlib.Path or str
        Directory of the repository.

    Returns
    -------
    icechunk.Repository
        The repository.
    """
    import icechunk  # pylint: disable=import-outside-toplevel

    return icechunk.Repository.open_or_create(icechunk.local_filesystem_storage(str(Path(path).expanduser())))


def ingest(
    data_set: str,
    frequency: str,
    years: Sequence[int],
    source: Path | str,
    repository: Path | str,
    levels: str = "single",
    first_year: int = FIRST_YEAR,
    time_chunk: int | None = None,
    space_chunk: int = SPACE_CHUNK,
    overwrite: bool = False,
    allow_partial: bool = False,
    progress: bool = False,
) -> dict[str, list[str]]:
    """
    Copy years of downloaded files into an Icechunk repository.

    Parameters
    ----------
    data_set : str
        One of :data:`DATA_SETS`.
    frequency : str
        ``"daily"`` or ``"monthly"``.
    years : sequence of int
        Years to copy.
    source : pathlib.Path or str
        The data set's directory for this frequency, as given to :func:`download`.
    repository : pathlib.Path or str
        Directory of the Icechunk repository; created if it does not exist.
    levels : str, default ``"single"``
        Level type.
    first_year : int, default :data:`FIRST_YEAR`
        Start of the time axis, if the group is new.
    time_chunk : int, optional
        Time steps per chunk of a new field; :data:`TIME_CHUNKS` by default.
    space_chunk : int, default :data:`SPACE_CHUNK`
        Cells per horizontal chunk side of a new field.
    overwrite : bool, default False
        Copy years a field already holds again.
    allow_partial : bool, default False
        Accept a year that is not whole (CARRA2 begins in autumn 1985).
    progress : bool, default False
        Show a bar over (request, year) pairs and one over the blocks of the
        field being written.

    Returns
    -------
    dict
        ``written`` and ``skipped``, as ``"<request> <year>"``, or the
        request's name alone for the orography. The orography is copied
        once, as ``orog`` in metres without a time dimension, from
        ``<source>/../static``; it is copied first, so a missing file stops
        the run before anything is written.
    """
    source = Path(source).expanduser()
    repo = open_repository(repository)
    chunk = time_chunk or TIME_CHUNKS[frequency]
    result: dict[str, list[str]] = {"written": [], "skipped": []}
    todo = [(request, year) for request in requests(data_set, frequency, levels) for year in years]
    # A static field is copied once, not once per year.
    todo = [(r, y) for r, y in todo if not r.static or y == years[0]]
    outer = tqdm(total=len(todo), desc=f"{data_set} {frequency}", unit="yr", disable=not progress)
    inner = tqdm(desc="blocks", unit="block", leave=False, disable=not progress)
    with outer, inner:
        for request, year in todo:
            session = repo.writable_session("main")
            store = Store(session, data_set, frequency, first_year, chunk, space_chunk)
            if request.static:
                outer.set_postfix_str(request.name)
                path = request.path(source, STATIC_YEAR)
                if not path.exists():
                    raise FileNotFoundError(f"{request.name}: missing {path}; download it with pism-download")
                if "orog" in store.group and not overwrite:
                    result["skipped"].append(request.name)
                else:
                    ds, name, da = _static_field(path, request, data_set)
                    store.check_grid(ds)
                    store.write_static(name, da, request)
                    ds.close()
                    session.commit(f"{data_set} {frequency}: {request.name} ({name})")
                    result["written"].append(request.name)
                outer.update()
                continue
            label = f"{request.name} {year}"
            outer.set_postfix_str(label)
            done = [
                n for n in (request.keep or []) if n in store.group and year in store.group[n].attrs.get("years", [])
            ]
            if request.keep is not None and len(done) == len(request.keep) and not overwrite:
                result["skipped"].append(label)
                outer.update()
                continue
            parts = []
            # Opened with dask: concatenating, selecting the year and reading
            # a band stay lazy, where plain lazy arrays would be loaded whole
            # by ``xr.concat`` (a CARRA2 year is 12 GB per field).
            for path in _year_sources(request, source, year):
                ds = _horizontal(xr.open_dataset(path, decode_timedelta=True, chunks={}), data_set)
                dim = _time_dim(ds)
                dates = step_dates(ds, request.dating)
                ds = ds.assign_coords({dim: dates})
                if dim != "time":
                    ds = ds.rename({dim: "time"})
                parts.append(ds)
            names = _fields(parts[0], request, store.dims)
            if request.keep is None and not overwrite:
                if names and all(n in store.group and year in store.group[n].attrs.get("years", []) for n in names):
                    result["skipped"].append(label)
                    outer.update()
                    continue
            year_ds = xr.concat([p[names] for p in parts], dim="time", data_vars="all", join="exact")
            year_ds = year_ds.sel(time=year_ds["time"].dt.year == year)
            dates = pd.DatetimeIndex(year_ds["time"].values)
            if dates.has_duplicates or not dates.is_monotonic_increasing:
                raise ValueError(f"{label}: steps are repeated or out of order")
            expected = _expected_steps(frequency, year)
            if len(dates) != expected and not allow_partial:
                raise ValueError(
                    f"{label}: {len(dates)} steps instead of {expected}; pass --allow-partial to copy them anyway"
                )
            store.check_grid(parts[0])
            store.cover(dates)
            for name in names:
                array = store.field(name, parts[0][name], request)
                store.write(name, year_ds[name], dates, inner)
                covered = sorted(set(array.attrs.get("years", [])) | {year})
                array.attrs["years"] = covered
            for part in parts:
                part.close()
            session.commit(f"{data_set} {frequency}: {request.name} {year} ({', '.join(names)})")
            result["written"].append(label)
            logger.debug("%s %s: %s written", data_set, frequency, label)
            outer.update()
    return result


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add the arguments both commands take.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add to.
    """
    parser.add_argument("--data-set", required=True, choices=DATA_SETS)
    parser.add_argument("--levels", default="single", choices=LEVELS)
    parser.add_argument("--temporal-resolution", required=True, choices=FREQUENCIES, dest="frequency")
    parser.add_argument(
        "--years", required=True, nargs=2, type=int, metavar=("FIRST", "LAST"), help="Years, both included."
    )


def _years(pair: Sequence[int]) -> list[int]:
    """
    Expand a FIRST LAST pair.

    Parameters
    ----------
    pair : sequence of int
        First and last year.

    Returns
    -------
    list of int
        Every year from first to last.
    """
    first, last = pair
    if last < first:
        raise SystemExit(f"--years: {last} is before {first}")
    return list(range(first, last + 1))


def download_cli(argv: Sequence[str] | None = None) -> None:
    """
    Run ``pism-download``.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(
        prog="pism-download",
        description="Download single-level 2 m temperature, precipitation and snowfall from the CDS, one file per "
        "request and year, and the orography, one file in a static folder beside DEST. Daily CARRA2 also has the "
        "fields of a surface energy balance: 10 m wind speed, 2 m relative and specific humidity, surface pressure, "
        "skin temperature, incoming longwave radiation, and the sensible and latent heat fluxes. Files already on "
        "disk are not downloaded again.",
    )
    _common_arguments(parser)
    parser.add_argument("--max-workers", type=int, default=5, help="Years of one request downloaded at a time.")
    parser.add_argument("--dry-run", action="store_true", help="Only list what would be downloaded.")
    parser.add_argument("dest", type=Path, help="Directory for this data set and frequency, e.g. .../era5/daily")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    download(
        args.data_set,
        args.frequency,
        _years(args.years),
        args.dest,
        levels=args.levels,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
    )


def ingest_cli(argv: Sequence[str] | None = None) -> None:
    """
    Run ``pism-icechunk-ingest``.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(
        prog="pism-icechunk-ingest",
        description="Copy years of files downloaded by pism-download into an Icechunk repository, one group per "
        "temporal resolution and one commit per request and year. Years can be added in any order.",
    )
    _common_arguments(parser)
    parser.add_argument("--first-year", type=int, default=FIRST_YEAR, help="Start of a new repository's time axis.")
    parser.add_argument("--time-chunk", type=int, default=None, help="Time steps per chunk of a new field.")
    parser.add_argument("--space-chunk", type=int, default=SPACE_CHUNK, help="Cells per horizontal chunk side.")
    parser.add_argument("--overwrite", action="store_true", help="Copy years the repository already holds again.")
    parser.add_argument("--allow-partial", action="store_true", help="Accept years that are not whole.")
    parser.add_argument("source", type=Path, help="Directory given to pism-download.")
    parser.add_argument("repository", type=Path, help="Icechunk repository, e.g. era5.icechunk")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = ingest(
        args.data_set,
        args.frequency,
        _years(args.years),
        args.source,
        args.repository,
        levels=args.levels,
        first_year=args.first_year,
        time_chunk=args.time_chunk,
        space_chunk=args.space_chunk,
        overwrite=args.overwrite,
        allow_partial=args.allow_partial,
        progress=True,
    )
    print(f"{len(result['written'])} written, {len(result['skipped'])} already there")
