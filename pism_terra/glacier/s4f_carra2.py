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
Daily CARRA2 forcing for one RGI7 glacier complex, on CARRA2's own grid.

``pism-s4f-carra2`` takes an RGI7 id, finds the outline, and downloads the
daily CARRA2 means (CDS dataset ``reanalysis-pan-carra-means``) over the
outline's bounding box: air temperature and geopotential on the twelve
pressure levels from 1000 to 500 hPa, the 2 m air temperature, snow depth, snow depth water
equivalent, snow-on-ice total depth, total precipitation, surface runoff, and the net and downward
surface shortwave radiation. The geopotential is converted to the geometric height
of each pressure level the way :mod:`pism_terra.glacier.climate` converts
ERA5's geopotential, so a temperature profile can be read at a site's
elevation. The daily means carry no surface geopotential, so the static
orography is fetched from ``reanalysis-pan-carra`` for one analysis time
and stored as a 2-D surface elevation. The result is one Zarr store per
glacier.

Two things set this apart from the monthly, whole-domain store that
:func:`pism_terra.glacier.climate.prepare_carra2` builds.

**No reprojection.** The store stays on CARRA2's polar-stereographic grid.
CDS delivers the file without projected coordinates -- only the 2-D
latitude/longitude of each cell -- so the ``x``/``y`` axes are rebuilt by
projecting those back onto :data:`CARRA2_PROJ` and snapping to the 2.5 km
lattice. Snapping is checked, not assumed: a cell that lands more
than a few metres off the lattice means the projection or the file is not
what this module expects, and it raises rather than write a subtly shifted
grid.

**The whole domain is downloaded, once.** CDS accepts an ``area`` for this
dataset but returns the full pan-Arctic grid regardless (checked: a 3-degree
box came back as 2869 x 2869 cells). So no area is requested, the per-year
files are cached once and shared by every glacier, and the outline's box is
cut out locally. The first glacier pays for the download; the next ones are
a local clip.

**A vertical axis.** Temperature carries a ``pressure_level`` dimension,
ordered from 1000 hPa up, encoded with CF ``positive = "down"`` so that
tools which read the axis direction get it right.

Time is daily, stamped at the start of each day with ``time_bounds``
spanning it, and ``time`` and ``time_bounds`` are written with one shared
encoding -- xarray otherwise picks their units independently.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import multiprocessing
import re
import shutil
import warnings
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rioxarray  # noqa: F401  pylint: disable=unused-import
import shapely
import xarray as xr
from pyproj import CRS, Transformer
from tqdm.auto import tqdm

from pism_terra.download import carra_download_request
from pism_terra.glacier.climate import CARRA2_PROJ, write_zarr_in_bands
from pism_terra.glacier.rgi import prepare_rgi_region
from pism_terra.log import setup_logging
from pism_terra.ntasks_option import add_ntasks_argument
from pism_terra.vector import get_glacier_from_rgi_id

# The store is consolidated on purpose (consumers open it with
# consolidated=True); zarr warns about that on every write. Set at import so
# the spawned clip_files workers inherit it too.
warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part", category=UserWarning)

logger = logging.getLogger(__name__)

#: CDS dataset holding the daily and monthly CARRA2 means.
DATASET = "reanalysis-pan-carra-means"

#: CDS dataset holding the 3-hourly analyses, and with them the static
#: orography the means dataset lacks.
OROGRAPHY_DATASET = "reanalysis-pan-carra"

#: Which request goes to which dataset; the daily means unless listed.
REQUEST_DATASETS = {"orography": OROGRAPHY_DATASET}

#: Years the dataset spans, per its CDS form.
FIRST_YEAR = 1985
LAST_YEAR = 2025

#: Pressure levels of the temperature and geopotential profiles, hPa, bottom
#: up: every level CDS offers for the daily means from 1000 to 500 hPa. Five
#: alone leave a site high on a glacier with a single level above CARRA2's
#: terrain, too few to fit a lapse rate through real air.
PRESSURE_LEVELS = (1000, 950, 925, 900, 875, 850, 825, 800, 750, 700, 600, 500)

#: How the levels are split into requests, by request-name suffix. The CDS
#: cache is keyed on the request, so the five levels first downloaded keep
#: their own unchanged request and are reused; the rest come in a second one.
LEVEL_REQUESTS = {"": (1000, 900, 800, 750, 500), "_extra": (950, 925, 875, 850, 825, 700, 600)}

#: Names CDS has used for the pressure axis.
VERTICAL_NAMES = ("isobaricInhPa", "pressure_level", "level", "plev")

#: Grid spacing and origin of the CARRA2 lattice, metres, from
#: ``pism_terra/grids/carra2.txt``.
GRID_SPACING = 2500.0
GRID_ORIGIN = -3585000.0
#: Cells along each axis of the CARRA2 domain, from the same file.
GRID_SIZE = 2869

#: How far a reprojected cell centre may sit from the lattice before the
#: grid is declared not to be CARRA2's. A few metres of float noise is
#: normal; hundreds means the wrong projection.
SNAP_TOLERANCE = 25.0

#: Standard gravity, m s^-2, turning geopotential into geometric height; the
#: same constant :mod:`pism_terra.glacier.climate` uses for ERA5.
STANDARD_GRAVITY = 9.80665

#: Margin added around the outline's bounding box, kilometres. CARRA2 cells
#: are 2.5 km; a glacier's forcing needs the cells around it, not just the
#: ones it covers.
DEFAULT_MARGIN_KM = 25.0

#: RGI7 region codes to the NSIDC regional-file names.
RGI7_REGIONS = {
    "01": "01_alaska",
    "02": "02_western_canada_usa",
    "03": "03_arctic_canada_north",
    "04": "04_arctic_canada_south",
    "05": "05_greenland_periphery",
    "06": "06_iceland",
    "07": "07_svalbard_jan_mayen",
    "08": "08_scandinavia",
    "09": "09_russian_arctic",
    "10": "10_asia_north",
    "11": "11_central_europe",
    "12": "12_caucasus_middle_east",
    "13": "13_asia_central",
    "14": "14_asia_south_west",
    "15": "15_asia_south_east",
    "16": "16_low_latitudes",
    "17": "17_southern_andes",
    "18": "18_new_zealand",
    "19": "19_subantarctic_antarctic_islands",
}

RGI_ID_PATTERN = re.compile(r"^RGI2000-v7\.0-([CG])-(\d{2})-\d+$")

MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS = [f"{d:02d}" for d in range(1, 32)]

#: Output names, and how each field is recognised in what CDS returns.
#: ECMWF short names are not stable across versions, so a field is matched
#: on its CF metadata first and its short name last.
FIELDS: dict[str, dict[str, Any]] = {
    "air_temp": {"standard_name": "air_temperature", "short": ("t", "temperature")},
    # Same standard name as the profile; the two never share a file, so the
    # match is unambiguous within the request that fetches it.
    "air_temp_2m": {"standard_name": "air_temperature", "short": ("t2m", "2t", "2m_temperature")},
    "snow_depth": {"standard_name": "lwe_thickness_of_surface_snow_amount", "short": ("sde", "sd", "snow_depth")},
    # Its own request, so ``sd`` here cannot be confused with the snow depth.
    "snow_depth_water_equivalent": {
        "standard_name": "surface_snow_amount",
        "short": ("sd", "swe", "snow_depth_water_equivalent"),
    },
    # No CF standard name; ecCodes calls it ``sitd`` (UERRA/CARRA local table).
    "snow_on_ice_total_depth": {"standard_name": None, "short": ("sitd", "snow_on_ice_total_depth")},
    "surface_runoff": {"standard_name": "surface_runoff_amount", "short": ("sro", "surfro", "surface_runoff")},
    "precipitation": {"standard_name": "precipitation_amount", "short": ("tp", "total_precipitation")},
    "surface_net_solar_radiation": {
        "standard_name": "surface_net_downward_shortwave_flux",
        "short": ("ssr", "surface_net_solar_radiation"),
    },
    "surface_solar_radiation_downwards": {
        "standard_name": "surface_downwelling_shortwave_flux_in_air",
        "short": ("ssrd", "surface_solar_radiation_downwards"),
    },
    "geopotential": {"standard_name": "geopotential", "short": ("z", "geopotential")},
    "orography": {"standard_name": "surface_altitude", "short": ("orog", "orography")},
}

TIME_ENCODING = {"dtype": "int64", "units": "hours since 1850-01-01 00:00:00", "calendar": "standard"}
# Every chunk holds a cell's whole record, while the downloads hold one year of
# the whole domain each, so writing the store is a rechunk of the entire
# record. It is written one row of chunks at a time to bound memory: a
# ten-year band of 64 rows is about 8 GB per pressure-level field, where
# writing the whole store at once ran a 123 GB machine out of memory.
ZARR_CHUNKS = {"time": -1, "pressure_level": -1, "y": 64, "x": 64}
# Concurrent processes for clip_files. Each holds one block of one file, a
# couple of GB for the pressure-level fields of an S4F-sized outline.
DEFAULT_CLIP_WORKERS = 8
# Days per read in clip_file when a file is not chunked along time.
CLIP_TIME_BLOCK = 32


def parse_rgi_id(rgi_id: str) -> tuple[str, str]:
    """
    Split an RGI7 id into its outline type and region code.

    Parameters
    ----------
    rgi_id : str
        E.g. ``"RGI2000-v7.0-C-01-12784"``.

    Returns
    -------
    tuple of str
        Outline type (``"C"`` or ``"G"``) and two-digit region code.

    Raises
    ------
    ValueError
        If the id is not an RGI7 id.
    """
    match = RGI_ID_PATTERN.match(rgi_id)
    if match is None:
        raise ValueError(f"not an RGI7 id: {rgi_id!r}")
    return match.group(1), match.group(2)


def load_outline(rgi_id: str, rgi_file: Path | str | None = None, cache_path: Path | str = ".") -> gpd.GeoDataFrame:
    """
    Find the outline of one RGI7 id.

    Parameters
    ----------
    rgi_id : str
        RGI7 id.
    rgi_file : Path or str or None, optional
        Outline file to look it up in. When None, the id's region is fetched
        from NSIDC and cached under ``cache_path``.
    cache_path : Path or str, optional
        Where the regional archive is cached.

    Returns
    -------
    geopandas.GeoDataFrame
        The single outline, in the file's CRS (RGI7 ships EPSG:4326).

    Raises
    ------
    ValueError
        If the id is not found.
    """
    if rgi_file is not None:
        # Push the id filter down into GDAL: a regional or global GeoPackage
        # is hundreds of MB, and reading all of it to keep one row takes
        # minutes with nothing on the console to show for it.
        outline = pyogrio.read_dataframe(rgi_file, where=f"rgi_id = '{rgi_id}'", use_arrow=False)
    else:
        outline_type, region = parse_rgi_id(rgi_id)
        regional = prepare_rgi_region(
            {"region": RGI7_REGIONS[region]},
            outline_type=outline_type,
            extract_path=Path(cache_path) / "rgi_archive",
            area_threshold=0.0,
        )
        outline = get_glacier_from_rgi_id(regional, rgi_id)
    if outline.empty:
        raise ValueError(f"RGI id not found: {rgi_id}")
    return outline


def area_from_outline(outline: gpd.GeoDataFrame, margin_km: float = DEFAULT_MARGIN_KM) -> list[float]:
    """
    CDS ``area`` -- ``[north, west, south, east]`` -- around an outline.

    Parameters
    ----------
    outline : geopandas.GeoDataFrame
        Outline in any CRS; converted to geographic coordinates.
    margin_km : float, optional
        Margin around the bounding box, kilometres.

    Returns
    -------
    list of float
        ``[north, west, south, east]`` in degrees, rounded outward to 0.01.
    """
    west, south, east, north = outline.to_crs("EPSG:4326").total_bounds
    lat_mid = np.deg2rad(0.5 * (south + north))
    dlat = margin_km / 111.2
    dlon = margin_km / (111.2 * max(np.cos(lat_mid), 0.05))
    return [
        float(min(np.ceil((north + dlat) * 100) / 100, 90.0)),
        float(np.floor((west - dlon) * 100) / 100),
        float(np.floor((south - dlat) * 100) / 100),
        float(np.ceil((east + dlon) * 100) / 100),
    ]


def bbox_from_outline(
    outline: gpd.GeoDataFrame, margin_km: float = DEFAULT_MARGIN_KM
) -> tuple[float, float, float, float]:
    """
    The outline's bounding box in CARRA2 metres, padded.

    Parameters
    ----------
    outline : geopandas.GeoDataFrame
        Outline in any CRS.
    margin_km : float, optional
        Margin on every side, kilometres.

    Returns
    -------
    tuple of float
        ``(x_min, x_max, y_min, y_max)``.
    """
    x_min, y_min, x_max, y_max = outline.to_crs(CRS.from_proj4(CARRA2_PROJ)).total_bounds
    pad = 1e3 * margin_km
    return float(x_min - pad), float(x_max + pad), float(y_min - pad), float(y_max + pad)


def build_requests(years: Iterable[int]) -> dict[str, dict[str, Any]]:
    """
    The CDS requests, one per product type the fields need.

    Analysis-based and forecast-based fields cannot share a request, and
    pressure-level fields cannot share one with single-level fields, so
    three requests it is. Fields added later -- the geopotential on the same
    pressure levels, the 2 m temperature, the snow depth water equivalent,
    the snow-on-ice total depth and the surface runoff -- each get a request of their own rather than join
    the one they could share, so that a cache downloaded before they were
    added stays valid. One more goes to :data:`OROGRAPHY_DATASET` for the
    static orography at a single analysis time (the first day of the first
    year at 00:00; the field does not change). Temperature and geopotential
    are each split over two requests by :data:`LEVEL_REQUESTS`, ``<name>``
    and ``<name>_extra``, for the same
    reason. The pressure levels go under ``level_location``: that is the
    key the pan-CARRA form uses, not ``pressure_level``. No ``area``: CDS
    ignores it for this dataset (the full grid comes back either way) and
    leaving it out lets every glacier share the same files.

    Parameters
    ----------
    years : iterable of int
        Years to request.

    Returns
    -------
    dict
        Request name to CDS request dict.
    """
    years = list(years)
    base = {
        "time_aggregation": "daily",
        "year": [str(y) for y in years],
        "month": MONTHS,
        "day": DAYS,
        "data_format": "netcdf",
    }
    profiles = {}
    for variable in ("temperature", "geopotential"):
        for suffix, levels in LEVEL_REQUESTS.items():
            profiles[f"{variable}{suffix}"] = {
                **base,
                "level_type": "pressure_levels",
                "product_type": "analysis_based",
                "variable": [variable],
                "level_location": [str(p) for p in levels],
            }
    return {
        **profiles,
        "snow": {
            **base,
            "level_type": "single_levels",
            "product_type": "analysis_based",
            "variable": ["snow_depth"],
        },
        "surface_temperature": {
            **base,
            "level_type": "single_levels",
            "product_type": "analysis_based",
            "variable": ["2m_temperature"],
        },
        "snow_water_equivalent": {
            **base,
            "level_type": "single_levels",
            "product_type": "analysis_based",
            "variable": ["snow_depth_water_equivalent"],
        },
        "snow_on_ice": {
            **base,
            "level_type": "single_levels",
            "product_type": "analysis_based",
            "variable": ["snow_on_ice_total_depth"],
        },
        "runoff": {
            **base,
            "level_type": "single_levels",
            "product_type": "forecast_based",
            "variable": ["surface_runoff"],
        },
        "forecast": {
            **base,
            "level_type": "single_levels",
            "product_type": "forecast_based",
            "variable": ["total_precipitation", "surface_net_solar_radiation", "surface_solar_radiation_downwards"],
        },
        "orography": {
            "level_type": "single_levels",
            "product_type": "analysis",
            "variable": ["orography"],
            "year": [str(years[0])],
            "month": [MONTHS[0]],
            "day": [DAYS[0]],
            "time": ["00:00"],
            "data_format": "netcdf",
        },
    }


def _find(ds: xr.Dataset, name: str) -> str:
    """
    Locate the source variable for one output field.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.
    name : str
        Key of :data:`FIELDS`.

    Returns
    -------
    str
        The source variable's name.

    Raises
    ------
    KeyError
        If nothing in the file matches.
    """
    spec = FIELDS[name]
    for var in ds.data_vars:
        attrs = ds[var].attrs
        if spec["standard_name"] is not None and attrs.get("standard_name") == spec["standard_name"]:
            return str(var)
    for var in ds.data_vars:
        attrs = ds[var].attrs
        candidates = {
            str(var).lower(),
            str(attrs.get("GRIB_shortName", "")).lower(),
            str(attrs.get("GRIB_cfVarName", "")).lower(),
        }
        if candidates & set(spec["short"]):
            return str(var)
    raise KeyError(f"no variable for {name!r} among {sorted(map(str, ds.data_vars))}")


def projected_axes(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Rebuild the CARRA2 ``x``/``y`` axes from a subset's 2-D latitude/longitude.

    CDS returns an ``area`` subset with only the cell centres' geographic
    coordinates. Projecting those onto CARRA2's own CRS recovers the
    projected coordinates; along a lattice row they must agree to float
    noise, and they must fall on the 2.5 km lattice. Both are checked.

    Parameters
    ----------
    lat, lon : numpy.ndarray
        2-D arrays of shape ``(ny, nx)``.

    Returns
    -------
    tuple of numpy.ndarray
        1-D ``x`` (length ``nx``) and ``y`` (length ``ny``), metres.

    Raises
    ------
    ValueError
        If the projected cells are not a rectilinear lattice with CARRA2's
        spacing and origin.
    """
    transformer = Transformer.from_crs("EPSG:4326", CRS.from_proj4(CARRA2_PROJ), always_xy=True)
    xx, yy = transformer.transform(np.asarray(lon, dtype="float64"), np.asarray(lat, dtype="float64"))
    x_spread = float(np.nanmax(np.nanstd(xx, axis=0)))
    y_spread = float(np.nanmax(np.nanstd(yy, axis=1)))
    if max(x_spread, y_spread) > SNAP_TOLERANCE:
        raise ValueError(
            f"projected cells do not form a rectilinear grid (spread {x_spread:.1f} m in x, {y_spread:.1f} m in y): "
            "is this really CARRA2 on its native projection?"
        )
    x = np.nanmean(xx, axis=0)
    y = np.nanmean(yy, axis=1)
    x_snapped = GRID_ORIGIN + np.round((x - GRID_ORIGIN) / GRID_SPACING) * GRID_SPACING
    y_snapped = GRID_ORIGIN + np.round((y - GRID_ORIGIN) / GRID_SPACING) * GRID_SPACING
    x_off = float(np.max(np.abs(x - x_snapped)))
    y_off = float(np.max(np.abs(y - y_snapped)))
    if max(x_off, y_off) > SNAP_TOLERANCE:
        raise ValueError(
            f"cells sit {x_off:.1f} m (x) / {y_off:.1f} m (y) off the CARRA2 lattice; "
            f"expected multiples of {GRID_SPACING:.0f} m from {GRID_ORIGIN:.0f} m"
        )
    return x_snapped, y_snapped


def _spatial_dims(ds: xr.Dataset) -> tuple[str, str, str, str]:
    """
    Find the latitude/longitude variables and the dims they span.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.

    Returns
    -------
    tuple of str
        ``(lat_name, lon_name, y_dim, x_dim)``.

    Raises
    ------
    ValueError
        If no 2-D latitude/longitude pair is present.
    """
    names = {str(v): v for v in list(ds.coords) + list(ds.data_vars)}
    lat = next((n for n in names if n.lower() in ("latitude", "lat")), None)
    lon = next((n for n in names if n.lower() in ("longitude", "lon")), None)
    if lat is None or lon is None or ds[lat].ndim != 2:
        raise ValueError(f"expected 2-D latitude/longitude in the CDS file, found {sorted(names)}")
    y_dim, x_dim = (str(d) for d in ds[lat].dims)
    return lat, lon, y_dim, x_dim


def _time_dim(ds: xr.Dataset, spatial: set[str], vertical: str | None = None) -> str | None:
    """
    Find the time dimension of a CDS file, whatever it is called this year.

    A static field requested for a single analysis time (the orography)
    comes back with ``time`` and ``valid_time`` as scalars, so it has no
    time dimension at all; that is reported as None rather than an error.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.
    spatial : set of str
        The two spatial dims.
    vertical : str or None, optional
        The vertical dim, if any.

    Returns
    -------
    str or None
        Its name, or None when the file has only the spatial (and vertical)
        dimensions.

    Raises
    ------
    ValueError
        If more than one remaining dimension could be time.
    """
    for candidate in ("time", "valid_time"):
        if candidate in ds.dims:
            return candidate
    rest = [str(d) for d in ds.dims if str(d) not in spatial and str(d) != vertical]
    if not rest:
        return None
    if len(rest) != 1:
        raise ValueError(f"cannot tell which of {rest} is time")
    return rest[0]


def _vertical_dim(ds: xr.Dataset) -> str | None:
    """
    Find the pressure axis of a CDS file, if it has one.

    A request may carry any subset of :data:`PRESSURE_LEVELS`, so the axis is
    recognised by its name or by its values being pressure levels, not by
    its length.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.

    Returns
    -------
    str or None
        The dimension's name, or None for a single-level file.
    """
    for dim in map(str, ds.dims):
        if dim in ("x", "y", "time", "valid_time"):
            continue
        if dim in VERTICAL_NAMES:
            return dim
        if dim in ds.coords:
            try:
                values = np.asarray(ds[dim].values, dtype="float64")
            except (TypeError, ValueError):
                continue
            if values.size and np.isin(values, PRESSURE_LEVELS).all():
                return dim
    return None


def normalize(ds: xr.Dataset, fields: Sequence[str], bbox: Sequence[float] | None = None) -> xr.Dataset:
    """
    Turn one CDS file into the store's layout.

    Renames the fields, rebuilds projected ``x``/``y``, cuts out ``bbox``,
    names the vertical dimension ``pressure_level`` and gives it CF
    attributes, and reduces time to daily stamps at 00:00.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file, times decoded.
    fields : sequence of str
        Keys of :data:`FIELDS` expected in it.
    bbox : sequence of float or None, optional
        ``(x_min, x_max, y_min, y_max)`` in CARRA2 metres to keep; the whole
        domain when None.

    Returns
    -------
    xarray.Dataset
        Fields on ``(time[, pressure_level], y, x)``.
    """
    lat, lon, y_dim, x_dim = _spatial_dims(ds)
    x, y = projected_axes(ds[lat].values, ds[lon].values)
    renamed = {_find(ds, name): name for name in fields}
    out = ds[list(renamed)].rename(renamed)
    if y_dim != "y" or x_dim != "x":
        out = out.rename({y_dim: "y", x_dim: "x"})
    out = out.assign_coords(
        x=(
            "x",
            x,
            {
                "standard_name": "projection_x_coordinate",
                "long_name": "x coordinate of projection",
                "units": "m",
                "axis": "X",
            },
        ),
        y=(
            "y",
            y,
            {
                "standard_name": "projection_y_coordinate",
                "long_name": "y coordinate of projection",
                "units": "m",
                "axis": "Y",
            },
        ),
        latitude=(
            ("y", "x"),
            np.asarray(ds[lat].values, dtype="float64"),
            {"standard_name": "latitude", "units": "degrees_north"},
        ),
        longitude=(
            ("y", "x"),
            np.asarray(ds[lon].values, dtype="float64"),
            {"standard_name": "longitude", "units": "degrees_east"},
        ),
    )

    if bbox is not None:
        # Before anything touches the data: the file is the whole domain and
        # the fields are still lazy, so this is the step that keeps memory
        # and the store small. The axes are ascending, so plain slices work.
        x_min, x_max, y_min, y_max = bbox
        out = out.sel(x=slice(x_min, x_max), y=slice(y_min, y_max))
        if out.sizes["x"] == 0 or out.sizes["y"] == 0:
            raise ValueError(f"bbox {bbox} selects no cells of the CARRA2 domain")

    vertical = _vertical_dim(out)
    time_dim = _time_dim(out, {"x", "y"}, vertical)
    if time_dim is not None and time_dim != "time":
        out = out.rename({time_dim: "time"})
    if vertical is not None:
        out = out.rename({vertical: "pressure_level"})
        levels = np.asarray(out["pressure_level"].values, dtype="float64")
        unknown = levels[~np.isin(levels, PRESSURE_LEVELS)]
        if unknown.size or np.unique(levels).size != levels.size:
            raise ValueError(f"pressure levels {levels} are not distinct levels of {PRESSURE_LEVELS}")
        out = out.assign_coords(pressure_level=("pressure_level", levels)).sortby("pressure_level", ascending=False)
        out["pressure_level"].attrs.update(
            {
                "standard_name": "air_pressure",
                "long_name": "pressure level",
                "units": "hPa",
                "positive": "down",
                "axis": "Z",
            }
        )

    if time_dim is not None:
        # Daily means are stamped by day; stamp them at 00:00 and drop
        # anything else. CDS files carry the forecast reference time as
        # ``time`` and the valid time beside it; the valid time is the day
        # the mean describes, which for a forecast-based field is not the
        # reference time.
        valid = ds["valid_time"] if "valid_time" in ds.coords else None
        source = valid if valid is not None and valid.dims == (time_dim,) else out["time"]
        stamps = np.asarray(source.values).astype("datetime64[D]").astype("datetime64[ns]")
        out = out.assign_coords(time=("time", stamps)).sortby("time")
        out = out.isel(time=~out.get_index("time").duplicated())
    # A static field keeps no time at all: its scalar ``time``/``valid_time``
    # go with the other leftovers, so it merges as a plain (y, x) field.
    out = out.drop_vars(
        [v for v in out.coords if v not in ("time", "pressure_level", "y", "x", "latitude", "longitude")]
    )
    for name in fields:
        leading = ["time"] if "time" in out[name].dims else []
        vertical_dims = ["pressure_level"] if "pressure_level" in out[name].dims else []
        out[name] = out[name].transpose(*leading, *vertical_dims, "y", "x")
    return out


def _bbox_slices(ds: xr.Dataset, bbox: Sequence[float]) -> dict[str, slice]:
    """
    Index ranges of a CDS file's own spatial dims that fall inside ``bbox``.

    Parameters
    ----------
    ds : xarray.Dataset
        A CDS file.
    bbox : sequence of float
        ``(x_min, x_max, y_min, y_max)`` in CARRA2 metres.

    Returns
    -------
    dict
        Spatial dim name to slice, inclusive of cells on the box's edges as
        the ``sel`` in :func:`normalize` is.

    Raises
    ------
    ValueError
        If the box selects no cell.
    """
    lat, lon, y_dim, x_dim = _spatial_dims(ds)
    x, y = projected_axes(ds[lat].values, ds[lon].values)
    x_min, x_max, y_min, y_max = bbox
    ix = slice(int(np.searchsorted(x, x_min, "left")), int(np.searchsorted(x, x_max, "right")))
    iy = slice(int(np.searchsorted(y, y_min, "left")), int(np.searchsorted(y, y_max, "right")))
    if ix.start >= ix.stop or iy.start >= iy.stop:
        raise ValueError(f"bbox {bbox} selects no cells of the CARRA2 domain")
    return {y_dim: iy, x_dim: ix}


def clip_file(path: Path | str, fields: Sequence[str], bbox: Sequence[float], dest: Path | str) -> Path:
    """
    Cut ``bbox`` out of one CDS file into a normalized Zarr store on local disk.

    The CDS files are deflated in chunks of a few dozen days by a few hundred
    cells, and decompression is serialized behind the HDF5 library's lock. Read
    lazily one 64-row band at a time, as :func:`write_store` would, every chunk
    is inflated once per band it overlaps -- on a network share that ran at
    40 MB/s. Here the file is read one block of its own time chunking at a
    time, so every chunk the box touches is inflated once, and
    :func:`clip_files` runs one process per file to get around the lock.

    Parameters
    ----------
    path : Path or str
        A CDS file.
    fields : sequence of str
        Keys of :data:`FIELDS` expected in it.
    bbox : sequence of float
        ``(x_min, x_max, y_min, y_max)`` in CARRA2 metres.
    dest : Path or str
        Store to create. It is written under a temporary name and renamed
        when complete, so an existing ``dest`` is always whole.

    Returns
    -------
    pathlib.Path
        ``dest``.
    """
    dest = Path(dest)
    if dest.exists():
        return dest
    partial = dest.with_name(dest.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    with xr.open_dataset(path, decode_timedelta=False) as ds:
        window = _bbox_slices(ds, bbox)
        vertical = _vertical_dim(ds)
        time_dim = _time_dim(ds, set(window), vertical)
        blocks: list[slice | None] = [None]
        if time_dim is not None:
            source = ds[_find(ds, fields[0])]
            chunksizes = source.encoding.get("chunksizes")
            step = int(chunksizes[source.dims.index(time_dim)]) if chunksizes else CLIP_TIME_BLOCK
            blocks = [slice(t, t + step) for t in range(0, ds.sizes[time_dim], step)]
        for block in blocks:
            selection = dict(window)
            if block is not None and time_dim is not None:
                selection[time_dim] = block
            part = normalize(ds.isel(selection).load(), fields)
            for var in part.variables.values():
                var.encoding = {}
            if block is not None and block.start > 0:
                part.to_zarr(partial, mode="a", append_dim="time", consolidated=False)
                continue
            encoding: dict[str, dict[str, Any]] = {}
            for name in fields:
                sizes = {**part[name].sizes, "y": 64}
                encoding[name] = {
                    "dtype": "float32",
                    "chunks": tuple(min(sizes[d], part.sizes[d]) for d in part[name].dims),
                }
            if "time" in part.dims:
                encoding["time"] = dict(TIME_ENCODING)
            part.to_zarr(partial, mode="w", consolidated=False, encoding=encoding)
    partial.rename(dest)
    return dest


def clip_files(
    files: dict[str, list[Path]],
    bbox: Sequence[float],
    work_path: Path | str,
    workers: int = DEFAULT_CLIP_WORKERS,
) -> dict[str, list[Path]]:
    """
    Clip every downloaded file to ``bbox`` on local disk, several at a time.

    Parameters
    ----------
    files : dict
        Request name to per-year files, as :func:`download` returns.
    bbox : sequence of float
        ``(x_min, x_max, y_min, y_max)`` in CARRA2 metres.
    work_path : Path or str
        Directory for the clipped stores; one already there from an earlier
        run with the same box is reused.
    workers : int, optional
        Concurrent processes.

    Returns
    -------
    dict
        Request name to the clipped stores, in the order of ``files``.
    """
    work_path = Path(work_path)
    work_path.mkdir(parents=True, exist_ok=True)
    jobs = {(name, path): work_path / f"{Path(path).stem}.zarr" for name, paths in files.items() for path in paths}
    # Spawned, not forked: the parent already runs zarr's and dask's threads,
    # and a fork of a threaded process can deadlock in the child.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [
            pool.submit(clip_file, path, REQUEST_FIELDS[name], bbox, dest)
            for (name, path), dest in jobs.items()
            if not dest.exists()  # clipped by an earlier run
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Clipping", unit="file"):
            future.result()
    return {name: [jobs[(name, path)] for path in paths] for name, paths in files.items()}


def _clip_path(work_path: Path | str, rgi_id: str, bbox: Sequence[float]) -> Path:
    """
    Name the directory of one outline's clipped files.

    Parameters
    ----------
    work_path : Path or str
        Local scratch directory.
    rgi_id : str
        RGI7 id.
    bbox : sequence of float
        The box the files are clipped to; a changed margin gets new files.

    Returns
    -------
    pathlib.Path
        ``<work_path>/clipped_<rgi_id>_<digest>``.
    """
    digest = hashlib.sha1(",".join(f"{v:.0f}" for v in bbox).encode()).hexdigest()[:8]
    return Path(work_path) / f"clipped_{rgi_id}_{digest}"


def add_time_bounds(ds: xr.Dataset) -> xr.Dataset:
    """
    Give daily stamps the day they cover.

    Parameters
    ----------
    ds : xarray.Dataset
        Daily data stamped at 00:00.

    Returns
    -------
    xarray.Dataset
        With ``time_bounds`` on ``(time, nv)`` and ``time`` pointing at it.
    """
    start = pd.DatetimeIndex(ds["time"].values)
    bounds = np.stack([start.values, (start + pd.Timedelta(days=1)).values], axis=1)
    ds["time_bounds"] = xr.DataArray(bounds, dims=("time", "nv"))
    ds["time"].attrs.update({"standard_name": "time", "long_name": "time", "axis": "T", "bounds": "time_bounds"})
    return ds


def download(
    years: Iterable[int],
    cache_path: Path | str,
    max_workers: int = 4,
    force_overwrite: bool = False,
) -> dict[str, list[Path]]:
    """
    Fetch the CDS requests :func:`build_requests` makes.

    Parameters
    ----------
    years : iterable of int
        Years to request.
    cache_path : Path or str
        Directory the per-year files are cached under. Not per glacier: the
        files are the whole domain, so every glacier shares them.
    max_workers : int, optional
        Concurrent CDS requests.
    force_overwrite : bool, optional
        Re-download even when the cache is complete.

    Returns
    -------
    dict
        Request name to the per-year files it produced.
    """
    cache_path = Path(cache_path)
    cache_path.mkdir(parents=True, exist_ok=True)
    files: dict[str, list[Path]] = {}
    for name, request in build_requests(years).items():
        dataset = REQUEST_DATASETS.get(name, DATASET)
        logger.info("CDS %s %s: %s %s", dataset, name, request["product_type"], request["variable"])
        files[name] = [
            Path(f)
            for f in carra_download_request(
                dataset,
                dict(request),
                file_path=cache_path / f"{name}.nc",
                max_workers=max_workers,
                force_overwrite=force_overwrite,
            )
        ]
    return files


REQUEST_FIELDS = {
    "temperature": ["air_temp"],
    "temperature_extra": ["air_temp"],
    "geopotential_extra": ["geopotential"],
    "snow": ["snow_depth"],
    "surface_temperature": ["air_temp_2m"],
    "snow_water_equivalent": ["snow_depth_water_equivalent"],
    "snow_on_ice": ["snow_on_ice_total_depth"],
    "runoff": ["surface_runoff"],
    "forecast": ["precipitation", "surface_net_solar_radiation", "surface_solar_radiation_downwards"],
    "geopotential": ["geopotential"],
    "orography": ["orography"],
}


def orography_to_static(ds: xr.Dataset) -> xr.Dataset:
    """
    Make ``orography`` a static 2-D field.

    The orography is requested for a single analysis time, so it arrives
    with a one-step time axis that the daily fields do not share; the step
    is dropped and the field given CF surface-altitude attributes, as
    :func:`pism_terra.glacier.climate.prepare_carra2` does.

    Parameters
    ----------
    ds : xarray.Dataset
        With ``orography`` on ``(time, y, x)`` in metres.

    Returns
    -------
    xarray.Dataset
        With ``orography`` on ``(y, x)`` and no time axis. Unchanged when
        there is no ``orography``.
    """
    if "orography" not in ds:
        return ds
    orography = ds["orography"]
    if "time" in orography.dims:
        orography = orography.isel(time=0, drop=True)
    orography.attrs = {"standard_name": "surface_altitude", "long_name": "surface altitude", "units": "m"}
    ds = ds.drop_vars("orography")
    if "time" in ds.coords and not any("time" in ds[v].dims for v in ds.data_vars):
        ds = ds.drop_vars("time")
    return ds.assign(orography=orography.transpose("y", "x"))


def geopotential_to_elevation(ds: xr.Dataset) -> xr.Dataset:
    """
    Replace ``geopotential`` by the geometric height of each pressure level.

    Divides by standard gravity, as :mod:`pism_terra.glacier.climate` does
    with ERA5's ``z``; the dimensions are kept, so the height varies by day
    and level.

    Parameters
    ----------
    ds : xarray.Dataset
        With ``geopotential`` in m^2 s^-2.

    Returns
    -------
    xarray.Dataset
        With ``geopotential_height`` in metres on the same dimensions and
        ``geopotential`` gone. Unchanged when there is no ``geopotential``.
    """
    if "geopotential" not in ds:
        return ds
    height = ds["geopotential"] / STANDARD_GRAVITY
    height.attrs = {
        "standard_name": "geopotential_height",
        "long_name": "height of the pressure level above sea level",
        "units": "m",
    }
    return ds.drop_vars("geopotential").assign(geopotential_height=height)


def _stack_levels(parts: list[xr.Dataset]) -> xr.Dataset:
    """
    Join parts of one profile that hold different pressure levels.

    Parameters
    ----------
    parts : list of xarray.Dataset
        Normalized parts with the same fields; a single part is returned as is.

    Returns
    -------
    xarray.Dataset
        One dataset on every level of the parts, bottom up.

    Raises
    ------
    ValueError
        If the parts have no pressure axis or share a level.
    """
    if len(parts) == 1:
        return parts[0]
    if any("pressure_level" not in part.dims for part in parts):
        raise ValueError("only pressure-level parts of one field can be stacked")
    stacked = xr.concat(
        parts, dim="pressure_level", data_vars="minimal", coords="minimal", compat="override", join="exact"
    )
    if stacked.get_index("pressure_level").has_duplicates:
        raise ValueError(f"pressure levels requested twice: {stacked['pressure_level'].values}")
    stacked = stacked.sortby("pressure_level", ascending=False)
    stacked["pressure_level"].attrs = dict(parts[0]["pressure_level"].attrs)
    return stacked


def outline_outside_domain(outline: gpd.GeoDataFrame) -> float:
    """
    Measure how much of an outline lies outside the CARRA2 domain.

    Parameters
    ----------
    outline : geopandas.GeoDataFrame
        Outline in any CRS.

    Returns
    -------
    float
        Fraction of the outline's area, 0 to 1, outside the domain's edge
        (the outer edge of its outermost cells).
    """
    half = GRID_SPACING / 2
    edge = GRID_ORIGIN + (GRID_SIZE - 1) * GRID_SPACING + half
    domain = shapely.box(GRID_ORIGIN - half, GRID_ORIGIN - half, edge, edge)
    shapes = outline.to_crs(CRS.from_proj4(CARRA2_PROJ)).geometry.make_valid()
    area = float(shapes.area.sum())
    if area == 0:
        return 0.0
    return float(1.0 - shapes.intersection(domain).area.sum() / area)


def _on_common_grid(parts: dict[str, xr.Dataset]) -> dict[str, xr.Dataset]:
    """
    Cut every part to the grid cells all of them share.

    CDS does not deliver every field on the same grid: the daily snow depth
    has come on 2880 x 2880 cells, eleven rows and columns past the 2869 x
    2869 of the others. Inside the domain they coincide, so where a clip
    reaches the edge the extra cells are dropped rather than left to break
    the merge.

    Parameters
    ----------
    parts : dict of str to xarray.Dataset
        Normalized parts on ``(…, y, x)``, by name.

    Returns
    -------
    dict of str to xarray.Dataset
        The parts on the shared ``y`` and ``x``.

    Raises
    ------
    ValueError
        If the parts share no cell.
    """
    x = functools.reduce(np.intersect1d, [part["x"].values for part in parts.values()])
    y = functools.reduce(np.intersect1d, [part["y"].values for part in parts.values()])
    if x.size == 0 or y.size == 0:
        raise ValueError("the downloaded files share no grid cell")
    common = {}
    for name, part in parts.items():
        if part.sizes["x"] != x.size or part.sizes["y"] != y.size:
            logger.warning(
                "%s: %d x %d cells cut to the %d x %d the other files share",
                name,
                part.sizes["y"],
                part.sizes["x"],
                y.size,
                x.size,
            )
        common[name] = part.sel(x=x, y=y)
    return common


def assemble(files: dict[str, list[Path]], bbox: Sequence[float] | None = None) -> xr.Dataset:
    """
    Merge the downloaded files into one dataset on CARRA2's grid.

    Parameters
    ----------
    files : dict
        Request name to per-year files, as :func:`download` returns, or the
        clipped stores :func:`clip_files` made of them.
    bbox : sequence of float or None, optional
        ``(x_min, x_max, y_min, y_max)`` in CARRA2 metres to keep. Clipped
        stores are already cut to it.

    Returns
    -------
    xarray.Dataset
        Every field, with time bounds and the CARRA2 CRS attached.
    """

    def open_part(path: Path, fields: Sequence[str]) -> xr.Dataset:
        """
        Open one part in the store's layout.

        Parameters
        ----------
        path : Path
            A CDS file, or a store :func:`clip_file` made of one.
        fields : sequence of str
            Keys of :data:`FIELDS` in it.

        Returns
        -------
        xarray.Dataset
            The part, normalized and cut to ``bbox``.
        """
        if Path(path).suffix == ".zarr":
            return xr.open_zarr(path, consolidated=False)
        return normalize(xr.open_dataset(path, chunks={}), fields, bbox)

    parts = {}
    for name, paths in files.items():
        yearly = [open_part(p, REQUEST_FIELDS[name]) for p in sorted(paths)]
        part = xr.concat(yearly, dim="time", data_vars="minimal", coords="minimal", compat="override", join="exact")
        # The orography has one time step of its own; make it static before
        # the merge insists every part share the daily axis.
        parts[name] = orography_to_static(geopotential_to_elevation(part))
    # Requests that deliver the same fields on different pressure levels (see
    # LEVEL_REQUESTS) are stacked into one profile before the merge.
    groups: dict[tuple[str, ...], list[xr.Dataset]] = {}
    for name, part in _on_common_grid(parts).items():
        groups.setdefault(tuple(REQUEST_FIELDS[name]), []).append(part)
    ds = xr.merge([_stack_levels(group) for group in groups.values()], join="exact", compat="override")
    ds = add_time_bounds(ds)
    # rioxarray records the grid mapping in each variable's *encoding*, and
    # xarray writes that out as the CF ``grid_mapping`` attribute; setting the
    # attribute as well makes the writer refuse the duplicate. Bounds are not
    # a field, so they get no grid mapping.
    ds = ds.rio.write_crs(CARRA2_PROJ).rio.write_grid_mapping("spatial_ref").rio.write_coordinate_system()
    ds["time_bounds"].encoding.pop("grid_mapping", None)
    ds["time_bounds"].attrs.pop("grid_mapping", None)
    return ds


def write_store(ds: xr.Dataset, store: Path | str) -> Path:
    """
    Write the dataset as a consolidated Zarr store, one band of rows at a time.

    Parameters
    ----------
    ds : xarray.Dataset
        Assembled dataset.
    store : Path or str
        Store path; replaced if present. The store is written under a
        temporary name and renamed when complete: :func:`run` takes an
        existing store as done, and a run killed half way left one behind.

    Returns
    -------
    pathlib.Path
        The store.
    """
    store = Path(store)
    partial = store.with_name(store.name + ".partial")
    chunks = {k: v for k, v in ZARR_CHUNKS.items() if k in ds.dims}
    ds = ds.chunk(chunks)
    encoding: dict[str, dict[str, Any]] = {"time": dict(TIME_ENCODING), "time_bounds": dict(TIME_ENCODING)}
    # Coordinates too: the 2-D latitude/longitude of a clipped part come with
    # the chunking zarr picked for them, which the store's does not match.
    for var in ds.variables.values():
        var.encoding.pop("chunks", None)
        var.encoding.pop("preferred_chunks", None)
    write_zarr_in_bands(ds, partial, encoding=encoding, dim="y", band_size=ds.chunksizes["y"][0])
    shutil.rmtree(store, ignore_errors=True)
    partial.rename(store)
    logger.info("Wrote %s", store)
    return store


def run(
    rgi_id: str,
    output_path: Path | str,
    *,
    rgi_file: Path | str | None = None,
    start: int = FIRST_YEAR,
    end: int = LAST_YEAR,
    margin_km: float = DEFAULT_MARGIN_KM,
    max_workers: int = 4,
    force_overwrite: bool = False,
    skip_existing: bool = False,
    work_path: Path | str | None = None,
    clip_workers: int = DEFAULT_CLIP_WORKERS,
) -> Path:
    """
    Download and write the daily CARRA2 store for one glacier.

    Parameters
    ----------
    rgi_id : str
        RGI7 id.
    output_path : Path or str
        Directory the store and download cache go under.
    rgi_file : Path or str or None, optional
        Outline file; the region is fetched from NSIDC when None.
    start, end : int, optional
        First and last year, inclusive.
    margin_km : float, optional
        Margin around the outline, kilometres.
    max_workers : int, optional
        Concurrent CDS requests.
    force_overwrite : bool, optional
        Re-download and rewrite.
    skip_existing : bool, optional
        Rewrite an existing store, but skip the downloads already in the
        cache: only requests and years missing from it go to CDS. This is how
        a store picks up fields added to :data:`FIELDS` after it was written.
        Without it (and without ``force_overwrite``) an existing store is
        returned as is.
    work_path : Path or str or None, optional
        Scratch directory on a fast local disk. When given, every file is
        first clipped to the outline's box there (see :func:`clip_files`) and
        the store is built from the clipped files, which are removed once it
        is written. When None, the store is built from the downloads
        directly, which is much slower when they sit on a network share.
    clip_workers : int, optional
        Concurrent processes for the clipping.

    Returns
    -------
    pathlib.Path
        The Zarr store.

    Raises
    ------
    ValueError
        If the years are out of range or reversed, or the outline lies
        entirely outside the CARRA2 domain.
    """
    if not FIRST_YEAR <= start <= end <= LAST_YEAR:
        raise ValueError(f"years must satisfy {FIRST_YEAR} <= start <= end <= {LAST_YEAR}, got {start}..{end}")
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    store = output_path / f"carra2_daily_{rgi_id}.zarr"
    if store.exists() and not (force_overwrite or skip_existing):
        logger.info("Using existing %s", store)
        print(f"{store} exists; pass --skip-existing to rebuild it from the cached downloads.", flush=True)
        return store

    # INFO goes to the log file only (see setup_logging), and nothing else is
    # printed until CDS starts its progress bars -- so say what is happening
    # in between: the outline lookup alone can take minutes on a large
    # GeoPackage on a network share.
    if rgi_file is not None:
        size_mb = Path(rgi_file).stat().st_size / 1e6
        print(f"Looking up {rgi_id} in {rgi_file} ({size_mb:.0f} MB)...", flush=True)
    else:
        print(f"Fetching the RGI7 region archive for {rgi_id} from NSIDC...", flush=True)
    outline = load_outline(rgi_id, rgi_file, cache_path=output_path)
    outside = outline_outside_domain(outline)
    if outside > 0.999:
        raise ValueError(f"{rgi_id} lies outside the CARRA2 domain")
    if outside > 0:
        message = (
            f"WARNING: {100 * outside:.1f}% of the {rgi_id} outline's area lies outside the CARRA2 domain; "
            "the store covers only the part inside."
        )
        logger.warning(message)
        print(message, flush=True)
    area = area_from_outline(outline, margin_km)
    bbox = bbox_from_outline(outline, margin_km)
    logger.info("%s: area N %.2f W %.2f S %.2f E %.2f, years %d-%d", rgi_id, *area, start, end)
    print(f"Area N {area[0]} W {area[1]} S {area[2]} E {area[3]}, years {start}-{end}", flush=True)
    print(
        f"Submitting {len(build_requests([start]))} CDS requests (temperature and geopotential on "
        f"{len(PRESSURE_LEVELS)} pressure levels, two requests each; 2 m temperature; snow depth; "
        "snow depth water equivalent; snow-on-ice total depth; surface runoff; precipitation + radiation; and one analysis of the orography).",
        flush=True,
    )
    print(
        "CDS returns the whole pan-Arctic domain (about 100 GB per year across the daily requests); the files are "
        "cached",
        flush=True,
    )
    print(
        f"under {output_path / 'cds'} and shared by every glacier. The queue can take hours -- the bars track it.",
        flush=True,
    )
    files = download(range(start, end + 1), output_path / "cds", max_workers, force_overwrite)
    clip_path = None
    if work_path is not None:
        clip_path = _clip_path(work_path, rgi_id, bbox)
        print(f"Clipping the downloads to the outline under {clip_path}...", flush=True)
        files = clip_files(files, bbox, clip_path, clip_workers)
    print("Assembling the store...", flush=True)
    ds = assemble(files, bbox)
    ds.attrs.update(
        {
            "title": f"Daily CARRA2 forcing for {rgi_id}",
            "source": f"CDS {DATASET}, time_aggregation=daily",
            "rgi_id": rgi_id,
            "area": f"N {area[0]} W {area[1]} S {area[2]} E {area[3]}",
            "bbox": f"x {bbox[0]:.0f}..{bbox[1]:.0f} y {bbox[2]:.0f}..{bbox[3]:.0f} m (CARRA2 projection)",
            "Conventions": "CF-1.8",
        }
    )
    write_store(ds, store)
    if clip_path is not None:
        shutil.rmtree(clip_path)
    return store


def main(argv: Sequence[str] | None = None) -> int:
    """
    Console entry point.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments without the program name.

    Returns
    -------
    int
        Exit code.
    """
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.description = "Daily CARRA2 forcing for one RGI7 glacier complex, on CARRA2's own grid, as Zarr."
    parser.add_argument(
        "--output-path", type=Path, default=Path("data/carra2"), help="Directory for the store and cache."
    )
    parser.add_argument(
        "--rgi-file", type=Path, default=None, help="Outline file with an rgi_id column; fetched from NSIDC if omitted."
    )
    parser.add_argument("--start", type=int, default=FIRST_YEAR, help="First year.")
    parser.add_argument("--end", type=int, default=LAST_YEAR, help="Last year (inclusive).")
    parser.add_argument("--margin-km", type=float, default=DEFAULT_MARGIN_KM, help="Margin around the outline.")
    add_ntasks_argument(
        parser, default=4, help_text="Concurrent CDS requests.", dest="max_workers", deprecated=("--max-workers",)
    )
    parser.add_argument("--force-overwrite", action="store_true", help="Re-download everything and rewrite the store.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Rewrite an existing store, but skip the downloads already cached; only missing requests (e.g. newly "
        "added fields) go to CDS. Without this or --force-overwrite an existing store is left as is.",
    )
    parser.add_argument(
        "--work-path",
        type=Path,
        default=None,
        help="Scratch directory on a fast local disk to clip the downloads into before building the store; "
        "much faster when --output-path is a network share. Needs roughly 10 GB per year for an S4F-sized outline.",
    )
    parser.add_argument(
        "--clip-workers", type=int, default=DEFAULT_CLIP_WORKERS, help="Concurrent processes for the clipping."
    )
    parser.add_argument("RGI_ID", help="RGI7 id, e.g. RGI2000-v7.0-C-01-12784.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    args.output_path.mkdir(parents=True, exist_ok=True)
    setup_logging(args.output_path / f"carra2_daily_{args.RGI_ID}.log")
    store = run(
        args.RGI_ID,
        args.output_path,
        rgi_file=args.rgi_file,
        start=args.start,
        end=args.end,
        margin_km=args.margin_km,
        max_workers=args.max_workers,
        force_overwrite=args.force_overwrite,
        skip_existing=args.skip_existing,
        work_path=args.work_path,
        clip_workers=args.clip_workers,
    )
    print(store)
    return 0


if __name__ == "__main__":
    __spec__ = None  # type: ignore
    raise SystemExit(main())
