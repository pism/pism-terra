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
Regional mass balance of an ISMIP7 Greenland submission, against Mankoff.

An ISMIP7 submission tree holds one file per variable and Core Experiment
counter, each a ``(time, y, x)`` flux per unit area. This module opens the
tree as one lazy ensemble on ``(gcm_id, ssp_id)``, integrates the surface,
basal and grounding-line fluxes over the Mouginot basins in a single pass
over the data, adds them up into a mass balance, accumulates it from a
reference year, and plots the result per basin next to the Mankoff et al.
(2021) input-output estimate.

The units of the fields decide how they are handled, not their names. A
flux per unit area (``acabf`` in ``kg m-2 s-1``) is multiplied by the cell
area before it is summed over a basin; a field that already holds each
cell's total (PISM's ``tendency_of_ice_mass_due_to_surface_mass_flux`` in
``Gt year-1``) is summed as it is. Either way the basin series come out in
:data:`FLUX_UNITS`, and a flux that cannot be brought there is an error.

The tree can sit in a bucket (``s3://pism-cloud-data/<name>/<project>/output``,
read anonymously) or on disk; everything goes through :mod:`fsspec`, so the
same code serves the cloud runs and a run on chinook. A cloud project keeps
one directory per job, and the counters land in different jobs, so the root
may carry a wildcard where the job id goes:
``s3://pism-cloud-data/<name>/<project>/*/output`` collects every job's
tree (and finds the observations in whichever job staged them). The pieces are meant
to be used one at a time from a notebook as much as from the console script:

>>> from pism_terra.ismip7.greenland import mass_balance as mb   # doctest: +SKIP
>>> ds = mb.open_submission(mb.find_files(root, ["acabf", "ligroundf", "libmassbfgr"]))
>>> regions = mb.compute_regions(ds, outline)                    # one Dask pass
>>> mb.plot_regions(regions, mb.load_mankoff(obs_url), "fluxes.png")

Progress is shown on a terminal: a bar over the files while they are
checked, and the Dask progress display while the basins are integrated
(the distributed one when a :class:`dask.distributed.Client` is active).
"""

from __future__ import annotations

import logging
import re
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Sequence
from functools import partial
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

import cf_xarray.units  # pylint: disable=unused-import  # noqa: F401  (teaches pint UDUNITS: "kg m-2 s-1")
import dask
import dask.array as dask_array
import fsspec
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pylab as plt
import numpy as np
import pandas as pd
import pint
import pint_xarray  # pylint: disable=unused-import  # noqa: F401  (registers the .pint accessor)
import rioxarray  # pylint: disable=unused-import  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from tqdm.contrib.logging import logging_redirect_tqdm

from pism_terra.ismip7.postprocess_flux import submission_crs
from pism_terra.log import setup_logging
from pism_terra.ntasks_option import add_ntasks_argument
from pism_terra.plotting import rc_params
from pism_terra.postprocess_scalar import basin_masks
from pism_terra.processing import (
    integrate_rate,
    normalize_timeseries,
    onto_standard_calendar,
    preprocess_netcdf,
)
from pism_terra.progress import compute, distributed_client, progress_bar
from pism_terra.workflow import drop_grid_mapping

# Named after the module even under ``python -m``, where ``__name__`` is
# ``__main__`` and a logger of that name would sit outside the ``pism_terra``
# tree that :func:`pism_terra.log.setup_logging` writes to the log file.
logger = logging.getLogger("pism_terra.ismip7.greenland.mass_balance" if __name__ == "__main__" else __name__)

#: Fluxes summed into the mass balance: surface mass balance, basal mass
#: balance of grounded ice and the flux across the grounding line, all per
#: unit area in the submission files.
MASS_BALANCE_FLUXES = ("acabf", "libmassbfgr", "ligroundf")

#: Ice thickness and surface elevation. They are states, not rates, and are
#: stamped at the year boundaries while the fluxes are stamped mid-year: in
#: a mass balance they make every sum missing and interleave records that hold
#: no flux, so :func:`mass_balance_series` leaves them out. Read them on their
#: own for maps and thickness change.
STATE_VARIABLES = ("lithk", "orog")

#: Variables the mass balance reads from a submission.
DEFAULT_VARIABLES = MASS_BALANCE_FLUXES

#: Where a submission tree sits below a run's ``output`` directory.
DEFAULT_TREE = ("GrIS", "UAF", "PISM", "CORE")

#: Reference year the cumulative series is zeroed at.
DEFAULT_REFERENCE_YEAR = "1990"

#: Outline the basins are read from, looked for in the run's observations
#: directory first and in the package's data otherwise.
DEFAULT_OUTLINE = "mouginot_basins_w_shelves.gpkg"

#: The staged Mankoff product, in the run's observations directory.
DEFAULT_MANKOFF = "mankoff_greenland_mass_balance.nc"

#: Name of the whole-ice-sheet total added to the basin sums.
TOTAL_REGION = "GIS_GIS"

#: Units the regional fluxes are reported in.
FLUX_UNITS = "Gt year-1"

#: The bins a series can be averaged on (:func:`on_frequency`), as pandas offsets.
FREQUENCIES = {"yearly": "YS", "monthly": "MS"}

#: Ice mass per millimetre of global mean sea level, as ``(magnitude, units)``.
GT_PER_MM_SLE = (362.5, "Gt mm^-1")

#: How the files are opened: h5netcdf reads over fsspec, and each chunk is
#: a few time steps of the whole grid, so the basin integration streams
#: through a file in ~100 MB pieces at 1200 m.
OPEN_KWARGS: dict[str, Any] = {"engine": "h5netcdf"}
DEFAULT_CHUNKS: dict[str, int] = {"time": 5, "y": -1, "x": -1}

#: Line colours per pathway and styles per GCM in the figures.
SSP_COLORS = {
    "historical": "k",
    "OCX": "#009E73",
    "ctrl": "0.5",
    "ssp119": "#00ADCF",
    "ssp126": "#173C66",
    "ssp245": "#F79420",
    "ssp370": "#E71D25",
    "ssp585": "#951B1E",
}
GCM_STYLES = {"CESM2-WACCM": "solid", "MRI-ESM2-0": "dashed"}

#: Fill colour and label of the observed band.
OBS_COLOR = "0.75"
OBS_LABEL = "Mankoff et al. (2021)"

#: File-name parsing for the submission tree: the GCM sits between the
#: model and forcing counters, the experiment between the forcing counter
#: and the set counter. There is no RGI id and no UQ draw to read.
preprocess_ismip7 = partial(
    preprocess_netcdf,
    gcm_dim="gcm_id",
    gcm_regexp=r"_m\d+_(.+?)_f\d+_",
    exp_dim="ssp_id",
    exp_regexp=r"_f\d+_(.+?)_[CEP]\d{3}_",
    rgi_dim=None,
    uq_dim=None,
    process_config=False,
)


# --- Files -----------------------------------------------------------------------


def filesystem(root: str) -> tuple[fsspec.AbstractFileSystem, str]:
    """
    Resolve a root that is either an S3 URL or a local path.

    Parameters
    ----------
    root : str
        ``s3://bucket/prefix`` or a directory.

    Returns
    -------
    fsspec.AbstractFileSystem
        The filesystem, anonymous for S3 (the production bucket is public).
    str
        The root path on that filesystem, without the protocol.
    """
    options = {"anon": True} if root.startswith("s3://") else {}
    fs, path = fsspec.core.url_to_fs(root, **options)
    return fs, path.rstrip("/")


def with_protocol(fs: fsspec.AbstractFileSystem, path: str) -> str:
    """
    Put a filesystem's protocol back in front of a path, as xarray wants it.

    Parameters
    ----------
    fs : fsspec.AbstractFileSystem
        Filesystem the path belongs to.
    path : str
        Path without protocol, as :meth:`fs.glob` returns it.

    Returns
    -------
    str
        ``s3://path`` for S3, the path itself for local files.
    """
    protocol = fs.protocol[0] if isinstance(fs.protocol, (tuple, list)) else fs.protocol
    return path if protocol in ("file", "local") else f"{protocol}://{path}"


def first_match(root: str, relative: str) -> str | None:
    """
    The first file matching a path below the root, wildcards in the root included.

    Parameters
    ----------
    root : str
        A run's ``output`` directory, possibly with a wildcard for the job id.
    relative : str
        Path below it, e.g. ``observations/mankoff_greenland_mass_balance.nc``.

    Returns
    -------
    str or None
        URL of the first match in sorted order, or None when there is none.
    """
    fs, path = filesystem(root)
    matches = sorted(fs.glob(f"{path}/{relative}"))
    return with_protocol(fs, matches[0]) if matches else None


def find_files(
    root: str, variables: Sequence[str] = DEFAULT_VARIABLES, tree: Sequence[str] = DEFAULT_TREE
) -> list[str]:
    """
    List the per-counter files of some variables in a submission tree.

    Parameters
    ----------
    root : str
        A run's ``output`` directory, S3 URL or local path.
    variables : sequence of str, optional
        ISMIP7 variable names.
    tree : sequence of str, optional
        Path components from ``root`` to the counter directories.

    Returns
    -------
    list of str
        Sorted file URLs, ready for :func:`open_submission`.
    """
    fs, path = filesystem(root)
    fs.invalidate_cache()
    base = "/".join([path, *tree])
    found = [with_protocol(fs, p) for v in variables for p in fs.glob(f"{base}/*/{v}_*.nc")]
    if not found:
        raise FileNotFoundError(f"no {'/'.join(variables)} files matching {base}/*/<variable>_*.nc")
    logger.info("%d file(s) for %s below %s", len(found), ", ".join(variables), base)
    return sorted(found)


def storage_options(url: str) -> dict[str, Any]:
    """
    The ``storage_options`` xarray needs to open a URL.

    Parameters
    ----------
    url : str
        File URL or path.

    Returns
    -------
    dict
        ``{"storage_options": {"anon": True}}`` for S3, empty otherwise.
    """
    return {"storage_options": {"anon": True}} if str(url).startswith("s3://") else {}


def _open_member(path: str, chunks: dict[str, int] | None, **kwargs: Any) -> xr.Dataset | None:
    """
    Open one submission file lazily; None when it has no records yet.

    Parameters
    ----------
    path : str
        File URL.
    chunks : dict or None
        Dask chunks; :data:`DEFAULT_CHUNKS` when None.
    **kwargs : Any
        Further :func:`xarray.open_dataset` options.

    Returns
    -------
    xarray.Dataset or None
        The file on ``(gcm_id, ssp_id, time, y, x)`` after
        :data:`preprocess_ismip7`, or None for a file a run in flight has
        left empty. A ``365_day`` time axis is put on the standard calendar
        (:func:`pism_terra.processing.onto_standard_calendar`), so runs on
        either calendar share one.
    """
    # Decode to datetime64[s]: nanoseconds end in 2262, and a run past that
    # would come back as cftime while the rest of the ensemble stays
    # datetime64, which leaves one time axis of two incomparable types.
    kwargs.setdefault("decode_times", xr.coders.CFDatetimeCoder(time_unit="s"))  # pylint: disable=no-member
    ds = xr.open_dataset(
        path,
        chunks=DEFAULT_CHUNKS if chunks is None else chunks,
        decode_timedelta=True,
        **OPEN_KWARGS,
        **storage_options(path),
        **kwargs,
    )
    if ds.sizes.get("time", 1) == 0:
        ds.close()
        return None
    return preprocess_ismip7(onto_standard_calendar(ds))


def open_members(paths: Sequence[str], chunks: dict[str, int] | None = None, **kwargs: Any) -> list[xr.Dataset]:
    """
    Open submission files lazily, one by one, skipping the ones without records.

    A run still in flight, or an rsync still copying, leaves files whose
    ``time`` is empty; they cannot be combined with the rest. Opening a
    file over S3 means fetching its HDF5 metadata in many small reads, so
    from far away it costs seconds per file; from the same AWS region it
    is quick. Opening on Dask worker processes does not help: the datasets
    they hand back reopen their files, and refetch that metadata, on every
    later access.

    Parameters
    ----------
    paths : sequence of str
        File URLs.
    chunks : dict or None, optional
        Dask chunks; :data:`DEFAULT_CHUNKS` when None.
    **kwargs : Any
        Further :func:`xarray.open_dataset` options.

    Returns
    -------
    list of xarray.Dataset
        The files with records, each on ``(gcm_id, ssp_id, time, y, x)``
        after :data:`preprocess_ismip7`, in the given order.
    """
    members = []
    # Log lines go through tqdm while the bar is up, so they do not tear it.
    with logging_redirect_tqdm():
        for path in progress_bar(paths, desc="Opening files", unit="file"):
            ds = _open_member(path, chunks, **kwargs)
            if ds is None:
                logger.warning("%s has no records yet; skipped", path)
            else:
                members.append(ds)
    return members


def nonempty(paths: Sequence[str]) -> list[str]:
    """
    Keep the files whose time axis has records.

    Parameters
    ----------
    paths : sequence of str
        File URLs.

    Returns
    -------
    list of str
        The ones with at least one record, in the given order.
    """
    return [str(ds.encoding["source"]) for ds in open_members(paths)]


def onto_labels(ds: xr.Dataset, dim: str, labels: pd.Index) -> xr.Dataset:
    """
    Put a dataset on the given labels of one dimension, padding lazily.

    This is ``ds.reindex({dim: labels})`` without what makes that expensive
    on gridded Dask arrays: xarray builds a boolean mask as large as the
    whole variable in a single chunk along the other dimensions, 1.5 GB for
    315 steps of the 1 km Greenland grid, and reads a neighbouring chunk
    of real data for every missing one only to mask it out. Here the lazy
    floating-point variables are padded with NaN blocks chunked like the
    data, which cost nothing until computed and nothing to speak of then.
    Everything else, small by comparison, goes through ``reindex``.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with an index on ``dim``.
    dim : str
        Dimension to put on ``labels``.
    labels : pandas.Index
        The labels wanted, in order; those ``ds`` lacks come out missing.

    Returns
    -------
    xarray.Dataset
        ``ds`` on ``labels``.
    """
    index = ds.indexes[dim]
    if index.equals(labels):
        return ds
    lazy = [
        name
        for name, var in ds.data_vars.items()
        if dim in var.dims and var.chunks is not None and var.dtype.kind == "f"
    ]
    out = ds.drop_vars(lazy).reindex({dim: labels})
    missing = labels.difference(index, sort=False)
    # Position of every wanted label in the data followed by the padding.
    order = index.append(missing).get_indexer(labels)
    in_place = len(order) == len(index) + len(missing) and bool((order == np.arange(len(order))).all())
    for name in lazy:
        var = ds[name]
        axis = var.get_axis_num(dim)
        data = var.data
        if len(missing):
            shape = list(data.shape)
            shape[axis] = len(missing)
            chunks = [max(c) for c in data.chunks]
            pad = dask_array.full(shape, np.nan, dtype=data.dtype, chunks=tuple(chunks))
            data = dask_array.concatenate([data, pad], axis=axis)
        if not in_place:
            data = dask_array.take(data, order, axis=axis)
        out[name] = (var.dims, data, var.attrs)
    return out[list(ds.data_vars)]


def open_submission(paths: Sequence[str], chunks: dict[str, int] | None = None, **kwargs: Any) -> xr.Dataset:
    """
    Open submission files as one lazy ensemble on ``(gcm_id, ssp_id)``.

    The files are combined explicitly rather than by coordinates: the
    variables of one counter share a time axis and are merged, the
    pathways of one GCM are concatenated on ``ssp_id`` with an outer join on
    time, and the GCMs on ``gcm_id`` likewise. An outer join is what lets a
    historical run (1985 to 2014), a projection (2015 on) and an OCX run
    (1990 to 2024) sit side by side: their time axes overlap, which a
    combine by coordinates cannot order.

    Parameters
    ----------
    paths : sequence of str
        File URLs of one or more variables, one file per variable and
        counter (:func:`find_files`).
    chunks : dict or None, optional
        Dask chunks; :data:`DEFAULT_CHUNKS` when None.
    **kwargs : Any
        Further :func:`xarray.open_dataset` options.

    Returns
    -------
    xarray.Dataset
        Lazy dataset with dims ``(gcm_id, ssp_id, time, y, x)``. A pathway a
        GCM never ran is NaN, as is any instant a run does not cover.

    Raises
    ------
    FileNotFoundError
        If no file has records.
    """
    members = open_members(paths, chunks, **kwargs)
    if not members:
        raise FileNotFoundError("no submission file with records")
    combine: dict[str, Any] = {
        "data_vars": "minimal",
        "coords": "minimal",
        "compat": "override",
        "join": "outer",
        "combine_attrs": "drop_conflicts",
    }
    by_counter: dict[tuple[str, str], list[xr.Dataset]] = {}
    for ds in members:
        key = (str(ds["gcm_id"].values[0]), str(ds["ssp_id"].values[0]))
        by_counter.setdefault(key, []).append(ds)
    by_gcm: dict[str, list[xr.Dataset]] = {}
    for (gcm, _), parts in sorted(by_counter.items()):
        by_gcm.setdefault(gcm, []).append(
            xr.merge(parts, compat="override", join="outer", combine_attrs="drop_conflicts")
        )
    # Every run goes onto the union of the time axes, and every GCM onto the
    # union of the pathways, before anything is concatenated, so the joins
    # below find nothing left to align (:func:`onto_labels` says why).
    time = pd.Index([])
    for runs in by_gcm.values():
        for run in runs:
            time = run.indexes["time"] if time.empty else time.union(run.indexes["time"])
    time = time.sort_values()
    per_gcm = [
        xr.concat([onto_labels(run, "time", time) for run in runs], dim="ssp_id", **combine)
        for _, runs in sorted(by_gcm.items())
    ]
    pathways = pd.Index(sorted({str(p) for gcm in per_gcm for p in gcm["ssp_id"].values}), dtype=object)
    ds = xr.concat([onto_labels(gcm, "ssp_id", pathways) for gcm in per_gcm], dim="gcm_id", **combine)
    logger.info(
        "Ensemble: GCMs %s, pathways %s, %d time step(s)",
        list(ds["gcm_id"].values),
        list(ds["ssp_id"].values),
        ds.sizes["time"],
    )
    return ds


def splice_historical(ds: xr.Dataset, historical: str = "historical", projections: str = r"ssp\d+|ctrl") -> xr.Dataset:
    """
    Prepend a GCM's historical run to each of its projections.

    Parameters
    ----------
    ds : xarray.Dataset
        Ensemble on ``(gcm_id, ssp_id, time, ...)`` with a historical pathway.
    historical : str, optional
        Name of the historical pathway.
    projections : str, optional
        Regular expression matching the pathways that continue the historical
        run: the SSPs and the control run (C009/C010, constant 2000-2029
        climate from 2015), which starts from the historical state like a
        projection. Others, such as OCX, stand on their own and are left
        untouched, so a GCM without an OCX run does not grow one.

    Returns
    -------
    xarray.Dataset
        The pathways other than the historical one, each projection filled
        with its GCM's historical values where it has none (before 2015).
        Lazy input stays lazy. An ensemble without the historical pathway,
        or without a projection, is returned unchanged.
    """
    pathways = [str(p) for p in ds["ssp_id"].values]
    continues = [re.fullmatch(projections, p) is not None for p in pathways]
    if historical not in pathways or not any(continues):
        return ds
    hist = ds.sel(ssp_id=historical, drop=True)
    kept = ds.drop_sel(ssp_id=historical)
    spliced = kept.combine_first(hist)
    is_projection = xr.DataArray(
        [c for p, c in zip(pathways, continues) if p != historical], coords={"ssp_id": kept["ssp_id"]}, dims="ssp_id"
    )
    for name, var in spliced.data_vars.items():
        if "ssp_id" in var.dims:
            spliced[name] = var.where(is_projection, kept[name])
    return spliced


def read_outline(path: str) -> gpd.GeoDataFrame:
    """
    Read a basin outline from disk or S3.

    GDAL's own ``/vsis3/`` reader wants credentials even for a public
    bucket, so an S3 file is opened through fsspec instead.

    Parameters
    ----------
    path : str
        GeoPackage path or URL.

    Returns
    -------
    geopandas.GeoDataFrame
        The outlines.
    """
    if str(path).startswith("s3://"):
        fs, _ = filesystem(path)
        with fs.open(path, "rb") as handle:
            return gpd.read_file(handle)
    return gpd.read_file(path)


def resolve_outline(root: str, outline: str | None) -> str:
    """
    Decide which outline file to read.

    Parameters
    ----------
    root : str
        A run's ``output`` directory.
    outline : str or None
        A path or URL, a bare file name looked for in ``<root>/observations``,
        or None for :data:`DEFAULT_OUTLINE`.

    Returns
    -------
    str
        Path or URL of the outline. A bare name missing from the run's
        observations falls back to the copy shipped with the package.
    """
    name = outline or DEFAULT_OUTLINE
    if "/" in name or Path(name).is_file():
        return name
    found = first_match(root, f"observations/{name}")
    if found is not None:
        return found
    packaged = files("pism_terra") / "data" / name
    logger.info("%s not in %s/observations; using the packaged %s", name, root, packaged)
    return str(packaged)


def cell_weight(units: str | None, cell_area: float, target: str | None = FLUX_UNITS) -> tuple[float, str | None]:
    """
    Tell what a cell of a field contributes to a basin total, from its units.

    A field in units of the total (``Gt year-1``, ``kg s-1``) holds each
    cell's share already and is summed as it is. Any other field is taken
    per unit area (``kg m-2 s-1``) and weighted by the cell area.

    Parameters
    ----------
    units : str or None
        Units of the gridded field; None when the file gives none.
    cell_area : float
        Area of a grid cell, m^2.
    target : str or None, optional
        Units of a basin total. None takes every field per unit area.

    Returns
    -------
    tuple of (float, str or None)
        What to multiply a cell's value by, and the units of the sum (None
        without input units).
    """
    if not units:
        return cell_area, None
    quantity = pint.application_registry(units)
    if target is not None and quantity.is_compatible_with(target):
        return 1.0, units
    return cell_area, f"{(quantity * pint.application_registry('m^2')).units:~}"


def basin_block(block: np.ndarray, cells: np.ndarray, bounds: np.ndarray, cell_area: float) -> np.ndarray:
    """
    Integrate one block of a gridded field over every basin.

    Parameters
    ----------
    block : numpy.ndarray
        Field with the whole grid on its last two axes, ``(..., y, x)``.
    cells : numpy.ndarray
        Flat ``(y, x)`` indices of the cells of all basins, basin after basin.
    bounds : numpy.ndarray
        Where each basin starts in ``cells``, with the total length appended.
    cell_area : float
        What a cell's value is multiplied by: the area of a grid cell in m^2
        for a field per unit area, 1 for one that holds each cell's total
        (:func:`cell_weight`).

    Returns
    -------
    numpy.ndarray
        ``(..., basin)`` integrals in float64. Missing cells count as zero;
        a basin without a single valid cell is missing.
    """
    flat = block.reshape(block.shape[:-2] + (-1,))
    out = np.full(flat.shape[:-1] + (len(bounds) - 1,), np.nan)
    for i, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
        values = flat[..., cells[start:stop]]
        valid = ~np.isnan(values)
        total = np.nansum(values, axis=-1, dtype=np.float64) * cell_area
        out[..., i] = np.where(valid.any(axis=-1), total, np.nan)
    return out


def regional_sums(
    ds: xr.Dataset,
    outline: gpd.GeoDataFrame | str,
    *,
    column: str | None = None,
    dim_name: str = "region",
    crs: str | None = None,
    all_touched: bool = False,
    total: str | None = TOTAL_REGION,
    target: str | None = FLUX_UNITS,
    client=None,
) -> xr.Dataset:
    """
    Integrate every gridded flux over each outline, lazily and in one pass.

    Each basin mask is rasterized once and every chunk of the data is read
    once however many basins there are; masking and summing basin by basin
    would read it once per basin. A chunk holding the whole grid is reduced
    to its basin integrals in a single task (:func:`basin_block`), so
    nothing of it outlives that task and memory stays at a few chunks per
    thread. A chunk holding part of the grid is contracted with the stacked
    masks in an ``xr.dot`` instead. Missing values count as zero, which is
    right for a flux over cells without ice.

    The units of a field say whether its cells are weighted by their area
    (:func:`cell_weight`): a flux per unit area is, a field already in units
    of ``target`` holds each cell's total and is not.

    Parameters
    ----------
    ds : xarray.Dataset
        Ensemble with ``(y, x)`` fields, per unit area or per cell.
    outline : geopandas.GeoDataFrame or str
        Basin outlines, or where to read them from (:func:`read_outline`).
    column : str or None, optional
        Outline column naming the basins; resolved from the file when None.
    dim_name : str, optional
        Name of the basin dimension.
    crs : str or None, optional
        CRS of the grid, when the files do not say.
    all_touched : bool, optional
        Count cells the outline merely touches, not only those whose centre
        is inside.
    total : str or None, optional
        Name of the whole-domain sum appended to the basins; None adds none.
    target : str or None, optional
        Units of a basin total. A field in units compatible with it is summed
        without the cell area; None weights every field by the cell area.
    client : dask.distributed.Client or None, optional
        Client to scatter the masks to; the active one when None.

    Returns
    -------
    xarray.Dataset
        Lazy per-basin integrals (per-area units times m^2, per-cell units
        unchanged), the outline ``area`` in m^2, and no grid mapping.
    """
    dst_crs = submission_crs(ds, crs)
    if not isinstance(outline, gpd.GeoDataFrame):
        outline = read_outline(outline)
    outline = gpd.GeoDataFrame(outline.to_crs(dst_crs), crs=dst_crs)

    spatial_vars = [v for v in ds.data_vars if {"x", "y"} <= set(ds[v].dims)]
    grid = ds[spatial_vars].rio.write_crs(dst_crs).rio.set_spatial_dims(x_dim="x", y_dim="y")
    cell_area = abs(float(ds["x"][1] - ds["x"][0]) * float(ds["y"][1] - ds["y"][0]))
    # kg m-2 s-1 summed over cells x m^2 = kg s-1, while Gt year-1 per cell
    # is summed as it is; pint does the bookkeeping, because the files spell
    # the units several ways ("kg m^-2 s^-1", "kg m^-2 second^-1").
    weight = {v: cell_weight(ds[v].attrs.get("units"), cell_area, target) for v in spatial_vars}

    client = client or distributed_client()
    whole_grid = [v for v in spatial_vars if all(len(grid[v].chunksizes.get(d, (1,))) == 1 for d in ("y", "x"))]
    masks = basin_masks(grid, outline, column=column, all_touched=all_touched, client=None if whole_grid else client)
    names = [name for name, _ in masks]
    weights = xr.concat([mask for _, mask in masks], dim=dim_name).assign_coords({dim_name: names})
    out = xr.Dataset()
    cells = bounds = np.empty(0, dtype=np.int32)
    shared = None
    if whole_grid:
        rasters = weights.transpose(dim_name, "y", "x").values
        per_basin = [np.flatnonzero(raster).astype(np.int32) for raster in rasters]
        bounds = np.concatenate([[0], np.cumsum([len(c) for c in per_basin])])
        cells = np.concatenate(per_basin)
        # One copy of the cell indices in the graph, shared by all tasks.
        shared = dask.delayed(cells)
    for var in spatial_vars:
        field = grid[var].transpose(..., "y", "x")
        if var in whole_grid:
            dims = field.dims[:-2] + (dim_name,)
            if field.chunks is None:
                data = basin_block(field.values, cells, bounds, weight[var][0])
            else:
                data = dask_array.map_blocks(
                    basin_block,
                    field.data,
                    cells=shared,
                    bounds=bounds,
                    cell_area=weight[var][0],
                    drop_axis=[field.ndim - 2, field.ndim - 1],
                    new_axis=field.ndim - 2,
                    chunks=field.data.chunks[:-2] + ((len(names),),),
                    dtype=np.float64,
                    meta=np.array((), dtype=np.float64),
                )
            coords = {d: field[d] for d in dims[:-1] if d in field.coords} | {dim_name: names}
            out[var] = xr.DataArray(data, dims=dims, coords=coords)
            continue
        w = weights.astype(field.dtype)
        # Missing cells count as zero in the integral, but a basin with no
        # data at all -- a pathway this GCM never ran, a year outside a run's
        # span -- must stay missing rather than sum to zero, so the valid
        # cells are counted in the same pass.
        valid = xr.dot(field.notnull().astype(field.dtype), w, dim=("y", "x"))
        out[var] = (xr.dot(field.fillna(0.0), w, dim=("y", "x")) * weight[var][0]).where(valid > 0)
    for var in spatial_vars:
        if units := weight[var][1]:
            out[var].attrs = dict(ds[var].attrs, units=units)
    out["area"] = xr.DataArray(
        [geom.area for geom in outline.geometry],
        dims=(dim_name,),
        coords={dim_name: names},
        attrs={"units": "m^2", "long_name": "outline area"},
    )
    if total is not None:
        # ``min_count`` keeps a step every basin lacks as missing rather than zero.
        with xr.set_options(keep_attrs=True):
            whole = out.sum(dim_name, skipna=True, min_count=1).expand_dims({dim_name: [total]})
            out = xr.concat([out, whole], dim_name)
    return drop_grid_mapping(out)


def to_units(ds: xr.Dataset, target: str = FLUX_UNITS) -> xr.Dataset:
    """
    Convert every variable whose units allow it; leave the rest alone.

    Parameters
    ----------
    ds : xarray.Dataset
        Variables with ``units`` attributes.
    target : str, optional
        Target units.

    Returns
    -------
    xarray.Dataset
        ``ds`` with the compatible variables converted.
    """
    ureg = pint.application_registry
    convertible = [
        v for v in ds.data_vars if ds[v].attrs.get("units") and ureg(ds[v].attrs["units"]).is_compatible_with(target)
    ]
    out = ds[convertible].pint.quantify().pint.to({v: target for v in convertible}).pint.dequantify()
    for v in convertible:
        # pint writes its own spelling of the unit; keep the one asked for.
        out[v].attrs["units"] = target
    return out.assign({v: ds[v] for v in ds.data_vars if v not in convertible})


def record_lengths(time: xr.DataArray) -> xr.DataArray:
    """
    The time each record of a series stands for, in days.

    The files carry no time bounds this far down, so the length is read off
    the spacing of the stamps: a record about a month from the next stands
    for the calendar month it is stamped in, one a year or more from the
    next for its calendar year, and any other for the time to the next
    record. That is exact for monthly and yearly means wherever in their
    period they are stamped (a mid-month stamp is 29.5 days from the next
    after a 28-day February), and for daily records.

    Parameters
    ----------
    time : xarray.DataArray
        Time stamps, ascending.

    Returns
    -------
    xarray.DataArray
        Days per record on ``time``; the last record takes the spacing of
        the one before it, and a lone record counts 1.
    """
    stamps = time.values
    if stamps.size < 2:
        days = np.ones(stamps.size)
    else:
        gaps = (np.diff(stamps) / np.timedelta64(1, "D")).astype(float)
        gaps = np.append(gaps, gaps[-1])
        in_month = time.dt.days_in_month.values.astype(float)
        in_year = np.where(time.dt.is_leap_year.values, 366.0, 365.0)
        days = np.where(gaps >= 360, in_year, np.where((gaps >= 27) & (gaps <= 32), in_month, gaps))
    return xr.DataArray(days, dims="time", coords={"time": stamps})


def _bin_mean(series: xr.DataArray, offset: str) -> xr.DataArray:
    """
    Average one series on bins, each record weighted by its length.

    Parameters
    ----------
    series : xarray.DataArray
        Series; one without a ``time`` dimension is returned as it is.
    offset : str
        Pandas offset of the bins, e.g. ``"YS"``.

    Returns
    -------
    xarray.DataArray
        The weighted means, attributes kept. Missing records carry no
        weight; a bin without a valid record is missing.
    """
    if "time" not in series.dims:
        return series
    days = record_lengths(series["time"])
    total = (series * days).resample(time=offset).sum(skipna=True)
    weight = days.where(series.notnull()).resample(time=offset).sum(skipna=True)
    mean = (total / weight.where(weight > 0)).transpose(*series.dims)
    mean.attrs = dict(series.attrs)
    return mean.rename(series.name)


def on_frequency(data: Any, frequency: str | None) -> Any:
    """
    Average series on yearly or monthly bins, each stamped at its start.

    The model series and the observations both come through here
    (:func:`mass_balance_series`, :func:`load_mankoff`), so they are binned
    the same way: a mean over the records in a bin, each weighted by the time
    it stands for (:func:`record_lengths`). Monthly fluxes thus go into a
    year by the days of each month. Records that all series lack are dropped
    before the lengths are read, so a run padded onto a longer time axis is
    weighted by its own spacing; series of different cadence on one time
    axis are not told apart and should be binned one by one.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        Series with a ``time`` dimension.
    frequency : {"yearly", "monthly"} or None
        The bins (:data:`FREQUENCIES`); None leaves the series as they are.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The binned series, attributes kept. Bins without a record are left
        out rather than filled, so bins finer than the records change
        nothing but the time stamps.

    Raises
    ------
    ValueError
        If ``frequency`` is neither None nor one of :data:`FREQUENCIES`.
    """
    if frequency is None:
        return data
    if frequency not in FREQUENCIES:
        raise ValueError(f"frequency is {frequency!r}; it has to be one of {sorted(FREQUENCIES)}")
    offset = FREQUENCIES[frequency]
    data = data.dropna("time", how="all")
    if isinstance(data, xr.Dataset):
        binned = data.map(_bin_mean, keep_attrs=True, offset=offset)
    else:
        binned = _bin_mean(data, offset)
    return binned.dropna("time", how="all")


def compute_regions(
    ds: xr.Dataset,
    outline: gpd.GeoDataFrame | str,
    *,
    variables: Sequence[str] = DEFAULT_VARIABLES,
    reference_year: str = DEFAULT_REFERENCE_YEAR,
    splice: bool = True,
    frequency: str | None = None,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Integrate the fluxes over the basins and build the mass balance series.

    This is the one expensive step: the whole ensemble is read once. The
    Dask progress display follows it on a terminal. Each GCM's historical
    run is then prepended to its projections (:func:`splice_historical`, on
    the small regional series), so a pathway's cumulative mass balance
    runs from the reference year through the projection.

    Parameters
    ----------
    ds : xarray.Dataset
        Lazy ensemble (:func:`open_submission`).
    outline : geopandas.GeoDataFrame or str
        Basin outlines.
    variables : sequence of str, optional
        The fluxes integrated over the basins and summed into
        ``mass_balance``, when all are present. Every other gridded field of
        ``ds`` is left unread: a PISM spatial file holds dozens of them, and
        integrating them all costs as many passes over the data.
    reference_year : str, optional
        Year the cumulative mass balance is zeroed at.
    splice : bool, optional
        Prepend the historical run to each projection and drop it as a pathway
        of its own. False keeps the pathways as they were run.
    frequency : {"yearly", "monthly"} or None, optional
        Bins the fluxes are averaged on (:func:`mass_balance_series`); None
        keeps the records as they were written.
    **kwargs : Any
        Passed to :func:`regional_sums`.

    Returns
    -------
    xarray.Dataset
        In memory: the fluxes in Gt/yr per basin, ``mass_balance`` and
        ``cumulative_mass_balance`` (Gt, zero at ``reference_year``).

    Raises
    ------
    ValueError
        If ``ds`` holds none of ``variables`` as a gridded field, or one of
        them is no mass flux (:func:`mass_balance_series`).
    """
    gridded = [v for v in ds.data_vars if {"x", "y"} <= set(ds[v].dims)]
    wanted = [v for v in gridded if v in set(variables)]
    if not wanted:
        raise ValueError(f"none of {list(variables)} among the gridded fields {gridded}")
    unasked = [v for v in gridded if v not in wanted]
    if unasked:
        logger.info("Integrating %s only; leaving %d other gridded field(s) unread", ", ".join(wanted), len(unasked))
        ds = ds.drop_vars(unasked)
    sums = regional_sums(ds, outline, **kwargs)
    # One compute per flux. In a single graph Dask reads far ahead on some
    # fluxes before finishing others: on the 2026-10 plume ensemble (three
    # fluxes, one run to 2299) that held 27 GB against 3 GB flux by flux, in
    # the same time. The basin masks are built once above and shared.
    lazy = [name for name in sums.data_vars if sums[name].chunks is not None]
    for name in lazy:
        (sums[name],) = compute(sums[name], desc=f"Integrating {name} over the basins")
    return mass_balance_series(
        sums, variables=variables, reference_year=reference_year, splice=splice, frequency=frequency
    )


def mass_balance_series(
    sums: xr.Dataset,
    *,
    variables: Sequence[str] = MASS_BALANCE_FLUXES,
    reference_year: str = DEFAULT_REFERENCE_YEAR,
    splice: bool = True,
    frequency: str | None = None,
) -> xr.Dataset:
    """
    Build the mass balance series from fluxes already summed over the basins.

    The part of :func:`compute_regions` after the integration over the
    basins, so that basin sums from elsewhere (the regional scalar files of
    :mod:`pism_terra.postprocess_scalar`, say) give series built exactly like
    those of a submission: the same units, the same sum and the same
    accumulation from the reference year.

    Parameters
    ----------
    sums : xarray.Dataset
        Per-basin fluxes in units convertible to Gt/yr, on ``time`` and
        ``region`` plus whatever else (``gcm_id``, ``ssp_id``), in memory.
        Each record is taken as the mean over the interval to the next one.
    variables : sequence of str, optional
        The fluxes summed into ``mass_balance``, when all are present.
        :data:`STATE_VARIABLES`, here or in ``sums``, are left out, together
        with the records only they had.
    reference_year : str, optional
        Year the cumulative mass balance is zeroed at.
    splice : bool, optional
        Prepend the historical run to each projection and drop it as a pathway
        of its own (:func:`splice_historical`). False keeps the pathways as
        they were run.
    frequency : {"yearly", "monthly"} or None, optional
        Bins the fluxes are averaged on before they are summed and
        accumulated (:func:`on_frequency`), as :func:`load_mankoff` does for
        the observations. None keeps the records as they are.

    Returns
    -------
    xarray.Dataset
        The fluxes in Gt/yr, ``mass_balance`` and ``cumulative_mass_balance``
        (Gt, zero at ``reference_year``).

    Raises
    ------
    ValueError
        If one of ``variables`` has no units or units that are no mass flux,
        or ``frequency`` is not one of :data:`FREQUENCIES`.
    """
    states = [v for v in STATE_VARIABLES if v in sums]
    if states:
        logger.info("Leaving %s out of the mass balance: states, not fluxes", ", ".join(states))
        # They were the only variables on the year-boundary records; without
        # them those records hold nothing.
        sums = sums.drop_vars(states).dropna("time", how="all")
    regions = to_units(sums)
    if splice and "ssp_id" in regions.dims:
        regions = splice_historical(regions)
    # Bin the rates, then accumulate: the cumulative series is the integral
    # of the binned fluxes, not a mean of a finer cumulative series.
    regions = on_frequency(regions, frequency)
    fluxes = [v for v in variables if v not in STATE_VARIABLES]
    present = [v for v in fluxes if v in regions]
    if len(present) < len(fluxes):
        logger.warning("mass_balance is the sum of %s only; %s missing", present, sorted(set(fluxes) - set(present)))
    # ``to_units`` leaves alone what it cannot convert, which is right for a
    # by-product but not for a term of the sum: adding m^3/yr to Gt/yr gives
    # a number with no meaning.
    stray = {v: regions[v].attrs.get("units") for v in present if regions[v].attrs.get("units") != FLUX_UNITS}
    if stray:
        raise ValueError(
            f"cannot bring {stray} to {FLUX_UNITS}: the mass balance needs mass fluxes, "
            "per unit area (kg m-2 s-1) or per cell (Gt year-1)"
        )
    regions["mass_balance"] = sum(regions[v] for v in present)
    regions["mass_balance"].attrs = {
        "units": FLUX_UNITS,
        "long_name": "mass balance",
        "components": " + ".join(present),
    }
    regions["cumulative_mass_balance"] = accumulate(regions["mass_balance"], reference_year)
    return regions


def accumulate(rate: xr.DataArray, reference_year: str) -> xr.DataArray:
    """
    Accumulate a mass balance from a reference year.

    The model series and the observations both get their cumulative mass
    balance here (:func:`mass_balance_series`, :func:`load_mankoff`), so the
    two are built alike: each record of the rate is held until the next one
    and the sum is stamped like the rate, a record holding what had
    accumulated when it began.

    Parameters
    ----------
    rate : xarray.DataArray
        Mass balance with ``units`` of a mass flux, on ``time``.
    reference_year : str
        Year the series is zeroed at.

    Returns
    -------
    xarray.DataArray
        Cumulative mass balance in Gt, zero at ``reference_year`` and missing
        wherever the rate is.
    """
    # ``integrate_rate`` hands back a pint quantity when given target units;
    # the series is stored as plain numbers with the units in its attributes.
    # It treats gaps as zero increments, which would carry a run that has
    # not finished yet (or a pathway outer-joined onto a longer axis)
    # forward as a flat line; the series is missing wherever the rate is.
    cumulative = integrate_rate(rate, to="Gt").pint.dequantify()
    cumulative = cumulative.where(rate.notnull())
    cumulative = cast(xr.DataArray, normalize_timeseries(cumulative, reference_date=reference_year))
    cumulative.attrs = {"units": "Gt", "long_name": f"cumulative mass balance since {reference_year}"}
    return cumulative


#: The Mankoff series kept by default: the cumulative mass balance and its
#: uncertainty, which the overview figure draws.
MANKOFF_CUMULATIVE = ("cumulative_mass_balance", "cumulative_mass_balance_uncertainty")

#: The Mankoff flux series, with their uncertainties, for per-basin flux panels.
MANKOFF_FLUXES = (
    "mass_balance",
    "mass_balance_uncertainty",
    "surface_mass_balance",
    "surface_mass_balance_uncertainty",
    "grounding_line_flux",
    "grounding_line_flux_uncertainty",
)


#: The bins :func:`load_mankoff` averages the record on: :data:`FREQUENCIES`,
#: under the name it had when only the observations were binned.
MANKOFF_FREQUENCIES = FREQUENCIES


def load_mankoff(
    url: str,
    reference_year: str = DEFAULT_REFERENCE_YEAR,
    start_year: str = "1985",
    end_year: str = "2025",
    variables: Sequence[str] = MANKOFF_CUMULATIVE,
    *,
    frequency: str = "yearly",
) -> xr.Dataset:
    """
    Load the staged Mankoff mass balance on yearly or monthly bins, zeroed at the reference year.

    Parameters
    ----------
    url : str
        ``mankoff_greenland_mass_balance.nc`` from ``pism-ismip7-greenland-observations``.
    reference_year : str, optional
        Year the cumulative series are zeroed at.
    start_year, end_year : str, optional
        First and last year kept.
    variables : sequence of str, optional
        Series to keep: :data:`MANKOFF_CUMULATIVE` by default, plus
        :data:`MANKOFF_FLUXES` for the flux panels. Cumulative ones come
        out in Gt and are zeroed at ``reference_year``; fluxes in Gt/yr.
        The cumulative mass balance is not the product's own: it is
        accumulated from the binned mass balance (:func:`accumulate`), as
        the model's is. Its uncertainty is the product's, averaged on the
        bins.
    frequency : {"yearly", "monthly"}, optional
        Bins the record is averaged on, each stamped at its start. The
        record is daily from 1986 on and holds one value a year before, so
        a monthly series is yearly until 1986: months without a record are
        left out rather than filled.

    Returns
    -------
    xarray.Dataset
        The series, regions named like the model's (``GIS_NW``).

    Raises
    ------
    ValueError
        If ``frequency`` is neither ``"yearly"`` nor ``"monthly"``.
    """
    if frequency not in MANKOFF_FREQUENCIES:
        raise ValueError(f"frequency is {frequency!r}; it has to be one of {sorted(MANKOFF_FREQUENCIES)}")
    obs = xr.open_dataset(url, decode_timedelta=True, chunks={"time": -1}, **OPEN_KWARGS, **storage_options(url))
    keep = [v for v in variables if v in obs]
    cumulative = [v for v in keep if v.startswith("cumulative")]
    # The cumulative mass balance is accumulated from the binned mass balance,
    # as the model's is, so the rate is read even when it was not asked for.
    rebuilt = "cumulative_mass_balance" in keep and "mass_balance" in obs
    if "cumulative_mass_balance" in keep and not rebuilt:
        logger.warning("%s has no mass_balance; its cumulative series is averaged on the bins instead", url)
    read = keep + ["mass_balance"] if rebuilt and "mass_balance" not in keep else keep
    targets = {v: ("Gt" if v in cumulative else FLUX_UNITS) for v in read}
    obs = obs[read].pint.quantify().pint.to(targets).pint.dequantify().load()
    for v, units in targets.items():
        obs[v].attrs["units"] = units
    obs = obs.assign_coords(region=np.char.add("GIS_", obs["region"].values.astype(str)))
    # Bins finer than the record (the years to 1986) are left out.
    obs = on_frequency(obs.sel(time=slice(start_year, end_year)), frequency)
    if rebuilt:
        obs["cumulative_mass_balance"] = accumulate(obs["mass_balance"], reference_year)
        cumulative = [v for v in cumulative if v != "cumulative_mass_balance"]
    if cumulative:
        obs = cast(xr.Dataset, normalize_timeseries(obs, variables=cumulative, reference_date=reference_year))
    return obs[keep]


# --- Figure ----------------------------------------------------------------------


def _in_table_order(names: Sequence[str], table: dict[str, str]) -> list[str]:
    """
    Sort names into the key order of a style table, unknown ones last.

    Parameters
    ----------
    names : sequence of str
        Names drawn.
    table : dict
        Style table (:data:`SSP_COLORS`, :data:`GCM_STYLES`) whose key order
        sets the legend order.

    Returns
    -------
    list of str
        The names reordered; the sort is stable, so unknown names keep the
        order they were met in.
    """
    rank = {k: i for i, k in enumerate(table)}
    return sorted(names, key=lambda n: rank.get(n, len(rank)))


def draw_series(ax: Any, series: xr.DataArray, lw: float) -> tuple[list[str], list[str]]:
    """
    Draw every (GCM, pathway) series that has data.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw into.
    series : xarray.DataArray
        One basin's series on ``(gcm_id, ssp_id, time)``.
    lw : float
        Line width.

    Returns
    -------
    list of str
        Pathways drawn, in the order of :data:`SSP_COLORS` and then as met.
    list of str
        GCMs drawn, leaving out a GCM named like a pathway (OCX, which is
        its own forcing rather than a GCM), in the order of :data:`GCM_STYLES`.
    """
    pathways: list[str] = []
    gcms: list[str] = []
    for gcm in series["gcm_id"].values:
        for ssp in series["ssp_id"].values:
            line = series.sel(gcm_id=gcm, ssp_id=ssp).dropna("time")
            if not line.size:
                continue
            ax.plot(
                line["time"].values,
                line,
                ls=GCM_STYLES.get(str(gcm), "solid"),
                color=SSP_COLORS.get(str(ssp), "0.3"),
                lw=lw,
            )
            if str(ssp) not in pathways:
                pathways.append(str(ssp))
            if gcm != ssp and str(gcm) not in gcms:
                gcms.append(str(gcm))
    return _in_table_order(pathways, SSP_COLORS), _in_table_order(gcms, GCM_STYLES)


def add_legends(
    ax: Any,
    pathways: Sequence[str],
    gcms: Sequence[str],
    observed: bool,
    *,
    fontsize: float,
    lw: float,
) -> None:
    """
    Add the two legends: observations and pathways by colour, GCMs by line style.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to put the legends on.
    pathways : sequence of str
        Pathways drawn, each shown as a solid line in its colour.
    gcms : sequence of str
        GCMs drawn, each shown as a black line in its style.
    observed : bool
        Whether the observed band is drawn; it is listed first, as a patch.
    fontsize : float
        Legend font size.
    lw : float
        Line width of the legend lines.
    """
    kwargs = {"fontsize": fontsize, "frameon": False, "handlelength": 2.5}
    first: list[Any] = [Patch(facecolor=OBS_COLOR, alpha=0.5, lw=0, label=OBS_LABEL)] if observed else []
    first += [Line2D([], [], color=SSP_COLORS.get(p, "0.3"), lw=lw, label=p) for p in pathways]
    if first:
        legend = ax.legend(handles=first, loc="lower left", **kwargs)
        if gcms:
            # A second ``ax.legend`` replaces the first; keep it as an artist.
            ax.add_artist(legend)
    if gcms:
        second = [Line2D([], [], color="k", ls=GCM_STYLES.get(g, "solid"), lw=lw, label=g) for g in gcms]
        ax.legend(handles=second, loc="upper right", **kwargs)


def within(data: Any, xlim: tuple[str, str]) -> Any:
    """
    Keep the records inside the years shown.

    Matplotlib autoscales the y axis to everything drawn, also what
    ``set_xlim`` hides; cutting the series first makes the y limits follow the
    years shown.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        Series with a ``time`` dimension.
    xlim : tuple of str
        First and last year shown, both included.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The records from ``xlim[0]`` to ``xlim[1]``.
    """
    # By year rather than ``sel(time=slice(*xlim))``: pandas resolves a year
    # string in nanoseconds, which overflows past 2262.
    year = data["time"].dt.year
    return data.isel(time=np.flatnonzero((year >= int(xlim[0][:4])) & (year <= int(xlim[1][:4]))))


def plot_regions(
    regions: xr.Dataset,
    mankoff: xr.Dataset | None,
    filename: str | Path,
    *,
    sigma: float = 1.0,
    xlim: tuple[str, str] = ("1985", "2100"),
    variable: str = "cumulative_mass_balance",
) -> None:
    """
    One panel per basin: every (GCM, pathway) series over the observed band.

    Parameters
    ----------
    regions : xarray.Dataset
        Output of :func:`compute_regions`.
    mankoff : xarray.Dataset or None
        Output of :func:`load_mankoff`; None draws the model alone.
    filename : str or Path
        Output figure.
    sigma : float, optional
        Half-width of the observed band, in standard deviations.
    xlim : tuple of str, optional
        Years shown; the y limits follow the records inside them.
    variable : str, optional
        Series to plot.
    """
    regions = within(regions, xlim)
    if mankoff is not None:
        mankoff = within(mankoff, xlim)
    names = [str(r) for r in regions["region"].values]
    ncols = 4
    nrows = -(-len(names) // ncols)
    rc = dict(rc_params, **{"font.size": 4})
    with mpl.rc_context(rc=rc):
        fig, axs = plt.subplots(nrows, ncols, figsize=(6.4, 1.9 * nrows), sharex=True, squeeze=False)
        for ax in axs.flat[len(names) :]:
            ax.set_visible(False)
        pathways: list[str] = []
        gcms: list[str] = []
        observed = False
        for ax, region in zip(axs.flat, names):
            if mankoff is not None and region in mankoff["region"].values:
                obs = mankoff.sel(region=region)
                ax.fill_between(
                    obs["time"].values,
                    obs["cumulative_mass_balance"] - sigma * obs["cumulative_mass_balance_uncertainty"],
                    obs["cumulative_mass_balance"] + sigma * obs["cumulative_mass_balance_uncertainty"],
                    lw=0,
                    color=OBS_COLOR,
                    alpha=0.5,
                )
                observed = True
            drawn = draw_series(ax, regions[variable].sel(region=region), lw=0.5)
            for names, seen in zip(drawn, (pathways, gcms)):
                seen.extend(n for n in names if n not in seen)
            ax.set_xlim(np.datetime64(xlim[0]), np.datetime64(xlim[1]))
            ax.set_title(region)
        add_legends(
            axs.flat[0],
            _in_table_order(pathways, SSP_COLORS),
            _in_table_order(gcms, GCM_STYLES),
            observed,
            fontsize=3,
            lw=0.5,
        )
        fig.supylabel(f"{variable.replace('_', ' ')} ({regions[variable].attrs.get('units', '')})", fontsize=5)
        fig.tight_layout()
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(filename, dpi=300)
        plt.close(fig)
    logger.info("Wrote %s", filename)


def to_sea_level(cumulative: xr.DataArray) -> xr.DataArray:
    """
    Convert a cumulative mass balance to a contribution to sea level.

    Mass lost from the ice sheet raises sea level, so the sign flips: a
    cumulative mass balance of -362.5 Gt is +1 mm SLE (:data:`GT_PER_MM_SLE`),
    reported here as 0.1 cm.

    Parameters
    ----------
    cumulative : xarray.DataArray
        Cumulative mass balance with a mass ``units`` attribute (e.g. ``Gt``).

    Returns
    -------
    xarray.DataArray
        Sea-level contribution in ``cm``, positive for a sea-level rise.
    """
    ureg = pint.application_registry
    per_mm = ureg.Quantity(*GT_PER_MM_SLE)
    sle = -(cumulative.pint.quantify() / per_mm).pint.to("cm").pint.dequantify()
    sle.attrs = {"units": "cm", "long_name": "contribution to sea level (sea-level equivalent)"}
    return sle.rename(cumulative.name)


def _zero_at(series: xr.DataArray, year: str) -> xr.DataArray:
    """
    Subtract each series' value in its first record of ``year``.

    Parameters
    ----------
    series : xarray.DataArray
        Series with a ``time`` dimension.
    year : str
        Year of the reference record, e.g. ``"2015"``.

    Returns
    -------
    xarray.DataArray
        The series minus its reference value, attributes kept; missing
        wherever the series has no record in ``year``.
    """
    in_year = np.flatnonzero(series["time"].dt.year.values == int(year))
    if in_year.size == 0:
        return xr.full_like(series, np.nan)
    reference = series.isel(time=int(in_year[0])).drop_vars("time")
    with xr.set_options(keep_attrs=True):
        return series - reference


def plot_region(
    regions: xr.Dataset,
    mankoff: xr.Dataset | None,
    filename: str | Path,
    *,
    region: str = TOTAL_REGION,
    sigma: float = 1.0,
    xlim: tuple[str, str] = ("1985", "2100"),
    sle_reference: str = "2015",
) -> None:
    """
    One basin in one panel, with its contribution to sea level on the right.

    Every (GCM, pathway) cumulative mass balance is drawn over the observed
    band. Both are zeroed at ``sle_reference`` first: a second y axis can only
    be a fixed rescaling of the first, so "since 2015" on the right holds only
    for series that are zero in 2015. Each series is zeroed at its own record
    of that year; a line with none (a run not yet past it) is left out. The right axis is the same curve in
    cm SLE (:func:`to_sea_level`), mass loss counting as sea-level rise.

    Parameters
    ----------
    regions : xarray.Dataset
        Output of :func:`compute_regions`.
    mankoff : xarray.Dataset or None
        Output of :func:`load_mankoff`; None draws the model alone.
    filename : str or Path
        Output figure.
    region : str, optional
        Basin to draw, the whole ice sheet by default.
    sigma : float, optional
        Half-width of the observed band, in standard deviations.
    xlim : tuple of str, optional
        Years shown; the y limits follow the records inside them.
    sle_reference : str, optional
        Year both axes are zeroed at.
    """
    variable = "cumulative_mass_balance"
    series = regions[variable]
    if "region" in series.dims:
        series = series.sel(region=region)
    series = _zero_at(series, sle_reference)
    if not series.notnull().any():
        raise ValueError(
            f"no series has a record in {sle_reference}; pass another sle_reference "
            f"(the series span {str(regions['time'].values[0])[:4]}-{str(regions['time'].values[-1])[:4]})"
        )
    units = regions[variable].attrs.get("units", "Gt")
    # Cut after zeroing: the reference year may lie outside the years shown.
    series = within(series, xlim)

    # Axis transforms from pint, so the factor lives in one place.
    gt_to_cm = float(to_sea_level(xr.DataArray(1.0, attrs={"units": units})))

    with mpl.rc_context(rc=rc_params):
        fig, ax = plt.subplots(figsize=(4.8, 2.6))
        observed = False
        if mankoff is not None and region in mankoff["region"].values:
            observed = True
            obs = mankoff.sel(region=region)
            mean = within(_zero_at(obs["cumulative_mass_balance"], sle_reference), xlim)
            spread = sigma * within(obs["cumulative_mass_balance_uncertainty"], xlim)
            obs = within(obs, xlim)
            ax.fill_between(obs["time"].values, mean - spread, mean + spread, lw=0, color=OBS_COLOR, alpha=0.5)
            ax.plot(obs["time"].values, mean, lw=1.2, color="0.45")
        pathways, gcms = draw_series(ax, series, lw=0.8)
        ax.axhline(0.0, color="k", lw=0.4, ls="dotted", zorder=0)
        ax.set_xlim(np.datetime64(xlim[0]), np.datetime64(xlim[1]))
        ax.set_ylabel(f"Cumulative mass balance\nsince {sle_reference} ({units})")
        sle = ax.secondary_yaxis("right", functions=(lambda gt: gt * gt_to_cm, lambda cm: cm / gt_to_cm))
        sle.set_ylabel(f"Contribution to sea level\nsince {sle_reference} (cm SLE)")
        ax.set_title(region)
        add_legends(ax, pathways, gcms, observed, fontsize=5, lw=0.8)
        fig.tight_layout()
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(filename, dpi=300)
        plt.close(fig)
    logger.info("Wrote %s", filename)


def run(
    root: str,
    output_path: str | Path,
    *,
    variables: Sequence[str] = DEFAULT_VARIABLES,
    tree: Sequence[str] = DEFAULT_TREE,
    outline: str | None = None,
    mankoff: str | None = None,
    reference_year: str = DEFAULT_REFERENCE_YEAR,
    sigma: float = 1.0,
    xlim: tuple[str, str] = ("1985", "2100"),
    regions_file: str | Path | None = None,
    frequency: str | None = None,
) -> xr.Dataset:
    """
    Integrate a submission over the basins, save the series and plot them.

    Parameters
    ----------
    root : str
        A run's ``output`` directory, S3 URL or local path.
    output_path : str or Path
        Directory for the figure and the regional series.
    variables : sequence of str, optional
        Fluxes to integrate and sum.
    tree : sequence of str, optional
        Path components from ``root`` to the counter directories.
    outline : str or None, optional
        Basin outline (:func:`resolve_outline`).
    mankoff : str or None, optional
        The staged Mankoff file; ``<root>/observations/`` by default, and
        the figure goes without it when there is none.
    reference_year : str, optional
        Year the cumulative series is zeroed at.
    sigma : float, optional
        Half-width of the observed band.
    xlim : tuple of str, optional
        Years shown.
    regions_file : str or Path or None, optional
        A ``regional_mass_balance.nc`` from an earlier run to plot again
        without touching the ensemble.
    frequency : {"yearly", "monthly"} or None, optional
        Bins the model fluxes and the observations are averaged on; None
        keeps the model records as written and the observations yearly. A
        ``regions_file`` is plotted as it was saved.

    Returns
    -------
    xarray.Dataset
        The regional series (:func:`compute_regions`).
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    if regions_file is not None:
        regions = xr.open_dataset(regions_file).load()
        logger.info("Read the regional series from %s", regions_file)
    else:
        ds = open_submission(find_files(root, variables, tree))
        regions = compute_regions(
            ds,
            resolve_outline(root, outline),
            variables=variables,
            reference_year=reference_year,
            frequency=frequency,
        )
        regions.to_netcdf(output_path / "regional_mass_balance.nc")
        regions[["mass_balance", "cumulative_mass_balance"]].to_dataframe().to_csv(
            output_path / "regional_mass_balance.csv"
        )

    obs_url = mankoff or first_match(root, f"observations/{DEFAULT_MANKOFF}")
    observed = None
    if obs_url is None:
        logger.warning("No %s below %s/observations; plotting the model alone", DEFAULT_MANKOFF, root)
    else:
        try:
            observed = load_mankoff(obs_url, reference_year, frequency=frequency or "yearly")
        except (FileNotFoundError, OSError) as err:
            logger.warning("No Mankoff product at %s (%s); plotting the model alone", obs_url, err)
    plot_regions(regions, observed, output_path / "regional_mass_balance.png", sigma=sigma, xlim=xlim)
    plot_region(regions, observed, output_path / "greenland_mass_balance.png", sigma=sigma, xlim=xlim)
    return regions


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
        Exit code, ``0`` on success.
    """
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.description = "Regional mass balance of an ISMIP7 Greenland submission, against Mankoff et al. (2021)."
    parser.add_argument(
        "--root",
        default=None,
        help="A run's output directory, S3 URL or local path; a cloud project's jobs are collected with a "
        "wildcard for the job id, e.g. 's3://pism-cloud-data/ismip7_production/2026_09_core/*/output' (quoted). "
        "Default: s3://BUCKET/NAME/PROJECT/output.",
    )
    parser.add_argument("--bucket", default="pism-cloud-data", help="Bucket the cloud runs write to.")
    parser.add_argument("--name", default="ismip7_production", help="Job name of the cloud runs.")
    parser.add_argument("--project", default="2026_10_ismip7_core_ctrl", help="Project of the cloud runs.")
    parser.add_argument(
        "--variables",
        default=",".join(DEFAULT_VARIABLES),
        help="Comma-separated fluxes to integrate over the basins and sum into the mass balance.",
    )
    parser.add_argument(
        "--tree",
        default="/".join(DEFAULT_TREE),
        help="Path from the output directory to the counter directories (domain/group/model/set).",
    )
    parser.add_argument(
        "--outline",
        default=None,
        help=f"Basin outline: a path or URL, or a file name in <root>/observations. Default: {DEFAULT_OUTLINE}, "
        "falling back to the packaged copy.",
    )
    parser.add_argument(
        "--mankoff", default=None, help=f"The staged Mankoff file. Default: <root>/observations/{DEFAULT_MANKOFF}."
    )
    parser.add_argument(
        "--reference-year", default=DEFAULT_REFERENCE_YEAR, help="Year the cumulative series is zeroed at."
    )
    parser.add_argument(
        "--sigma", type=float, default=1.0, help="Half-width of the observed band, standard deviations."
    )
    parser.add_argument("--xlim", default="1985,2100", help="Years shown, comma-separated.")
    parser.add_argument(
        "--frequency",
        choices=sorted(FREQUENCIES),
        default=None,
        help="Average the model fluxes and the observations on these bins. Default: the model records as "
        "written, the observations yearly.",
    )
    parser.add_argument(
        "--regions-file",
        default=None,
        help="Plot a regional_mass_balance.nc from an earlier run instead of recomputing.",
    )
    add_ntasks_argument(
        parser,
        default=None,
        help_text="Start a local Dask cluster with this many workers; the default runs on the threaded scheduler.",
        dest="n_workers",
        deprecated=("--n-workers",),
    )
    parser.add_argument("OUTPUT_PATH", nargs=1, help="Directory for the figure and the regional series.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    output_path = Path(args.OUTPUT_PATH[0])
    output_path.mkdir(parents=True, exist_ok=True)
    setup_logging(output_path / "mass_balance.log")
    root = args.root or f"s3://{args.bucket}/{args.name}/{args.project}/output"
    xlim = args.xlim.split(",")
    if len(xlim) != 2:
        parser.error("--xlim takes two years, e.g. 1985,2100")

    client = None
    if args.n_workers:
        from dask.distributed import Client  # pylint: disable=import-outside-toplevel

        client = Client(n_workers=args.n_workers)
        logger.info("Dask dashboard at %s", client.dashboard_link)
    try:
        run(
            root,
            output_path,
            variables=[v.strip() for v in args.variables.split(",") if v.strip()],
            tree=[p for p in args.tree.split("/") if p],
            outline=args.outline,
            mankoff=args.mankoff,
            reference_year=args.reference_year,
            sigma=args.sigma,
            xlim=(xlim[0].strip(), xlim[1].strip()),
            regions_file=args.regions_file,
            frequency=args.frequency,
        )
    finally:
        if client is not None:
            client.close()
    return 0


if __name__ == "__main__":
    __spec__ = None  # type: ignore
    raise SystemExit(main())
