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
Importance-sample an ISMIP7 Greenland ensemble against observed thickness change.

The ice-sheet counterpart of ``pism-glacier-importance-sampling``. The
members of an OCX or historical ensemble -- their cumulative ``dh`` written
by ``pism-ismip7-greenland-postprocess-dh`` -- are weighed against the
observed thickness change staged by ``pism-ismip7-greenland-prepare --include
dh`` (Smith et al. 2020, 2003-2019), giving:

* per-member RMSE, MAE and bias over the cells both sides cover;
* a block-bootstrap RMSE ranking that honours the spatial autocorrelation
  of the field, and the members statistically tied with the best
  (:func:`pism_terra.calibration.rank_by_bootstrap_rmse`);
* Gaussian importance weights for several fudge factors on the observed
  error, resolved into resampling counts and an effective sample size
  (:func:`pism_terra.calibration.importance_weights`);
* one joint posterior when more than one product is given, since the
  members are shared parameter draws.

Two things differ from the glacier version.

**Conservative regridding, not interpolation.** The observations are on
their own 5 km grid, so a member is regridded onto it conservatively, which
preserves the field's integral across the change of support; the bilinear
``interp_like`` the glacier version uses does not, and for a thickness
change that sums into a mass budget that matters. A member that already
shares the observed grid is left alone.

**The observed uncertainty is used where there is one.** The Smith archive
ships a per-cell RMSE, which :func:`prepare_dh_observations` integrates into
``dh_error`` alongside the field; it is floored, because a cell claiming
millimetre accuracy over sixteen years would otherwise dominate everything
else. A product without an error falls back to a relative one
(:func:`pism_terra.calibration.observation_uncertainty`).

Cells whose uncertainty is beyond saving are dropped outright. The archive
reports RMSEs up to 5e4 m/yr where the survey was unconstrained, and those
same cells carry the field's most extreme values; the likelihood mutes them
on its own, but the plain RMSE and MAE have no such defence -- see
:data:`DEFAULT_MAX_ERROR`.

Results go to ``<output-path>/<product>/`` per product, with the joint
posterior and the summary tables at the top level.
"""

from __future__ import annotations

import datetime
import logging
import re
import warnings
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import xarray_regrid.methods.conservative  # noqa: F401  pylint: disable=unused-import

from pism_terra.calibration import (
    importance_weights,
    joint_log_likelihood,
    observation_uncertainty,
    rank_by_bootstrap_rmse,
    weights_from_log_likelihood,
)
from pism_terra.likelihood import REDUCTIONS
from pism_terra.log import setup_logging
from pism_terra.processing import preprocess_netcdf
from pism_terra.progress import compute, progress_bar

logger = logging.getLogger(__name__)

#: Dimension the ensemble members are stacked along. Named as in the glacier
#: version so the posterior helpers and a run's ``uq.csv`` line up.
MEMBER_DIM = "uq_id"

#: Variables a model dh file may carry, in the order they are preferred when
#: the file is not told which to use. ``lithk`` first because it is the
#: thickness change the observations actually measure, and ``thk`` is the
#: same field under PISM's own name; ``usurf`` is what a plain run reports
#: when it wrote no thickness -- see :func:`simulated_variable` for why that
#: is not the same quantity.
SIM_VARS = ("lithk", "thk", "usurf")

#: Names under which a model file reports thickness change.
THICKNESS_VARS = frozenset({"lithk", "thk"})

#: How far, in days, an observed record may sit from the nearest model step
#: and still be compared with it. PISM stamps spatial output at the middle
#: of each reporting interval, so a monthly series puts its steps a couple
#: of weeks from an observed record dated on the first of a month, and a
#: yearly series half a year away; against a product integrated over
#: sixteen years either is a small slop. The offset used is logged.
DEFAULT_TIME_TOLERANCE_DAYS = 183.0

#: Variables that are never the field being compared.
NON_FIELD_VARS = frozenset({"time_bnds", "time_bounds", "mapping", "spatial_ref", "crs", "pism_config", "run_stats"})

#: Variable the observed dh files carry, and the name both are compared under.
OBS_VAR = "dh"

#: Uncertainty the observed dh files carry, when they carry one.
ERROR_VAR = "dh_error"

#: The set counter of an ISMIP7 file name, which is what identifies a member:
#: it is the key into the run's ``ismip7_members.csv`` parameter table.
SET_COUNTER_PATTERN = re.compile(r"_([CEP]\d{3})_")

#: A UQ draw, for ensembles named the way the glacier runs are.
UQ_PATTERN = re.compile(r"_uq_(\d+)")

#: Directory of a run the generators copy the observed products into
#: (``<run>/output/observations``); nothing in it is an ensemble member.
OBSERVATIONS_DIR = "observations"

#: Observed product in a staged ``dh_<product>_g1000m_*.nc`` file name.
PRODUCT_PATTERN = re.compile(r"^dh_([a-z0-9]+)_")

#: Relative error used only when a product ships none, and the floor applied
#: either way, in metres over the whole record.
#:
#: Against the Smith error the floor is doing something specific: that RMSE is
#: a formal one, and over the interior it falls to ~0.1 m across sixteen years
#: -- 7 mm/yr -- which says nothing about firn-model error or the bias between
#: the two missions. The floor stands in for those, and at 0.5 m it binds on
#: roughly 70% of cells, so it, not the reported error, sets the weight of the
#: interior. Lower it to let the survey's own error speak there; raise it to
#: lean further on the margins, where the reported error is large and real.
DEFAULT_RELATIVE_ERROR = 0.10
DEFAULT_ERROR_FLOOR = 0.5

#: Largest observed uncertainty a cell may carry and still be scored, metres
#: over the whole record. Chosen from where the Smith error distribution
#: breaks rather than from a round number: the 0.34% of cells above it hold
#: every one of the field's absurd values -- cumulative thinning to -937 m --
#: and dropping them takes the field's RMS from 15.2 m to 6.5 m while moving
#: its mean by 0.5 m. Thresholds much below this start removing genuine
#: fast-thinning margins, which is signal, not noise.
DEFAULT_MAX_ERROR = 1000.0

#: Inflations of the observed error, one filter each. Cells are far from
#: independent, so an uninflated likelihood is overconfident.
DEFAULT_FUDGE_FACTORS = (1.0, 3.0, 10.0)

DEFAULT_N_SAMPLES = 10_000
DEFAULT_N_BOOT = 500


def member_label(path: Path) -> str:
    """
    Identify the ensemble member a file belongs to.

    The set counter is preferred: the ISMIP7 protocol makes it the key into
    the spreadsheet of parameter and modelling choices, which is the table
    ``pism-ismip7-greenland-run`` writes as ``ismip7_members.csv``. A UQ draw
    is the fallback for ensembles named the way the glacier runs are, and the
    stem the last resort.

    Parameters
    ----------
    path : pathlib.Path
        Member file.

    Returns
    -------
    str
        Member label.
    """
    for pattern in (SET_COUNTER_PATTERN, UQ_PATTERN):
        match = pattern.search(path.name)
        if match:
            return match.group(1)
    return path.stem


def product_name(path: Path) -> str:
    """
    Name of an observed product, from its staged file name.

    Parameters
    ----------
    path : pathlib.Path
        Observed ``dh_<product>_g1000m_*.nc`` file.

    Returns
    -------
    str
        Product name, e.g. ``"khan"``; the stem when the name does not follow
        the staged convention.
    """
    match = PRODUCT_PATTERN.match(path.name)
    return match.group(1) if match else path.stem


def find_member_files(
    run_dir: Path | str, pattern: str = "dh_*.nc", observations: Sequence[Path | str] = ()
) -> list[Path]:
    """
    Collect the per-member ``dh`` files of an ensemble.

    The observed products are named ``dh_<product>_*.nc`` too, and the run
    generators copy them into ``<run>/output/observations``, so a recursive
    search of a run directory finds them beside the members. They are left
    out: a file that is one of ``observations``, carries the name of one, or
    sits in a directory called :data:`OBSERVATIONS_DIR` is not a member.

    Parameters
    ----------
    run_dir : Path or str
        Directory searched recursively.
    pattern : str, optional
        Glob the member files match.
    observations : sequence of Path or str, optional
        Observed products the ensemble is scored against.

    Returns
    -------
    list of pathlib.Path
        Sorted matches that are not observations.

    Raises
    ------
    FileNotFoundError
        If no member file is found, rather than reporting statistics over no
        members; the message says so when only observations matched.
    """
    run_dir = Path(run_dir)
    observed_paths = {Path(o).resolve() for o in observations}
    observed_names = {Path(o).name for o in observations}

    def is_observation(path: Path) -> bool:
        """
        Whether a match is an observed product rather than a member.

        Parameters
        ----------
        path : pathlib.Path
            File the pattern matched.

        Returns
        -------
        bool
            True for the observations themselves and their staged copies.
        """
        return (
            path.resolve() in observed_paths
            or path.name in observed_names
            or OBSERVATIONS_DIR in path.relative_to(run_dir).parts[:-1]
        )

    matches = sorted(run_dir.rglob(pattern))
    files = [path for path in matches if not is_observation(path)]
    skipped = len(matches) - len(files)
    if not files:
        hint = (
            "Write the per-member files with pism-ismip7-greenland-postprocess-dh "
            "(one call per member's spatial output) and point RUN_DIR at them."
        )
        if skipped:
            raise FileNotFoundError(
                f"no member files matching {pattern!r} under {run_dir}: the {skipped} match(es) are observed "
                f"products, not members. {hint}"
            )
        raise FileNotFoundError(f"no files matching {pattern!r} under {run_dir}. {hint}")
    if skipped:
        logger.info("Left out %d observed product file(s) that match %r", skipped, pattern)
    logger.info("Found %d member file(s) under %s", len(files), run_dir)
    return files


def same_grid(a: xr.Dataset, b: xr.Dataset) -> bool:
    """
    Whether two datasets share a grid, ignoring the direction of the axes.

    The submission files run ``y`` the other way from the observations, which
    alignment sorts out on its own; only the set of coordinates decides
    whether regridding is needed.

    Parameters
    ----------
    a, b : xarray.Dataset
        Datasets carrying ``x`` and ``y``.

    Returns
    -------
    bool
        ``True`` when both axes hold the same coordinates.
    """
    return all(
        a.sizes.get(axis) == b.sizes.get(axis) and np.allclose(np.sort(a[axis].values), np.sort(b[axis].values))
        for axis in ("x", "y")
    )


def to_observed_grid(ds: xr.Dataset, obs: xr.Dataset) -> xr.Dataset:
    """
    Put an ensemble on the observations' grid, conservatively.

    A no-op when the grids already match, which they do for members written
    into the submission tree -- that grid *is* the observations' 1 km grid.
    Otherwise the field is regridded conservatively, so its integral survives
    the change of support.

    The regridding is eager: every member and step is loaded and regridded
    in turn, so what comes back is in memory, on the observed grid. Hand it
    only the steps that are needed.

    Parameters
    ----------
    ds : xarray.Dataset
        Ensemble to regrid.
    obs : xarray.Dataset
        Observations whose grid is the target.

    Returns
    -------
    xarray.Dataset
        ``ds`` on the observed grid; in memory when it was regridded.
    """
    if same_grid(ds, obs):
        logger.info("Ensemble is already on the observed grid; not regridding")
        return ds
    logger.info(
        "Regridding %d x %d -> %d x %d (conservative)",
        ds.sizes["y"],
        ds.sizes["x"],
        obs.sizes["y"],
        obs.sizes["x"],
    )
    # Only the target's grid matters, so hand the regridder bare coordinates
    # rather than the observations and their data.
    target = xr.Dataset(coords={"y": obs["y"], "x": obs["x"]}).reset_coords(drop=True)
    # One field at a time, in memory, and never as a dask graph. The
    # regridder applies its weights with ``numpy.einsum``, which ends in BLAS
    # matrix products, and on a dask-backed field it does so twice over --
    # once for the data, once for the fraction of valid cells -- as two tasks
    # the threaded scheduler runs side by side. The OpenMP build of OpenBLAS
    # 0.3.33, as conda-forge shipped it for macOS, does not survive that
    # (0.3.34 does): products running concurrently in different threads
    # corrupt one another, and a field of ones comes back holding anything
    # from 0 to 1e5 and beyond, differently on every run, with nothing
    # raised. Loaded fields are regridded in the calling thread, one after
    # the other, which is exact whatever the BLAS. A 1 km Greenland field is
    # 19 MB, so that is also cheap.
    outer = [str(dim) for dim in ds.dims if dim not in ("y", "x")]
    shape = tuple(ds.sizes[dim] for dim in outer)
    fields: list = []
    for index in progress_bar(list(np.ndindex(*shape)), desc="Regridding", unit="field"):
        field = ds.isel({dim: [i] for dim, i in zip(outer, index)}).compute()
        # Where the observed grid reaches beyond the model domain the
        # regridder divides zero by a total weight of zero, and those cells
        # come out NaN, which is right: nothing is compared there. Only that
        # 0/0 is silenced; a non-zero sum over a zero weight ("divide by
        # zero") cannot happen in a sound regrid and is left to be reported.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
            fields.append(field.regrid.conservative(target))
    if not outer:
        return fields[0]
    # The fields are in C order over the outer dimensions; nest them to match.
    for size in reversed(shape[1:]):
        fields = [fields[i : i + size] for i in range(0, len(fields), size)]
    return xr.combine_nested(
        fields,
        concat_dim=outer,
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
        combine_attrs="override",
    )


def load_observations(
    path: Path | str,
    relative: float,
    floor: float,
    max_error: float | None = DEFAULT_MAX_ERROR,
) -> xr.Dataset:
    """
    Load an observed ``dh`` product and settle its uncertainty.

    The product's own per-cell error is used when it has one, floored so no
    cell can claim an accuracy the survey does not have; otherwise a relative
    error stands in. Cells whose uncertainty is past the point of being
    informative are then dropped, which matters less for the likelihood --
    which mutes them anyway -- than for the plain RMSE and MAE, where the
    same cells would otherwise dominate.

    Parameters
    ----------
    path : Path or str
        Staged ``dh_*`` file.
    relative : float
        Relative error as a fraction of the absolute value, used only when
        the product ships none of its own.
    floor : float
        Smallest error, metres.
    max_error : float or None, optional
        Largest error a cell may carry and still be scored, metres; ``None``
        keeps every cell.

    Returns
    -------
    xarray.Dataset
        ``dh`` and ``dh_error``.
    """
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)  # pylint: disable=no-member
    with xr.open_dataset(path, decode_times=coder) as ds:
        obs = ds[[OBS_VAR] + ([ERROR_VAR] if ERROR_VAR in ds else [])].load()

    if ERROR_VAR in obs:
        floored = int(((obs[ERROR_VAR] < floor) & obs[ERROR_VAR].notnull()).sum())
        if floored:
            logger.info("Raising %d reported uncertainty(ies) to the %.3g m floor", floored, floor)
        obs[ERROR_VAR] = np.maximum(obs[ERROR_VAR], floor)
    else:
        logger.info("%s carries no %s; using a %.0f%% relative error", Path(path).name, ERROR_VAR, 100 * relative)
        obs = observation_uncertainty(obs, relative=relative, floor=floor)

    if max_error is not None:
        keep = obs[ERROR_VAR] <= max_error
        dropped = int((obs[OBS_VAR].notnull() & ~keep).sum())
        if dropped:
            logger.info("Dropping %d cell(s) whose uncertainty exceeds %.3g m", dropped, max_error)
        obs = obs.where(keep)
    return obs


def simulated_variable(ds: xr.Dataset, variable: str | None = None) -> str:
    """
    Decide which field of a run's dh file is the one being compared.

    A submission run reports ``lithk``, and that is the thickness change the
    observations measure. A plain run reports ``usurf`` instead, which is
    *not* the same quantity: surface elevation also moves with the bed, so
    with bed deformation on the two diverge over the record, and neither
    tracks the firn the observations have already been corrected for. It is
    still the only field such a run offers, so it is accepted -- but as a
    different measurement, not a substitute.

    Parameters
    ----------
    ds : xarray.Dataset
        An opened member file.
    variable : str or None, optional
        Field to use; chosen from what the file carries when None.

    Returns
    -------
    str
        Name of the field to compare.

    Raises
    ------
    ValueError
        If the named field is absent, or if nothing can be chosen because the
        file carries no recognised field or several equally plausible ones.
    """
    available = [str(name) for name in ds.data_vars if str(name) not in NON_FIELD_VARS]
    if variable is not None:
        if variable not in ds.data_vars:
            raise ValueError(f"{variable!r} not among {sorted(available)}")
        return variable
    for candidate in SIM_VARS:
        if candidate in available:
            return candidate
    if len(available) == 1:
        return available[0]
    raise ValueError(
        f"cannot tell which of {sorted(available)} to compare; pass --variable " f"(expected one of {list(SIM_VARS)})"
    )


def load_ensemble(files: Sequence[Path], variable: str | None = None) -> xr.Dataset:
    """
    Open the member files as one ensemble.

    Parameters
    ----------
    files : sequence of pathlib.Path
        Per-member ``dh`` files.
    variable : str or None, optional
        Field to compare; chosen from what the files carry when None.

    Returns
    -------
    xarray.Dataset
        ``dh`` with a member dimension labelled by :func:`member_label`.

    Raises
    ------
    ValueError
        If the files do not carry the field being compared.
    """
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)  # pylint: disable=no-member
    # ISMIP7 file names carry none of the identifiers the glacier
    # preprocessor extracts, so every one of its dimensions is switched off
    # and the member dimension is attached here instead.
    ds = xr.open_mfdataset(
        [str(f) for f in files],
        preprocess=partial(
            preprocess_netcdf,
            process_config=False,
            exp_dim=None,
            rgi_dim=None,
            uq_dim=None,
            gcm_dim=None,
        ),
        decode_times=coder,
        combine="nested",
        concat_dim=MEMBER_DIM,
        join="outer",
        compat="no_conflicts",
    )
    try:
        name = simulated_variable(ds, variable)
    except ValueError as err:
        raise ValueError(f"{err} in {files[0]}") from err
    if name not in THICKNESS_VARS:
        logger.warning(
            "Comparing %r against observed thickness change: these are different quantities "
            "(%s also moves with the bed, and carries firn the observations are corrected for)",
            name,
            name,
        )
    else:
        logger.info("Comparing %r", name)
    ds = ds[[name]].assign_coords({MEMBER_DIM: [member_label(Path(f)) for f in files]})
    # A grid-mapping variable rides along as a scalar coordinate and would
    # otherwise turn up as ``mapping_x``/``mapping_y`` columns in the tables.
    ds = ds.drop_vars([v for v in NON_FIELD_VARS if v in ds.coords])
    return ds.rename({name: OBS_VAR})


def match_records(sim: xr.Dataset, obs: xr.Dataset, tolerance_days: float = DEFAULT_TIME_TOLERANCE_DAYS) -> xr.Dataset:
    """
    Pick, for every observed record, the model step nearest in time.

    Both sides are cumulative from the same reference date, but they are not
    stamped alike: an observed product is dated on the day its record ends,
    while PISM dates a spatial record at the middle of its reporting
    interval. The nearest model step within ``tolerance_days`` stands in for
    each observed date and is relabelled with it, so the two can be joined.

    Parameters
    ----------
    sim : xarray.Dataset
        Ensemble with a ``time`` dimension.
    obs : xarray.Dataset
        Observations with a ``time`` dimension.
    tolerance_days : float, optional
        Largest offset allowed between an observed record and its model step.

    Returns
    -------
    xarray.Dataset
        The matched model steps, on the observed dates.

    Raises
    ------
    ValueError
        If no observed record has a model step within the tolerance.
    """
    tolerance = datetime.timedelta(days=float(tolerance_days))
    index = sim.indexes["time"]
    positions = index.get_indexer(obs.indexes["time"], method="nearest", tolerance=tolerance)
    kept = [(i, t) for i, t in zip(positions, obs["time"].values) if i >= 0]
    if not kept:
        raise ValueError(
            f"no model step within {tolerance_days:g} days of an observed record "
            f"(model {index[0]} to {index[-1]}, observed {obs['time'].values})"
        )
    for i, t in kept:
        offset = abs(index[i] - t)
        logger.info("Observed record %s matched to model step %s (%s apart)", t, index[i], offset)
    matched = sim.isel(time=[i for i, _ in kept]).assign_coords(time=[t for _, t in kept])
    return matched


def align_to_observations(
    sim: xr.Dataset, obs: xr.Dataset, tolerance_days: float = DEFAULT_TIME_TOLERANCE_DAYS
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Put the ensemble on the observed grid and the observed dates.

    Every observed record is paired with the nearest model step
    (:func:`match_records`); for Smith's single total that is the one model
    step closest to the date it reports.

    Parameters
    ----------
    sim : xarray.Dataset
        Ensemble.
    obs : xarray.Dataset
        Observations.
    tolerance_days : float, optional
        Largest offset allowed between an observed record and its model step.

    Returns
    -------
    tuple of xarray.Dataset
        Aligned ensemble and observations.

    Raises
    ------
    ValueError
        If no observed record has a model step near it, which would
        otherwise be reported as statistics over nothing.
    """
    # Steps first: regridding is eager, so only the matched ones are read.
    sim = match_records(sim, obs, tolerance_days)
    sim = to_observed_grid(sim, obs)
    sim, obs = xr.align(sim, obs, join="inner")
    if sim.sizes.get("time", 0) == 0:
        raise ValueError("the ensemble and the observations share no time step")
    logger.info("Comparing %d member(s) over %d shared time step(s)", sim.sizes[MEMBER_DIM], sim.sizes["time"])
    return sim, obs


def error_stats(sim: xr.DataArray, obs: xr.DataArray, dim: str = MEMBER_DIM) -> xr.Dataset:
    """
    Per-member RMSE, MAE and bias over every dimension but the member one.

    All three are reported because they answer different questions: RMSE is
    what the Gaussian likelihood is built on and is driven by the worst
    cells, MAE says what a typical cell is off by, and bias says whether the
    member is systematically thick or thin. A member can have a small bias
    and a large RMSE, or the reverse, and only the pair tells a member that
    is wrong everywhere from one that is wrong in one place.

    Parameters
    ----------
    sim : xarray.DataArray
        Simulated field with a member dimension.
    obs : xarray.DataArray
        Observed field on the same grid.
    dim : str, optional
        Member dimension.

    Returns
    -------
    xarray.Dataset
        ``rmse``, ``mae``, ``bias`` and the number of cells each was taken
        over -- the count matters, because members that cover different parts
        of the observations are not being scored on the same thing.
    """
    over = [d for d in sim.dims if d != dim]
    error = sim - obs
    units = obs.attrs.get("units", "")
    stats = xr.Dataset(
        {
            "rmse": np.sqrt((error**2).mean(dim=over, skipna=True)),
            "mae": abs(error).mean(dim=over, skipna=True),
            "bias": error.mean(dim=over, skipna=True),
            "n_cells": error.notnull().sum(dim=over),
        }
    )
    for name in ("rmse", "mae", "bias"):
        stats[name].attrs["units"] = units
    return stats


def score_product(
    sim: xr.Dataset,
    obs: xr.Dataset,
    output_dir: Path,
    *,
    fudge_factors: Sequence[float] = DEFAULT_FUDGE_FACTORS,
    reduction: str = "blocks",
    n_samples: int = DEFAULT_N_SAMPLES,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
) -> tuple[xr.Dataset, pd.DataFrame]:
    """
    Score an ensemble against one observed product.

    Parameters
    ----------
    sim : xarray.Dataset
        Ensemble, already on the observed grid.
    obs : xarray.Dataset
        Observations with their uncertainty.
    output_dir : pathlib.Path
        Directory the product's table and NetCDF go to.
    fudge_factors : sequence of float, optional
        Inflations of the observed error, one filter each.
    reduction : str, optional
        How the cells are collapsed into the log-likelihood.
    n_samples : int, optional
        Draws with replacement that resolve the weights into counts.
    n_boot : int, optional
        Bootstrap resamples of the RMSE ranking.
    seed : int, optional
        Seed of the resampler and the bootstrap.

    Returns
    -------
    xarray.Dataset
        Weights, counts, ESS and log-likelihood on ``(fudge_factor, uq_id)``.
    pandas.DataFrame
        One row per member and fudge factor: the error statistics, the
        bootstrap ranking and the weights.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    (stats,) = compute(error_stats(sim[OBS_VAR], obs[OBS_VAR]), desc=f"{output_dir.name}: error statistics")
    # The ranking compares fields, not series, so it is taken on the record's
    # mean rather than once per time step.
    ranking = rank_by_bootstrap_rmse(
        sim[OBS_VAR].mean(dim="time"),
        obs[OBS_VAR].mean(dim="time"),
        n_boot=n_boot,
        seed=seed,
        dim=MEMBER_DIM,
    )
    weighted = importance_weights(
        sim,
        obs,
        OBS_VAR,
        fudge_factors=tuple(fudge_factors),
        n_samples=n_samples,
        seed=seed,
        dim=MEMBER_DIM,
        sum_dims=("time", "y", "x"),
        reduction=reduction,
    )

    table = weighted[["log_likelihood", "weights", "counts"]].to_dataframe().reset_index()
    table = table.join(weighted["ess"].to_dataframe(), on="fudge_factor", rsuffix="_ess")
    table = table.merge(stats.to_dataframe().reset_index(), on=MEMBER_DIM)
    table = table.merge(ranking.to_dataframe().reset_index(), on=MEMBER_DIM)
    table = table.sort_values(["fudge_factor", "rmse"])

    # The three share only their member coordinate; ``override`` says so and
    # keeps xarray from warning that its default will change.
    xr.merge([weighted, stats, ranking], compat="override").to_netcdf(output_dir / "importance_sampling.nc")
    table.to_csv(output_dir / "importance_sampling.csv", index=False)
    logger.info(
        "%s: best RMSE %s (%.3f m), %d member(s) tied",
        output_dir.name,
        ranking.attrs["best"],
        float(ranking["rmse_mean"].min()),
        int(ranking["tied_with_best"].sum()),
    )
    return weighted, table


def joint_posterior(
    log_likes: Mapping[str, xr.DataArray],
    output_dir: Path,
    *,
    n_samples: int = DEFAULT_N_SAMPLES,
    seed: int = 0,
) -> tuple[xr.Dataset, pd.DataFrame]:
    """
    Sum the log-likelihoods over the observed products.

    The members are shared parameter draws, so a member's evidence against
    Khan and against Smith is evidence about the same thing and adds.

    Parameters
    ----------
    log_likes : mapping of str to xarray.DataArray
        Per-product log-likelihood on ``(fudge_factor, uq_id)``.
    output_dir : pathlib.Path
        Directory the joint table and NetCDF go to.
    n_samples : int, optional
        Draws with replacement that resolve the weights into counts.
    seed : int, optional
        Seed of the resampler.

    Returns
    -------
    xarray.Dataset
        Joint weights, counts, ESS and log-likelihood.
    pandas.DataFrame
        One row per member and fudge factor.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    total, members = joint_log_likelihood(log_likes, dim=MEMBER_DIM)
    logger.info("Joint posterior over %d product(s) and %d shared member(s)", len(log_likes), len(members))
    weighted = weights_from_log_likelihood(total, dim=MEMBER_DIM, n_samples=n_samples, seed=seed)
    table = weighted[["log_likelihood", "weights", "counts"]].to_dataframe().reset_index()
    table = table.join(weighted["ess"].to_dataframe(), on="fudge_factor", rsuffix="_ess")
    table = table.sort_values(["fudge_factor", "weights"], ascending=[True, False])
    weighted.to_netcdf(output_dir / "importance_sampling.nc")
    table.to_csv(output_dir / "importance_sampling.csv", index=False)
    return weighted, table


def run_pipeline(
    run_dir: Path | str,
    observations: Sequence[Path | str],
    output_path: Path | str,
    *,
    pattern: str = "dh_*.nc",
    variable: str | None = None,
    relative: float = DEFAULT_RELATIVE_ERROR,
    floor: float = DEFAULT_ERROR_FLOOR,
    max_error: float | None = DEFAULT_MAX_ERROR,
    fudge_factors: Sequence[float] = DEFAULT_FUDGE_FACTORS,
    reduction: str = "blocks",
    n_samples: int = DEFAULT_N_SAMPLES,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    tolerance_days: float = DEFAULT_TIME_TOLERANCE_DAYS,
) -> pd.DataFrame:
    """
    Score an ensemble against every observed product and weigh its members.

    Parameters
    ----------
    run_dir : Path or str
        Directory holding the per-member ``dh`` files.
    observations : sequence of Path or str
        Observed ``dh`` products.
    output_path : Path or str
        Directory the results are written to.
    pattern : str, optional
        Glob the member files match.
    variable : str or None, optional
        Field to compare; chosen from what the member files carry when None.
    relative, floor : float, optional
        Relative error and floor of the observed uncertainty.
    max_error : float or None, optional
        Largest uncertainty a cell may carry and still be scored, metres.
    fudge_factors : sequence of float, optional
        Inflations of the observed error, one filter each.
    reduction : str, optional
        How the cells are collapsed into the log-likelihood.
    n_samples : int, optional
        Draws with replacement that resolve the weights into counts.
    n_boot : int, optional
        Bootstrap resamples of the RMSE ranking.
    seed : int, optional
        Seed of the resampler and the bootstrap.
    tolerance_days : float, optional
        Largest offset between an observed record and the model step that
        stands in for it.

    Returns
    -------
    pandas.DataFrame
        Every product's rows, with a ``product`` column.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    files = find_member_files(run_dir, pattern, observations)

    tables = []
    log_likes: dict[str, xr.DataArray] = {}
    for observed in progress_bar([Path(o) for o in observations], desc="Products", unit="product"):
        product = product_name(observed)
        obs = load_observations(observed, relative, floor, max_error=max_error)
        sim, obs = align_to_observations(load_ensemble(files, variable), obs, tolerance_days)
        weighted, table = score_product(
            sim,
            obs,
            output_path / product,
            fudge_factors=fudge_factors,
            reduction=reduction,
            n_samples=n_samples,
            n_boot=n_boot,
            seed=seed,
        )
        log_likes[product] = weighted["log_likelihood"]
        tables.append(table.assign(product=product))

    if len(log_likes) > 1:
        _, joint = joint_posterior(log_likes, output_path / "joint", n_samples=n_samples, seed=seed)
        tables.append(joint.assign(product="joint"))

    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(output_path / "importance_sampling_summary.csv", index=False)
    logger.info("Wrote %s", output_path / "importance_sampling_summary.csv")
    return summary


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
    parser.description = "Importance-sample an ISMIP7 Greenland ensemble against observed thickness change."
    # Repeatable rather than nargs="+": a greedy list in front of two
    # positionals swallows them, so RUN_DIR and OUTPUT_PATH could only be
    # reached through a "--" separator, and even -h landed inside the list.
    parser.add_argument(
        "--observations",
        action="append",
        required=True,
        metavar="FILE",
        help="Observed dh product, e.g. the staged dh_smith_* file. Repeat for more than one.",
    )
    parser.add_argument(
        "--pattern",
        default="dh_*.nc",
        help="Glob the per-member dh files match. The observed products and anything in an 'observations' "
        "directory are never taken as members.",
    )
    parser.add_argument(
        "--variable",
        default=None,
        help=f"Field to compare. Default: whichever of {list(SIM_VARS)} the member files carry.",
    )
    parser.add_argument(
        "--relative-error",
        type=float,
        default=DEFAULT_RELATIVE_ERROR,
        help="Observed uncertainty as a fraction of the absolute value.",
    )
    parser.add_argument(
        "--error-floor",
        type=float,
        default=DEFAULT_ERROR_FLOOR,
        help="Smallest observed uncertainty, metres.",
    )
    parser.add_argument(
        "--max-error",
        type=float,
        default=DEFAULT_MAX_ERROR,
        help="Drop cells whose uncertainty exceeds this, metres; negative keeps every cell.",
    )
    # Comma-separated, not nargs="+", for the same reason --observations is
    # repeatable: a greedy list would reach past itself into RUN_DIR.
    parser.add_argument(
        "--fudge-factors",
        type=lambda s: [float(part) for part in s.split(",")],
        default=list(DEFAULT_FUDGE_FACTORS),
        metavar="F[,F...]",
        help="Inflations of the observed error, one filter each.",
    )
    parser.add_argument(
        "--reduction",
        choices=REDUCTIONS,
        default="blocks",
        help="How the cells are collapsed into the log-likelihood.",
    )
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES, help="Draws resolving weights to counts.")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="Bootstrap resamples of the RMSE ranking.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the resampler and the bootstrap.")
    parser.add_argument(
        "--time-tolerance",
        type=float,
        default=DEFAULT_TIME_TOLERANCE_DAYS,
        metavar="DAYS",
        help="How far an observed record may sit from the nearest model step (PISM stamps spatial output "
        "mid-interval) and still be compared with it.",
    )
    parser.add_argument(
        "RUN_DIR",
        nargs=1,
        help="Directory searched recursively for the member dh files, as written by "
        "pism-ismip7-greenland-postprocess-dh.",
    )
    parser.add_argument("OUTPUT_PATH", nargs=1, help="Directory to write the results into.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    output_path = Path(args.OUTPUT_PATH[0])
    output_path.mkdir(parents=True, exist_ok=True)
    setup_logging(output_path / "importance_sampling.log")

    summary = run_pipeline(
        args.RUN_DIR[0],
        args.observations,
        output_path,
        pattern=args.pattern,
        variable=args.variable,
        relative=args.relative_error,
        floor=args.error_floor,
        max_error=args.max_error if args.max_error >= 0 else None,
        fudge_factors=args.fudge_factors,
        reduction=args.reduction,
        n_samples=args.n_samples,
        n_boot=args.n_boot,
        seed=args.seed,
        tolerance_days=args.time_tolerance,
    )
    logger.info("\n%s", summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    __spec__ = None  # type: ignore
    raise SystemExit(main())
