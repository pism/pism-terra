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
Join the per-region files of a run's legs into one record.

A run is split into legs -- an init leg, a historical leg, a projection leg --
and each writes its own spatial output, so :mod:`pism_terra.postprocess_scalar`
and :mod:`pism_terra.ismip7.postprocess_flux` write one per-region file per
leg. This module puts those files end to end along ``time``. It only reads
the reduced files, never the gridded output, so it needs neither a Dask
cluster nor any memory to speak of.

Time is handled as numbers rather than as dates. The legs may count from
different reference dates or in different units, so every axis is brought onto
the first leg's reference in seconds, and rounded to the whole second: PISM's
clock can drift by a fraction of a second within a leg (see
https://github.com/pism/pism/issues/597), and stamps that differ by that much
between two members do not line up when the members are combined.

Console entry point ``pism-postprocess-join``; the ISMIP7 Greenland run
scripts call it after the per-leg reductions.
"""

from __future__ import annotations

import logging
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Sequence
from pathlib import Path

import cftime
import numpy as np
import xarray as xr

from pism_terra.log import setup_logging

logger = logging.getLogger(__name__)

#: Slack, in seconds, when comparing the time stamps of two legs.
TOLERANCE = 1.0


def _to_seconds(values: np.ndarray, units: str, calendar: str, target: str) -> np.ndarray:
    """
    Express CF time values in another reference, rounded to whole seconds.

    Parameters
    ----------
    values : numpy.ndarray
        Time values in ``units``.
    units : str
        CF units of ``values``, e.g. ``"days since 1850-01-01"``.
    calendar : str
        CF calendar both references are in.
    target : str
        CF units to convert to; must count seconds.

    Returns
    -------
    numpy.ndarray
        The values in ``target``, as float64.
    """
    zero, one = cftime.num2date([0, 1], units, calendar)
    scale = (one - zero).total_seconds()
    offset = float(cftime.date2num(zero, target, calendar))
    return np.round(np.asarray(values, dtype="float64") * scale + offset)


def _read_leg(path: Path, target: str | None, calendar: str | None) -> tuple[xr.Dataset, str, str]:
    """
    Read one leg's region file with its time axis in seconds.

    Parameters
    ----------
    path : pathlib.Path
        Per-region file.
    target : str or None
        CF units to bring the time axis to; ``None`` keeps the file's own
        reference date.
    calendar : str or None
        Calendar the file has to be in; ``None`` accepts any.

    Returns
    -------
    tuple of (xarray.Dataset, str, str)
        The loaded dataset, the units of its time axis and its calendar.

    Raises
    ------
    ValueError
        If the file has no time axis or records, or another calendar.
    """
    with xr.open_dataset(path, decode_times=False, decode_timedelta=False) as opened:
        ds = opened.load()
    if "time" not in ds.dims or "time" not in ds.coords or ds.sizes["time"] == 0:
        raise ValueError(f"{path} has no time records")
    attrs = dict(ds["time"].attrs)
    units = attrs["units"]
    own_calendar = attrs.get("calendar", "standard")
    if calendar is not None and own_calendar != calendar:
        raise ValueError(f"{path} is in the {own_calendar!r} calendar, the other legs in {calendar!r}")
    if target is None:
        target = f"seconds since {units.split(' since ', 1)[1]}"

    ds = ds.assign_coords(time=("time", _to_seconds(ds["time"].values, units, own_calendar, target)))
    ds["time"].attrs = {**attrs, "units": target, "calendar": own_calendar}
    bounds = attrs.get("bounds")
    if bounds in ds:
        ds[bounds] = (ds[bounds].dims, _to_seconds(ds[bounds].values, units, own_calendar, target))
    return ds, target, own_calendar


def _span(ds: xr.Dataset) -> tuple[float, float]:
    """
    Give the interval a leg covers.

    Parameters
    ----------
    ds : xarray.Dataset
        Leg from :func:`_read_leg`.

    Returns
    -------
    tuple of float
        Start and end, from the time bounds when the file has them and from
        the stamps otherwise.
    """
    bounds = ds["time"].attrs.get("bounds")
    values = ds[bounds].values if bounds in ds else ds["time"].values
    return float(values.min()), float(values.max())


def _check_regions(legs: Sequence[xr.Dataset], paths: Sequence[Path]) -> None:
    """
    Refuse legs that were reduced over different regions or carry different units.

    Parameters
    ----------
    legs : sequence of xarray.Dataset
        Legs from :func:`_read_leg`.
    paths : sequence of pathlib.Path
        Their files, for the message.

    Raises
    ------
    ValueError
        If a non-time coordinate, or the units of a shared variable, differ
        from the last leg's.
    """
    last = legs[-1]
    for leg, path in zip(legs[:-1], paths[:-1]):
        for name in set(leg.coords) ^ set(last.coords):
            raise ValueError(f"{path} and {paths[-1]} do not both have the coordinate {name!r}")
        for name in set(last.coords) - {"time"}:
            if not np.array_equal(leg[name].values, last[name].values):
                raise ValueError(f"{path} and {paths[-1]} differ in {name!r}; reduce every leg over the same outlines")
        for name in set(leg.data_vars) & set(last.data_vars):
            units, expected = leg[name].attrs.get("units"), last[name].attrs.get("units")
            if units != expected:
                raise ValueError(f"{name} is in {units!r} in {path} and in {expected!r} in {paths[-1]}")


def join_legs(infiles: Sequence[Path | str], outfile: Path | str) -> Path:
    """
    Put the per-region files of consecutive legs end to end.

    The legs are ordered by their time axes, not by the order given. Where a
    leg runs past the start of the next one, the next one's records are
    used, since that is the state the run continued from. A record stamped
    exactly at the junction belongs to the leg that ends there.

    Variables that do not depend on time (``area``, ``pism_config``) and the
    attributes come from the last leg. A variable only some legs report is
    missing (NaN) in the others.

    Parameters
    ----------
    infiles : sequence of pathlib.Path or str
        Per-region files, one per leg.
    outfile : pathlib.Path or str
        File to write.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    FileNotFoundError
        If a leg's file does not exist. A record that silently lacks a leg
        would pass for a complete one.
    ValueError
        If no file is given, ``outfile`` is one of the inputs, or the legs
        cannot be joined (regions, units or calendars differ).
    """
    paths = [Path(p) for p in infiles]
    outfile = Path(outfile)
    if not paths:
        raise ValueError("no files to join")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"cannot join the legs, no such file: {', '.join(missing)}")
    if outfile.resolve() in {p.resolve() for p in paths}:
        raise ValueError(f"{outfile} is both an input and the output")

    legs: list[xr.Dataset] = []
    target = calendar = None
    for path in paths:
        ds, target, calendar = _read_leg(path, target, calendar)
        legs.append(ds)
    order = sorted(range(len(legs)), key=lambda i: _span(legs[i]))
    legs, paths = [legs[i] for i in order], [paths[i] for i in order]
    _check_regions(legs, paths)

    pieces: list[xr.Dataset] = []
    reached = -np.inf
    for i, (leg, path) in enumerate(zip(legs, paths)):
        start = _span(leg)[0]
        if np.isfinite(reached) and start - reached > TOLERANCE and leg["time"].attrs.get("bounds") in leg:
            logger.warning("Gap of %.1f days before %s", (start - reached) / 86400.0, path.name)
        stamps = leg["time"].values
        keep = np.ones(stamps.size, dtype=bool)
        if i + 1 < len(legs):
            keep &= stamps <= _span(legs[i + 1])[0] + TOLERANCE
        if pieces:
            keep &= stamps > pieces[-1]["time"].values[-1] + TOLERANCE
        if not keep.all():
            logger.info("%s: %d of %d records are covered by another leg", path.name, (~keep).sum(), keep.size)
        if not keep.any():
            continue
        piece = leg.isel(time=keep)
        pieces.append(piece[[v for v in piece.data_vars if "time" in piece[v].dims]])
        reached = _span(piece)[1]

    names = [set(p.data_vars) for p in pieces]
    partial = sorted(str(v) for v in set.union(*names) - set.intersection(*names))
    if partial:
        logger.warning("Not reported by every leg, so missing in part of the record: %s", ", ".join(partial))

    joined = xr.concat(
        pieces,
        dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
        combine_attrs="override",
    )
    last = legs[-1]
    joined = joined.assign({v: last[v] for v in last.data_vars if "time" not in last[v].dims})
    for name in set(last.data_vars) & set(joined.data_vars):
        joined[name].attrs = dict(last[name].attrs)
    joined.attrs = {**last.attrs, "legs": " ".join(p.name for p in paths)}

    joined = joined.drop_encoding()
    encoding: dict = {str(v): {"zlib": True, "complevel": 2} for v in joined.data_vars}
    encoding["time"] = {"dtype": "float64", "_FillValue": None}
    for name in joined.coords:
        # A char array rather than NC_STRING; see make_cdo_readable.
        if joined[name].dtype.kind in {"U", "S", "O"}:
            encoding[str(name)] = {"dtype": "S1"}
    outfile.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing %d records from %d legs to %s", joined.sizes["time"], len(legs), outfile)
    joined.to_netcdf(outfile, encoding=encoding)
    return outfile


def main(argv: Sequence[str] | None = None) -> None:
    """
    Run the ``pism-postprocess-join`` command line tool.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; ``None`` (default) uses ``sys.argv``.
    """
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.description = "Join the per-region files of a run's legs along time into one file."
    parser.add_argument("OUTFILE", help="File to write.")
    parser.add_argument("LEGFILE", nargs="+", help="Per-region file of each leg, in any order.")
    options = parser.parse_args(argv)

    outfile = Path(options.OUTFILE)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(outfile.resolve().parent / "postprocess.log")
    join_legs(options.LEGFILE, outfile)


if __name__ == "__main__":
    __spec__ = None  # type: ignore
    main()
