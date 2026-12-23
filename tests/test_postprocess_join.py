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
Tests for :mod:`pism_terra.postprocess_join`.

Covers the joined record's span and order, the sub-second drift of PISM's
clock, legs counting from different references, overlapping legs, variables
only some legs report, a run past 2262, and the inputs that are refused.
"""

from __future__ import annotations

from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr

from pism_terra.postprocess_join import join_legs, main
from pism_terra.workflow import make_cdo_readable

UNITS = "seconds since 1850-01-01"


def write_leg(
    path: Path,
    years: tuple[int, int],
    value: float,
    *,
    units: str = UNITS,
    drift: float = 0.0,
    regions: tuple[str, ...] = ("GIS_CE", "GIS_GIS"),
    bounds: bool = True,
    **extra: float,
) -> Path:
    """
    Write one leg's region file: yearly records stamped mid-interval.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    years : tuple of int
        First year and the year after the last.
    value : float
        Value of ``ice_mass`` in every record.
    units : str, optional
        CF units of the time axis.
    drift : float, optional
        Added to the time stamps and bounds, in ``units``.
    regions : tuple of str, optional
        Region names.
    bounds : bool, optional
        Write ``time_bounds``.
    **extra : float
        Further variables and their value.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    edges = np.array([cftime.date2num(cftime.datetime(y, 1, 1), units, "standard") for y in range(*years)] + [0.0])
    edges[-1] = cftime.date2num(cftime.datetime(years[1], 1, 1), units, "standard")
    edges = edges + drift
    shape = (edges.size - 1, len(regions))
    ds = xr.Dataset(
        {
            name: (("time", "region"), np.full(shape, v), {"units": "kg"})
            for name, v in {"ice_mass": value, **extra}.items()
        },
        coords={"region": list(regions)},
    )
    ds["area"] = ("region", np.arange(len(regions), dtype="float64"), {"units": "m^2"})
    attrs = {"units": units, "calendar": "standard"}
    if bounds:
        ds["time_bounds"] = (("time", "nv"), np.stack([edges[:-1], edges[1:]], axis=1))
        attrs["bounds"] = "time_bounds"
    ds = ds.assign_coords(time=("time", 0.5 * (edges[:-1] + edges[1:]), attrs))
    ds.attrs["title"] = path.stem
    make_cdo_readable(ds, "region").to_netcdf(path)
    return path


def test_joins_the_legs_in_time_order(tmp_path: Path):
    """
    The record spans all legs, whatever order they are given in, with the last leg's metadata.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    init = write_leg(tmp_path / "init.nc", (1958, 1990), 1.0)
    hist = write_leg(tmp_path / "hist.nc", (1990, 2015), 2.0)
    proj = write_leg(tmp_path / "proj.nc", (2015, 2301), 3.0)
    out = join_legs([proj, init, hist], tmp_path / "new" / "full.nc")

    coder = xr.coders.CFDatetimeCoder(time_unit="s")
    with xr.open_dataset(out, decode_times=coder) as ds:
        np.testing.assert_array_equal(ds.time.dt.year, np.arange(1958, 2301))
        assert ds["ice_mass"].dims == ("time", "region")
        # By year, not ``sel(time=slice("2015", "2300"))``: pandas resolves a
        # year string to its last nanosecond, which overflows after 2262 even
        # on an index in seconds.
        year = ds.time.dt.year.values
        for (first, last), value in (((1958, 1989), 1.0), ((1990, 2014), 2.0), ((2015, 2300), 3.0)):
            assert (ds["ice_mass"].isel(time=(year >= first) & (year <= last)) == value).all()
        assert list(ds["region_name"].values) == ["GIS_CE", "GIS_GIS"]
        assert ds["area"].dims == ("region",)
        assert ds.attrs["title"] == "proj"
        assert ds.attrs["legs"] == "init.nc hist.nc proj.nc"
        # Contiguous bounds: no gap and no overlap at the junctions.
        np.testing.assert_array_equal(ds["time_bounds"].values[1:, 0], ds["time_bounds"].values[:-1, 1])


def test_members_line_up_after_the_clock_drifted(tmp_path: Path):
    """
    A leg whose stamps are 0.4 s early joins onto the same axis as one whose are not.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    main_leg = write_leg(tmp_path / "main.nc", (1990, 1995), 2.0)
    joined = []
    for name, drift in (("exact", 0.0), ("drifted", -0.428)):
        init = write_leg(tmp_path / f"{name}.nc", (1980, 1990), 1.0, drift=drift)
        joined.append(xr.load_dataset(join_legs([init, main_leg], tmp_path / f"full_{name}.nc"), decode_times=False))
    np.testing.assert_array_equal(joined[0]["time"], joined[1]["time"])
    np.testing.assert_array_equal(joined[0]["time_bounds"], joined[1]["time_bounds"])


def test_legs_may_count_from_different_references(tmp_path: Path):
    """
    Put days since 1900 and seconds since 1850 on one axis.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    init = write_leg(tmp_path / "init.nc", (1980, 1985), 1.0, units="days since 1900-01-01")
    hist = write_leg(tmp_path / "hist.nc", (1985, 1990), 2.0)
    with xr.open_dataset(join_legs([init, hist], tmp_path / "full.nc")) as ds:
        np.testing.assert_array_equal(ds.time.dt.year, np.arange(1980, 1990))
        assert ds.indexes["time"].is_monotonic_increasing


@pytest.mark.parametrize("bounds", [True, False])
def test_the_next_leg_wins_where_two_overlap(tmp_path: Path, bounds: bool):
    """
    A leg that ran past the start of the next one is cut there, so no record is counted twice.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    bounds : bool
        Whether the files carry time bounds.
    """
    init = write_leg(tmp_path / "init.nc", (1980, 1993), 1.0, bounds=bounds)
    hist = write_leg(tmp_path / "hist.nc", (1990, 1995), 2.0, bounds=bounds)
    with xr.open_dataset(join_legs([init, hist], tmp_path / "full.nc")) as ds:
        assert ds.indexes["time"].is_unique
        np.testing.assert_array_equal(np.unique(ds.time.dt.year), np.arange(1980, 1995))
        assert (ds["ice_mass"].sel(time=slice("1991", None)) == 2.0).all()


def test_a_variable_of_one_leg_is_missing_in_the_others(tmp_path: Path):
    """
    An init leg with another surface model may report other variables.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    init = write_leg(tmp_path / "init.nc", (1980, 1985), 1.0)
    hist = write_leg(tmp_path / "hist.nc", (1985, 1990), 2.0, melt=5.0)
    with xr.open_dataset(join_legs([init, hist], tmp_path / "full.nc")) as ds:
        assert ds["melt"].sel(time=slice(None, "1984")).isnull().all()
        assert (ds["melt"].sel(time=slice("1985", None)) == 5.0).all()
        assert ds["melt"].attrs["units"] == "kg"


def test_refuses_what_it_cannot_join(tmp_path: Path):
    """
    A missing leg, other regions, and writing over an input are errors, not a shorter record.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    init = write_leg(tmp_path / "init.nc", (1980, 1985), 1.0)
    other = write_leg(tmp_path / "other.nc", (1985, 1990), 1.0, regions=("GIS_NO", "GIS_GIS"))
    out = tmp_path / "full.nc"
    with pytest.raises(FileNotFoundError, match="absent.nc"):
        join_legs([init, tmp_path / "absent.nc"], out)
    with pytest.raises(ValueError, match="same outlines"):
        join_legs([init, other], out)
    with pytest.raises(ValueError, match="both an input and the output"):
        join_legs([init, other], init)
    assert not out.exists()


def test_command_line(tmp_path: Path):
    """
    ``pism-postprocess-join OUTFILE LEGFILE...`` writes the file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    init = write_leg(tmp_path / "init.nc", (1980, 1985), 1.0)
    hist = write_leg(tmp_path / "hist.nc", (1985, 1990), 2.0)
    main([str(tmp_path / "full.nc"), str(init), str(hist)])
    with xr.open_dataset(tmp_path / "full.nc") as ds:
        assert ds.sizes["time"] == 10
