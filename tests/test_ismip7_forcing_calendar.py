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
# Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA

"""
The ISMIP7 forcing files come out on the standard calendar, with bounds that cover their records.

The sources are in each GCM's own calendar (365-day for CESM2-WACCM); the
forcings ``pism-ismip7-greenland-prepare`` writes from them -- climate,
climate gradient and ocean -- are on the calendar of the runs, the CalFin
masks and the observations. The cdo chain runs for real here, on a few
cells and two years, so the tests need ``cdo`` and ``ncatted``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr

from pism_terra.ismip7.greenland import forcing

pytestmark = pytest.mark.skipif(
    shutil.which("cdo") is None or shutil.which("ncatted") is None, reason="needs cdo and ncatted"
)

NX, NY, DX = 3, 2, 1000.0
X0, Y0 = -720000.0, -3450000.0
GCM, PATHWAY, VERSION = "CESM2-WACCM", "historical", "v2"
#: 2016 is a leap year: its February tells the standard calendar from a 365-day one.
YEARS = (2015, 2016)

GRID = f"""gridtype  = projection
xsize     = {NX}
ysize     = {NY}
xfirst    = {X0}
xinc      = {DX}
yfirst    = {Y0}
yinc      = {DX}
grid_mapping_name = polar_stereographic
straight_vertical_longitude_from_pole = -45.0
latitude_of_projection_origin = 90.0
standard_parallel = 70.0
false_easting = 0.0
false_northing = 0.0
semi_major_axis = 6378137.0
inverse_flattening = 298.257223563
"""


def write_source(data_path: Path, short_hand: str, var: str, year: int, *, months: list[int], units: str) -> Path:
    """
    Write one year of one ISMIP7 variable, in a 365-day calendar, where the local mirror keeps it.

    Parameters
    ----------
    data_path : pathlib.Path
        Root of the local mirror.
    short_hand : str
        Forcing short hand of the tree (``"none"`` for none).
    var : str
        ISMIP7 variable name.
    year : int
        Year of the file.
    months : list of int
        Months stamped, mid-month: twelve for a monthly field, one for an annual one.
    units : str
        Units of the variable.

    Returns
    -------
    pathlib.Path
        The written file.
    """
    path = forcing._local_path(  # pylint: disable=protected-access
        year, data_path, "GrIS", GCM, PATHWAY, short_hand, var, VERSION
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    time = [cftime.datetime(year, month, 15, calendar="365_day") for month in months]
    data = np.ones((len(time), NY, NX), dtype="float32")
    xr.Dataset(
        {var: (("time", "y", "x"), data, {"units": units})},
        coords={"time": time, "y": Y0 + DX * np.arange(NY), "x": X0 + DX * np.arange(NX)},
    ).to_netcdf(path, encoding={"time": {"units": "days since 1850-01-01", "calendar": "365_day"}})
    return path


@pytest.fixture(name="grid_file")
def fixture_grid_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    Serve the cdo grid description from disk instead of S3.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture.

    Returns
    -------
    pathlib.Path
        The grid description.
    """
    grid_file = tmp_path / "grid.txt"
    grid_file.write_text(GRID)
    monkeypatch.setattr(forcing, "file_localizer", lambda *args, **kwargs: grid_file)
    return grid_file


@pytest.mark.parametrize(
    ("kind", "fields"),
    [("climate", {"acabf": "kg m-2 s-1", "dacabfdz": "kg m-3 s-1"}), ("ocean", {"tf": "deg_C"})],
)
def test_forcings_are_written_on_the_standard_calendar(
    tmp_path: Path, grid_file: Path, kind: str, fields: dict[str, str]
):
    """
    Every forcing file is on the standard calendar, its records and bounds included, whatever the sources use.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    grid_file : pathlib.Path
        The cdo grid description, served from disk.
    kind : str
        Forcing processed.
    fields : dict
        ISMIP7 variables of the forcing and their units.
    """
    assert grid_file.exists()
    data_path = tmp_path / "ISMIP7"
    short_hand = "none"
    for var, units in fields.items():
        months = [7] if var.startswith("d") else list(range(1, 13))
        for year in YEARS:
            write_source(data_path, short_hand, var, year, months=months, units=units)
    names = {"acabf": "climatic_mass_balance", "dacabfdz": "dclimatic_mass_balance_dz", "tf": "theta_ocean"}
    # ``pism-ismip7-greenland-prepare`` creates the output directory first.
    (tmp_path / "out").mkdir()

    files = forcing._process_single_forcing(  # pylint: disable=protected-access
        "GrIS",
        GCM,
        kind,
        tmp_path / "cache",
        tmp_path / "out",
        PATHWAY,
        VERSION,
        YEARS[0],
        YEARS[-1],
        short_hand,
        list(fields),
        {var: names[var] for var in fields},
        data_path=data_path,
        staging_path=tmp_path / "staging",
    )

    assert len(files) == (2 if kind == "climate" else 1)
    for path in files:
        with xr.open_dataset(path, decode_times=False) as raw:
            assert raw["time"].attrs["calendar"] == forcing.FORCING_CALENDAR == "standard"
        with xr.open_dataset(path, use_cftime=True) as ds:
            assert all(t.calendar == "standard" for t in ds["time"].values)
            bounds = ds[ds["time"].attrs["bounds"]].values
            years = sorted({t.year for t in ds["time"].values})
            assert years == list(YEARS)
            # Records sit at noon (``settaxis`` dropped a time written into
            # the date, which put them at midnight).
            assert {(t.hour, t.minute) for t in ds["time"].values} == {(12, 0)}
            if "gradient" in path.name:
                # One record a year, mid-year, bounded by the whole year (it
                # was bounded by July alone).
                assert [(t.month, t.day) for t in ds["time"].values] == [(7, 2)] * len(YEARS)
                assert [(b[0].year, b[0].month, b[0].day, b[1].year, b[1].month, b[1].day) for b in bounds] == [
                    (year, 1, 1, year + 1, 1, 1) for year in YEARS
                ]
                assert [(b[1] - b[0]).days for b in bounds] == [365, 366]
            else:
                # Twelve months a year; February 2016 spans the 29 days of a
                # leap year, which a 365-day calendar does not have.
                assert len(ds["time"]) == 12 * len(YEARS)
                february = [(b[1] - b[0]).days for b in bounds if b[0].month == 2]
                assert february == [28, 29]
                assert sum((b[1] - b[0]).days for b in bounds) == 365 + 366
