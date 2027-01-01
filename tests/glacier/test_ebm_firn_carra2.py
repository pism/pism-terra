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
Tests for the cut-out of daily CARRA2 around glaciers.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import Transformer
from shapely.geometry import Point

from pism_terra import reanalysis
from pism_terra.glacier import ebm_firn_carra2
from pism_terra.glacier.climate import CARRA2_PROJ

SIZE = 12
UNITS = {"t2m": "K", "tp": "kg m**-2", "ssrd": "J m**-2", "ssr": "J m**-2", "strd": "J m**-2"}


def write_year(source: Path, name: str, year: int, shorts: dict[str, float], drop: int = 0) -> None:
    """
    Write a year of one request the way the CDS delivers it.

    Parameters
    ----------
    source : pathlib.Path
        Directory of the daily CARRA2.
    name : str
        Name of the request.
    year : int
        The year.
    shorts : dict
        Fields of the file, each to the factor its values are multiplied
        with: the value is the day of the year plus a hundredth of the column.
    drop : int, optional
        Days left out at the end.
    """
    request = {request.name: request for request in reanalysis.requests("carra2", "daily")}[name]
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")[: None if not drop else -drop]
    forecast = request.body["product_type"] == "forecast_based"
    # A forecast starts at noon of the day before and is valid at six of the day it covers.
    start = days - pd.Timedelta(hours=12) if forecast else days
    valid = days + pd.Timedelta(hours=6) if forecast else days
    values = days.dayofyear.to_numpy()[:, None, None] + 0.01 * np.arange(SIZE)[None, None, :] + np.zeros((1, SIZE, 1))
    ds = xr.Dataset(
        {
            short: (("time", "y", "x"), (factor * values).astype("float32"), {"units": UNITS.get(short, "1")})
            for short, factor in shorts.items()
        },
        coords={"time": ("time", start), "valid_time": ("time", valid)},
    )
    path = request.path(source, year)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


@pytest.fixture(name="source")
def fixture_source(tmp_path, monkeypatch) -> Path:
    """
    Write the daily CARRA2 of 2003 and 2004 on a grid of twelve cells a side.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        To make CARRA2's grid small.

    Returns
    -------
    pathlib.Path
        Directory of the daily CARRA2: the fields the model needs, the
        snowfall for both years and the skin temperature for 2003 only.
    """
    monkeypatch.setattr(reanalysis, "CARRA2_SIZE", SIZE)
    source = tmp_path / "carra2" / "daily"
    for year in (2003, 2004):
        write_year(source, "surface_temperature", year, {"t2m": 1.0})
        write_year(source, "precipitation", year, {"tp": 1.0, "ssrd": 86400.0, "ssr": 43200.0})
        write_year(source, "longwave_down", year, {"strd": 86400.0})
        for name in ("relative_humidity", "surface_pressure", "wind_speed", "snowfall"):
            write_year(source, name, year, {"field": 1.0})
    write_year(source, "skin_temperature", 2003, {"field": 1.0})
    orography = {request.name: request for request in reanalysis.requests("carra2", "daily")}["orography"]
    path = orography.path(source, reanalysis.STATIC_YEAR)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, columns = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")
    xr.Dataset(
        {"orog": (("y", "x"), (100.0 * rows + columns).astype("float32"))},
        coords={"latitude": (("y", "x"), 60.0 + 0.0 * rows), "longitude": (("y", "x"), 214.0 + 0.1 * columns)},
    ).to_netcdf(path)
    return source


def test_every_field_is_on_the_day_it_covers(source):
    """
    Cut two boxes out: the forecast fields line up with the analyses, and totals become rates.

    Parameters
    ----------
    source : pathlib.Path
        Directory of the synthetic daily CARRA2.
    """
    boxes = {"a": (slice(2, 5), slice(3, 7)), "b": (slice(0, 2), slice(10, 12))}
    out = ebm_firn_carra2.cut_out(source, [2004, 2003], boxes)
    a = out["a"]
    assert dict(a.sizes) == {"time": 731, "y": 3, "x": 4}
    assert pd.DatetimeIndex(a["time"].values).equals(pd.date_range("2003-01-01", "2004-12-31", freq="D"))
    day = a.sel(time="2004-03-01").isel(y=0)
    expected = 61 + 0.01 * np.arange(3, 7)
    for name in ("air_temp", "precipitation", "shortwave_down", "longwave_down", "wind_speed", "snowfall"):
        np.testing.assert_allclose(day[name], expected, rtol=1e-6, err_msg=name)
    np.testing.assert_allclose(day["shortwave_net"], 0.5 * expected, rtol=1e-6)
    assert a["shortwave_down"].attrs["units"] == "W m-2"
    assert a["precipitation"].attrs["units"] == "kg m-2 day-1"
    assert a["air_temp"].attrs["units"] == "K"
    # The skin temperature is there for one of the two years only.
    assert "skin_temperature" not in a and "snowfall" in a

    axis = ebm_firn_carra2.carra2_axis()
    np.testing.assert_allclose(a["x"], axis[3:7])
    np.testing.assert_allclose(a["y"], axis[2:5])
    np.testing.assert_allclose(a["orography"], 100.0 * np.arange(2, 5)[:, None] + np.arange(3, 7)[None, :])
    np.testing.assert_allclose(a["longitude"].isel(y=0), -146.0 + 0.1 * np.arange(3, 7))
    assert a.rio.crs is not None and a.attrs["rgi_id"] == "a"
    assert dict(out["b"].sizes) == {"time": 731, "y": 2, "x": 2}


def test_a_missing_or_short_year_stops_the_cut_out(source):
    """
    Ask for a year that is not there, then for one that is not whole.

    Parameters
    ----------
    source : pathlib.Path
        Directory of the synthetic daily CARRA2.
    """
    boxes = {"a": (slice(2, 5), slice(3, 7))}
    with pytest.raises(SystemExit, match="longwave_down 2005"):
        ebm_firn_carra2.cut_out(source, [2004, 2005], boxes)
    write_year(source, "wind_speed", 2003, {"field": 1.0}, drop=30)
    with pytest.raises(ValueError, match="holds 335 steps, not the 365 days of 2003"):
        ebm_firn_carra2.cut_out(source, [2003], boxes)


def test_the_box_is_the_staged_domain(tmp_path):
    """
    Find the box of an outline at site B of Gulkana Glacier.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    longitude, latitude = -145.410336, 63.285514
    outline = gpd.GeoDataFrame(
        {"rgi_id": ["RGI2000-v7.0-C-01-00001"], "crs": ["EPSG:32606"]},
        geometry=[Point(longitude, latitude).buffer(0.02)],
        crs="EPSG:4326",
    )
    rgi_file = tmp_path / "rgi.gpkg"
    outline.to_file(rgi_file)
    rows, columns = ebm_firn_carra2.domain_box("RGI2000-v7.0-C-01-00001", rgi_file)
    axis = ebm_firn_carra2.carra2_axis()
    x, y = Transformer.from_crs("EPSG:4326", CARRA2_PROJ, always_xy=True).transform(longitude, latitude)
    # About 1 km of outline, 5 km of buffer and three cells of 2.5 km on every side.
    for cells, here in ((axis[columns], x), (axis[rows], y)):
        assert cells[0] + 10_000.0 < here < cells[-1] - 10_000.0
        assert cells[-1] - cells[0] < 45_000.0
    with pytest.raises(ValueError, match="RGI id not found"):
        ebm_firn_carra2.domain_box("RGI2000-v7.0-C-01-99999", rgi_file)


def test_the_script_lists_or_writes(source, tmp_path, monkeypatch, capsys):
    """
    Run the command as a dry run and for real.

    Parameters
    ----------
    source : pathlib.Path
        Directory of the synthetic daily CARRA2.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        To give the glacier a box on the small grid.
    capsys : pytest.CaptureFixture
        To read what is printed.
    """
    monkeypatch.setattr(ebm_firn_carra2, "domain_box", lambda *_: (slice(2, 5), slice(3, 7)))
    arguments = ["--years", "2003", "2004", "--rgi-ids", "g", "--output-dir", str(tmp_path / "out"), "--no-progress"]
    ebm_firn_carra2.main([*arguments, "--dry-run", str(source)])
    printed = capsys.readouterr().out
    assert "g: 3 x 4 cells" in printed
    left_out = printed.split("not there for every year: ")[1]
    assert "skin_temperature" in left_out and "snowfall" not in left_out
    assert not list((tmp_path / "out").glob("*.nc"))

    ebm_firn_carra2.main([*arguments, str(source)])
    with xr.open_dataset(tmp_path / "out" / "carra2_daily_g_2003_2004.nc", decode_coords="all") as ds:
        assert ds.sizes["time"] == 731 and "longwave_down" in ds
        assert ds.rio.crs is not None
