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
Tests for the weather a stake run puts together from two stations.
"""

import argparse

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import CRS, Transformer

from pism_terra.glacier import webgm_model, webgm_stakes
from pism_terra.glacier.webgm import ureg

START, END = "2018-01-01", "2018-01-11"


def options(**changes) -> argparse.Namespace:
    """
    Return the options of a stake run.

    Parameters
    ----------
    **changes
        Options to change.

    Returns
    -------
    argparse.Namespace
        ``lapse_rate``, ``precipitation_factor``, ``gauge``, ``maximum_gap`` and ``relative_humidity``.
    """
    return argparse.Namespace(
        **{
            "lapse_rate": 6.5,
            "precipitation_factor": 2.0,
            "gauge": None,
            "maximum_gap": 24,
            "relative_humidity": 0.75,
            **changes,
        }
    )


def stations() -> dict[int, pd.DataFrame]:
    """
    Return two made-up station records, 400 m apart, that measure different things.

    Returns
    -------
    dict
        Station elevation to its hourly record over ten days.
    """
    index = pd.date_range(START, END, freq="1h", inclusive="left", name="time")
    lower = pd.DataFrame(
        {
            "air_temperature": -4.0,
            "relative_humidity": 0.8,
            "air_pressure": 90000.0,
            "wind_speed": 5.0,
            "precipitation_weighing": 0.5,
            "precipitation_stage": np.nan,
        },
        index=index,
    )
    upper = pd.DataFrame({"air_temperature": -8.0, "wind_speed": 9.0, "shortwave_down": 50.0}, index=index)
    # The upper station is silent for two days: too long to fill.
    upper.loc[index[48:96], ["air_temperature", "wind_speed"]] = np.nan
    lower.loc[index[:120], "precipitation_stage"] = 0.1
    return {1000: lower, 1400: upper}


def test_longest_gap():
    """Count the longest run of missing values."""
    assert webgm_stakes.longest_gap(pd.Series([1.0, 2.0])) == 0
    assert webgm_stakes.longest_gap(pd.Series([np.nan, 1.0, np.nan, np.nan, np.nan, 2.0, np.nan])) == 3
    assert webgm_stakes.longest_gap(pd.Series([np.nan, np.nan])) == 2


def test_weather_at_takes_each_variable_from_the_station_that_has_it():
    """Interpolate temperature between the stations, and take the rest from the nearest station with a record."""
    record, sources = webgm_stakes.weather_at(stations(), 1300.0, START, END, options())
    # 1300 m is nearer the upper station, but that one has a two-day gap: the lower one is the base.
    both = np.r_[0:48, 96:240]
    np.testing.assert_allclose(record["air_temperature"].to_numpy()[both], -7.0)
    np.testing.assert_allclose(record["air_temperature"].to_numpy()[48:96], -4.0 - 6.5e-3 * 300.0)
    assert sources["air_temperature"] == "1000 m and 1400 m, both in 192 of 240 h"
    np.testing.assert_allclose(record["air_pressure"], 90000.0 * np.exp(-300.0 / 8000.0))
    np.testing.assert_allclose(record["wind_speed"], 5.0)
    np.testing.assert_allclose(record["shortwave_down"], 50.0)
    assert sources["wind_speed"] == "1000 m" and sources["shortwave_down"] == "1400 m"
    assert "longwave_down" not in record and sources["longwave_down"] == "estimated"
    # The gauge with the most hours, times the factor.
    np.testing.assert_allclose(record["precipitation"], 1.0)
    assert sources["precipitation"].startswith("1000 m precipitation_weighing, 240 of 240 h")
    stage, _ = webgm_stakes.weather_at(stations(), 1300.0, START, END, options(gauge="precipitation_stage"))
    np.testing.assert_allclose(stage["precipitation"].to_numpy()[:120], 0.2)
    assert stage["precipitation"].isna().to_numpy()[120:].all()


def test_weather_at_says_what_is_missing():
    """Stop when no station has a variable the model cannot do without."""
    records = stations()
    del records[1400]
    with pytest.raises(SystemExit, match="shortwave_down"):
        webgm_stakes.weather_at(records, 1300.0, START, END, options())
    dry = stations()
    del dry[1000]["relative_humidity"]
    record, sources = webgm_stakes.weather_at(dry, 1300.0, START, END, options())
    np.testing.assert_allclose(record["relative_humidity"], 0.75)
    assert sources["relative_humidity"].startswith("assumed 0.75")
    with pytest.raises(SystemExit, match="precipitation"):
        webgm_stakes.weather_at(stations(), 1300.0, START, END, options(gauge="precipitation_disdrometer"))


def test_balance_at_and_stake_record(tmp_path):
    """
    Read a stake's row, and leave a balance without a date undefined.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    path = tmp_path / "stakes.csv"
    path.write_text("Year,site_name,spring_date,fall_date,elevation,bw,ba\n2018,B,2018/04/22,,1682,0.95,-0.72\n")
    row = webgm_stakes.stake_record(path, "B", 2018)
    assert row is not None
    assert row["elevation"] == 1682 and not isinstance(row["fall_date"], str)
    assert webgm_stakes.stake_record(path, "B", 2017) is None
    assert np.isnan(webgm_stakes.balance_at(None, row["fall_date"]))
    assert webgm_stakes.GULKANA.glaciology.name == "Input_Gulkana_Glaciological_Data.csv"

    path.write_text(
        "Year,site_name,spring_date,fall_date,elevation,bw,ba\n"
        "2018,D,2018/04/22,2018/09/01,1844,1.27,0.33\n"
        "2018,B,2018/04/22,2018/09/01,1682,0.95,-0.72\n"
        "2018,T,2018/04/22,2018/09/01,1870,,0.96\n"
        "2018,T,2018/04/23,2018/09/02,1871,,0.90\n"
        "2017,AU,2017/04/22,2017/09/01,1445,0.5,-2.0\n"
    )
    assert webgm_stakes.stakes_of(path, 2018) == ["B", "D"]
    assert not webgm_stakes.stakes_of(path, 2016)


def test_combine_stakes():
    """
    Put stakes run over different periods along ``stake_id``, named by ``stake_name``.
    """
    first = xr.Dataset(
        {"melt": ("time", [1.0, 2.0, 3.0], {"units": "kg m^-2 s^-1"})},
        coords={"time": pd.date_range("2018-01-01", periods=3, freq="1h")},
        attrs={"glacier": "Wolverine", "steps_not_converged": 0},
    )
    second = xr.Dataset(
        {"melt": ("time", [5.0, 6.0], {"units": "kg m^-2 s^-1"})},
        coords={"time": pd.date_range("2018-01-01 02:00", periods=2, freq="1h")},
        attrs={"glacier": "Wolverine", "steps_not_converged": 2},
    )
    table = pd.DataFrame({"stake": ["N", "C"], "elevation": [1001.0, 1294.0], "ba model": [-3.4, -2.1]})
    combined = webgm_stakes.combine_stakes([first, second], [7, 3], table)
    assert combined["melt"].dims == ("stake_id", "time") and combined.sizes == {"stake_id": 2, "time": 4}
    assert list(combined["stake_id"].values) == [7, 3]
    assert list(combined["stake_name"].values) == ["N", "C"]
    assert "elevation" in combined.coords and combined["ba_model"].dims == ("stake_id",)
    assert combined.attrs == {"glacier": "Wolverine"}
    assert combined["melt"].attrs["units"] == "kg m^-2 s^-1"
    by_name = combined.set_index(stake_id="stake_name")
    np.testing.assert_array_equal(by_name["melt"].sel(stake_id="C"), [np.nan, np.nan, 5.0, 6.0])
    np.testing.assert_array_equal(by_name["melt"].sel(stake_id="N"), [1.0, 2.0, 3.0, np.nan])


def test_spin_up_and_aquifer_options(tmp_path):
    """
    Spin a stake up from a monthly CARRA2 file, with the options a stake script takes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the CARRA2 file.
    """
    crs = CRS.from_epsg(3413)
    longitude, latitude = 18.5, 67.9
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(longitude, latitude)
    time = pd.date_range("2000-01-15", periods=36, freq="MS") + pd.Timedelta(days=14)
    shape = (len(time), 2, 2)
    season = 263.15 - 10.0 * np.cos(2.0 * np.pi * (time.month.to_numpy() - 1) / 12.0)
    monthly = xr.Dataset(
        {
            "air_temp": (("time", "y", "x"), np.broadcast_to(season[:, None, None], shape).copy(), {"units": "K"}),
            "precipitation": (("time", "y", "x"), np.full(shape, 3.0), {"units": "kg m^-2 day^-1"}),
            "orography": (("y", "x"), np.full((2, 2), 1400.0), {"units": "m"}),
            "spatial_ref": ((), 0, {"crs_wkt": crs.to_wkt()}),
        },
        coords={"time": time, "y": [y - 1000.0, y + 1000.0], "x": [x - 1000.0, x + 1000.0]},
    )
    path = tmp_path / "carra2_test.nc"
    monthly.to_netcdf(path)

    parser = argparse.ArgumentParser()
    parser.add_argument("--lapse-rate", type=float, default=6.5)
    webgm_stakes.add_spin_up_arguments(parser)
    webgm_stakes.add_aquifer_arguments(parser)
    args = parser.parse_args(
        ["--spin-up", str(path), "--spin-up-years", "1", "--spin-up-loops", "2", "--firn-aquifer"]
        + ["--aquifer-length", "100"]
    )
    settings = webgm_stakes.aquifer_parameters(args)
    assert settings["firn_aquifer"] is True and settings["aquifer_length"].to("m").magnitude == 100.0
    parameters = webgm_model.Parameters(**settings)

    position = (ureg.Quantity(latitude, "degree"), ureg.Quantity(longitude, "degree"), ureg.Quantity(1500.0, "m"))
    # The file ends in 2002: the year before the same day of the last year it reaches is repeated.
    column, summary = webgm_stakes.spin_up_at(args, position, "2020-05-10 11:00", parameters)
    assert summary.attrs["spin_up_start"] == "2001-05-10" and summary.attrs["spin_up_end"] == "2002-05-10"
    assert summary.attrs["carra2_cell_elevation_m"] == 1400.0 and summary.attrs["time_step_s"] == 3 * 3600.0
    assert 1 <= summary.attrs["loops"] <= 2 and column.snow_layers > 0
    row = webgm_stakes.spin_up_row(summary)
    assert row["spin up loops"] == summary.attrs["loops"] and row["firn depth"] >= 0.0

    elsewhere = (ureg.Quantity(60.4, "degree"), ureg.Quantity(-148.9, "degree"), ureg.Quantity(1000.0, "m"))
    with pytest.raises(SystemExit, match="does not cover 60.400 N, -148.900 E"):
        webgm_stakes.spin_up_at(args, elsewhere, "2020-05-10", parameters)

    args.spin_up_years = 5
    with pytest.raises(SystemExit, match="spin-up from 1997-05-10"):
        webgm_stakes.spin_up_at(args, position, "2020-05-10", parameters)
