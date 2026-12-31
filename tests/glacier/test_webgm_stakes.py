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

from pism_terra.glacier import webgm_stakes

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
