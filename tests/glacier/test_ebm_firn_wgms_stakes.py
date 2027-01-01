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
Tests for the summer runs at stakes of the WGMS database.
"""

import numpy as np
import pandas as pd
import pytest

from pism_terra.glacier import ebm_firn, ebm_firn_forcing
from pism_terra.glacier import ebm_firn_wgms_stakes as stakes


def write_tables(folder):
    """
    Write a small database with the oddities of Storglaciaren's records.

    Parameters
    ----------
    folder : Path
        Where the two tables go.
    """
    rows = [
        # glacier, year, name, begin, end, lat, lon, elevation, balance, density, code
        (332, 2020, "15S1", "2019-09-17", "2020-09-10", 67.9026, 18.5755, 1356, -1.4, 917, "annual"),
        (332, 2020, "15S1", "2019-09-17", "2020-05-09", 67.9026, 18.5755, 1356, 0.85, 416, "winter"),
        (332, 2020, "16C", "2019-09-17", "2020-09-10", 67.9036, 18.5732, 1364, -1.0, 917, "annual"),
        (332, 2020, "16N1", "2019-09-17", "2020-05-09", 67.9045, 18.5734, 1360, 0.97, 416, "winter"),
        (332, 2020, "29C", "2019-09-17", "2020-09-10", 67.9100, 18.5300, 1503, 1.5, 917, "annual"),
        (332, 2024, "15C", "2023-09-03", "2024-09-14", 67.9035, 18.5756, 1356, -3.8, 917, "annual"),
        (332, 2024, "15C", "2023-09-03", "2024-09-14", 67.9035, 18.5756, 1356, 0.56, 367, "winter"),
        (332, 2023, "15C", "2022-09-06", "2023-03-28", 67.9035, 18.5756, 1356, -1.2, 917, "annual"),
        (332, 2023, "15C", "2022-09-06", "2023-03-28", 67.9035, 18.5756, 1356, 0.8, 400, "winter"),
        (1, 2020, "15S1", "2019-09-17", "2020-09-10", 46.0, 8.0, 3000, 9.9, 917, "annual"),
    ]
    columns = [
        "glacier_id",
        "year",
        "original_id",
        "begin_date",
        "end_date",
        "latitude",
        "longitude",
        "elevation",
        "balance",
        "density",
        "balance_code",
    ]
    points = pd.DataFrame(rows, columns=columns)
    points.assign(id=4700 + points.index).to_csv(folder / "mass_balance_point.csv", index=False)
    pd.DataFrame(
        {
            "glacier_id": [332, 332, 332],
            "year": [2020, 2023, 2024],
            "midseason_date": ["2020-05-09", "2023-03-28", "2024-04-15"],
            "end_date": ["2020-09-10", "2023-09-02", "2024-09-14"],
        }
    ).to_csv(folder / "mass_balance.csv", index=False)


def test_stake_season(tmp_path):
    """
    Take a stake's own records, a neighbour's winter balance, or a given one.

    Parameters
    ----------
    tmp_path : Path
        Pytest's temporary directory.
    """
    write_tables(tmp_path)
    points, seasons = stakes.read_points(tmp_path, 332), stakes.read_seasons(tmp_path, 332)
    assert set(points["glacier_id"]) == {332}
    assert stakes.stakes_of(points, 2020) == ["15S1", "16C", "29C"]
    assert not stakes.stakes_of(points, 2019)

    own = stakes.stake_season(points, seasons, "15S1", 2020)
    assert (own["annual"], own["winter"], own["density"], own["elevation"]) == (-1.4, 0.85, 416.0, 1356.0)
    assert (own["spring"], own["fall"]) == (pd.Timestamp("2020-05-09"), pd.Timestamp("2020-09-10"))
    assert not own["notes"]
    assert own["id"] == 4700

    near = stakes.stake_season(points, seasons, "16C", 2020)
    assert near["winter"] == 0.97
    assert "16N1" in near["notes"][0]

    with pytest.raises(SystemExit, match="--winter-balance"):
        stakes.stake_season(points, seasons, "29C", 2020)
    given = stakes.stake_season(points, seasons, "29C", 2020, winter_balance=2.0)
    assert given["winter"] == 2.0 and np.isnan(given["density"])
    assert given["spring"] == pd.Timestamp("2020-05-09")

    with pytest.raises(SystemExit, match="15S1"):
        stakes.stake_season(points, seasons, "99X", 2020)
    with pytest.raises(SystemExit, match="mass_balance_point.csv"):
        stakes.read_points(tmp_path / "nowhere", 332)


def test_stake_season_replaces_dates_that_cannot_be_right(tmp_path):
    """
    Use the glacier-wide dates where a winter ends in September or a year in March.

    Parameters
    ----------
    tmp_path : Path
        Pytest's temporary directory.
    """
    write_tables(tmp_path)
    points, seasons = stakes.read_points(tmp_path, 332), stakes.read_seasons(tmp_path, 332)
    late = stakes.stake_season(points, seasons, "15C", 2024)
    assert late["spring"] == pd.Timestamp("2024-04-15")
    assert "2024-09-14" in late["notes"][0]
    early = stakes.stake_season(points, seasons, "15C", 2023)
    assert early["fall"] == pd.Timestamp("2023-09-02")
    assert any("fall date" in note for note in early["notes"])
    with pytest.raises(SystemExit, match="--start"):
        stakes.stake_season(points, seasons.drop(index=2024), "15C", 2024)


def test_mean_albedo():
    """
    Weight the albedo by the incoming radiation and leave the dark hours out.
    """
    shortwave = np.array([50.0, 200.0, 600.0, 400.0])
    reflected = np.array([49.0, 160.0, 300.0, np.nan])
    assert stakes.mean_albedo(shortwave, reflected) == pytest.approx(460.0 / 800.0)
    assert np.isnan(stakes.mean_albedo(shortwave[:1], reflected[:1]))


def test_read_tarfala_station(tmp_path):
    """
    Put the season files on hourly UTC and drop what the sensors made up.

    Parameters
    ----------
    tmp_path : Path
        Pytest's temporary directory.
    """
    early = pd.DataFrame({"TIMESTAMP": pd.date_range("2020-06-01 12:10", periods=12, freq="10min")})
    early = early.assign(AirT2_Avg=2.0, RH2=80.0, SWin_Avg=600.0, SWout_Avg=300.0, LWin_Avg=300.0, LWout_Avg=316.0)
    early = early.assign(Wspeed=3.0, Rain_Tot=0.5)
    early.loc[3, "Rain_Tot"] = 357.0
    early.loc[0, "SWin_Avg"] = -6.0
    early.to_csv(tmp_path / "08_season_2020.csv", index=False)

    late = pd.DataFrame({"TIMESTAMP": pd.date_range("2024-06-01 12:10", periods=60, freq="10min")})
    late = late.assign(AirT2_Avg=0.0, RH2=0.3, SWin_Avg=100.0, SWout_Avg=50.0, LWin_Avg=-30.0, LWout_Avg=-20.0)
    late = late.assign(wspeed=0.0, Rain_Tot=0.0)
    late.loc[:5, "wspeed"] = 2.0
    late.loc[54:55, "AirT2_Avg"] = np.nan
    late.iloc[:57].to_csv(tmp_path / "11_season_2024.csv", index=False, na_rep="NaN")

    station = ebm_firn_forcing.read_tarfala_station(tmp_path)
    assert station.index[0] == pd.Timestamp("2020-06-01 11:00")
    assert station.index.freqstr == "h"
    first = station.iloc[0]
    assert first["air_temperature"] == 2.0 and first["relative_humidity"] == pytest.approx(0.8)
    assert first["shortwave_down"] == pytest.approx(500.0)
    assert first["precipitation"] == pytest.approx(2.5)
    assert station.iloc[1]["precipitation"] == pytest.approx(3.0)
    assert first["longwave_down"] == 300.0
    assert station.loc["2021"].isna().all().all()

    later = station.loc["2024-06-01 11:00":]
    sensor = ebm_firn.STEFAN_BOLTZMANN.magnitude * 273.15**4
    assert later["longwave_down"].iloc[0] == pytest.approx(sensor - 30.0)
    assert later["longwave_up"].iloc[0] == pytest.approx(sensor - 20.0)
    assert later["relative_humidity"].isna().all()
    assert later["wind_speed"].iloc[0] == 2.0
    assert later["wind_speed"].iloc[1:].isna().all()
    # The last hour has three records of ten minutes, one of them without temperature.
    assert len(later) == 10 and np.isnan(later["air_temperature"].iloc[-1])
    assert later["shortwave_down"].iloc[-1] == 100.0

    with pytest.raises(FileNotFoundError):
        ebm_firn_forcing.read_tarfala_station(tmp_path / "nowhere")


def test_daily_albedo():
    """
    Take the ratio of the day's sums, and nothing from a day with too few hours.
    """
    index = pd.date_range("2020-06-01", periods=72, freq="1h")
    station = pd.DataFrame({"shortwave_down": 0.0, "shortwave_up": 0.0}, index=index)
    station.iloc[9:15] = [[100.0, 90.0], [400.0, 200.0], [600.0, 300.0], [400.0, 200.0], [100.0, 90.0], [20.0, 19.0]]
    station.iloc[33:35] = [[400.0, 200.0], [400.0, 200.0]]
    station.iloc[57:60] = [[400.0, 396.0], [400.0, 396.0], [400.0, np.nan]]
    station.iloc[60:62] = [[300.0, 297.0], [300.0, 0.0]]
    albedo = stakes.daily_albedo(station)
    assert albedo.index.equals(index)
    np.testing.assert_allclose(albedo.iloc[:24], 880.0 / 1600.0)
    assert albedo.iloc[24:48].isna().all()
    np.testing.assert_allclose(albedo.iloc[48:], 1089.0 / 1400.0)
    np.testing.assert_allclose(stakes.daily_albedo(station, most=0.7).iloc[48:], 0.7)
