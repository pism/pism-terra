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
Tests for the run of EBM-Firn at site B of Gulkana Glacier in 2024.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pism_terra.glacier import ebm_firn_gulkana_2024 as g24


def write_release(folder) -> None:
    """
    Write a few lines of each file of the data release that is read.

    Parameters
    ----------
    folder : pathlib.Path
        The folder that stands for ``gulkana_2024_data``.
    """
    for name in ("1_meteo", "2_snow_temperature", "3_surface_height_change", "5_albedo"):
        (folder / name).mkdir(parents=True)
    (folder / "1_meteo" / "single_summer_sim_data.csv").write_text(
        "TIMESTAMP,temp,SWin,sp,wind,rh,LWin\n"
        "4/17/2024 18:00,-2.5,720000,83800,6.5,40,900000\n"
        "4/17/2024 19:00,-3.0,360000,83800,4.5,50,1080000\n"
        "4/17/2024 20:00,-3.5,0,83700,3.5,60,1080000\n",
        encoding="utf-8",
    )
    (folder / "2_snow_temperature" / "gulkanaB_iButtons_2024.csv").write_text(
        "TIMESTAMP,260 cm,70 cm,0 cm\n4/20/2024 0:00,-8,-5,-4\n4/20/2024 0:15,-0.2,-5,-4\n", encoding="utf-8"
    )
    heights = folder / "3_surface_height_change"
    (heights / "gulkanaB_GNSSIR_2024.csv").write_text(
        "Date,CMB,sigma\n2024-04-20,-0.1,0.1\n2024-04-21,-0.2,0.1\n", encoding="utf-8"
    )
    (heights / "gulkanaB_stake_2024.csv").write_text(
        "Date,CMB,sfc_tye\n2024-04-19,0.0,Snow\n2024-04-20,-0.15,Ice\n", encoding="utf-8"
    )
    (heights / "gulkanaT_stake_2024.csv").write_text("Date,CMB\n2024-04-19,0.0\n", encoding="utf-8")
    (folder / "5_albedo" / "gulkanaB_daily_albedo_2024.csv").write_text(
        "date,albedo\n2024-04-19,0.85\n2024-04-20,0.80\n", encoding="utf-8"
    )


def test_the_release_is_read(tmp_path):
    """
    Read the forcing, the albedo, the surface heights and the snow temperatures.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the files.
    """
    write_release(tmp_path)
    forcing = g24.read_forcing(tmp_path)
    assert list(forcing.indexes["time"]) == list(pd.date_range("2024-04-17 18:00", periods=3, freq="1h"))
    # Joules in the hour become watts, per cent a fraction.
    np.testing.assert_allclose(forcing["shortwave_down"], [200.0, 100.0, 0.0])
    np.testing.assert_allclose(forcing["longwave_down"], [250.0, 300.0, 300.0])
    np.testing.assert_allclose(forcing["relative_humidity"], [0.4, 0.5, 0.6])
    assert forcing["air_temperature"].attrs["units"] == "degC" and float(forcing["precipitation"].sum()) == 0.0
    assert "1725" in forcing["longwave_down"].attrs["source"]

    assert g24.read_albedo(tmp_path)[pd.Timestamp("2024-04-20")] == 0.80
    heights = g24.read_surface_height(tmp_path)
    assert list(heights.columns) == ["gnss", "gnss_sigma", "camera", "surface"]
    assert np.isnan(heights.loc["2024-04-19", "gnss"]) and heights.loc["2024-04-20", "surface"] == "Ice"
    assert list(g24.read_surface_height(tmp_path, "T").columns) == ["camera"]
    sensors = g24.read_snow_temperature(tmp_path)
    assert list(sensors.columns) == [2.6, 0.7, 0.0] and sensors.index[1] == pd.Timestamp("2024-04-20 00:15")
    assert g24.first_reaching(sensors[2.6]) == pd.Timestamp("2024-04-20 00:15")
    assert g24.first_reaching(sensors[0.0]) is None

    (tmp_path / "1_meteo" / "single_summer_sim_data.csv").write_text(
        "TIMESTAMP,temp,SWin,sp,wind,rh,LWin\n4/17/2024 18:00,-2.5,0,83800,6.5,40,9\n4/17/2024 20:00,-3,0,83800,4,50,9\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="gaps"):
        g24.read_forcing(tmp_path)


def test_model_and_measurements_are_put_side_by_side():
    """Read the model at the sensors, average its albedo by local day, and sum up a fit."""
    time = pd.date_range("2024-06-01 18:00", periods=8, freq="1h")
    layers = 3
    depth = np.tile([0.5, 1.5, 2.5], (len(time), 1))
    kelvin = np.tile([263.15, 268.15, 273.15], (len(time), 1))
    output = xr.Dataset(
        {
            "snow_depth": ("time", np.r_[np.full(4, 2.0), np.full(4, 1.0)]),
            "firn_depth": ("time", np.zeros(len(time))),
            "layer_depth": (("time", "layer"), depth),
            "layer_temperature": (("time", "layer"), kelvin),
            "surface_albedo": ("time", np.r_[np.full(4, 0.8), np.full(4, 0.6)]),
        },
        coords={"time": time, "layer": np.arange(layers)},
    )
    at = g24.temperature_at_heights(output, [1.5, 0.5, 0.0])
    # 1.5 m above the ice is 0.5 m down in 2 m of snow, and out of 1 m of snow.
    np.testing.assert_allclose(at.isel(time=0), [-10.0, -5.0, -2.5])
    np.testing.assert_allclose(at.isel(time=-1).values[1:], [-10.0, -7.5])
    assert np.isnan(at.isel(time=-1).values[0])

    # 18:00 to 01:00 UTC is 10:00 to 17:00 local: the first four hours count.
    daily = g24.daily_albedo(output)
    assert list(daily.index) == [pd.Timestamp("2024-06-01")] and daily.iloc[0] == pytest.approx(0.8)

    days = pd.date_range("2024-06-01", periods=4)
    measured = pd.Series([0.0, -1.0, -2.0, np.nan], index=days)
    fit = g24.compare(pd.Series([0.5, -0.5, -1.5, -9.0], index=days), measured)
    assert fit["n"] == 3 and fit["bias"] == pytest.approx(0.5) and fit["rmse"] == pytest.approx(0.5)
    assert fit["r2"] == pytest.approx(1.0 - 0.75 / 2.0)
