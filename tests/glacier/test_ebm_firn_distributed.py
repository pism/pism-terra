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
Tests of EBM-Firn on the ice cells of a grid.
"""

# pylint: disable=too-many-positional-arguments

import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401  # pylint: disable=unused-import
import xarray as xr
from pyproj import CRS, Transformer

from pism_terra.glacier import (
    ebm_firn_distributed,
    ebm_firn_forcing,
    ebm_firn_kernel,
    ebm_firn_model,
    ebm_firn_regrid,
)
from pism_terra.glacier.ebm_firn import ureg

CARRA2 = CRS.from_proj4("+proj=stere +lat_0=90 +lat_ts=90 +lon_0=-30 +R=6371229 +units=m +no_defs")
ALASKA = CRS.from_epsg(5936)
DAYS = pd.date_range("2004-06-01", periods=4, freq="D")
BIAS = ebm_firn_forcing.Carra2Bias()


def cutout() -> xr.Dataset:
    """
    Make four days of a small cut-out around Gulkana Glacier.

    Returns
    -------
    xarray.Dataset
        Summer weather that changes from day to day and slopes across six by six cells.
    """
    x0, y0 = Transformer.from_crs("EPSG:4326", CARRA2, always_xy=True).transform(-145.4, 63.28)
    x = x0 + 2500.0 * np.arange(-3, 3)
    y = y0 + 2500.0 * np.arange(-3, 3)
    plane = ((x[None, :] - x0) / 2500.0 + 2.0 * (y[:, None] - y0) / 2500.0)[None]
    day = np.arange(len(DAYS), dtype="float64")[:, None, None]

    def field(values: np.ndarray, units: str) -> tuple:
        """
        Describe a variable of the cut-out.

        Parameters
        ----------
        values : numpy.ndarray
            Values along time, y and x.
        units : str
            Units, as the cut-out writes them.

        Returns
        -------
        tuple
            Dimensions, values and attributes.
        """
        return (("time", "y", "x"), (values + 0.0 * day + 0.0 * plane).astype("float32"), {"units": units})

    ds = xr.Dataset(
        {
            "air_temp": field(275.0 + 0.2 * plane + day, "K"),
            "relative_humidity": field(80.0 + plane, "%"),
            "surface_pressure": field(82000.0 + 50.0 * plane, "Pa"),
            "wind_speed": field(4.0 + 0.1 * plane + 0.5 * day, "m s**-1"),
            "precipitation": field(np.where(day == 1, 12.0, 0.0), "kg m-2 day-1"),
            "shortwave_down": field(260.0 - 40.0 * (day == 1), "W m-2"),
            "longwave_down": field(285.0 + plane, "W m-2"),
            "orography": (("y", "x"), (1600.0 + 30.0 * plane[0]).astype("float32"), {"units": "m"}),
        },
        coords={"time": DAYS + pd.Timedelta(hours=12), "y": y, "x": x},
    )
    return ds.rio.write_crs(CARRA2)


def grid() -> xr.Dataset:
    """
    Make a 100 m grid of five by six cells with ice on most of it.

    Returns
    -------
    xarray.Dataset
        ``surface`` and ``thickness`` along ``y`` and ``x``.
    """
    x0, y0 = Transformer.from_crs("EPSG:4326", ALASKA, always_xy=True).transform(-145.4, 63.28)
    x = x0 + 100.0 * np.arange(-3, 3)
    y = y0 + 100.0 * np.arange(2, -3, -1)
    surface = 1500.0 + 60.0 * np.arange(6)[None, :] + 0.0 * y[:, None]
    thickness = np.full(surface.shape, 100.0)
    thickness[0, :2] = 0.0
    ds = xr.Dataset(
        {
            "surface": (("y", "x"), surface.astype("float32"), {"units": "m"}),
            "thickness": (("y", "x"), thickness.astype("float32"), {"units": "m"}),
        },
        coords={"y": y, "x": x},
    )
    return ds.rio.write_crs(ALASKA)


def at_stake(cells: xr.Dataset, cell: int, source: xr.Dataset, start: str, end: str, bias) -> tuple:
    """
    Make the forcing a stake at the place of a cell would get.

    Parameters
    ----------
    cells : xarray.Dataset
        The cells of the grid.
    cell : int
        Which.
    source : xarray.Dataset
        The cut-out, its days at midnight.
    start, end : str
        First day and the day after the last.
    bias : Carra2Bias or None
        The temperature correction.

    Returns
    -------
    tuple
        The hourly forcing and the position of the cell.
    """
    one = cells.isel(cell=[cell])
    daily = ebm_firn_regrid.regrid(source, one["x"], one["y"], ALASKA).isel(cell=0)
    east, north = Transformer.from_crs(ALASKA, "EPSG:4326", always_xy=True).transform(
        float(one["x"][0]), float(one["y"][0])
    )
    position = (
        ureg.Quantity(north, "degree"),
        ureg.Quantity(east, "degree"),
        ureg.Quantity(float(one["surface"][0]), "m"),
    )
    above = ureg.Quantity(float(daily["orography"].pint.to("m").pint.magnitude), "m")
    forcing = ebm_firn_forcing.daily_forcing(daily, *position, start, end, source_elevation=above, bias=bias)
    return forcing, position


def test_hourly_rows_are_what_a_stake_at_the_cell_gets():
    """
    Spread days over the hours for all cells as the point functions do for one.
    """
    source, target = cutout(), grid()
    source = source.assign_coords(time=DAYS)
    cells = ebm_firn_regrid.ice_cells(target)
    moved = ebm_firn_regrid.regrid_to_cells(source, cells).pint.dequantify()
    daily = {name: moved[name].transpose("time", "cell").values for name in ebm_firn_forcing.DAILY_UNITS}
    east, north = Transformer.from_crs(ALASKA, "EPSG:4326", always_xy=True).transform(
        cells["x"].values, cells["y"].values
    )
    elevation = cells["surface"].values.astype("float64")
    index, rows = ebm_firn_distributed.hourly_rows(daily, DAYS, north, east, elevation, bias=BIAS)
    assert rows.shape == (96, cells.sizes["cell"], len(ebm_firn_kernel.FORCING))
    assert index[0] == DAYS[0] and index[-1] == DAYS[-1] + pd.Timedelta(hours=23)
    assert np.isnan(rows[:, :, ebm_firn_kernel.F_ALBEDO]).all()

    for cell in (0, 11, cells.sizes["cell"] - 1):
        forcing, position = at_stake(cells, cell, source, "2004-06-01", "2004-06-05", BIAS)
        series, step = ebm_firn_model.prepare_forcing(forcing, *position)
        assert step == 3600.0
        for position_of, name in enumerate(ebm_firn_kernel.FORCING):
            if name != "albedo":
                scale = max(float(np.abs(series[name]).max()), 1e-12)
                np.testing.assert_allclose(rows[:, cell, position_of], series[name], atol=1e-4 * scale, err_msg=name)

    with pytest.raises(ValueError, match="a step of 7h does not divide the day"):
        ebm_firn_distributed.hourly_rows(daily, DAYS, north, east, elevation, step="7h")
    daily["wind_speed"] = np.full_like(daily["wind_speed"], np.nan)
    with pytest.raises(ValueError, match="non-finite wind_speed"):
        ebm_firn_distributed.hourly_rows(daily, DAYS, north, east, elevation)


def test_initial_cells_start_at_their_temperature_and_never_above_freezing():
    """
    Set up one column for each temperature that occurs and copy it to the cells.
    """
    parameters = ebm_firn_model.Parameters(initial_snow_depth=ureg.Quantity(0.5, "m"))
    kelvin = np.array([268.04, 280.0, 268.0, 273.149])
    cells = ebm_firn_distributed.initial_cells(parameters, kelvin, 3600.0)
    assert cells.size == 4
    np.testing.assert_array_equal(cells.enthalpy[0], cells.enthalpy[2])
    assert (cells.enthalpy[3, :5] < cells.enthalpy[1, :5]).all()
    warm, cold = cells.column(1), cells.column(0)
    assert warm.snow_layers == cold.snow_layers > 0
    reference = ebm_firn_model.initialize(parameters, ureg.Quantity(273.15, "K"))
    np.testing.assert_allclose(warm.enthalpy, reference.enthalpy)
    assert (cold.enthalpy < warm.enthalpy).all()


def test_run_distributed_writes_daily_means_that_match_the_column_model(tmp_path):
    """
    Run a small grid, in two blocks of days, and compare a cell with a stake at its place.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    source, target = cutout(), grid()
    parameters = ebm_firn_model.Parameters(
        initial_snow_depth=ureg.Quantity(0.3, "m"), initial_temperature=ureg.Quantity(272.0, "K")
    )
    store = tmp_path / "run.zarr"
    result = ebm_firn_distributed.run_distributed(
        source, target, "2004-06-01", "2004-06-04", store, parameters, bias=BIAS, write_days=2
    ).load()
    assert dict(result.sizes) == {"time": 3, "y": 5, "x": 6}
    assert result.attrs["cells"] == 28 and result.attrs["cell_steps"] == 28 * 72 and result.attrs["spin_up"] == 0
    assert result.attrs["steps_not_converged"] == 0 and result.attrs["carra2_bias"] == 1
    assert result.rio.crs == ALASKA
    ice = target["thickness"].values > 0.0
    assert "climatic_mass_balance" in ebm_firn_distributed.VARIABLES
    for name in ebm_firn_distributed.VARIABLES:
        assert result[name].dtype == np.float32 and result[name].attrs["cell_methods"] == "time: mean"
        np.testing.assert_array_equal(np.isfinite(result[name].values), np.broadcast_to(ice, (3,) + ice.shape))
    np.testing.assert_array_equal(result["surface"].values[ice], target["surface"].values[ice])
    lost = result["steps_not_converged"]
    assert lost.dims == ("time", "y", "x") and lost.attrs["cell_methods"] == "time: sum"
    assert float(lost.sum()) == result.attrs["steps_not_converged"] == 0 and np.isnan(lost.values[0, 0, 0])
    # Lower cells are warmer and melt more; it snowed or rained on the second day only.
    melt = result["surface_melt_flux"].mean("time").values
    assert melt[2, 0] > melt[2, 5] > 0.0
    wet = (result["surface_accumulation_flux"] + result["rainfall"]).values[:, ice]
    # Rates are saved per year: 12 kg m^-2 in a day is 365.25 times that in a year.
    assert result["climatic_mass_balance"].attrs["units"] == "kg m^-2 year^-1"
    assert result["snow_depth"].attrs["units"] == "m" and result["surface_temperature"].attrs["units"] == "K"
    np.testing.assert_allclose(wet[1], 12.0 * 365.25, rtol=1e-5)
    assert wet[0].max() == 0.0 and wet[2].max() == 0.0

    cells = ebm_firn_regrid.ice_cells(target)
    midnight = source.assign_coords(time=DAYS)
    for cell in (3, 20):
        forcing, position = at_stake(cells, cell, midnight, "2004-06-01", "2004-06-04", BIAS)
        reference = ebm_firn_model.run(forcing, position[0], position[1], position[2], parameters)
        row, column = int(cells["row"][cell]), int(cells["column"][cell])
        for name in ebm_firn_distributed.VARIABLES:
            factor = ebm_firn_model.saved_units(ebm_firn_model.OUTPUT_UNITS[name])[1]
            expected = factor * reference[name].resample(time="1D").mean().values
            scale = factor * max(float(np.ptp(reference[name].values)), 1e-12)
            np.testing.assert_allclose(result[name].values[:, row, column], expected, atol=1e-4 * scale, err_msg=name)

    with pytest.raises(ValueError, match="no output called \\['smb'\\]"):
        ebm_firn_distributed.run_distributed(source, target, "2004-06-01", "2004-06-02", store, variables=["smb"])
    with pytest.raises(ValueError, match="lacks 2 of the 3 days"):
        ebm_firn_distributed.run_distributed(source, target, "2004-06-04", "2004-06-07", store)


def test_spin_up_by_bands_matches_the_column_model_and_fills_the_cells():
    """
    Spin up one column per band of elevation and give it to the band's cells.
    """
    source, target = cutout().assign_coords(time=DAYS), grid()
    cells = ebm_firn_regrid.ice_cells(target)
    # Cold ice under summer weather, so that it is not steady after a loop.
    parameters = ebm_firn_model.Parameters(
        initial_snow_depth=ureg.Quantity(0.3, "m"), initial_temperature=ureg.Quantity(268.0, "K")
    )
    never = ureg.Quantity(1e-9, "K")
    state, summary = ebm_firn_distributed.spin_up_bands(
        source,
        cells,
        "2004-06-01",
        "2004-06-05",
        parameters,
        band_width=ureg.Quantity(100.0, "m"),
        bias=BIAS,
        maximum_loops=2,
        temperature_tolerance=never,
    )
    # Surfaces of 1500 to 1800 m in steps of 60 m, two cells of the lowest two without ice.
    np.testing.assert_allclose(summary["elevation"].values, [1530.0, 1650.0, 1740.0, 1800.0])
    np.testing.assert_array_equal(summary["cells"].values, [8, 10, 5, 5])
    assert summary.attrs["loops"] == 2 and summary.attrs["converged"] == 0 and not summary["steady"].any()
    assert summary.attrs["steps_not_converged"] == 0
    np.testing.assert_allclose(summary.attrs["years_per_loop"], 4 / 365.25)
    band = summary["band_of_cell"].values
    np.testing.assert_array_equal(band, np.floor(cells["surface"].values / 100.0).astype(int) - 15)
    # Every cell has the column of its band.
    assert state.size == cells.sizes["cell"]
    for index in range(4):
        same = np.flatnonzero(band == index)
        assert np.ptp(state.enthalpy[same], axis=0).max() == 0.0 and np.ptp(state.mass[same], axis=0).max() == 0.0
    # Higher bands are colder and lose less.
    assert (np.diff(summary["ice_temperature"].values) < 0.0).all()
    assert (np.diff(summary["climatic_mass_balance"].values) > 0.0).all()

    # A band of one column of the grid, all at one height, is a stake at its middle cell:
    # the cut-out's fields are planes, so their mean over the column is their value there.
    cell = int(np.flatnonzero(band == 2)[2])
    forcing, position = at_stake(cells, cell, source, "2004-06-01", "2004-06-05", BIAS)
    _, reference = ebm_firn_model.spin_up(
        forcing, position[0], position[1], position[2], parameters, maximum_loops=2, temperature_tolerance=never
    )
    for name in ("ice_temperature", "climatic_mass_balance", "firn_mass"):
        expected = float(reference[name].values[-1])
        np.testing.assert_allclose(float(summary[name].values[2]), expected, rtol=1e-5, atol=1e-12, err_msg=name)

    with pytest.raises(ValueError, match="lacks 2 of the 4 days of the spin-up"):
        ebm_firn_distributed.spin_up_bands(source, cells, "2004-06-03", "2004-06-07")
    with pytest.raises(ValueError, match="at least 1"):
        ebm_firn_distributed.spin_up_bands(source, cells, "2004-06-01", "2004-06-05", maximum_loops=0)


def test_run_distributed_starts_from_the_spin_up(tmp_path):
    """
    Spin up, then run, and note the spin-up in the store.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    source, target = cutout(), grid()
    picked = ["surface_temperature", "surface_melt_flux"]
    plain = ebm_firn_distributed.run_distributed(
        source, target, "2004-06-01", "2004-06-03", tmp_path / "plain.zarr", step="3h", variables=picked
    ).load()
    spun = ebm_firn_distributed.run_distributed(
        source,
        target,
        "2004-06-01",
        "2004-06-03",
        tmp_path / "spun.zarr",
        spin_up=("2004-06-01", "2004-06-05"),
        spin_up_loops=2,
        band_width=ureg.Quantity(100.0, "m"),
        step="3h",
        variables=picked,
    ).load()
    assert plain.attrs["spin_up"] == 0 and "firn_depth_at_start" not in plain
    attrs = spun.attrs
    assert attrs["spin_up"] == 1 and attrs["spin_up_bands"] == 4 and attrs["spin_up_loops"] == 2
    assert attrs["spin_up_start"] == "2004-06-01" and attrs["spin_up_end"] == "2004-06-05"
    assert attrs["spin_up_band_width_m"] == 100.0 and attrs["spin_up_converged"] in (0, 1)
    ice = target["thickness"].values > 0.0
    firn = spun["firn_depth_at_start"]
    assert firn.dims == ("y", "x") and firn.attrs["units"] == "m"
    np.testing.assert_array_equal(np.isfinite(firn.values), ice)
    # Eight summer days behind it, the ice is no longer where the mean air temperature put it.
    assert not np.allclose(plain["surface_melt_flux"].values[0][ice], spun["surface_melt_flux"].values[0][ice])


def test_the_state_is_saved_at_each_write(tmp_path):
    """
    Save the state of every column when the days held are written, and a column reads as the model's.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    source, target = cutout(), grid()
    parameters = ebm_firn_model.Parameters(
        initial_snow_depth=ureg.Quantity(0.3, "m"), initial_temperature=ureg.Quantity(272.0, "K")
    )
    plain = ebm_firn_distributed.run_distributed(
        source, target, "2004-06-01", "2004-06-04", tmp_path / "a.zarr", parameters, bias=BIAS, write_days=2
    )
    assert "state_time" not in plain.dims and "layer_temperature" not in plain
    file = tmp_path / "b.nc"
    result = ebm_firn_distributed.run_distributed(
        source, target, "2004-06-01", "2004-06-04", file, parameters, bias=BIAS, write_days=2, save_state=True
    ).load()
    # Two days, then the third: a state after each write, at the end of its last day.
    np.testing.assert_array_equal(result["state_time"].values, pd.to_datetime(["2004-06-03", "2004-06-04"]).values)
    assert dict(result.sizes)["time"] == 3 and result.sizes["layer"] > 10
    for name, (units, _) in ebm_firn_distributed.STATE_LAYERS.items():
        assert result[name].dims == ("state_time", "layer", "y", "x") and result[name].attrs["units"] == units
        assert result[name].encoding["zlib"] and result[name].encoding["complevel"] == 2
    for name in ebm_firn_distributed.STATE_COLUMNS:
        assert result[name].dims == ("state_time", "y", "x")
    assert result["state_recent_snowfall"].dims == ("state_time", "recent_step", "y", "x")
    assert result["climatic_mass_balance"].encoding["complevel"] == 2
    ice = target["thickness"].values > 0.0
    np.testing.assert_array_equal(np.isfinite(result["state_snow_layers"].values[-1]), ice)
    np.testing.assert_allclose(result["climatic_mass_balance"].values, plain["climatic_mass_balance"].values)

    # A cell's last state is the column a stake at its place ends with.
    cells = ebm_firn_regrid.ice_cells(target)
    cell = 20
    forcing, position = at_stake(cells, cell, source.assign_coords(time=DAYS), "2004-06-01", "2004-06-04", BIAS)
    reference = ebm_firn_model.run(forcing, position[0], position[1], position[2], parameters).isel(time=-1)
    here = result.isel(state_time=-1, y=int(cells["row"][cell]), x=int(cells["column"][cell]))
    layers = int(np.isfinite(here["layer_mass"]).sum())
    assert layers == int(np.isfinite(reference["layer_thickness"]).sum())
    assert int(here["state_snow_layers"]) == int((reference["layer_type"] == 0).sum())
    # The model's output keeps the ice at the same layers and is empty above the snow; the state starts at the surface.
    there = np.isfinite(reference["layer_thickness"].values)
    for name in ("layer_temperature", "layer_thickness", "layer_depth", "layer_liquid_water", "layer_type"):
        np.testing.assert_allclose(
            here[name].values[:layers], reference[name].values[there], rtol=1e-4, atol=1e-5, err_msg=name
        )
    np.testing.assert_allclose(
        here["layer_density"].values[:layers], (here["layer_mass"] / here["layer_thickness"]).values[:layers], rtol=1e-5
    )
    assert np.isnan(here["layer_temperature"].values[layers:]).all()
    np.testing.assert_allclose(float(here["state_surface_height"]), float(reference["surface_height"]), atol=1e-5)


def test_the_script_runs_from_files(tmp_path, capsys):
    """
    Run from a cut-out and a grid on disk and report what was written.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    capsys : pytest.CaptureFixture
        Captures what is printed.
    """
    cutout().to_netcdf(tmp_path / "carra2_daily.nc")
    grid().to_netcdf(tmp_path / "boot.nc")
    store = tmp_path / "out.zarr"
    arguments = [str(tmp_path / "carra2_daily.nc"), str(tmp_path / "boot.nc"), "--start", "2004-06-01"]
    arguments += [
        "--end",
        "2004-06-03",
        "--output",
        str(store),
        "--step",
        "3h",
        "--variables",
        "surface_melt_flux",
        "surface_albedo",
    ]
    ebm_firn_distributed.main(arguments + ["--initial-snow-depth", "0.2", "--no-progress"])
    printed = capsys.readouterr().out
    assert "28 cells, 2 days" in printed and "of 448 cell-steps" in printed
    result = xr.open_zarr(store, decode_coords="all")
    assert (
        set(result.data_vars) == {"surface_melt_flux", "surface_albedo", "surface", "steps_not_converged"}
        and result.attrs["time_step_s"] == 10800.0
    )
    ebm_firn_distributed.main(
        arguments
        + ["--no-progress", "--spin-up", "2004-06-01", "2004-06-05", "--spin-up-loops", "1"]
        + ["--spin-up-band", "100"]
    )
    assert "spin-up of 4 bands" in capsys.readouterr().out
    assert xr.open_zarr(store, decode_coords="all").attrs["spin_up_loops"] == 1
    # An output that ends in .nc is one NetCDF file with the same content, and no store is left behind.
    file = tmp_path / "out.nc"
    ebm_firn_distributed.main(arguments[:6] + ["--output", str(file), "--step", "3h", "--no-progress"])
    assert f"in {file}" in capsys.readouterr().out and file.is_file() and not (tmp_path / "out.nc.zarr").exists()
    with xr.open_dataset(file, decode_coords="all") as saved:
        assert dict(saved.sizes) == {"time": 2, "y": 5, "x": 6} and saved.rio.crs == ALASKA
        assert {"climatic_mass_balance", "surface_runoff_flux", "surface_accumulation_flux"} <= set(saved.data_vars)
        assert saved["climatic_mass_balance"].encoding["grid_mapping"] == "spatial_ref"
        assert saved["climatic_mass_balance"].attrs["units"] == "kg m^-2 year^-1" and saved.attrs["cell_steps"] == 448
        assert (
            saved["climatic_mass_balance"].encoding["zlib"] and np.isfinite(saved["surface_albedo"].values).sum() == 56
        )
    ebm_firn_distributed.main(arguments[:6] + ["--output", str(file), "--step", "3h", "--no-progress", "--save-state"])
    assert "the state of every column at 1 times along state_time" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="lacks 1 of the 1 days"):
        ebm_firn_distributed.main(arguments[:3] + ["2004-07-01", "--end", "2004-07-02", "--output", str(store)])
