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
Tests for the compiled EBM-Firn kernel: it is held against the column model.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pism_terra.glacier import ebm_firn, ebm_firn_cells, ebm_firn_kernel, ebm_firn_model

ureg = ebm_firn.ureg
Q = ureg.Quantity
POSITION = (Q(62.0, "degree"), Q(-143.0, "degree"), Q(1500.0, "m"))

#: Diagnostics that are round-off or a count, and are not compared number for number.
LOOSE = ("energy_residual", "mass_residual", "iterations")


def weather(steps: int, seed: int = 0, warm: float = 0.0) -> xr.Dataset:
    """
    Make hourly weather around the melting point, with sun, snow and rain.

    Parameters
    ----------
    steps : int
        Number of hours, from 10 August 2001.
    seed : int, optional
        Seed of the noise.
    warm : float, optional
        Added to the air temperature, K.

    Returns
    -------
    xarray.Dataset
        The quantified forcing.
    """
    random = np.random.default_rng(seed)
    time = pd.date_range("2001-08-10", periods=steps, freq="1h")
    hour = np.arange(steps) % 24
    sun = np.clip(np.sin(np.pi * (hour - 5) / 14.0), 0.0, None)
    wet = (np.arange(steps) // 12) % 4 == 1
    values = {
        "air_temperature": (271.5 + warm + 5.0 * sun + random.normal(0.0, 1.0, steps), "K"),
        "relative_humidity": (np.clip(0.75 + 0.2 * wet + random.normal(0.0, 0.05, steps), 0.3, 1.0), "dimensionless"),
        "air_pressure": (np.full(steps, 85000.0), "Pa"),
        "wind_speed": (np.clip(4.0 + random.normal(0.0, 2.0, steps), 0.0, None), "m s^-1"),
        "precipitation": (np.where(wet, 6e-4, 0.0), "kg m^-2 s^-1"),
        "shortwave_down": (650.0 * sun * np.where(wet, 0.4, 1.0), "W m^-2"),
        "longwave_down": (260.0 + 50.0 * wet + random.normal(0.0, 5.0, steps), "W m^-2"),
    }
    return xr.Dataset(
        {
            name: xr.DataArray(number, dims="time", coords={"time": time}).pint.quantify(units)
            for name, (number, units) in values.items()
        }
    )


def by_the_column_model(
    parameters: ebm_firn_model.Parameters, forcing: xr.Dataset, temperature: float = 270.0
) -> tuple[np.ndarray, ebm_firn_model.Column, ebm_firn_model.Column, dict[str, np.ndarray], float]:
    """
    Step a column with the column model.

    Parameters
    ----------
    parameters : pism_terra.glacier.ebm_firn_model.Parameters
        The settings.
    forcing : xarray.Dataset
        The forcing.
    temperature : float, optional
        Temperature the column starts at, K.

    Returns
    -------
    tuple
        The diagnostics, ``(steps, len(OUTPUT))``; the column as it started
        and as it ended; the prepared forcing; and the time step, s.
    """
    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    series, step = ebm_firn_model.prepare_forcing(forcing, *POSITION)
    start = ebm_firn_model.initialize(parameters, Q(temperature, "K"))
    column = ebm_firn_cells.Cells.from_columns([start], settings, step).column(0)
    steps = len(series["air_temperature"])
    output = np.empty((steps, len(ebm_firn_kernel.OUTPUT)))
    with ebm_firn.si_values():
        for index in range(steps):
            current = {name: float(values[index]) for name, values in series.items()}
            result = ebm_firn_model.step_column(column, current, step, settings)
            output[index] = [result[name] for name in ebm_firn_kernel.OUTPUT]
    return output, start, column, series, step


def assert_same(kernel: np.ndarray, model: np.ndarray) -> None:
    """
    Hold the diagnostics of the kernel against those of the column model.

    Parameters
    ----------
    kernel, model : numpy.ndarray
        ``(steps, len(OUTPUT))``.
    """
    for index, name in enumerate(ebm_firn_kernel.OUTPUT):
        ours, theirs = kernel[:, index], model[:, index]
        np.testing.assert_array_equal(np.isfinite(ours), np.isfinite(theirs), err_msg=name)
        if name in LOOSE:
            continue
        there = np.isfinite(theirs)
        if not there.any():
            continue
        scale = max(float(np.abs(theirs[there]).max()), 1e-12)
        np.testing.assert_allclose(ours[there], theirs[there], rtol=0.0, atol=1e-6 * scale, err_msg=name)
    # The residuals are round-off in both, and both converge.
    assert np.abs(kernel[:, ebm_firn_kernel.OUTPUT.index("mass_residual")]).max() < 1e-8
    assert (kernel[:, -1] >= 0).all() and (model[:, -1] >= 0).all()


CASES = {
    "snow on ice": {"initial_snow_depth": Q(0.6, "m")},
    "few layers, old snow becomes firn": {
        "initial_snow_depth": Q(1.5, "m"),
        "maximum_snow_layers": 3,
        "firn_age": Q(1.0, "day"),
        "summer_end_day": 224,
        "new_snow_threshold": Q(5.0, "kg m^-2"),
    },
    "firn with an aquifer": {
        "initial_snow_depth": Q(0.3, "m"),
        "initial_firn_depth": Q(6.0, "m"),
        "firn_aquifer": True,
        "aquifer_length": Q(50.0, "m"),
    },
    "bare ice": {"initial_snow_depth": Q(0.0, "m")},
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_kernel_steps_as_the_column_model_does(case):
    """
    Step a column with both for ten days of changing weather.

    Parameters
    ----------
    case : str
        Key of ``CASES``.
    """
    parameters = ebm_firn_model.Parameters(**CASES[case])
    # The aquifer needs meltwater to reach the ice: warm weather on firn at the melting point.
    wet = case == "firn with an aquifer"
    model, start, end, series, step = by_the_column_model(
        parameters, weather(240, warm=6.0 if wet else 0.0), 273.15 if wet else 270.0
    )
    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    cells = ebm_firn_cells.Cells.from_columns([start], settings, step)
    forcing = ebm_firn_cells.forcing_rows(series)
    kernel = ebm_firn_cells.run_cells(cells, forcing[:, None, :], step, settings)[:, 0, :]
    assert_same(kernel, model)

    ours = cells.column(0)
    assert (ours.snow_layers, ours.firn_layers, ours.firn_year) == (end.snow_layers, end.firn_layers, end.firn_year)
    for name in ("enthalpy", "mass", "thickness", "age"):
        np.testing.assert_allclose(getattr(ours, name), getattr(end, name), rtol=1e-6, atol=1e-6, err_msg=name)
    np.testing.assert_allclose(ours.recent_snow, end.recent_snow[-len(ours.recent_snow) :], atol=1e-12)
    if case == "few layers, old snow becomes firn":
        assert end.firn_layers > 0 and end.firn_year == 2001
    if case == "firn with an aquifer":
        assert np.nanmax(model[:, ebm_firn_kernel.OUTPUT.index("aquifer_storage")]) > 0.0


def test_trace_snow_on_bare_ice_is_no_layer():
    """
    Fold a film of snow into the ice, in the column model and the kernel alike.

    Daily CARRA2 has a trace of precipitation on most days. Kept as a layer
    it has next to no heat capacity, and its temperature runs away.
    """
    forcing = weather(240, warm=-8.0)
    # A twentieth of a gram per square metre and hour, as snow.
    forcing["precipitation"] = forcing["precipitation"] * 0.0 + Q(1.3e-8, "kg m^-2 s^-1")
    snow_mass = ebm_firn_kernel.OUTPUT.index("snow_mass")
    surface = ebm_firn_kernel.OUTPUT.index("surface_temperature")
    snowfall = ebm_firn_kernel.OUTPUT.index("surface_accumulation_flux")

    parameters = ebm_firn_model.Parameters()
    assert parameters.trace_snow_mass.to("kg m^-2").magnitude == 0.01
    model, start, end, series, step = by_the_column_model(parameters, forcing)
    assert model[:, snowfall].min() > 0.0
    assert model[:, snow_mass].max() == 0.0 and end.snow_layers == 0
    assert model[:, surface].min() > 250.0
    # The snow is in the ice: the mass budget of every step closes.
    assert np.abs(model[:, ebm_firn_kernel.OUTPUT.index("mass_residual")]).max() < 1e-8

    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    cells = ebm_firn_cells.Cells.from_columns([start], settings, step)
    kernel = ebm_firn_cells.run_cells(cells, ebm_firn_cells.forcing_rows(series)[:, None, :], step, settings)[:, 0, :]
    assert_same(kernel, model)
    assert cells.column(0).snow_layers == 0

    # Without the rule the film is a layer of its own.
    kept = ebm_firn_model.Parameters(trace_snow_mass=Q(0.0, "kg m^-2"))
    film = by_the_column_model(kept, forcing)[0]
    assert 0.0 < film[:, snow_mass].max() < 0.01


def test_trace_snowfall_on_melting_ice_does_not_stop_the_solve():
    """
    Give snowfall too light for a layer to the ice before the energy solve.

    A few nanograms per square metre falling on melting ice were a layer of
    their own during the solve, which then did not converge.
    """
    forcing = weather(240, warm=2.0)
    forcing["precipitation"] = forcing["precipitation"] * 0.0 + Q(1.3e-12, "kg m^-2 s^-1")
    iterations = ebm_firn_kernel.OUTPUT.index("iterations")

    parameters = ebm_firn_model.Parameters()
    model, start, end, series, step = by_the_column_model(parameters, forcing)
    assert model[:, ebm_firn_kernel.OUTPUT.index("surface_accumulation_flux")].max() > 0.0
    assert model[:, ebm_firn_kernel.OUTPUT.index("surface_melt_flux")].max() > 0.0
    assert model[:, iterations].min() > 0 and end.snow_layers == 0
    assert np.abs(model[:, ebm_firn_kernel.OUTPUT.index("mass_residual")]).max() < 1e-8

    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    cells = ebm_firn_cells.Cells.from_columns([start], settings, step)
    kernel = ebm_firn_cells.run_cells(cells, ebm_firn_cells.forcing_rows(series)[:, None, :], step, settings)[:, 0, :]
    assert_same(kernel, model)

    # Kept as a layer, the snowfall stops the solve on some steps.
    kept = ebm_firn_model.Parameters(trace_snow_mass=Q(0.0, "kg m^-2"))
    assert by_the_column_model(kept, forcing)[0][:, iterations].min() < 0


def test_cells_do_not_see_each_other():
    """
    Run three columns with different weather at once and one by one.
    """
    parameters = ebm_firn_model.Parameters(initial_snow_depth=Q(0.8, "m"))
    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    runs = [by_the_column_model(parameters, weather(72, seed, warm)) for seed, warm in ((1, 0.0), (2, 3.0), (3, -4.0))]
    step = runs[0][4]
    cells = ebm_firn_cells.Cells.from_columns([run[1] for run in runs], settings, step)
    forcing = np.stack([ebm_firn_cells.forcing_rows(run[3]) for run in runs], axis=1)
    assert (
        forcing.shape == (72, 3, len(ebm_firn_kernel.FORCING))
        and np.isnan(forcing[..., ebm_firn_kernel.F_ALBEDO]).all()
    )
    output = ebm_firn_cells.run_cells(cells, forcing, step, settings)
    for index, run in enumerate(runs):
        assert_same(output[:, index, :], run[0])
    melt = output[..., ebm_firn_kernel.OUTPUT.index("surface_melt_flux")].sum(axis=0)
    assert melt[1] > melt[0] > melt[2]


def test_the_settings_and_the_diagnostics_are_those_of_the_column_model():
    """
    Pack the settings and a column, and unpack the column again.
    """
    parameters = ebm_firn_model.Parameters(minimum_albedo=Q(0.55, "dimensionless"), firn_aquifer=True)
    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    packed = ebm_firn_cells.pack_settings(settings)
    assert packed[ebm_firn_kernel.S_MINIMUM_ALBEDO] == 0.55 and packed[ebm_firn_kernel.S_FIRN_AQUIFER] == 1.0
    assert packed[ebm_firn_kernel.S_VISCOSITY] == settings.compaction.viscosity
    assert packed[ebm_firn_kernel.S_AQUIFER_RATE] == settings.aquifer_rate
    assert ebm_firn_kernel.OUTPUT == tuple(ebm_firn_model.OUTPUT_UNITS)

    column = ebm_firn_model.initialize(ebm_firn_model.Parameters(initial_firn_depth=Q(3.0, "m")), Q(268.0, "K"))
    column.recent_snow = [1.0, 2.0, 3.0]
    cells = ebm_firn_cells.Cells.from_columns([column, column], settings, 3600.0)
    assert cells.mass.shape == (2, 10 + 10 + len(settings.ice_thickness) + ebm_firn_kernel.SPARE_SLOTS)
    back = cells.column(1)
    for name in ("enthalpy", "mass", "thickness", "age"):
        np.testing.assert_array_equal(getattr(back, name), getattr(column, name))
    assert back.recent_snow == [1.0, 2.0, 3.0] and back.firn_layers == column.firn_layers
    assert back.albedo == column.albedo and back.firn_year == column.firn_year
