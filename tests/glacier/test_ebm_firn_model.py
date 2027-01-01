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
Tests for the EBM-Firn column model and its forcing.

The column model is pinned three ways: against cases with a known answer
(ice at the melting point under a constant sensible heat flux, a column in
equilibrium with the air, snow falling on cold ice), against its own energy
and mass budgets over a year of varied weather, and for the pieces it is
built from (the layer bookkeeping, the sun, the synthetic forcing).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pism_terra.glacier import ebm_firn, ebm_firn_forcing, ebm_firn_model
from pism_terra.glacier.ebm_firn import ureg

Q = ureg.Quantity

LATITUDE = Q(62.0, "degree")
LONGITUDE = Q(-143.0, "degree")
ELEVATION = Q(1500.0, "m")
PRESSURE = Q(850.0, "hPa")
T_FREEZE = 273.15
SIGMA = 5.669e-8


def constant_forcing(  # pylint: disable=too-many-positional-arguments
    steps: int = 48,
    step: str = "1h",
    air_temperature: float = 268.15,
    relative_humidity: float = 0.8,
    wind_speed: float = 4.0,
    precipitation: float = 0.0,
    shortwave_down: float = 0.0,
    longwave_down: float = 250.0,
) -> xr.Dataset:
    """
    A forcing that does not change in time.

    Parameters
    ----------
    steps : int, optional
        Number of time steps.
    step : str, optional
        Time step, as a pandas frequency.
    air_temperature : float, optional
        Air temperature, K.
    relative_humidity : float, optional
        Relative humidity, 0 to 1.
    wind_speed : float, optional
        Wind speed, m s^-1.
    precipitation : float, optional
        Precipitation rate, kg m^-2 s^-1.
    shortwave_down, longwave_down : float, optional
        Downward radiation, W m^-2.

    Returns
    -------
    xarray.Dataset
        The quantified forcing, starting 1 January 2000.
    """
    time = pd.date_range("2000-01-01", periods=steps, freq=step)
    values = {
        "air_temperature": (air_temperature, "K"),
        "relative_humidity": (relative_humidity, "dimensionless"),
        "air_pressure": (PRESSURE.to("Pa").magnitude, "Pa"),
        "wind_speed": (wind_speed, "m s^-1"),
        "precipitation": (precipitation, "kg m^-2 s^-1"),
        "shortwave_down": (shortwave_down, "W m^-2"),
        "longwave_down": (longwave_down, "W m^-2"),
    }
    return xr.Dataset(
        {
            name: xr.DataArray(np.full(steps, number), dims="time", coords={"time": time}).pint.quantify(units)
            for name, (number, units) in values.items()
        }
    )


def saturated_humidity(temperature: float) -> float:
    """
    Relative humidity of air that is saturated with respect to a surface at the same temperature.

    Parameters
    ----------
    temperature : float
        Temperature of air and surface, K.

    Returns
    -------
    float
        Relative humidity, with respect to liquid water as the forcing has it.
    """
    t = Q(temperature, "K")
    return float(ebm_firn.saturation_vapor_pressure(t, "auto") / ebm_firn.saturation_vapor_pressure(t, "water"))


def run(forcing: xr.Dataset, **parameters) -> xr.Dataset:
    """
    Run the model at the test site.

    Parameters
    ----------
    forcing : xarray.Dataset
        The forcing.
    **parameters
        Fields of :class:`pism_terra.glacier.ebm_firn_model.Parameters`.

    Returns
    -------
    xarray.Dataset
        The model output.
    """
    return ebm_firn_model.run(forcing, LATITUDE, LONGITUDE, ELEVATION, ebm_firn_model.Parameters(**parameters))


# -- cases with a known answer -----------------------------------------------


def test_temperate_ice_melts_at_the_rate_the_sensible_heat_flux_sets():
    """
    Ice at the melting point under warm, saturated air melts by the sensible heat flux alone.

    No sun, a sky that returns what the surface emits and air saturated at
    the surface temperature leave only the sensible heat flux, which is
    constant because the surface stays at the melting point. All of it melts
    ice, and all the melt runs off.
    """
    warm = T_FREEZE + 5.0
    humidity = float(
        ebm_firn.saturation_specific_humidity(Q(T_FREEZE, "K"), PRESSURE)
        / ebm_firn.saturation_specific_humidity(Q(warm, "K"), PRESSURE, "water")
    )
    forcing = constant_forcing(
        air_temperature=warm,
        relative_humidity=humidity,
        longwave_down=SIGMA * T_FREEZE**4,
    )
    out = run(forcing, initial_temperature=Q(T_FREEZE, "K"))

    coefficient = ebm_firn.heat_transfer_coefficient(
        Q(4.0, "m s^-1"), Q(warm, "K"), Q(T_FREEZE, "K"), PRESSURE, Q(10.0, "m"), Q(2.0, "m"), iterations=10
    )
    flux = ebm_firn.sensible_heat_flux(
        ebm_firn.air_density(PRESSURE, Q(warm, "K")), Q(4.0, "m s^-1"), coefficient, Q(warm, "K"), Q(T_FREEZE, "K")
    )
    expected = float((flux / ebm_firn.L_FUSION).to("kg m^-2 s^-1").magnitude)
    assert expected > 0
    np.testing.assert_allclose(out["sensible_heat_flux"].values, float(flux.to("W m^-2").magnitude), rtol=1e-9)
    np.testing.assert_allclose(out["longwave_net"].values, 0.0, atol=1e-9)
    # Specific humidity is not exactly linear in relative humidity, so the latent flux is small, not zero.
    assert np.abs(out["latent_heat_flux"].values).max() < 0.02 * float(flux.to("W m^-2").magnitude)
    np.testing.assert_allclose(out["surface_melt_flux"].values, expected, rtol=0.02)
    # The melt runs off; the residual latent flux adds a trace of sublimation to the loss.
    lost = out["surface_runoff_flux"].values + out["sublimation"].values
    np.testing.assert_allclose(lost, out["surface_melt_flux"].values, rtol=1e-3)
    np.testing.assert_allclose(out["surface_temperature"].values, T_FREEZE)
    np.testing.assert_allclose(out["surface_albedo"].values[0], 0.3 + 0.00449 + 0.229)
    # The ice column keeps its depth: what melts at the top is supplied at the bottom.
    np.testing.assert_allclose(out["ice_supply"].values, lost, rtol=1e-6)
    np.testing.assert_allclose(out["climatic_mass_balance"].values, -lost, rtol=1e-6)


def test_a_column_in_equilibrium_stays_put():
    """Cold ice under air of its own temperature, saturated, and a sky that returns its emission does nothing."""
    cold = 263.15
    forcing = constant_forcing(
        air_temperature=cold, relative_humidity=saturated_humidity(cold), longwave_down=SIGMA * cold**4
    )
    out = run(forcing, initial_temperature=Q(cold, "K"))
    np.testing.assert_allclose(out["surface_temperature"].values, cold, atol=1e-3)
    for name in ("surface_melt_flux", "surface_runoff_flux", "refreeze", "surface_accumulation_flux", "rainfall"):
        np.testing.assert_allclose(out[name].values, 0.0, atol=1e-12)
    assert np.abs(out["sublimation"].values).max() < 1e-8
    assert np.abs(out["sensible_heat_flux"].values).max() < 1e-2


def test_snow_accumulates_on_cold_ice_and_brightens_it():
    """Snowfall in cold air stays where it falls, and the albedo rises from that of ice toward that of fresh snow."""
    cold = 258.15
    rate = 2e-4
    forcing = constant_forcing(
        steps=72,
        air_temperature=cold,
        relative_humidity=0.9,
        precipitation=rate,
        longwave_down=SIGMA * cold**4,
    )
    out = run(forcing, initial_temperature=Q(cold, "K"))
    np.testing.assert_allclose(out["surface_accumulation_flux"].values, rate)
    np.testing.assert_allclose(out["rainfall"].values, 0.0, atol=1e-15)
    np.testing.assert_allclose(out["surface_runoff_flux"].values, 0.0, atol=1e-12)
    sublimed = float(out["sublimation"].sum()) * 3600.0
    np.testing.assert_allclose(out["snow_mass"].values[-1], rate * 72 * 3600.0 - sublimed, rtol=1e-9)
    assert abs(sublimed) < 0.05 * rate * 72 * 3600.0
    assert np.all(np.diff(out["snow_mass"].values) > 0)
    # 51.8 kg m^-2 of fresh snow at 50 kg m^-3, less what its own weight has compacted it.
    assert 0.5 < out["snow_depth"].values[-1] < 1.04
    # 10 UTC is past midnight at 143 W: the corrections are those for night and for no cloud.
    # By then eleven steps of snow have fallen; eqs. 16-21 give the basic albedo by hand.
    fallen = Q(11 * rate * 3600.0, "kg m^-2")
    density = ebm_firn.fresh_snow_density(Q(cold, "K"))
    grain = ebm_firn.snow_grain_diameter(density)
    new = ebm_firn.new_snow_albedo(
        ebm_firn.fresh_snow_albedo(grain), ebm_firn.fresh_snow_optical_depth(grain, fallen), Q(0.3, "")
    )
    cover = ebm_firn.snow_cover_fraction(fallen / density)
    expected = float(ebm_firn.snowfall_basic_albedo(new, Q(0.3, ""), cover).magnitude)
    assert 0.6 < expected < 0.8
    np.testing.assert_allclose(out["surface_albedo"].values[10], expected + 0.229 + 0.00449, rtol=1e-9)
    # A day later the snow is deep, and with the night correction the albedo reaches its ceiling.
    np.testing.assert_allclose(out["surface_albedo"].values[34], 1.0)
    assert float(out["surface_albedo"].min()) > 0.3


def test_rain_on_cold_ice_freezes():
    """Rain onto cold ice gives up its latent heat: it refreezes, warms the ice and does not run off."""
    cold = 263.15
    forcing = constant_forcing(steps=6, air_temperature=278.15, relative_humidity=0.6, precipitation=2e-4)
    out = run(forcing, initial_temperature=Q(cold, "K"))
    np.testing.assert_allclose(out["rainfall"].values, 2e-4)
    np.testing.assert_allclose(out["surface_runoff_flux"].values[0], 0.0, atol=1e-12)
    assert out["refreeze"].values[0] > 0
    assert out["surface_temperature"].values[0] > cold
    assert out["ice_supply"].values[0] < 0  # the thickened ice is trimmed at the bottom


def test_meltwater_is_held_and_refrozen_by_snow():
    """A warm spell on cold snow melts some of it; the snow holds the water and the cold below refreezes it."""
    time = pd.date_range("2000-06-01", periods=96, freq="1h")
    forcing = constant_forcing(steps=96, air_temperature=263.15, relative_humidity=0.8, longwave_down=220.0)
    forcing = forcing.assign_coords(time=time)
    warm = np.where((np.arange(96) >= 24) & (np.arange(96) < 36), 281.15, 263.15)
    forcing["air_temperature"] = xr.DataArray(warm, dims="time", coords={"time": time}).pint.quantify("K")
    sky = np.where((np.arange(96) >= 24) & (np.arange(96) < 36), 330.0, 220.0)
    forcing["longwave_down"] = xr.DataArray(sky, dims="time", coords={"time": time}).pint.quantify("W m^-2")
    out = run(forcing, initial_temperature=Q(258.15, "K"), initial_snow_depth=Q(1.0, "m"))
    step = 3600.0
    melt = float(out["surface_melt_flux"].sum()) * step
    refreeze = float(out["refreeze"].sum()) * step
    runoff = float(out["surface_runoff_flux"].sum()) * step
    assert melt > 1.0
    assert refreeze > 0.5 * melt
    assert runoff < 0.5 * melt
    np.testing.assert_allclose(out["energy_residual"].values, 0.0, atol=50.0)


def test_deposition_onto_ice_reaching_the_melting_point_is_solved():
    """
    Warm, moist air over ice a hair below melting: the balance has a solution, and the solve finds it.

    A step recorded from a ten-year run at Wolverine Glacier. With a latent
    heat that switches from sublimation to evaporation at the melting point
    the heat of the vapour condensing on the ice jumps there by 1.3 W m^-2,
    the balance fell inside the jump, and the solve gave up 14 kJ m^-2 short.
    """
    thickness = np.array([0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 2.0, 2.0, 3.0])
    mass = 917.0 * thickness
    temperature = np.array(
        [273.149271, 273.131443, 273.101312, 273.036827, 272.898495, 272.690716]
        + [272.440841, 272.190191, 272.000884, 271.874413, 271.892785, 271.94332]
    )
    enthalpy = mass * (2117.27 * (temperature - T_FREEZE) - 0.3336e6)
    conductance = 2.0 * 2.29 / (thickness[:-1] + thickness[1:])
    forcing = {
        "air_temperature": 281.8136517659306,
        "air_pressure": 89385.47281637625,
        "longwave_down": 279.1202896761026,
        "humidity": 0.005476830918020634,
    }
    exchange, step = 0.003170195145219589, 10800.0
    settings = ebm_firn_model._Settings.from_parameters(ebm_firn_model.Parameters())  # pylint: disable=protected-access
    with ebm_firn.si_values():
        solved, fluxes, iterations = ebm_firn_model._solve_energy(  # pylint: disable=protected-access
            enthalpy, mass, np.zeros(12), conductance, forcing, exchange, step, settings
        )
    assert 0 <= iterations < 20
    ice, _, after, _ = ebm_firn_model._phases(solved, mass)  # pylint: disable=protected-access
    # The surface layer ends at the melting point, a little of it melted.
    assert after[0] == T_FREEZE and 0.99 < ice[0] / mass[0] < 1.0
    assert fluxes["latent"] > 0
    np.testing.assert_allclose(fluxes["latent_heat"], 2.5104e6 + 0.3336e6 * ice[0] / mass[0])
    # Energy is conserved: the column gains what the surface takes in.
    surface = fluxes["longwave"] + fluxes["sensible"] + fluxes["latent"]
    np.testing.assert_allclose(solved.sum() - enthalpy.sum(), step * surface, atol=12.0)


# -- budgets -----------------------------------------------------------------


@pytest.fixture(name="year", scope="module")
def fixture_year() -> tuple[xr.Dataset, xr.Dataset]:
    """
    A year of varied synthetic weather and the model's answer to it.

    Returns
    -------
    tuple of xarray.Dataset
        The forcing and the model output.
    """
    time = pd.date_range("1999-12-15", periods=14, freq="MS") + pd.Timedelta(days=14)
    month = np.arange(14)
    monthly = xr.Dataset(
        {
            "air_temp": ("time", 268.0 - 9.0 * np.cos(2 * np.pi * (month - 1.5) / 12)),
            "precipitation": ("time", 3.0 + 2.0 * np.sin(2 * np.pi * month / 12)),
        },
        coords={"time": time},
    )
    monthly["air_temp"].attrs["units"] = "K"
    monthly["precipitation"].attrs["units"] = "kg m^-2 day^-1"
    forcing = ebm_firn_forcing.synthetic_forcing(
        monthly.pint.quantify(), LATITUDE, LONGITUDE, ELEVATION, "2000-01-01", "2001-01-01", step="3h", seed=1
    )
    return forcing, ebm_firn_model.run(forcing, LATITUDE, LONGITUDE, ELEVATION)


def test_a_year_closes_its_budgets(year):
    """
    Account for the energy and mass of every step, through snowfall, melt, refreezing and bare ice.

    Parameters
    ----------
    year : tuple
        The forcing of a year and the model's output for it.
    """
    _, out = year
    step = out.attrs["time_step_s"]
    assert step == 3 * 3600
    assert float(out["surface_accumulation_flux"].sum()) > 0 and float(out["rainfall"].sum()) > 0
    assert float(out["surface_melt_flux"].sum()) > 0 and float(out["refreeze"].sum()) > 0
    assert float(out["snow_depth"].max()) > 0.2 and float(out["snow_depth"].min()) == 0.0
    assert out.attrs["steps_not_converged"] == 0
    np.testing.assert_allclose(out["mass_residual"].values, 0.0, atol=1e-9)
    # Fluxes of order 1e6 J m^-2 a step; the solve stops at 1 J m^-2 a layer.
    assert np.abs(out["energy_residual"].values).max() < 30.0
    total = step * float(
        (
            out["surface_accumulation_flux"]
            + out["rainfall"]
            - out["sublimation"]
            - out["surface_runoff_flux"]
            - out["climatic_mass_balance"]
        ).sum()
    )
    np.testing.assert_allclose(total, 0.0, atol=1e-6)


def test_a_year_stays_physical(year):
    """
    Keep temperatures at or below melting, albedo within bounds, and masses and rates positive.

    Parameters
    ----------
    year : tuple
        The forcing of a year and the model's output for it.
    """
    _, out = year
    assert float(out["surface_temperature"].max()) <= T_FREEZE + 1e-9
    assert float(out["surface_temperature"].min()) > 200.0
    assert 0.0 <= float(out["surface_albedo"].min()) and float(out["surface_albedo"].max()) <= 1.0
    for name in (
        "snow_depth",
        "snow_mass",
        "surface_melt_flux",
        "refreeze",
        "surface_runoff_flux",
        "surface_accumulation_flux",
        "rainfall",
        "shortwave_net",
    ):
        assert float(out[name].min()) >= -1e-12, name
    # There is no water table without a firn aquifer.
    names = [name for name in ebm_firn_model.OUTPUT_UNITS if name != "water_table_depth"]
    assert np.all(np.isfinite(out[names].to_dataarray().values))
    assert np.all(np.isnan(out["water_table_depth"].values))


def test_layers_are_saved_by_time_and_depth(year):
    """
    Save each layer's temperature, depth, thickness and liquid water, the ice in fixed slots.

    Parameters
    ----------
    year : tuple
        The forcing of a year and the model's output for it.
    """
    _, out = year
    ice = len(ebm_firn_model.Parameters().ice_layers)
    assert out["layer_temperature"].dims == ("time", "layer")
    assert list(out["layer"].values[-ice:]) == list(range(ice))
    defaults = ebm_firn_model.Parameters()
    assert out["layer"].values[0] == -(defaults.maximum_snow_layers + defaults.maximum_firn_layers)
    kind = out["layer_type"].values
    assert np.all(kind[:, -ice:] == 2) and set(np.unique(kind[np.isfinite(kind)])) == {0.0, 2.0}
    temperature, depth, thickness = (out[f"layer_{n}"].values for n in ("temperature", "depth", "thickness"))
    # The ice layers are always there, the snow layers only while there is snow.
    assert np.all(np.isfinite(temperature[:, -ice:]))
    there = np.isfinite(temperature)
    np.testing.assert_array_equal(there, np.isfinite(depth))
    snow = there[:, :-ice].sum(axis=1)
    assert snow.max() > 1 and snow.min() == 0
    np.testing.assert_array_equal(snow > 0, out["snow_depth"].values > 0)
    # Present layers are contiguous down from the surface, and depths are their midpoints.
    assert np.all(np.diff(there.astype(int), axis=1) >= 0)
    np.testing.assert_allclose(np.nansum(thickness[:, :-ice], axis=1), out["snow_depth"].values, atol=1e-12)
    middle = np.nancumsum(thickness, axis=1) - 0.5 * thickness
    np.testing.assert_allclose(depth[there], middle[there], atol=1e-12)
    np.testing.assert_allclose(np.nansum(thickness[:, -ice:], axis=1), 10.0)
    assert np.nanmax(temperature) <= T_FREEZE + 1e-9
    # The surface layer is the first one present.
    surface = temperature[np.arange(len(temperature)), there.argmax(axis=1)]
    np.testing.assert_allclose(surface, out["surface_temperature"].values)
    wet = out["layer_liquid_water"].values > 0
    assert wet.any() and np.all(temperature[wet] == T_FREEZE)


def late_summer_forcing(snow_from: str = "2000-09-01") -> xr.Dataset:
    """
    Return a cold, dark forcing from June into September that is dry until it snows.

    Parameters
    ----------
    snow_from : str, optional
        When the snowfall starts.

    Returns
    -------
    xarray.Dataset
        The quantified forcing, every three hours from 1 June to 10 September 2000.
    """
    time = pd.date_range("2000-06-01", "2000-09-10", freq="3h", inclusive="left")
    forcing = constant_forcing(steps=len(time), step="3h", air_temperature=263.15).assign_coords(time=time)
    snowing = xr.DataArray(time >= pd.Timestamp(snow_from), dims="time", coords={"time": time})
    # 2e-4 kg m^-2 s^-1 is 50 kg m^-2 in just under three days.
    forcing["precipitation"] = forcing["precipitation"] + snowing * Q(2e-4, "kg m^-2 s^-1")
    return forcing


def test_old_snow_becomes_firn_when_the_accumulation_season_starts():
    """
    Turn the snow of the season before into one firn layer once enough new snow has fallen.
    """
    forcing = late_summer_forcing()
    out = run(forcing, initial_snow_depth=Q(1.0, "m"))
    firn = out["firn_mass"].values
    fallen = np.cumsum(out["surface_accumulation_flux"].values) * out.attrs["time_step_s"]
    assert out.attrs["steps_not_converged"] == 0
    np.testing.assert_allclose(out["mass_residual"].values, 0.0, atol=1e-9)
    assert np.abs(out["energy_residual"].values).max() < 30.0
    # No firn until 50 kg m^-2 of snow have fallen; from that step on, one layer of it.
    first = int(np.argmax(firn > 0))
    assert fallen[first - 1] < 50.0 <= fallen[first]
    assert np.all(firn[:first] == 0) and np.all(firn[first:] > 0)
    kind = out["layer_type"].values
    assert np.all((kind[first:] == 1).sum(axis=1) == 1)
    # The firn is the old snow, the new snow stays snow, and nothing is lost on the way.
    before = float(out["snow_mass"][first - 1])
    np.testing.assert_allclose(
        firn[first] + float(out["snow_mass"][first]), before + fallen[first] - fallen[first - 1], rtol=1e-3
    )
    np.testing.assert_allclose(firn[first], 350.0, rtol=0.03)
    # A few kg m^-2 of the new snow have sublimated in the dry wind.
    np.testing.assert_allclose(float(out["snow_mass"][first]), fallen[first], rtol=0.06)
    # Firn lies between the snow and the ice.
    last = kind[-1][np.isfinite(kind[-1])]
    assert np.all(np.diff(last) >= 0) and set(last) == {0.0, 1.0, 2.0}


def test_snow_stays_snow_outside_the_window_and_when_it_is_young():
    """
    Leave the snow alone before the window opens, and when it fell less than the firn age ago.
    """
    forcing = late_summer_forcing()
    late = run(forcing, initial_snow_depth=Q(1.0, "m"), summer_end_day=300)
    assert float(late["firn_mass"].max()) == 0.0
    # Snowfall in early August is before day 228.
    early = run(late_summer_forcing("2000-08-01").sel(time=slice(None, "2000-08-10")), initial_snow_depth=Q(1.0, "m"))
    assert float(early["firn_mass"].max()) == 0.0
    young = run(forcing.sel(time=slice("2000-08-01", None)), initial_snow_depth=Q(1.0, "m"))
    assert float(young["firn_mass"].max()) == 0.0


def test_firn_compacts_and_joins_the_ice_at_the_density_of_ice():
    """
    Compact firn under its own weight, show its albedo at the surface, and turn it into ice at 900 kg m^-3.
    """
    forcing = constant_forcing(steps=24 * 20, shortwave_down=100.0)
    out = run(forcing, initial_firn_depth=Q(5.0, "m"), initial_temperature=Q(-2.0, "degC"))
    np.testing.assert_allclose(out["mass_residual"].values, 0.0, atol=1e-9)
    assert float(out["snow_depth"].max()) == 0.0
    depth, mass = out["firn_depth"].values, out["firn_mass"].values
    assert np.all(np.diff(depth) < 0) and 4.9 < depth[-1] < 5.0
    # Less the little that sublimates from the surface.
    np.testing.assert_allclose(mass, 3500.0, rtol=3e-3)
    # The lower layers carry more and compact faster.
    thickness = out["layer_thickness"].where(out["layer_type"] == 1).isel(time=-1).dropna("layer").values
    assert len(thickness) == 5 and np.all(np.diff(thickness) < 0)
    # At the surface firn has its own albedo.
    ice = run(forcing, ice_albedo=Q(0.4, "dimensionless"), initial_temperature=Q(-2.0, "degC"))
    np.testing.assert_allclose(out["surface_albedo"].values, ice["surface_albedo"].values)

    dense = run(
        forcing.isel(time=slice(0, 4)), initial_firn_depth=Q(2.0, "m"), initial_firn_density=Q(905.0, "kg m^-3")
    )
    assert float(dense["firn_depth"].max()) == 0.0
    assert np.all(dense["layer_type"].values[np.isfinite(dense["layer_type"].values)] == 2)
    np.testing.assert_allclose(dense["mass_residual"].values, 0.0, atol=1e-9)
    # The surplus of ice leaves at the bottom of the column, and is not mass balance.
    np.testing.assert_allclose(float(dense["ice_supply"][0]) * dense.attrs["time_step_s"], -2.0 * 905.0, rtol=1e-4)


def test_the_paper_compaction_can_be_chosen():
    """
    Compact fresh snow more slowly with the default constants than with the paper's.
    """
    forcing = constant_forcing(steps=48)
    boone = run(forcing, initial_snow_depth=Q(1.0, "m"), initial_snow_density=Q(150.0, "kg m^-3"))
    ding = run(
        forcing,
        initial_snow_depth=Q(1.0, "m"),
        initial_snow_density=Q(150.0, "kg m^-3"),
        compaction=ebm_firn.COMPACTION_DING,
    )
    assert ebm_firn_model.Parameters().compaction is ebm_firn.COMPACTION_BOONE
    assert float(ding["snow_depth"][-1]) < float(boone["snow_depth"][-1]) < 1.0
    np.testing.assert_allclose(float(boone["snow_mass"][-1]), float(ding["snow_mass"][-1]), rtol=1e-2)


def test_a_given_albedo_replaces_the_modelled_one():
    """
    Use the albedo of the forcing where it has one, and the model's where it is NaN.
    """
    forcing = constant_forcing(steps=24)
    own = run(forcing)
    given = np.full(24, 0.8)
    given[12:] = np.nan
    forcing["albedo"] = ("time", given, {"units": "1"})
    out = run(forcing)
    np.testing.assert_allclose(out["surface_albedo"][:12], 0.8)
    np.testing.assert_allclose(out["surface_albedo"][12:], own["surface_albedo"][12:])
    shortwave = forcing["shortwave_down"].pint.dequantify().to_numpy()
    np.testing.assert_allclose(out["shortwave_net"][:12], 0.2 * shortwave[:12], atol=1e-9)
    assert np.abs(out["energy_residual"]).max() < 1.0

    forcing["albedo"] = ("time", np.full(24, 1.2), {"units": "1"})
    with pytest.raises(ValueError, match="between 0 and 1"):
        run(forcing)


def test_output_carries_units(year):
    """
    Quantify the output, and convert its mass balance to metres of water a year.

    Parameters
    ----------
    year : tuple
        The forcing of a year and the model's output for it.
    """
    _, out = year
    quantified = out.pint.quantify()
    assert quantified["surface_melt_flux"].pint.units == ureg.Unit("kg m^-2 s^-1")
    balance = (quantified["climatic_mass_balance"].mean() / ebm_firn.RHO_WATER).pint.to("m / year")
    assert np.isfinite(float(balance.pint.dequantify()))


def test_forcing_is_checked():
    """A missing variable and an uneven time axis are refused."""
    forcing = constant_forcing(steps=4)
    with pytest.raises(ValueError, match="lacks"):
        run(forcing.drop_vars("wind_speed"))
    with pytest.raises(ValueError, match="evenly"):
        run(forcing.isel(time=[0, 1, 3]))


def test_forcing_with_units_attributes_runs_like_a_quantified_one():
    """Accept units given as attributes, and in other units, with the same result."""
    forcing = constant_forcing(steps=6, shortwave_down=100.0)
    plain = forcing.pint.dequantify()
    plain["air_temperature"] = plain["air_temperature"] - 273.15
    plain["air_temperature"].attrs["units"] = "degC"
    plain["air_pressure"] = plain["air_pressure"] / 100.0
    plain["air_pressure"].attrs["units"] = "hPa"
    np.testing.assert_allclose(
        run(plain)["surface_melt_flux"].values, run(forcing)["surface_melt_flux"].values, rtol=1e-12, atol=1e-18
    )
    np.testing.assert_allclose(
        run(plain)["surface_temperature"].values, run(forcing)["surface_temperature"].values, rtol=1e-12
    )


# -- pieces ------------------------------------------------------------------


def test_regrid_ice_conserves_and_reports_the_supply():
    """Thinned ice is topped up from below; mass and enthalpy are conserved apart from what is supplied."""
    thickness = np.array([0.02, 0.08, 0.4, 1.5])
    mass = 917.0 * thickness
    enthalpy = mass * (2117.27 * np.array([0.0, -1.0, -3.0, -5.0]) - 0.3336e6)
    melted = mass.copy()
    melted[0] *= 0.5
    thinned = enthalpy.copy()
    thinned[0] *= 0.5
    new_enthalpy, new_mass, supply, supply_enthalpy = ebm_firn_model._regrid_ice(  # pylint: disable=protected-access
        thinned, melted, thickness
    )
    np.testing.assert_allclose(new_mass, mass)
    np.testing.assert_allclose(supply, 0.5 * mass[0])
    np.testing.assert_allclose(supply_enthalpy, supply * enthalpy[3] / mass[3])
    np.testing.assert_allclose(new_enthalpy.sum(), thinned.sum() + supply_enthalpy)
    # An untouched column comes back as it went in.
    same_enthalpy, same_mass, none, _ = ebm_firn_model._regrid_ice(  # pylint: disable=protected-access
        enthalpy, mass, thickness
    )
    np.testing.assert_allclose(same_enthalpy, enthalpy)
    np.testing.assert_allclose(same_mass, mass)
    np.testing.assert_allclose(none, 0.0, atol=1e-9)


def test_initialize():
    """Ten metres of ice at the given temperature, with snow on top if asked for."""
    bare = ebm_firn_model.initialize(ebm_firn_model.Parameters(), Q(-5.0, "degC"))
    assert bare.snow_layers == 0
    np.testing.assert_allclose(bare.thickness.sum(), 10.0)
    np.testing.assert_allclose(bare.mass.sum(), 9170.0)
    assert bare.firn_layers == 0 and bare.porous == 0 and len(bare.age) == 0
    firn = ebm_firn_model.initialize(
        ebm_firn_model.Parameters(initial_firn_depth=Q(4.0, "m"), initial_snow_depth=Q(50.0, "cm")), Q(-5.0, "degC")
    )
    assert (firn.snow_layers, firn.firn_layers, firn.porous) == (5, 4, 9)
    np.testing.assert_allclose(firn.thickness[5:9], 1.0)
    np.testing.assert_allclose(firn.mass[5:9], 700.0)
    assert np.all(firn.age[:5] == 0.0) and np.all(firn.age[5:] >= 60 * 86400.0)
    snowy = ebm_firn_model.initialize(ebm_firn_model.Parameters(initial_snow_depth=Q(50.0, "cm")), Q(-5.0, "degC"))
    assert snowy.snow_layers == 5
    np.testing.assert_allclose(snowy.thickness[:5], [0.02, 0.03, 0.05, 0.1, 0.3])
    np.testing.assert_allclose(snowy.mass[:5].sum(), 175.0)
    assert snowy.albedo > bare.albedo
    with pytest.raises(ValueError, match="freezing"):
        ebm_firn_model.initialize(ebm_firn_model.Parameters(), Q(1.0, "degC"))


def test_si_values_matches_quantities():
    """Inside si_values a bare SI number gives the bare SI answer of the same formula."""
    with_units = ebm_firn.snow_thermal_conductivity(Q(300.0, "kg m^-3"), Q(263.15, "K"), Q(800.0, "hPa"))
    lower, upper = ebm_firn.precipitation_thresholds(Q(0.95, ""), Q(1.5, "km"))
    with ebm_firn.si_values():
        bare = ebm_firn.snow_thermal_conductivity(300.0, 263.15, 80000.0)
        bare_lower, bare_upper = ebm_firn.precipitation_thresholds(0.95, 1500.0)
        angle = ebm_firn.solar_elevation_albedo_correction(np.deg2rad(10.0))
    assert not isinstance(bare, ureg.Quantity)
    np.testing.assert_allclose(bare, with_units.to("W m^-1 K^-1").magnitude)
    np.testing.assert_allclose([bare_lower, bare_upper], [lower.magnitude, upper.magnitude])
    np.testing.assert_allclose(angle, ebm_firn.solar_elevation_albedo_correction(Q(10.0, "degree")).magnitude)
    with pytest.raises(TypeError):
        ebm_firn.snow_grain_diameter(300.0)


# -- forcing -----------------------------------------------------------------


def test_solar_elevation():
    """Overhead at the equator at an equinox noon, below the horizon in the polar night."""
    noon = pd.DatetimeIndex(["2001-03-20 12:00", "2001-09-22 12:00"])
    overhead = ebm_firn_forcing.solar_elevation(noon, Q(0.0, "degree"), Q(0.0, "degree"))
    assert np.all(overhead.pint.dequantify().values > 87.0)
    winter = pd.date_range("2001-12-21", periods=24, freq="1h")
    dark = ebm_firn_forcing.solar_elevation(winter, Q(80.0, "degree"), Q(0.0, "degree"))
    assert np.all(dark.pint.dequantify().values < 0.0)
    # Solar noon follows longitude: 90 degrees west, six hours later.
    day = pd.date_range("2001-06-21", periods=24, freq="1h")
    west = ebm_firn_forcing.solar_elevation(day, Q(45.0, "degree"), Q(-90.0, "degree")).pint.dequantify().values
    assert int(np.argmax(west)) == 18
    np.testing.assert_allclose(west.max(), 90.0 - 45.0 + 23.44, atol=0.5)


def test_clear_sky_shortwave():
    """Less than at the top of the atmosphere, more at altitude, nothing at night."""
    day = pd.date_range("2001-06-21", periods=24, freq="1h")
    sun = ebm_firn_forcing.solar_elevation(day, LATITUDE, LONGITUDE)
    top = ebm_firn_forcing.top_of_atmosphere_shortwave(day, sun).pint.dequantify().values
    low = ebm_firn_forcing.clear_sky_shortwave(day, sun, Q(0.0, "m")).pint.dequantify().values
    high = ebm_firn_forcing.clear_sky_shortwave(day, sun, Q(3000.0, "m")).pint.dequantify().values
    np.testing.assert_allclose(low, 0.75 * top)
    np.testing.assert_allclose(high, 0.81 * top)
    assert top.max() < 1361.0 * 1.04 and top.max() > 900.0
    winter = pd.date_range("2001-12-21", periods=24, freq="1h")
    night = ebm_firn_forcing.solar_elevation(winter, Q(80.0, "degree"), Q(0.0, "degree"))
    np.testing.assert_allclose(
        ebm_firn_forcing.top_of_atmosphere_shortwave(winter, night).pint.dequantify().values, 0.0
    )


def test_synthetic_forcing(year):
    """
    Keep the monthly precipitation, stay near the monthly temperature and say what is made up.

    Parameters
    ----------
    year : tuple
        The forcing of a year and the model's output for it.
    """
    forcing, _ = year
    assert set(forcing.data_vars) == set(ebm_firn_forcing.FORCING_UNITS)
    assert forcing.sizes["time"] == 366 * 8
    for name, units in ebm_firn_forcing.FORCING_UNITS.items():
        assert forcing[name].pint.units == ureg.Unit(units), name
    assert forcing["air_temperature"].attrs["source"] == "CARRA2 monthly, disaggregated"
    assert forcing["longwave_down"].attrs["source"] == "synthetic"

    precipitation = forcing["precipitation"].pint.dequantify()
    month = np.arange(14)
    expected = (3.0 + 2.0 * np.sin(2 * np.pi * month / 12))[:12] / 86400.0
    np.testing.assert_allclose(precipitation.resample(time="1MS").mean().values, expected, rtol=1e-9)
    wet = (precipitation.resample(time="1D").mean() > 0).resample(time="1MS").sum().values
    np.testing.assert_array_equal(wet, 12)

    temperature = forcing["air_temperature"].pint.dequantify()
    assert abs(float(temperature.mean()) - 268.0) < 1.5
    july = float(temperature.sel(time="2000-07").mean())
    january = float(temperature.sel(time="2000-01").mean())
    assert july - january > 12.0
    shortwave = forcing["shortwave_down"].pint.dequantify()
    assert float(shortwave.min()) == 0.0 and 400.0 < float(shortwave.max()) < 1100.0
    assert 150.0 < float(forcing["longwave_down"].pint.dequantify().mean()) < 350.0

    again = ebm_firn_forcing.synthetic_forcing(
        _monthly_for(forcing), LATITUDE, LONGITUDE, ELEVATION, "2000-03-01", "2000-04-01", step="3h", seed=1
    )
    assert again.sizes["time"] == 31 * 8
    with pytest.raises(ValueError, match="lacks"):
        ebm_firn_forcing.synthetic_forcing(
            _monthly_for(forcing), LATITUDE, LONGITUDE, ELEVATION, "2000-03-01", "2000-06-01", step="3h"
        )


def _monthly_for(forcing: xr.Dataset) -> xr.Dataset:
    """
    A two-month monthly series, for the synthetic forcing's own checks.

    Parameters
    ----------
    forcing : xarray.Dataset
        Unused; kept so the helper reads as derived from the fixture.

    Returns
    -------
    xarray.Dataset
        Quantified monthly air temperature and precipitation for March and April 2000.
    """
    del forcing
    time = pd.DatetimeIndex(["2000-03-15", "2000-04-15"])
    monthly = xr.Dataset(
        {"air_temp": ("time", [265.0, 268.0]), "precipitation": ("time", [2.0, 3.0])}, coords={"time": time}
    )
    monthly["air_temp"].attrs["units"] = "K"
    monthly["precipitation"].attrs["units"] = "kg m^-2 day^-1"
    return monthly.pint.quantify()


def test_carra2_bias():
    """The bias is PISM's formula: by hand at one elevation, held at the ends of its range, one cycle a year."""
    time = pd.DatetimeIndex(["2001-01-01", "2001-04-02 06:00", "2001-07-02 12:00"])  # t = 0, 1/4, 1/2
    bias = ebm_firn_forcing.carra2_bias(time, Q(2.0, "km")).pint.dequantify().values
    mean = 2.22 + 3.09 * np.exp(-2000.0 / 1250.0)
    cos, sin = -1.45 + 0.53 * 2.0, -0.57 + 0.12 * 2.0
    np.testing.assert_allclose(bias, [mean + cos, mean + sin, mean - cos], rtol=1e-12)
    low = ebm_firn_forcing.carra2_bias(time, Q(100.0, "m")).pint.dequantify().values
    np.testing.assert_allclose(low, ebm_firn_forcing.carra2_bias(time, Q(625.0, "m")).pint.dequantify().values)
    high = ebm_firn_forcing.carra2_bias(time, Q(6000.0, "m")).pint.dequantify().values
    np.testing.assert_allclose(high, ebm_firn_forcing.carra2_bias(time, Q(5125.0, "m")).pint.dequantify().values)
    year = pd.date_range("2001-01-01", "2002-01-01", freq="1D", inclusive="left")
    flat = ebm_firn_forcing.Carra2Bias(excess=Q(0.0, "delta_degC"))
    np.testing.assert_allclose(float(ebm_firn_forcing.carra2_bias(year, Q(1500.0, "m"), flat).mean()), 2.22, atol=1e-9)


def test_synthetic_forcing_moves_and_corrects_the_temperature():
    """A source elevation shifts the temperature by the lapse rate, and the bias is added on top."""
    monthly = _monthly_for(xr.Dataset())
    args = (monthly, LATITUDE, LONGITUDE, ELEVATION, "2000-03-16", "2000-04-14")
    plain = ebm_firn_forcing.synthetic_forcing(*args, step="3h")
    moved = ebm_firn_forcing.synthetic_forcing(*args, step="3h", source_elevation=Q(1.3, "km"))
    corrected = ebm_firn_forcing.synthetic_forcing(
        *args, step="3h", source_elevation=Q(1.3, "km"), bias=ebm_firn_forcing.Carra2Bias()
    )
    shift = (moved["air_temperature"] - plain["air_temperature"]).pint.dequantify().values
    np.testing.assert_allclose(shift, -1.3, rtol=1e-9)
    added = (corrected["air_temperature"] - moved["air_temperature"]).pint.dequantify().values
    expected = ebm_firn_forcing.carra2_bias(pd.DatetimeIndex(plain["time"].values), ELEVATION).pint.dequantify().values
    np.testing.assert_allclose(added, expected, rtol=1e-9, atol=1e-9)
    for name in ("precipitation", "wind_speed"):
        np.testing.assert_array_equal(corrected[name].values, plain[name].values)


def _station_files(directory, hours: int = 96, utc: bool = True) -> pd.DatetimeIndex:
    """
    Write a made-up station record in the layout of the USGS release, split over two files.

    Parameters
    ----------
    directory : pathlib.Path
        Where to write.
    hours : int, optional
        Length of the record.
    utc : bool, optional
        Write the ``UTC_time`` column.

    Returns
    -------
    pandas.DatetimeIndex
        The UTC time stamps written, each the end of its hour.
    """
    stamps = pd.date_range("2018-06-30 01:00", periods=hours, freq="1h")
    hour = np.arange(hours)
    table = pd.DataFrame(
        {
            "local_time": (stamps - pd.Timedelta(hours=9)).strftime("%Y/%m/%d %H:%M"),
            "site_temp_USGS": 2.0 + 0.01 * hour,
            "RelHum": 80.0,
            "Barom": 89.5,
            "WindSpeed": 5.0,
            "ShortwaveIn": 100.0,
            "Precip_Weighing_Incremental": np.where(hour % 24 == 3, 2.5, 0.0),
        }
    )
    if utc:
        table.insert(1, "UTC_time", stamps.strftime("%Y/%m/%d %H:%M"))
    half = hours // 2
    # The second file repeats the last hour of the first and writes its dates the other way.
    second = table.iloc[half - 1 :].copy()
    second["local_time"] = (stamps[half - 1 :] - pd.Timedelta(hours=9)).strftime("%m/%d/%Y %H:%M")
    if utc:
        second["UTC_time"] = stamps[half - 1 :].strftime("%m/%d/%Y %H:%M")
    table.iloc[:half].to_csv(directory / "site_hourly_LVL2_2018a.csv", index=False)
    second.to_csv(directory / "site_hourly_LVL2_2018b.csv", index=False)
    return stamps


def test_read_usgs_station(tmp_path):
    """
    Join files on a gapless UTC index of hour starts, in the model's units, from either time column.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    stamps = _station_files(tmp_path)
    station = ebm_firn_forcing.read_usgs_station(tmp_path)
    assert station.index.equals(pd.DatetimeIndex(stamps - pd.Timedelta(hours=1), name="time"))
    np.testing.assert_allclose(station["air_temperature"], 2.0 + 0.01 * np.arange(96))
    np.testing.assert_allclose(station["relative_humidity"], 0.8)
    np.testing.assert_allclose(station["air_pressure"], 89500.0)
    np.testing.assert_allclose(station["precipitation_weighing"].sum(), 10.0)
    assert "longwave_down" not in station
    assert ebm_firn_forcing.read_usgs_station(tmp_path, hour_ending=False).index[0] == stamps[0]

    local = tmp_path / "local"
    local.mkdir()
    _station_files(local, utc=False)
    with pytest.raises(ValueError, match="utc_offset"):
        ebm_firn_forcing.read_usgs_station(local)
    pd.testing.assert_frame_equal(ebm_firn_forcing.read_usgs_station(local, utc_offset=9), station)
    with pytest.raises(FileNotFoundError):
        ebm_firn_forcing.read_usgs_station(tmp_path / "local" / "none")


def test_station_forcing(tmp_path):
    """
    Pass measured series through, fill and count short gaps, and estimate and mark what is missing.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    _station_files(tmp_path)
    station = ebm_firn_forcing.read_usgs_station(tmp_path)
    station.loc[station.index[10:13], "wind_speed"] = np.nan
    station.loc[station.index[20], "precipitation_weighing"] = np.nan
    args = (LATITUDE, LONGITUDE, ELEVATION, "2018-06-30", "2018-07-04")
    forcing = ebm_firn_forcing.station_forcing(station, *args)
    assert set(forcing.data_vars) == set(ebm_firn_forcing.FORCING_UNITS)
    assert forcing.sizes["time"] == 96
    for name, units in ebm_firn_forcing.FORCING_UNITS.items():
        assert forcing[name].pint.units == ureg.Unit(units), name
        assert forcing[name].attrs["source"] == ("estimated" if name == "longwave_down" else "measured")
    np.testing.assert_allclose(forcing["air_temperature"].pint.dequantify(), 275.15 + 0.01 * np.arange(96))
    np.testing.assert_allclose(forcing["wind_speed"].pint.dequantify(), 5.0)
    assert forcing["wind_speed"].attrs["filled"] == 3 and forcing["precipitation"].attrs["filled"] == 1
    np.testing.assert_allclose(float(forcing["precipitation"].pint.dequantify().sum()) * 3600.0, 10.0)
    # The made-up shortwave is on all night: it is kept only while the sun is up.
    shortwave = forcing["shortwave_down"].pint.dequantify().values
    assert set(np.unique(shortwave)) == {0.0, 100.0}
    # A dim sky all day is a cloudy one, so the estimated longwave is near that of a black sky.
    longwave = forcing["longwave_down"].pint.dequantify().values
    black = SIGMA * forcing["air_temperature"].pint.dequantify().values ** 4
    assert np.all(longwave > 0.85 * black) and np.all(longwave < black)
    out = ebm_firn_model.run(forcing, LATITUDE, LONGITUDE, ELEVATION)
    assert out.attrs["steps_not_converged"] == 0 and float(out["surface_melt_flux"].sum()) > 0

    # Shortwave from a second station; no barometer; a measured longwave.
    other = station["shortwave_down"] * 2.0
    bare = station.drop(columns=["air_pressure", "shortwave_down"]).assign(longwave_down=300.0)
    forcing = ebm_firn_forcing.station_forcing(bare, *args, shortwave=other)
    assert forcing["air_pressure"].attrs["source"] == "estimated"
    np.testing.assert_allclose(forcing["air_pressure"].pint.dequantify(), 101325.0 * np.exp(-1500.0 / 8000.0))
    assert forcing["longwave_down"].attrs["source"] == "measured"
    np.testing.assert_allclose(forcing["longwave_down"].pint.dequantify(), 300.0)
    assert float(forcing["shortwave_down"].pint.dequantify().max()) == 200.0

    with pytest.raises(ValueError, match="no shortwave_down"):
        ebm_firn_forcing.station_forcing(bare, *args)
    with pytest.raises(ValueError, match="no precipitation_stage"):
        ebm_firn_forcing.station_forcing(station, *args, precipitation="precipitation_stage")
    station.loc[station.index[40:70], "air_temperature"] = np.nan
    with pytest.raises(ValueError, match="air_temperature has a gap of 30 hours"):
        ebm_firn_forcing.station_forcing(station, *args)


# -- spin-up and the firn aquifer ---------------------------------------------


def test_spin_up_repeats_the_forcing_until_the_column_is_steady():
    """Loop a forcing until the ice stops warming, and hand the column on to a run."""
    forcing = constant_forcing(steps=16, step="3h", air_temperature=263.15)
    parameters = ebm_firn_model.Parameters(initial_temperature=Q(250.0, "K"))
    site = (LATITUDE, LONGITUDE, ELEVATION)

    column, summary = ebm_firn_model.spin_up(forcing, *site, parameters, maximum_loops=3)
    assert summary.attrs["loops"] == 3 and summary.attrs["converged"] == 0
    assert set(summary.data_vars) == set(ebm_firn_model.SPIN_UP_UNITS) and summary.sizes["loop"] == 3
    # The cold ice warms toward the air from loop to loop.
    assert np.all(np.diff(summary["ice_temperature"].values) > 0)
    np.testing.assert_allclose(summary.attrs["years_per_loop"], 2.0 / 365.25)
    # Three loops are one run three times as long.
    long = xr.concat([forcing] * 3, dim="time").assign_coords(time=pd.date_range("2000-01-01", periods=48, freq="3h"))
    out = ebm_firn_model.run(long, *site, parameters)
    np.testing.assert_allclose(column.surface_temperature, float(out["surface_temperature"][-1]), rtol=1e-12)
    # The column carries on where the spin-up left it.
    after = ebm_firn_model.run(forcing, *site, parameters, column=column)
    assert abs(float(after["surface_temperature"][0]) - float(out["surface_temperature"][-1])) < 1.0

    _, loose = ebm_firn_model.spin_up(forcing, *site, parameters, temperature_tolerance=Q(50.0, "K"))
    assert loose.attrs["loops"] == 1 and loose.attrs["converged"] == 1
    with pytest.raises(ValueError, match="maximum_loops"):
        ebm_firn_model.spin_up(forcing, *site, parameters, maximum_loops=0)


def test_set_snow_replaces_the_snow_and_keeps_the_firn():
    """Put a measured snowpack on a column and take it off again."""
    parameters = ebm_firn_model.Parameters(initial_firn_depth=Q(3.0, "m"), initial_snow_depth=Q(0.5, "m"))
    column = ebm_firn_model.initialize(parameters, Q(265.0, "K"))
    firn = column.mass[column.snow_layers : column.porous].copy()

    ebm_firn_model.set_snow(column, Q(2.0, "m"), Q(400.0, "kg m^-3"))
    snow = column.snow_layers
    assert snow > 1 and column.firn_layers == 3 and len(column.age) == column.porous
    np.testing.assert_allclose(column.thickness[:snow].sum(), 2.0)
    np.testing.assert_allclose(column.mass[:snow].sum(), 800.0)
    np.testing.assert_allclose(column.mass[snow : column.porous], firn)
    np.testing.assert_allclose(column.surface_temperature, 265.0)
    assert len(column.mass) == len(column.enthalpy) == len(column.thickness)

    ebm_firn_model.set_snow(column, Q(1.0, "m"), Q(400.0, "kg m^-3"), Q(-6.0, "degC"))
    np.testing.assert_allclose(column.surface_temperature, 267.15)
    ebm_firn_model.set_snow(column, Q(0.0, "m"), Q(400.0, "kg m^-3"))
    assert column.snow_layers == 0 and column.firn_layers == 3
    np.testing.assert_allclose(column.mass[:3], firn)


def test_the_aquifer_fills_from_the_ice_up_and_drains_sideways():
    """Fill four metres of firn with water from the bottom, drain it, and flood it."""
    parameters = ebm_firn_model.Parameters(
        initial_firn_depth=Q(4.0, "m"), initial_firn_density=Q(800.0, "kg m^-3"), firn_aquifer=True
    )
    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    column = ebm_firn_model.initialize(parameters, Q(T_FREEZE, "K"))
    pores = 1000.0 * (1.0 - 800.0 / 917.0)
    held = 0.03 * 800.0
    # More than the lowest layer has room for.
    column.mass[3] += 200.0
    before = float(column.mass.sum())
    with ebm_firn.si_values():
        overflow, drainage, storage, water_table = ebm_firn_model._aquifer(  # pylint: disable=protected-access
            column, settings, 3600.0
        )
    saturated = 1.0 + (200.0 - pores - held) / (pores - held)
    expected = 1000.0 * 4.9e-5 * 0.1 / 300.0 * saturated * 3600.0
    assert overflow == 0.0
    np.testing.assert_allclose(drainage, expected, rtol=1e-3)
    np.testing.assert_allclose(storage, 200.0 - 2.0 * held - drainage, rtol=1e-3)
    np.testing.assert_allclose(water_table, 4.0 - saturated, rtol=1e-3)
    np.testing.assert_allclose(float(column.mass.sum()), before - drainage)
    # The lowest layer is still full: the water table falls from the top.
    np.testing.assert_allclose(column.mass[3], 800.0 + pores, rtol=1e-3)

    column.mass[3] += 1000.0
    before = float(column.mass.sum())
    with ebm_firn.si_values():
        overflow, drainage, _, water_table = ebm_firn_model._aquifer(  # pylint: disable=protected-access
            column, settings, 3600.0
        )
    assert overflow > 0.0 and water_table < 1e-9
    np.testing.assert_allclose(float(column.mass.sum()), before - drainage - overflow)


def test_firn_with_an_aquifer_keeps_the_meltwater_the_ice_stops():
    """Melt temperate firn with and without an aquifer; the budgets close either way."""
    forcing = constant_forcing(steps=24 * 10, air_temperature=278.15, shortwave_down=300.0, longwave_down=320.0)
    start = {"initial_firn_depth": Q(5.0, "m"), "initial_temperature": Q(T_FREEZE, "K")}
    shed = run(forcing, **start)
    kept = run(forcing, firn_aquifer=True, **start)
    step = 3600.0
    assert np.all(np.isnan(shed["water_table_depth"].values)) and float(shed["aquifer_drainage"].max()) == 0.0
    # Water stands on the ice and the water table rises through the firn.
    table = kept["water_table_depth"].dropna("time").values
    assert len(table) > 100 and table[-1] < table[0] < 5.0
    assert float(kept["aquifer_storage"][-1]) > 10.0
    drained = float(kept["aquifer_drainage"].sum()) * step
    assert 0.0 < drained <= float(kept["surface_runoff_flux"].sum()) * step
    assert float(kept["surface_runoff_flux"].sum()) < float(shed["surface_runoff_flux"].sum())
    for out in (shed, kept):
        np.testing.assert_allclose(out["mass_residual"].values, 0.0, atol=1e-9)
        np.testing.assert_allclose(out["energy_residual"].values, 0.0, atol=50.0)
    # Snow on bare ice sheds its water along the ice, aquifer or not.
    snow = {"initial_snow_depth": Q(1.0, "m"), "initial_temperature": Q(T_FREEZE, "K")}
    np.testing.assert_allclose(
        run(forcing, firn_aquifer=True, **snow)["surface_runoff_flux"], run(forcing, **snow)["surface_runoff_flux"]
    )


def test_the_surface_height_follows_snow_and_ice():
    """Lower the surface by the ice that melts, and raise it by the snow that falls."""
    warm = constant_forcing(steps=48, air_temperature=278.15, shortwave_down=300.0, longwave_down=320.0)
    melting = run(warm, initial_temperature=Q(T_FREEZE, "K"))
    step = 3600.0
    # Bare ice keeps no water: the surface falls by the ice that ran off and sublimated.
    gone = float(melting["surface_runoff_flux"].sum() + melting["sublimation"].sum()) * step
    assert gone > 10.0
    np.testing.assert_allclose(float(melting["surface_height"][-1]), -gone / 917.0, rtol=1e-6)
    assert np.all(np.diff(melting["surface_height"].values) <= 1e-12)

    snowing = run(constant_forcing(steps=48, air_temperature=263.15, precipitation=1e-3))
    np.testing.assert_allclose(
        snowing["surface_height"].values, snowing["snow_depth"].values, atol=float(snowing["sublimation"].sum()) * step
    )
    assert float(snowing["surface_height"][-1]) > 0.1


def test_melting_snow_darkens_to_the_albedo_of_old_snow_not_of_ice():
    """Age a deep melting snowpack for three weeks: its albedo stops at the snow's minimum."""
    forcing = constant_forcing(steps=24 * 21, air_temperature=281.15, longwave_down=350.0)
    start = {
        "initial_snow_depth": Q(4.0, "m"),
        "initial_temperature": Q(T_FREEZE, "K"),
        "initial_albedo": Q(0.7, "dimensionless"),
    }
    old = run(forcing, **start)
    paper = run(forcing, minimum_albedo=None, **start)
    assert float(old["snow_depth"][-1]) > 1.0 and float(paper["snow_depth"][-1]) > 1.0
    # The corrections for cloud and sun are the same in both, and so is the start.
    np.testing.assert_allclose(float(old["surface_albedo"][0]), float(paper["surface_albedo"][0]), atol=2e-3)
    # exp(-0.24 * 21) of the way is left: the two end at their minima, 0.5 and the ice's 0.3.
    np.testing.assert_allclose(float(old["surface_albedo"][-1] - paper["surface_albedo"][-1]), 0.2, atol=2e-3)
    assert float(old["surface_albedo"].min()) >= 0.5

    column = ebm_firn_model.initialize(ebm_firn_model.Parameters(**start), Q(270.0, "K"))
    assert column.albedo == 0.7


def test_mass_fluxes_are_written_per_year():
    """
    Turn mass fluxes from per second to per year for a file, and nothing else.
    """
    assert ebm_firn_model.saved_units("kg m^-2 s^-1") == ("kg m^-2 year^-1", 31557600.0)
    for units in ("K", "1", "m", "kg m^-2", "W m^-2", "m s^-1"):
        assert ebm_firn_model.saved_units(units) == (units, 1.0)
    names = ("climatic_mass_balance", "surface_melt_flux", "surface_runoff_flux", "surface_accumulation_flux")
    assert all(ebm_firn_model.OUTPUT_UNITS[name] == "kg m^-2 s^-1" for name in names)
    assert ebm_firn_model.OUTPUT_UNITS["surface_albedo"] == "1"

    time = pd.date_range("2001-01-01", periods=2, freq="1h")
    output = xr.Dataset(
        {
            "climatic_mass_balance": ("time", [1e-5, -2e-5], {"units": "kg m^-2 s^-1", "long_name": "balance"}),
            "snow_depth": ("time", [0.5, 0.4], {"units": "m"}),
            "wind_speed": ("time", [3.0, 4.0], {"units": "m s^-1"}),
            "stake": ("time", ["A", "B"]),
        },
        coords={"time": time},
        attrs={"time_step_s": 3600.0},
    )
    yearly = ebm_firn_model.per_year(output)
    np.testing.assert_allclose(yearly["climatic_mass_balance"].values, [315.576, -631.152])
    assert yearly["climatic_mass_balance"].attrs == {"units": "kg m^-2 year^-1", "long_name": "balance"}
    for name in ("snow_depth", "wind_speed", "stake"):
        assert yearly[name].identical(output[name])
    assert yearly.attrs == output.attrs and output["climatic_mass_balance"].attrs["units"] == "kg m^-2 s^-1"


def test_files_are_written_compressed(tmp_path):
    """
    Deflate the numbers of a NetCDF file at level 2 and leave text and the dataset alone.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    time = pd.date_range("2001-01-01", periods=500, freq="1h")
    output = xr.Dataset(
        {
            "surface_melt_flux": ("time", np.linspace(0.0, 1.0, 500), {"units": "kg m^-2 s^-1"}),
            "stake_name": ("stake_id", np.array(["A", "B"], dtype=object)),
            "elevation": ((), 1000.0),
        },
        coords={"time": time, "stake_id": [1, 2]},
    )
    assert ebm_firn_model.COMPRESSION_LEVEL == 2
    ebm_firn_model.write_netcdf(output, tmp_path / "out.nc")
    assert "zlib" not in output["surface_melt_flux"].encoding
    with xr.open_dataset(tmp_path / "out.nc") as saved:
        encoding = saved["surface_melt_flux"].encoding
        assert encoding["zlib"] and encoding["complevel"] == 2 and encoding["shuffle"]
        assert not saved["stake_name"].encoding.get("zlib", False)
        np.testing.assert_allclose(saved["surface_melt_flux"].values, output["surface_melt_flux"].values)
        assert list(saved["stake_name"].values) == ["A", "B"] and float(saved["elevation"]) == 1000.0
