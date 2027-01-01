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
Tests for the WEB-GM parameterizations (Ding et al., 2017).

Each parameterization is pinned at values that can be worked out by hand
from the paper's equations, at its limits, and for the units it returns.
The unit handling is tested once for all of them: arguments in other units
give the same answer, bare numbers are refused, and DataArrays come back as
DataArrays.
"""

from __future__ import annotations

import numpy as np
import pint
import pytest
import xarray as xr

from pism_terra.glacier import ebm_firn
from pism_terra.glacier.ebm_firn import ureg

Q = ureg.Quantity


def value(quantity, units: str) -> np.ndarray:
    """
    Magnitude of a quantity in the given units.

    Parameters
    ----------
    quantity : pint.Quantity
        The quantity.
    units : str
        Units to express it in.

    Returns
    -------
    numpy.ndarray
        The magnitude.
    """
    return np.asarray(quantity.to(units).magnitude)


# -- units -------------------------------------------------------------------


def test_bare_numbers_are_refused():
    """A number without units is an error, not a guess."""
    with pytest.raises(TypeError, match="pint Quantity"):
        ebm_firn.fresh_snow_density(270.0)
    with pytest.raises(TypeError, match="without units"):
        ebm_firn.fresh_snow_density(xr.DataArray([270.0]))


def test_wrong_dimension_is_refused():
    """A pressure where a temperature belongs does not convert."""
    with pytest.raises(pint.DimensionalityError):
        ebm_firn.fresh_snow_density(Q(900.0, "hPa"))


def test_arguments_convert_from_other_units():
    """Convert degrees Celsius, hectopascal and percent to what kelvin, pascal and fractions give."""
    a = ebm_firn.specific_humidity(Q(278.15, "K"), Q(0.8, "dimensionless"), Q(90000.0, "Pa"))
    b = ebm_firn.specific_humidity(Q(5.0, "degC"), Q(80.0, "percent"), Q(900.0, "hPa"))
    np.testing.assert_allclose(value(a, "g/kg"), value(b, "g/kg"), rtol=1e-12)
    daily = ebm_firn.precipitation_enthalpy_flux(Q(86.4, "kg m^-2 day^-1"), Q(0.0, "kg m^-2 day^-1"), Q(0.0, "degC"))
    np.testing.assert_allclose(value(daily, "W m^-2"), -1e-3 * 0.3336e6)


def test_dataarrays_come_back_quantified_with_coordinates():
    """A quantified DataArray in, a quantified DataArray on the same coordinates out."""
    time = np.arange(3)
    wet_bulb = xr.DataArray([250.0, 270.0, 280.0], dims="time", coords={"time": time}).pint.quantify("K")
    density = ebm_firn.fresh_snow_density(wet_bulb)
    assert isinstance(density, xr.DataArray)
    assert density.pint.units == ureg.Unit("kg m^-3")
    np.testing.assert_array_equal(density["time"].values, time)
    scalar = [value(ebm_firn.fresh_snow_density(Q(t, "K")), "kg m^-3") for t in (250.0, 270.0, 280.0)]
    np.testing.assert_allclose(density.pint.dequantify().values, scalar)


def test_dataarray_and_quantity_arguments_mix():
    """A scalar quantity broadcasts against a DataArray."""
    temperature = xr.DataArray([268.15, 278.15], dims="time").pint.quantify("K")
    humidity = ebm_firn.specific_humidity(temperature, Q(80.0, "percent"), Q(900.0, "hPa"))
    assert isinstance(humidity, xr.DataArray)
    assert humidity.sizes == {"time": 2}


# -- moist air ---------------------------------------------------------------


def test_saturation_vapor_pressure_at_the_triple_point():
    """About 611 Pa at 0 degC over water and over ice."""
    for over in ("water", "ice", "auto"):
        e = ebm_firn.saturation_vapor_pressure(Q(273.15, "K"), over=over)
        np.testing.assert_allclose(value(e, "Pa"), 611.0, atol=0.3)
    cold = Q(253.15, "K")
    assert ebm_firn.saturation_vapor_pressure(cold, "ice") < ebm_firn.saturation_vapor_pressure(cold, "water")
    with pytest.raises(ValueError):
        ebm_firn.saturation_vapor_pressure(cold, over="steam")


def test_air_density_at_sea_level():
    """Dry air at 1013.25 hPa and 0 degC weighs about 1.29 kg m^-3."""
    rho = ebm_firn.air_density(Q(1013.25, "hPa"), Q(0.0, "degC"))
    np.testing.assert_allclose(value(rho, "kg m^-3"), 1.292, atol=2e-3)


def test_wet_bulb_temperature():
    """Saturated air has the air temperature; drier air a lower one that closes the psychrometric equation."""
    t, p = Q(278.15, "K"), Q(800.0, "hPa")
    np.testing.assert_allclose(value(ebm_firn.wet_bulb_temperature(t, Q(1.0, ""), p), "K"), 278.15, atol=1e-6)
    rh = Q(0.5, "")
    tw = ebm_firn.wet_bulb_temperature(t, rh, p)
    assert Q(268.0, "K") < tw < t
    e_air = 0.5 * value(ebm_firn.saturation_vapor_pressure(t, "water"), "Pa")
    psychrometer = 1004.0 * 80000.0 / (0.622 * 2.5104e6)
    e_wet = value(ebm_firn.saturation_vapor_pressure(tw, "water"), "Pa")
    np.testing.assert_allclose(e_wet - psychrometer * (278.15 - value(tw, "K")), e_air, rtol=1e-8)


# -- precipitation type ------------------------------------------------------


def test_thresholds_coincide_in_dry_air():
    """At or below 78 % relative humidity there is one threshold, T0 of eq. 30."""
    lower, upper = ebm_firn.precipitation_thresholds(Q(0.6, ""), Q(2000.0, "m"))
    t0 = 267.28 - 0.1042 * 2.0 + 0.0885 * 4.0 + 16.06 * 0.6 - 9.614 * 0.36
    np.testing.assert_allclose(value(lower, "K"), t0)
    np.testing.assert_allclose(value(upper, "K"), t0)


def test_thresholds_open_a_sleet_range_in_humid_air():
    """In humid air the thresholds sit symmetrically about T0 (eq. 27)."""
    rh, z = 0.95, 1.5
    lower, upper = ebm_firn.precipitation_thresholds(Q(rh, ""), Q(z, "km"))
    t0 = 267.28 - 0.1042 * z + 0.0885 * z**2 + 16.06 * rh - 9.614 * rh**2
    delta_t = 0.215 - 0.099 * rh + 1.018 * rh**2
    delta_s = 2.374 - 1.634 * rh
    expected = t0 - delta_s * np.log(np.exp(delta_t / delta_s) - 2 * np.exp(-delta_t / delta_s))
    np.testing.assert_allclose(value(lower, "K"), expected)
    np.testing.assert_allclose(value(lower, "K") + value(upper, "K"), 2 * t0)
    assert lower < upper


def test_partition_precipitation():
    """Snow below, rain above, an even split at T0, and nothing lost."""
    rate = Q(10.0, "kg m^-2 day^-1")
    rh, z = Q(0.95, ""), Q(1.5, "km")
    lower, upper = ebm_firn.precipitation_thresholds(rh, z)
    snow, rain = ebm_firn.partition_precipitation(rate, lower - Q(1.0, "delta_degC"), rh, z)
    np.testing.assert_allclose(value(snow, "kg m^-2 day^-1"), 10.0)
    np.testing.assert_allclose(value(rain, "kg m^-2 day^-1"), 0.0, atol=1e-12)
    snow, rain = ebm_firn.partition_precipitation(rate, upper + Q(1.0, "delta_degC"), rh, z)
    np.testing.assert_allclose(value(snow, "kg m^-2 day^-1"), 0.0, atol=1e-12)
    np.testing.assert_allclose(value(rain, "kg m^-2 day^-1"), 10.0)
    middle = Q(0.5 * (value(lower, "K") + value(upper, "K")), "K")
    snow, rain = ebm_firn.partition_precipitation(rate, middle, rh, z)
    np.testing.assert_allclose(value(snow, "kg m^-2 day^-1"), 5.0)
    np.testing.assert_allclose(value(snow + rain, "kg m^-2 day^-1"), 10.0)


def test_precipitation_enthalpy_flux():
    """Rain at the freezing point brings nothing; warm rain brings its sensible heat (eq. 13)."""
    none = Q(0.0, "kg m^-2 s^-1")
    rain = Q(1e-3, "kg m^-2 s^-1")
    np.testing.assert_allclose(value(ebm_firn.precipitation_enthalpy_flux(none, rain, Q(273.15, "K")), "W m^-2"), 0.0)
    warm = ebm_firn.precipitation_enthalpy_flux(none, rain, Q(278.15, "K"))
    np.testing.assert_allclose(value(warm, "W m^-2"), 1e-3 * 4188.0 * 5.0)
    cold_snow = ebm_firn.precipitation_enthalpy_flux(rain, none, Q(263.15, "K"))
    np.testing.assert_allclose(value(cold_snow, "W m^-2"), 1e-3 * (2117.27 * -10.0 - 0.3336e6))


# -- snow properties ---------------------------------------------------------


def test_fresh_snow_density_branches():
    """Eq. A7: 50 when cold, 169 when warm, continuous at +2 degC."""
    np.testing.assert_allclose(value(ebm_firn.fresh_snow_density(Q(-20.0, "degC")), "kg m^-3"), 50.0)
    np.testing.assert_allclose(value(ebm_firn.fresh_snow_density(Q(5.0, "degC")), "kg m^-3"), 169.0)
    np.testing.assert_allclose(value(ebm_firn.fresh_snow_density(Q(-5.0, "degC")), "kg m^-3"), 50.0 + 1.7 * 10.0**1.5)
    np.testing.assert_allclose(value(ebm_firn.fresh_snow_density(Q(2.0, "degC")), "kg m^-3"), 169.0, atol=0.3)


def test_snow_grain_diameter():
    """Eq. A9, by hand at 100 kg m^-3 and on the dense branch."""
    np.testing.assert_allclose(value(ebm_firn.snow_grain_diameter(Q(100.0, "kg m^-3")), "m"), 1.6e-4 + 1.1e-5)
    np.testing.assert_allclose(value(ebm_firn.snow_grain_diameter(Q(0.5, "g cm^-3")), "mm"), 2.796)


def test_compaction_constants():
    """Compact fresh snow more slowly and firn faster with Boone's constants than with the paper's."""
    t = Q(273.15, "K")
    assert ebm_firn.COMPACTION_DING == ebm_firn.Compaction(3.6e6, 0.08, 0.021, 2.778e-6, 0.04, 0.046, 150.0, 2.0)
    # By hand: load over viscosity, the viscosity 3.7e7 exp(0.016 * 800) Pa s at the melting point.
    firn = ebm_firn.compaction_overburden(t, Q(800.0, "kg m^-3"), Q(78480.0, "Pa"), ebm_firn.COMPACTION_BOONE)
    np.testing.assert_allclose(value(firn, "s^-1"), -78480.0 / (3.7e7 * np.exp(12.8)), rtol=1e-12)
    paper = ebm_firn.compaction_overburden(t, Q(800.0, "kg m^-3"), Q(78480.0, "Pa"))
    np.testing.assert_allclose(value(firn, "s^-1") / value(paper, "s^-1"), 0.0973 * np.exp(4.0), rtol=1e-3)
    # Settling slows from 50 kg m^-3, not 150, has no factor for wet snow, and weakens with cold.
    fresh = ebm_firn.compaction_metamorphism(t, Q(150.0, "kg m^-3"), Q(5.0, "kg m^-3"), ebm_firn.COMPACTION_BOONE)
    np.testing.assert_allclose(value(fresh, "s^-1"), -2.7e-6 * np.exp(-4.6), rtol=1e-12)
    cold = ebm_firn.compaction_metamorphism(
        Q(263.15, "K"), Q(40.0, "kg m^-3"), Q(0.0, "kg m^-3"), ebm_firn.COMPACTION_BOONE
    )
    np.testing.assert_allclose(value(cold, "s^-1"), -2.7e-6 * np.exp(-0.42), rtol=1e-12)


def test_compaction_rates():
    """Eqs. A2-A6 by hand; every rate thins the layer."""
    t = Q(273.15, "K")
    dry = ebm_firn.compaction_metamorphism(t, Q(100.0, "kg m^-3"), Q(0.0, "kg m^-3"))
    np.testing.assert_allclose(value(dry, "s^-1"), -2.778e-6)
    wet = ebm_firn.compaction_metamorphism(t, Q(100.0, "kg m^-3"), Q(5.0, "kg m^-3"))
    np.testing.assert_allclose(value(wet, "s^-1"), -2 * 2.778e-6)
    dense = ebm_firn.compaction_metamorphism(t, Q(250.0, "kg m^-3"), Q(0.0, "kg m^-3"))
    np.testing.assert_allclose(value(dense, "s^-1"), -2.778e-6 * np.exp(-4.6))

    load = ebm_firn.compaction_overburden(t, Q(200.0, "kg m^-3"), Q(1000.0, "Pa"))
    np.testing.assert_allclose(value(load, "s^-1"), -1000.0 / 3.6e6 * np.exp(-4.2))
    colder = ebm_firn.compaction_overburden(Q(263.15, "K"), Q(200.0, "kg m^-3"), Q(1000.0, "Pa"))
    assert load < colder < Q(0.0, "s^-1")

    melt = ebm_firn.compaction_melt(Q(1e-4, "kg m^-2 s^-1"), Q(200.0, "kg m^-3"), Q(0.1, "m"))
    np.testing.assert_allclose(value(melt, "s^-1"), -1e-4 / 20.0)
    none = ebm_firn.compaction_melt(Q(1e-4, "kg m^-2 s^-1"), Q(300.0, "kg m^-3"), Q(0.1, "m"))
    np.testing.assert_allclose(value(none, "s^-1"), 0.0)


def test_firn_density_limits():
    """Eq. A8: the surface density at the surface, ice at depth."""
    surface, scale = Q(400.0, "kg m^-3"), Q(30.0, "m")
    np.testing.assert_allclose(value(ebm_firn.firn_density(Q(0.0, "m"), surface, scale), "kg m^-3"), 400.0)
    np.testing.assert_allclose(value(ebm_firn.firn_density(Q(1.0, "km"), surface, scale), "kg m^-3"), 917.0)


def test_holding_capacity():
    """Eq. A10: 10 % for the lightest snow, 3 % from 200 kg m^-3 up."""
    np.testing.assert_allclose(value(ebm_firn.holding_capacity(Q(0.0, "kg m^-3")), ""), 0.10)
    np.testing.assert_allclose(value(ebm_firn.holding_capacity(Q(100.0, "kg m^-3")), ""), 0.065)
    np.testing.assert_allclose(value(ebm_firn.holding_capacity(Q(400.0, "kg m^-3")), ""), 0.03)


# -- liquid water ------------------------------------------------------------


def test_potential_infiltration():
    """Eq. A12 by hand."""
    rate = ebm_firn.potential_infiltration(Q(1.0, "mm"), Q(300.0, "kg m^-3"))
    np.testing.assert_allclose(value(rate, "m s^-1"), 4.2129e5 * 1e-6 * np.exp(-2.34))


def test_infiltration_and_runoff_conserve_the_excess():
    """What a layer holds above its capacity leaves it, down or sideways (eqs. A11, A13)."""
    dt = Q(1800.0, "s")
    ice, liquid, capacity = Q(50.0, "kg m^-2"), Q(4.0, "kg m^-2"), Q(0.05, "")
    excess = 4.0 - 0.05 * 50.0
    fast = Q(1.0, "m s^-1")

    def fluxes(room_ice, room_liquid, potential):
        """
        Infiltration and runoff, as mass per area over the step.

        Parameters
        ----------
        room_ice, room_liquid : float
            Ice and liquid water in the layer below, kg m^-2.
        potential : pint.Quantity
            Potential infiltration.

        Returns
        -------
        tuple of float
            Infiltrated and run-off mass, kg m^-2.
        """
        down = ebm_firn.infiltration_rate(
            liquid, ice, capacity, Q(room_liquid, "kg m^-2"), Q(room_ice, "kg m^-2"), capacity, potential, dt
        )
        away = ebm_firn.runoff_rate(liquid, ice, capacity, down, dt)
        scale = ebm_firn.RHO_WATER * dt
        return float(value(down * scale, "kg m^-2")), float(value(away * scale, "kg m^-2"))

    # Room below and no limit on the rate: all of it infiltrates.
    down, away = fluxes(100.0, 0.0, fast)
    np.testing.assert_allclose([down, away], [excess, 0.0], atol=1e-12)
    # The layer below takes only 0.5 kg m^-2: the rest runs off.
    down, away = fluxes(100.0, 4.5, fast)
    np.testing.assert_allclose([down, away], [0.5, excess - 0.5], atol=1e-12)
    # The layer below is full: everything runs off.
    down, away = fluxes(100.0, 9.0, fast)
    np.testing.assert_allclose([down, away], [0.0, excess], atol=1e-12)
    # The potential rate limits it.
    slow = Q(1e-7, "m s^-1")
    down, away = fluxes(100.0, 0.0, slow)
    np.testing.assert_allclose([down, away], [0.18, excess - 0.18], atol=1e-12)

    dry = ebm_firn.infiltration_rate(Q(1.0, "kg m^-2"), ice, capacity, Q(0.0, "kg m^-2"), ice, capacity, fast, dt)
    np.testing.assert_allclose(value(dry, "m s^-1"), 0.0)
    np.testing.assert_allclose(value(ebm_firn.runoff_rate(Q(1.0, "kg m^-2"), ice, capacity, dry, dt), "m s^-1"), 0.0)


# -- albedo ------------------------------------------------------------------


def test_fresh_snow_albedo_range():
    """Eq. 19 runs from 0.82 for the finest snow to 0.61 for the coarsest."""
    np.testing.assert_allclose(value(ebm_firn.fresh_snow_albedo(Q(0.0, "m")), ""), 0.82)
    np.testing.assert_allclose(value(ebm_firn.fresh_snow_albedo(Q(1.0, "m")), ""), 0.61)
    by_hand = 0.61 + 0.21 * np.exp(-200e-6 / 1.069e-3)
    np.testing.assert_allclose(value(ebm_firn.fresh_snow_albedo(Q(200.0, "micrometer")), ""), by_hand)


def test_fresh_snow_optical_depth():
    """Eq. 20 times the mass, by hand; nothing for no snow, more for more."""
    d, mass = 200e-6, 5.0
    k = (2.4 * np.exp(-d / 1.16e-4) + 0.33) * mass ** (-0.91 * np.exp(-d / 1.06e-4) - 0.03)
    tau = ebm_firn.fresh_snow_optical_depth(Q(d, "m"), Q(mass, "kg m^-2"))
    np.testing.assert_allclose(value(tau, ""), k * mass)
    np.testing.assert_allclose(value(ebm_firn.fresh_snow_optical_depth(Q(d, "m"), Q(0.0, "kg m^-2")), ""), 0.0)
    masses = Q(np.array([0.1, 1.0, 10.0, 100.0]), "kg m^-2")
    assert np.all(np.diff(value(ebm_firn.fresh_snow_optical_depth(Q(d, "m"), masses), "")) > 0)


def test_new_snow_albedo_limits():
    """Eq. 18: the old albedo under no snow, the fresh-snow albedo under deep snow."""
    fresh, old = Q(0.8, ""), Q(0.3, "")
    np.testing.assert_allclose(value(ebm_firn.new_snow_albedo(fresh, Q(0.0, ""), old), ""), 0.3)
    np.testing.assert_allclose(value(ebm_firn.new_snow_albedo(fresh, Q(50.0, ""), old), ""), 0.8)
    by_hand = 0.8 * (1 - np.exp(-1.0)) + 0.3 * np.exp(-2.0)
    np.testing.assert_allclose(value(ebm_firn.new_snow_albedo(fresh, Q(1.0, ""), old), ""), by_hand)


def test_sleet_albedo():
    """Eq. 17: no change up to half solid, linear from there to all snow."""
    new, old = Q(0.8, ""), Q(0.3, "")
    for solid, expected in ((0.2, 0.3), (0.5, 0.3), (0.75, 0.55), (1.0, 0.8)):
        np.testing.assert_allclose(value(ebm_firn.sleet_albedo(new, old, Q(solid, "")), ""), expected)
    np.testing.assert_allclose(value(ebm_firn.sleet_albedo(new, old, Q(75.0, "percent")), ""), 0.55)


def test_snow_cover_fraction_and_basic_albedo():
    """Eqs. 21 and 16: half covered at 2 cm, and the albedo is the area mean."""
    np.testing.assert_allclose(value(ebm_firn.snow_cover_fraction(Q(0.0, "m")), ""), 0.0)
    half = ebm_firn.snow_cover_fraction(Q(2.0, "cm"))
    np.testing.assert_allclose(value(half, ""), 0.5)
    np.testing.assert_allclose(value(ebm_firn.snowfall_basic_albedo(Q(0.8, ""), Q(0.3, ""), half), ""), 0.55)


def test_aged_albedo():
    """Eq. 22: exponential decay when melting, 0.008 a day otherwise, floored at the minimum."""
    old, minimum, day = Q(0.7, ""), Q(0.2, ""), Q(1.0, "day")
    melting = ebm_firn.aged_albedo(old, day, True, minimum)
    np.testing.assert_allclose(value(melting, ""), 0.2 + 0.5 * np.exp(-0.24))
    cold = ebm_firn.aged_albedo(old, day, False, minimum)
    np.testing.assert_allclose(value(cold, ""), 0.692)
    hourly = ebm_firn.aged_albedo(old, Q(1.0, "hour"), False, minimum)
    np.testing.assert_allclose(value(hourly, ""), 0.7 - 0.008 / 24)
    np.testing.assert_allclose(value(ebm_firn.aged_albedo(Q(0.201, ""), day, False, minimum), ""), 0.2)
    both = ebm_firn.aged_albedo(old, day, np.array([True, False]), minimum)
    np.testing.assert_allclose(value(both, ""), [value(melting, ""), value(cold, "")])


def test_cloud_fraction():
    """Eq. A17: the shortfall against clear sky; none at night or under a brighter sky."""
    clear = Q(np.array([800.0, 800.0, 800.0, 0.0]), "W m^-2")
    seen = Q(np.array([200.0, 800.0, 900.0, 0.0]), "W m^-2")
    np.testing.assert_allclose(value(ebm_firn.cloud_fraction(seen, clear), ""), [0.75, 0.0, 0.0, 0.0])


def test_albedo_corrections():
    """Eqs. 23, 24 and 15."""
    np.testing.assert_allclose(value(ebm_firn.cloud_albedo_correction(Q(0.0, "")), ""), 0.00449)
    np.testing.assert_allclose(value(ebm_firn.cloud_albedo_correction(Q(1.0, "")), ""), 0.10149)
    low = ebm_firn.solar_elevation_albedo_correction(Q(10.0, "degree"))
    np.testing.assert_allclose(value(low, ""), -0.019 + 0.248 * np.exp(-10 / 15.5))
    np.testing.assert_allclose(value(ebm_firn.solar_elevation_albedo_correction(Q(60.0, "degree")), ""), 0.0)
    in_radians = ebm_firn.solar_elevation_albedo_correction(Q(np.deg2rad(10.0), "radian"))
    np.testing.assert_allclose(value(in_radians, ""), value(low, ""))
    # The two branches of eq. 24 meet at 40 degrees to within 0.001.
    np.testing.assert_allclose(value(ebm_firn.solar_elevation_albedo_correction(Q(40.0, "degree")), ""), 0.0, atol=1e-3)
    total = ebm_firn.surface_albedo(Q(0.5, ""), Q(0.05, ""), Q(0.1, ""))
    np.testing.assert_allclose(value(total, ""), 0.65)
    np.testing.assert_allclose(value(ebm_firn.surface_albedo(Q(0.95, ""), Q(0.1, ""), Q(0.1, "")), ""), 1.0)


# -- radiation ---------------------------------------------------------------


def test_shortwave_transmission():
    """Eq. 8 by hand; the surface layer passes exp(-0.8) of what an internal one would."""
    mass, d = Q(20.0, "kg m^-2"), Q(1.0, "mm")
    inner = ebm_firn.shortwave_transmission(mass, d)
    np.testing.assert_allclose(value(inner, ""), np.exp(-3.795e-3 * 20.0 / np.sqrt(1e-3)))
    top = ebm_firn.shortwave_transmission(mass, d, surface=True)
    np.testing.assert_allclose(value(top / inner, ""), np.exp(-0.8))
    np.testing.assert_allclose(value(ebm_firn.shortwave_transmission(Q(0.0, "kg m^-2"), d), ""), 1.0)


def test_net_longwave():
    """Eq. 9: zero when the sky radiates what a black surface would emit."""
    t = Q(273.15, "K")
    emitted = Q(5.669e-8 * 273.15**4, "W m^-2")
    np.testing.assert_allclose(value(ebm_firn.net_longwave(emitted, t), "W m^-2"), 0.0, atol=1e-9)
    net = ebm_firn.net_longwave(Q(300.0, "W m^-2"), t)
    np.testing.assert_allclose(value(net, "W m^-2"), 0.99 * (300.0 - 5.669e-8 * 273.15**4))


# -- turbulent fluxes --------------------------------------------------------


def test_kinematic_viscosity():
    """Eq. 35 at its reference state, and thinner air is more viscous."""
    reference = ebm_firn.kinematic_viscosity(Q(1013.0, "hPa"), Q(273.15, "K"))
    np.testing.assert_allclose(value(reference, "m^2 s^-1"), 1.328e-5)
    high = ebm_firn.kinematic_viscosity(Q(570.0, "hPa"), Q(273.15, "K"))
    np.testing.assert_allclose(value(high / reference, ""), 1013.0 / 570.0)


def test_thermal_roughness_length():
    """Eq. 34 by hand; without a temperature scale it is 70 nu / u*."""
    nu = Q(1.5e-5, "m^2 s^-1")
    neutral = ebm_firn.thermal_roughness_length(Q(0.2, "m s^-1"), Q(0.0, "delta_degC"), nu)
    np.testing.assert_allclose(value(neutral, "m"), 70 * 1.5e-5 / 0.2)
    damped = ebm_firn.thermal_roughness_length(Q(0.2, "m s^-1"), Q(-0.1, "delta_degC"), nu)
    np.testing.assert_allclose(value(damped, "m"), 70 * 1.5e-5 / 0.2 * np.exp(-7.2 * 0.2**0.5 * 0.1**0.25))


def test_stability_functions():
    """Zero when neutral, negative when stable, positive when unstable, and continuous through zero."""
    for kind in ("heat", "momentum"):
        np.testing.assert_allclose(value(ebm_firn.stability_function(Q(0.0, ""), kind), ""), 0.0, atol=1e-12)
        assert ebm_firn.stability_function(Q(0.5, ""), kind) < Q(0.0, "")
        assert ebm_firn.stability_function(Q(-0.5, ""), kind) > Q(0.0, "")
        near = value(ebm_firn.stability_function(Q(np.array([-1e-6, 1e-6]), ""), kind), "")
        np.testing.assert_allclose(near, 0.0, atol=1e-5)
    with pytest.raises(ValueError):
        ebm_firn.stability_function(Q(0.0, ""), "moisture")


def test_heat_transfer_coefficient_neutral():
    """With no temperature difference eq. 33 reduces to the neutral logarithmic profiles."""
    u, p, t = 4.0, Q(800.0, "hPa"), Q(273.15, "K")
    coefficient = ebm_firn.heat_transfer_coefficient(Q(u, "m s^-1"), t, t, p, Q(2.0, "m"), Q(2.0, "m"))
    u_star = 0.4 * u / np.log(2.0 / 0.005)
    z_0h = 70 * value(ebm_firn.kinematic_viscosity(p, t), "m^2 s^-1") / u_star
    expected = 0.4**2 / (np.log(2.0 / 0.005) * np.log(2.0 / z_0h))
    np.testing.assert_allclose(value(coefficient, ""), expected, rtol=1e-10)


def test_heat_transfer_coefficient_stability():
    """
    Stable air exchanges less heat the more stable it is; calm air stays finite.

    The neutral value is a peak, not a midpoint: eq. 34 shrinks the thermal
    roughness length with the size of the temperature scale, whatever its
    sign, so unstable air also exchanges less than neutral air does.
    """
    args = (Q(800.0, "hPa"), Q(2.0, "m"), Q(2.0, "m"))
    surface = Q(273.15, "K")
    wind = Q(3.0, "m s^-1")
    neutral = ebm_firn.heat_transfer_coefficient(wind, surface, surface, *args)
    stable = ebm_firn.heat_transfer_coefficient(wind, Q(283.15, "K"), surface, *args)
    unstable = ebm_firn.heat_transfer_coefficient(wind, Q(268.15, "K"), surface, *args)
    very_stable = ebm_firn.heat_transfer_coefficient(wind, Q(293.15, "K"), surface, *args)
    assert Q(0.0, "") < very_stable < stable < unstable < neutral
    assert 1e-4 < value(very_stable, "") and value(neutral, "") < 2e-2
    calm = ebm_firn.heat_transfer_coefficient(Q(0.0, "m s^-1"), Q(283.15, "K"), surface, *args)
    assert np.isfinite(value(calm, "")) and value(calm, "") > 0
    more = ebm_firn.heat_transfer_coefficient(wind, Q(283.15, "K"), surface, *args, iterations=200)
    np.testing.assert_allclose(value(stable, ""), value(more, ""), rtol=1e-3)


def test_heat_transfer_coefficient_on_a_dataarray():
    """A time series gives what the scalars give one by one."""
    air = xr.DataArray([268.15, 273.15, 283.15], dims="time").pint.quantify("K")
    args = (Q(273.15, "K"), Q(800.0, "hPa"), Q(2.0, "m"), Q(2.0, "m"))
    series = ebm_firn.heat_transfer_coefficient(Q(3.0, "m s^-1"), air, *args)
    assert isinstance(series, xr.DataArray) and series.sizes == {"time": 3}
    single = [
        value(ebm_firn.heat_transfer_coefficient(Q(3.0, "m s^-1"), Q(t, "K"), *args), "")
        for t in (268.15, 273.15, 283.15)
    ]
    np.testing.assert_allclose(series.pint.dequantify().values, single, rtol=1e-12)


def test_sensible_heat_flux():
    """Eq. 10 by hand: warm air heats the surface."""
    flux = ebm_firn.sensible_heat_flux(Q(1.0, "kg m^-3"), Q(4.0, "m s^-1"), Q(2e-3, ""), Q(5.0, "degC"), Q(0.0, "degC"))
    np.testing.assert_allclose(value(flux, "W m^-2"), 1.0 * 4.0 * 2e-3 * 1004.0 * 5.0)


def test_latent_heat_flux_and_evaporation():
    """Eq. 11: air drier than the saturated surface draws vapour and energy from it."""
    p, surface = Q(800.0, "hPa"), Q(273.15, "K")
    rho, wind, coefficient = Q(1.0, "kg m^-3"), Q(4.0, "m s^-1"), Q(2e-3, "")
    q_surface = ebm_firn.saturation_specific_humidity(surface, p)
    at_rest = ebm_firn.latent_heat_flux(rho, wind, coefficient, q_surface, surface, p)
    np.testing.assert_allclose(value(at_rest, "W m^-2"), 0.0, atol=1e-9)
    dry = ebm_firn.latent_heat_flux(rho, wind, coefficient, q_surface - Q(1.0, "g/kg"), surface, p)
    np.testing.assert_allclose(value(dry, "W m^-2"), 1.0 * 4.0 * 2e-3 * 2.5104e6 * -1e-3)
    np.testing.assert_allclose(value(ebm_firn.evaporation_rate(dry, surface), "kg m^-2 s^-1"), 8e-6)
    # Below the freezing point the surface sublimates.
    frozen = Q(263.15, "K")
    q_frozen = ebm_firn.saturation_specific_humidity(frozen, p)
    cold = ebm_firn.latent_heat_flux(rho, wind, coefficient, q_frozen - Q(1.0, "g/kg"), frozen, p)
    np.testing.assert_allclose(value(cold, "W m^-2"), 1.0 * 4.0 * 2e-3 * 2.844e6 * -1e-3)
    np.testing.assert_allclose(value(ebm_firn.evaporation_rate(cold, frozen), "kg m^-2 s^-1"), 8e-6)


# -- heat conduction ---------------------------------------------------------


def test_snow_thermal_conductivity():
    """Eq. A15 gives air at no density and ice at the density of ice; eq. A16 adds to it."""
    p = Q(1000.0, "hPa")
    vapor = (-0.06023 - 2.5425 / (273.15 - 289.99)) * 1000.0 / 1000.0
    assert 0.08 < vapor < 0.1
    empty = ebm_firn.snow_thermal_conductivity(Q(0.0, "kg m^-3"), Q(273.15, "K"), p)
    np.testing.assert_allclose(value(empty, "W m^-1 K^-1"), 0.023 + vapor)
    solid = ebm_firn.snow_thermal_conductivity(Q(917.0, "kg m^-3"), Q(273.15, "K"), p)
    np.testing.assert_allclose(value(solid, "W m^-1 K^-1") - vapor, 2.29, rtol=2e-3)
    cold = ebm_firn.snow_thermal_conductivity(Q(300.0, "kg m^-3"), Q(243.15, "K"), p)
    warm = ebm_firn.snow_thermal_conductivity(Q(300.0, "kg m^-3"), Q(273.15, "K"), p)
    assert Q(0.0, "W m^-1 K^-1") < cold < warm
    thin = ebm_firn.snow_thermal_conductivity(Q(300.0, "kg m^-3"), Q(273.15, "K"), Q(500.0, "hPa"))
    assert thin > warm


def test_conductive_heat_flux():
    """Eq. 12: Fourier's law for equal layers, zero without a gradient, positive downward."""
    k, dz = Q(2.0, "W m^-1 K^-1"), Q(0.5, "m")
    flux = ebm_firn.conductive_heat_flux(k, dz, Q(273.15, "K"), k, dz, Q(271.15, "K"))
    np.testing.assert_allclose(value(flux, "W m^-2"), 2.0 * 2.0 / 0.5)
    none = ebm_firn.conductive_heat_flux(k, dz, Q(270.0, "K"), k, dz, Q(270.0, "K"))
    np.testing.assert_allclose(value(none, "W m^-2"), 0.0)
    # Two unlike layers conduct as their resistances in series.
    snow = Q(0.2, "W m^-1 K^-1")
    mixed = ebm_firn.conductive_heat_flux(snow, Q(0.1, "m"), Q(273.15, "K"), k, dz, Q(271.15, "K"))
    np.testing.assert_allclose(value(mixed, "W m^-2"), 2.0 / (0.05 / 0.2 + 0.25 / 2.0))


# -- enthalpy ----------------------------------------------------------------


def test_enthalpy_reference_state():
    """Eq. 4: zero for water at the freezing point, minus the latent heat for ice there."""
    none, some, t_f = Q(0.0, "kg m^-2"), Q(10.0, "kg m^-2"), Q(273.15, "K")
    np.testing.assert_allclose(value(ebm_firn.enthalpy(none, some, t_f), "J m^-2"), 0.0)
    np.testing.assert_allclose(value(ebm_firn.enthalpy(some, none, t_f), "J m^-2"), -10.0 * 0.3336e6)
    cold = ebm_firn.enthalpy(some, none, Q(263.15, "K"))
    np.testing.assert_allclose(value(cold, "J m^-2"), 10.0 * (2117.27 * -10.0 - 0.3336e6))
    np.testing.assert_allclose(value(cold, "MJ m^-2"), value(cold, "J m^-2") / 1e6)


@pytest.mark.parametrize(
    "ice, liquid, temperature",
    [
        (10.0, 0.0, 253.15),  # cold ice
        (10.0, 0.0, 273.15),  # ice at the freezing point
        (7.0, 3.0, 273.15),  # wet snow
        (0.0, 10.0, 273.15),  # water at the freezing point
        (0.0, 10.0, 278.15),  # warm water
    ],
)
def test_state_from_enthalpy_inverts_enthalpy(ice, liquid, temperature):
    """
    Recover with eqs. B11-B13 the state eq. 4 was evaluated for.

    Parameters
    ----------
    ice : float
        Ice mass, kg m^-2.
    liquid : float
        Liquid water mass, kg m^-2.
    temperature : float
        Temperature, K.
    """
    h = ebm_firn.enthalpy(Q(ice, "kg m^-2"), Q(liquid, "kg m^-2"), Q(temperature, "K"))
    ice_out, liquid_out, temperature_out = ebm_firn.state_from_enthalpy(h, Q(ice + liquid, "kg m^-2"))
    np.testing.assert_allclose(value(ice_out, "kg m^-2"), ice, atol=1e-10)
    np.testing.assert_allclose(value(liquid_out, "kg m^-2"), liquid, atol=1e-10)
    np.testing.assert_allclose(value(temperature_out, "K"), temperature, atol=1e-10)


def test_state_from_enthalpy_melts_at_the_freezing_point():
    """Energy added to ice at the freezing point melts it without warming it."""
    mass = Q(10.0, "kg m^-2")
    h = ebm_firn.enthalpy(mass, Q(0.0, "kg m^-2"), Q(273.15, "K")) + Q(1.0, "kg m^-2") * ebm_firn.L_FUSION
    ice, liquid, temperature = ebm_firn.state_from_enthalpy(h, mass)
    np.testing.assert_allclose(value(ice, "kg m^-2"), 9.0)
    np.testing.assert_allclose(value(liquid, "kg m^-2"), 1.0)
    np.testing.assert_allclose(value(temperature, "K"), 273.15)


def test_state_from_enthalpy_on_a_column():
    """A column of layers is handled layer by layer, and mass is conserved."""
    mass = xr.DataArray([10.0, 10.0, 10.0], dims="layer").pint.quantify("kg m^-2")
    h = xr.DataArray([-4.0e6, -1.0e6, 1.0e5], dims="layer").pint.quantify("J m^-2")
    ice, liquid, temperature = ebm_firn.state_from_enthalpy(h, mass)
    assert ice.dims == ("layer",)
    np.testing.assert_allclose((ice + liquid).pint.to("kg m^-2").pint.dequantify().values, 10.0)
    kelvin = temperature.pint.dequantify().values
    assert kelvin[0] < 273.15 < kelvin[2]
    assert kelvin[1] == 273.15
    back = ebm_firn.enthalpy(ice, liquid, temperature)
    np.testing.assert_allclose(back.pint.dequantify().values, [-4.0e6, -1.0e6, 1.0e5], rtol=1e-12)
