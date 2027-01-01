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

# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals

"""
Parameterizations of the Water and Enthalpy Budget-based Glacier mass balance Model.

The physics of EBM-Firn, which is that of WEB-GM (Ding et al., 2017, Water Resources Research 53,
3146-3178, doi:10.1002/2016WR018865), one function per parameterization.
Equation numbers in the docstrings are the paper's. This module holds the
physics only: the implicit energy solve of the paper's Appendix B, the
layering and the time stepping are not here.

**Units.** Every argument must carry units, either as a :class:`pint.Quantity`
or as a pint-quantified :class:`xarray.DataArray` (``da.pint.quantify()``);
a bare number raises :class:`TypeError`, except inside :func:`si_values`. The paper's empirical formulas
expect particular units -- hPa in one, kilometres in another, a time step in
days in a third -- so each function converts its arguments to the units its
formula was fitted in, evaluates it, and attaches units to the result. The
result is a quantified ``DataArray`` when any argument was one, a
``Quantity`` on :data:`ureg` otherwise.

**Sign convention.** Energy fluxes are positive downward, toward the glacier,
as in the paper.

**Where this departs from the paper.** Five printed formulas are taken to be
misprints and corrected; each is marked ``Paper:`` where it is used:

- eq. 35: ``p0`` is printed as 1.013e-5 Pa; 1.013e5 Pa is used.
- eq. B13: the temperature of an all-liquid layer is printed with the heat
  capacity of ice; that of liquid water is used.
- eq. A15: the quadratic coefficient is printed as 1.105e-5; Jordan (1991),
  the cited source, has 1.105e-6, which is the value that returns the
  conductivity of ice at the density of ice.
- eq. A16: the denominator is printed as ``T - Tf + c``, which makes the
  vapour conductivity negative; Sun et al. (1999), the cited source, has
  ``T + c``.
- eq. 20: the exponent's constant is -0.03 in the text and garbled in
  Appendix C; -0.03 is used.

Four things the paper cites but does not give are filled in here:
the saturation vapour pressure (Magnus form, Alduchov and Eskridge, 1996),
the wet-bulb temperature (psychrometric equation, solved by bisection), the
density of air (ideal gas, dry air) and the stability functions (Paulson,
1970, unstable; Holtslag and De Bruin, 1988, stable).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, TypeAlias

# Before pint_xarray and before any quantity is made: it replaces pint's registry
# with one that reads the units of CF and the CDS ("W m-2", "m s**-1", "%").
import cf_xarray.units  # noqa: F401  # pylint: disable=unused-import
import numpy as np
import pint
import pint_xarray
import xarray as xr

#: The unit registry results are expressed on; pint-xarray's own.
ureg = pint_xarray.unit_registry

#: A value with units: a pint quantity or a pint-quantified DataArray.
Quantified: TypeAlias = pint.Quantity | xr.DataArray

#: Specific heat capacity of ice (eq. 4).
C_ICE = ureg.Quantity(2117.27, "J kg^-1 K^-1")
#: Specific heat capacity of liquid water (eq. 4).
C_WATER = ureg.Quantity(4188.0, "J kg^-1 K^-1")
#: Specific latent heat of fusion (eq. 4).
L_FUSION = ureg.Quantity(0.3336e6, "J kg^-1")
#: Specific latent heat of sublimation (eq. 11).
L_SUBLIMATION = ureg.Quantity(2.844e6, "J kg^-1")
#: Specific latent heat of vaporization (eq. 11).
L_VAPORIZATION = ureg.Quantity(2.5104e6, "J kg^-1")
#: Freezing point of water (eq. 4).
T_FREEZE = ureg.Quantity(273.15, "K")
#: Density of liquid water (eq. 2).
RHO_WATER = ureg.Quantity(1000.0, "kg m^-3")
#: Density of ice over the ablation area (Table 1, eq. A8).
RHO_ICE = ureg.Quantity(917.0, "kg m^-3")
#: Longwave emissivity of the glacier surface (eq. 9).
EMISSIVITY = ureg.Quantity(0.99, "dimensionless")
#: Stefan-Boltzmann constant, as the paper has it (eq. 9).
STEFAN_BOLTZMANN = ureg.Quantity(5.669e-8, "W m^-2 K^-4")
#: Specific heat capacity of air at constant pressure (eq. 10).
CP_AIR = ureg.Quantity(1004.0, "J kg^-1 K^-1")
#: Thermal conductivity of air (eq. A15).
K_AIR = ureg.Quantity(0.023, "W m^-1 K^-1")
#: Thermal conductivity of ice (eq. A15).
K_ICE = ureg.Quantity(2.29, "W m^-1 K^-1")
#: Aerodynamic roughness length (Table 1, section 3.3).
Z0M = ureg.Quantity(0.005, "m")
#: Snow depth at which fresh snow covers half the surface (eq. 21).
SNOW_COVER_DEPTH = ureg.Quantity(0.02, "m")
#: Gas constant of dry air; not in the paper.
R_DRY_AIR = ureg.Quantity(287.05, "J kg^-1 K^-1")
#: Standard gravity; not in the paper.
GRAVITY = ureg.Quantity(9.80665, "m s^-2")

#: Von Karman constant (eq. 33).
VON_KARMAN = 0.4
#: Ratio of the gas constants of dry air and water vapour.
EPSILON = 0.622
#: Wind speed below which the bulk method is not evaluated, m s^-1; a
#: numerical guard, not in the paper.
MIN_WIND_SPEED = 0.1

_C_ICE = C_ICE.magnitude
_C_WATER = C_WATER.magnitude
_L_FUSION = L_FUSION.magnitude
_L_SUBLIMATION = L_SUBLIMATION.magnitude
_L_VAPORIZATION = L_VAPORIZATION.magnitude
_T_FREEZE = T_FREEZE.magnitude
_RHO_WATER = RHO_WATER.magnitude
_CP_AIR = CP_AIR.magnitude
_GRAVITY = GRAVITY.magnitude
_SECONDS_PER_DAY = 86400.0


_SI_VALUES: contextvars.ContextVar[bool] = contextvars.ContextVar("ebm_firn_si_values", default=False)


@contextlib.contextmanager
def si_values() -> Iterator[None]:
    """
    Let the parameterizations take and return bare numbers in SI base units.

    Inside the ``with`` block a bare number or array is taken to be in SI
    base units (K, Pa, kg, m, s, radian and what they combine to), and
    results come back as bare arrays in SI base units. Quantities and
    quantified DataArrays are still converted as usual. The formulas are
    unchanged: a bare value is converted from SI to the units a formula
    expects exactly as a quantity would be.

    This is for the time-stepping loop of :mod:`pism_terra.glacier.ebm_firn_model`,
    which calls these functions many thousands of times on values whose
    units it has already checked once.

    Yields
    ------
    None
        Control, with bare SI values accepted until the block exits.
    """
    token = _SI_VALUES.set(True)
    try:
        yield
    finally:
        _SI_VALUES.reset(token)


@functools.lru_cache(maxsize=None)
def _si_factor(units: str) -> float:
    """
    Size of one of ``units`` in SI base units.

    Parameters
    ----------
    units : str
        A unit expression.

    Returns
    -------
    float
        The factor that turns a magnitude in ``units`` into SI base units.
    """
    return float(ureg.Quantity(1.0, units).to_base_units().magnitude)


def _magnitude(value: Quantified, units: str, name: str = "argument") -> Any:
    """
    Convert a value to ``units`` and strip them.

    Parameters
    ----------
    value : pint.Quantity or xarray.DataArray
        The value, with units.
    units : str
        Units the caller's formula expects.
    name : str, optional
        Name used in the error message.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        The magnitudes in ``units``; a DataArray keeps its coordinates.

    Raises
    ------
    TypeError
        If the value carries no units.
    """
    if isinstance(value, xr.DataArray):
        if value.pint.units is None:
            raise TypeError(f"{name} is a DataArray without units; call .pint.quantify() first")
        converted = value.pint.to(units)
        return xr.DataArray(converted.data.magnitude, coords=converted.coords, dims=converted.dims)
    if isinstance(value, pint.Quantity):
        return np.asarray(value.to(units).magnitude, dtype="float64")
    if _SI_VALUES.get():
        return np.asarray(value, dtype="float64") / _si_factor(units)
    raise TypeError(f"{name} must be a pint Quantity or a quantified DataArray, got {type(value).__name__}")


def _quantity(values: Any, units: str) -> Quantified:
    """
    Attach units to magnitudes.

    Parameters
    ----------
    values : numpy.ndarray or xarray.DataArray
        Magnitudes.
    units : str
        Their units.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        A quantified DataArray if ``values`` is a DataArray, a Quantity otherwise.
    """
    if isinstance(values, xr.DataArray):
        values = values.copy()
        values.attrs = {}
        return values.pint.quantify(units)
    if _SI_VALUES.get():
        return np.asarray(values) * _si_factor(units)
    return ureg.Quantity(np.asarray(values), units)


def _where(condition: Any, if_true: Any, if_false: Any) -> Any:
    """
    Choose elementwise, for arrays and DataArrays alike.

    Parameters
    ----------
    condition : array-like of bool
        Where to take ``if_true``.
    if_true, if_false : array-like
        The two choices.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        A DataArray if any argument is one.
    """
    if any(isinstance(v, xr.DataArray) for v in (condition, if_true, if_false)):
        return xr.where(condition, if_true, if_false)
    return np.where(condition, if_true, if_false)


# ---------------------------------------------------------------------------
# Moist air
# ---------------------------------------------------------------------------


def _saturation_vapor_pressure(temperature: Any, over: str = "auto") -> Any:
    """
    Evaluate the Magnus formula on magnitudes.

    Parameters
    ----------
    temperature : array-like
        Temperature, K.
    over : {"auto", "water", "ice"}, optional
        Surface of saturation.

    Returns
    -------
    array-like
        Saturation vapour pressure, Pa.

    Raises
    ------
    ValueError
        If ``over`` is not one of the three choices.
    """
    celsius = temperature - _T_FREEZE
    water = 610.94 * np.exp(17.625 * celsius / (243.04 + celsius))
    ice = 611.21 * np.exp(22.587 * celsius / (273.86 + celsius))
    if over == "water":
        return water
    if over == "ice":
        return ice
    if over == "auto":
        return _where(celsius < 0.0, ice, water)
    raise ValueError(f"over must be 'auto', 'water' or 'ice', got {over!r}")


def saturation_vapor_pressure(temperature: Quantified, over: str = "auto") -> Quantified:
    """
    Saturation vapour pressure, by the Magnus formula.

    Not given in the paper; the coefficients are those of Alduchov and
    Eskridge (1996).

    Parameters
    ----------
    temperature : pint.Quantity or xarray.DataArray
        Temperature.
    over : {"auto", "water", "ice"}, optional
        Saturation over liquid water, over ice, or over ice below the
        freezing point and water above it.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Saturation vapour pressure, Pa.
    """
    return _quantity(_saturation_vapor_pressure(_magnitude(temperature, "K", "temperature"), over), "Pa")


def saturation_specific_humidity(temperature: Quantified, pressure: Quantified, over: str = "auto") -> Quantified:
    """
    Specific humidity of saturated air, ``q_sat`` of eq. 11.

    Parameters
    ----------
    temperature : pint.Quantity or xarray.DataArray
        Temperature; the surface temperature for the latent heat flux.
    pressure : pint.Quantity or xarray.DataArray
        Air pressure.
    over : {"auto", "water", "ice"}, optional
        Surface of saturation, as in :func:`saturation_vapor_pressure`.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Specific humidity, kg of vapour per kg of moist air.
    """
    e = _saturation_vapor_pressure(_magnitude(temperature, "K", "temperature"), over)
    p = _magnitude(pressure, "Pa", "pressure")
    return _quantity(EPSILON * e / (p - (1.0 - EPSILON) * e), "dimensionless")


def specific_humidity(temperature: Quantified, relative_humidity: Quantified, pressure: Quantified) -> Quantified:
    """
    Specific humidity of air from its relative humidity.

    Relative humidity is taken with respect to liquid water at every
    temperature, the meteorological convention.

    Parameters
    ----------
    temperature : pint.Quantity or xarray.DataArray
        Air temperature.
    relative_humidity : pint.Quantity or xarray.DataArray
        Relative humidity, as a fraction or in percent.
    pressure : pint.Quantity or xarray.DataArray
        Air pressure.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Specific humidity, kg of vapour per kg of moist air.
    """
    rh = _magnitude(relative_humidity, "dimensionless", "relative_humidity")
    e = rh * _saturation_vapor_pressure(_magnitude(temperature, "K", "temperature"), "water")
    p = _magnitude(pressure, "Pa", "pressure")
    return _quantity(EPSILON * e / (p - (1.0 - EPSILON) * e), "dimensionless")


def air_density(pressure: Quantified, temperature: Quantified) -> Quantified:
    """
    Density of air, treated as a dry ideal gas.

    Parameters
    ----------
    pressure : pint.Quantity or xarray.DataArray
        Air pressure.
    temperature : pint.Quantity or xarray.DataArray
        Air temperature.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Density, kg m^-3.
    """
    p = _magnitude(pressure, "Pa", "pressure")
    t = _magnitude(temperature, "K", "temperature")
    return _quantity(p / (R_DRY_AIR.magnitude * t), "kg m^-3")


def wet_bulb_temperature(
    temperature: Quantified, relative_humidity: Quantified, pressure: Quantified, iterations: int = 40
) -> Quantified:
    """
    Wet-bulb temperature of the near-surface air.

    The paper uses it for the precipitation type (eq. 25), the density of
    fresh snow (eq. A7) and the temperature of precipitation (eq. 13), but
    gives no formula. Here the psychrometric equation
    ``e = e_sat(Tw) - cp p (T - Tw) / (0.622 Lv)`` is solved for ``Tw`` by
    bisection between ``T - 60 K`` and ``T``.

    Parameters
    ----------
    temperature : pint.Quantity or xarray.DataArray
        Air temperature.
    relative_humidity : pint.Quantity or xarray.DataArray
        Relative humidity, as a fraction or in percent.
    pressure : pint.Quantity or xarray.DataArray
        Air pressure.
    iterations : int, optional
        Bisection steps; each halves the bracket, so 40 resolve it far
        below a microkelvin.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Wet-bulb temperature, K.
    """
    t = _magnitude(temperature, "K", "temperature")
    rh = _magnitude(relative_humidity, "dimensionless", "relative_humidity")
    p = _magnitude(pressure, "Pa", "pressure")
    vapor = rh * _saturation_vapor_pressure(t, "water")
    psychrometer = _CP_AIR * p / (EPSILON * _L_VAPORIZATION)
    high = t + 0.0 * (vapor + p)  # broadcast to the common shape
    low = high - 60.0
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        residual = _saturation_vapor_pressure(middle, "water") - psychrometer * (t - middle) - vapor
        low = _where(residual < 0.0, middle, low)
        high = _where(residual < 0.0, high, middle)
    return _quantity(0.5 * (low + high), "K")


# ---------------------------------------------------------------------------
# Precipitation type (section 3.2)
# ---------------------------------------------------------------------------


def _threshold_parameters(rh: Any, elevation_km: Any) -> tuple[Any, Any, Any]:
    """
    Evaluate eqs. 28-30 on magnitudes.

    Parameters
    ----------
    rh : array-like
        Daily mean relative humidity, 0 to 1.
    elevation_km : array-like
        Surface elevation, km.

    Returns
    -------
    tuple
        ``(delta_t, delta_s, t0)``, in K.
    """
    delta_t = 0.215 - 0.099 * rh + 1.018 * rh**2
    delta_s = 2.374 - 1.634 * rh
    t0 = 267.28 - 0.1042 * elevation_km + 0.0885 * elevation_km**2 + 16.06 * rh - 9.614 * rh**2
    return delta_t, delta_s, t0


def _thresholds(rh: Any, elevation_km: Any) -> tuple[Any, Any, Any, Any]:
    """
    Evaluate eqs. 26-27 on magnitudes.

    Parameters
    ----------
    rh : array-like
        Daily mean relative humidity, 0 to 1.
    elevation_km : array-like
        Surface elevation, km.

    Returns
    -------
    tuple
        ``(lower, upper, t0, delta_s)``, in K.
    """
    delta_t, delta_s, t0 = _threshold_parameters(rh, elevation_km)
    ratio = delta_t / delta_s
    # Positive wherever RH > 78 %; the floor only keeps the unused branch finite.
    argument = np.maximum(np.exp(ratio) - 2.0 * np.exp(-ratio), 1e-12)
    humid = rh > 0.78
    lower = _where(humid, t0 - delta_s * np.log(argument), t0)
    upper = _where(humid, 2.0 * t0 - lower, t0)
    return lower, upper, t0, delta_s


def precipitation_thresholds(relative_humidity: Quantified, elevation: Quantified) -> tuple[Quantified, Quantified]:
    """
    Wet-bulb temperatures that separate snow, sleet and rain (eqs. 26-30).

    Below the lower threshold precipitation is snow, above the upper one it
    is rain, in between sleet. At or below 78 % relative humidity the two
    coincide and there is no sleet.

    Parameters
    ----------
    relative_humidity : pint.Quantity or xarray.DataArray
        Daily mean relative humidity, as a fraction or in percent.
    elevation : pint.Quantity or xarray.DataArray
        Surface elevation.

    Returns
    -------
    tuple of pint.Quantity or xarray.DataArray
        Lower and upper threshold, K.
    """
    rh = _magnitude(relative_humidity, "dimensionless", "relative_humidity")
    z = _magnitude(elevation, "km", "elevation")
    lower, upper, _, _ = _thresholds(rh, z)
    return _quantity(lower, "K"), _quantity(upper, "K")


def partition_precipitation(
    precipitation: Quantified,
    wet_bulb: Quantified,
    relative_humidity: Quantified,
    elevation: Quantified,
) -> tuple[Quantified, Quantified]:
    """
    Split precipitation into snowfall and rainfall (eqs. 25, 31, 32).

    Parameters
    ----------
    precipitation : pint.Quantity or xarray.DataArray
        Total precipitation rate, as mass per area and time.
    wet_bulb : pint.Quantity or xarray.DataArray
        Daily mean wet-bulb temperature.
    relative_humidity : pint.Quantity or xarray.DataArray
        Daily mean relative humidity, as a fraction or in percent.
    elevation : pint.Quantity or xarray.DataArray
        Surface elevation.

    Returns
    -------
    tuple of pint.Quantity or xarray.DataArray
        Snowfall and rainfall rate, kg m^-2 s^-1; they sum to the total.
    """
    total = _magnitude(precipitation, "kg m^-2 s^-1", "precipitation")
    tw = _magnitude(wet_bulb, "K", "wet_bulb")
    rh = _magnitude(relative_humidity, "dimensionless", "relative_humidity")
    z = _magnitude(elevation, "km", "elevation")
    lower, upper, t0, delta_s = _thresholds(rh, z)
    sleet_fraction = 1.0 / (1.0 + np.exp((tw - t0) / delta_s))
    solid = _where(tw <= lower, 1.0, _where(tw < upper, sleet_fraction, 0.0))
    snowfall = total * solid
    return _quantity(snowfall, "kg m^-2 s^-1"), _quantity(total - snowfall, "kg m^-2 s^-1")


def precipitation_enthalpy_flux(snowfall: Quantified, rainfall: Quantified, temperature: Quantified) -> Quantified:
    """
    Enthalpy that precipitation brings to the surface layer (eq. 13).

    Relative to liquid water at the freezing point, so rain at 0 degC
    brings none and snow brings the latent heat it would take to melt it.

    Parameters
    ----------
    snowfall : pint.Quantity or xarray.DataArray
        Snowfall rate, as mass per area and time.
    rainfall : pint.Quantity or xarray.DataArray
        Rainfall rate, as mass per area and time.
    temperature : pint.Quantity or xarray.DataArray
        Temperature of the precipitation; the wet-bulb temperature.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Enthalpy flux, W m^-2.
    """
    ps = _magnitude(snowfall, "kg m^-2 s^-1", "snowfall")
    pl = _magnitude(rainfall, "kg m^-2 s^-1", "rainfall")
    t = _magnitude(temperature, "K", "temperature")
    return _quantity((ps * _C_ICE + pl * _C_WATER) * (t - _T_FREEZE) - ps * _L_FUSION, "W m^-2")


# ---------------------------------------------------------------------------
# Snow properties (Appendix A1-A5)
# ---------------------------------------------------------------------------


def fresh_snow_density(wet_bulb: Quantified) -> Quantified:
    """
    Density of falling snow (eq. A7).

    Parameters
    ----------
    wet_bulb : pint.Quantity or xarray.DataArray
        Wet-bulb temperature of the near-surface air.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Density, kg m^-3, between 50 and 169.
    """
    tw = _magnitude(wet_bulb, "K", "wet_bulb")
    celsius = tw - _T_FREEZE
    middle = 50.0 + 1.7 * np.maximum(tw - 258.15, 0.0) ** 1.5
    return _quantity(_where(celsius > 2.0, 169.0, _where(celsius > -15.0, middle, 50.0)), "kg m^-3")


def snow_grain_diameter(dry_density: Quantified) -> Quantified:
    """
    Diameter of snow particles from the density of dry snow (eq. A9).

    Parameters
    ----------
    dry_density : pint.Quantity or xarray.DataArray
        Bulk density of the ice matrix of the snow, without liquid water.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Diameter, m.
    """
    rho = _magnitude(dry_density, "kg m^-3", "dry_density")
    return _quantity(_where(rho >= 400.0, 2.796e-3, 1.6e-4 + 1.1e-13 * rho**4), "m")


@dataclass(frozen=True)
class Compaction:  # pylint: disable=too-many-instance-attributes
    """
    Constants of the compaction of snow and firn after Anderson (1976), in SI base units.

    The rate of thickness change of a layer is the sum of settling,
    ``-settling_rate * exp(-settling_temperature * (T_f - T) - settling_density
    * max(0, gamma_i - settling_threshold))``, times ``wet_settling_factor``
    when the layer holds liquid water, and of compression under the load
    ``P`` above, ``-P / (viscosity * exp(viscosity_temperature * (T_f - T) +
    viscosity_density * rho))``.

    Attributes
    ----------
    viscosity : float
        Viscosity of snow of zero density at the melting point, Pa s.
    viscosity_temperature : float
        Growth of the viscosity with cold, K^-1.
    viscosity_density : float
        Growth of the viscosity with density, m^3 kg^-1.
    settling_rate : float
        Settling rate of fresh snow at the melting point, s^-1.
    settling_temperature : float
        Decay of the settling with cold, K^-1.
    settling_density : float
        Decay of the settling with density above the threshold, m^3 kg^-1.
    settling_threshold : float
        Density of the ice matrix up to which settling is not slowed, kg m^-3.
    wet_settling_factor : float
        Factor on the settling of a layer that holds liquid water.
    """

    viscosity: float
    viscosity_temperature: float
    viscosity_density: float
    settling_rate: float
    settling_temperature: float
    settling_density: float
    settling_threshold: float
    wet_settling_factor: float


#: The constants of Ding et al. (2017), eqs. A2-A5.
COMPACTION_DING = Compaction(3.6e6, 0.08, 0.021, 2.778e-6, 0.04, 0.046, 150.0, 2.0)

#: The constants of Boone (2002) as PEBSI has them (Wilson et al., 2026,
#: doi:10.1017/jog.2026.10154, eqs. 8-9; ``Boone_c1`` to ``Boone_c5`` and
#: ``viscosity_snow`` of its defaults). Against Ding et al.'s, fresh snow
#: compacts several times more slowly and firn several times faster.
COMPACTION_BOONE = Compaction(3.7e7, 0.081, 0.016, 2.7e-6, 0.042, 0.046, 50.0, 1.0)


def compaction_metamorphism(
    temperature: Quantified,
    ice_bulk_density: Quantified,
    liquid_bulk_density: Quantified,
    constants: Compaction | None = None,
) -> Quantified:
    """
    Compaction rate of a snow layer by destructive metamorphism (eqs. A2-A4).

    Parameters
    ----------
    temperature : pint.Quantity or xarray.DataArray
        Layer temperature.
    ice_bulk_density : pint.Quantity or xarray.DataArray
        Mass of ice per volume of the layer.
    liquid_bulk_density : pint.Quantity or xarray.DataArray
        Mass of liquid water per volume of the layer.
    constants : Compaction or None, optional
        The constants; the paper's, :data:`COMPACTION_DING`, when None.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Relative rate of thickness change, s^-1; negative.
    """
    t = _magnitude(temperature, "K", "temperature")
    gamma_i = _magnitude(ice_bulk_density, "kg m^-3", "ice_bulk_density")
    gamma_l = _magnitude(liquid_bulk_density, "kg m^-3", "liquid_bulk_density")
    k = COMPACTION_DING if constants is None else constants
    c1 = np.exp(-k.settling_density * np.maximum(gamma_i - k.settling_threshold, 0.0))
    c2 = _where(gamma_l > 0.0, k.wet_settling_factor, 1.0)
    return _quantity(-k.settling_rate * c1 * c2 * np.exp(k.settling_temperature * (t - _T_FREEZE)), "s^-1")


def compaction_overburden(
    temperature: Quantified, density: Quantified, load: Quantified, constants: Compaction | None = None
) -> Quantified:
    """
    Compaction rate of a snow layer under the snow above it (eq. A5).

    Parameters
    ----------
    temperature : pint.Quantity or xarray.DataArray
        Layer temperature.
    density : pint.Quantity or xarray.DataArray
        Bulk density of the layer.
    load : pint.Quantity or xarray.DataArray
        Weight per area of the snow above the layer, as a pressure.
    constants : Compaction or None, optional
        The constants; the paper's, :data:`COMPACTION_DING`, when None.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Relative rate of thickness change, s^-1; negative.
    """
    t = _magnitude(temperature, "K", "temperature")
    rho = _magnitude(density, "kg m^-3", "density")
    p = _magnitude(load, "N m^-2", "load")
    k = COMPACTION_DING if constants is None else constants
    viscosity = k.viscosity * np.exp(k.viscosity_temperature * (_T_FREEZE - t) + k.viscosity_density * rho)
    return _quantity(-p / viscosity, "s^-1")


def compaction_melt(melt_rate: Quantified, ice_bulk_density: Quantified, thickness: Quantified) -> Quantified:
    """
    Compaction rate of a snow layer as its ice melts (eq. A6).

    Parameters
    ----------
    melt_rate : pint.Quantity or xarray.DataArray
        Rate at which the layer's ice melts, as mass per area and time.
    ice_bulk_density : pint.Quantity or xarray.DataArray
        Mass of ice per volume of the layer.
    thickness : pint.Quantity or xarray.DataArray
        Layer thickness.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Relative rate of thickness change, s^-1; negative, and zero once the
        ice bulk density reaches 250 kg m^-3.
    """
    melt = _magnitude(melt_rate, "kg m^-2 s^-1", "melt_rate")
    gamma_i = _magnitude(ice_bulk_density, "kg m^-3", "ice_bulk_density")
    dz = _magnitude(thickness, "m", "thickness")
    return _quantity(_where(gamma_i < 250.0, -melt / (gamma_i * dz), 0.0), "s^-1")


def firn_density(depth: Quantified, surface_density: Quantified, scale_depth: Quantified) -> Quantified:
    """
    Density of ice with depth over the accumulation area (eq. A8).

    Over the ablation area the density is :data:`RHO_ICE` at every depth.

    Parameters
    ----------
    depth : pint.Quantity or xarray.DataArray
        Depth below the ice surface.
    surface_density : pint.Quantity or xarray.DataArray
        Density of the surface snow.
    scale_depth : pint.Quantity or xarray.DataArray
        E-folding depth of the density profile.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Density, kg m^-3.
    """
    z = _magnitude(depth, "m", "depth")
    rho_s = _magnitude(surface_density, "kg m^-3", "surface_density")
    z_rho = _magnitude(scale_depth, "m", "scale_depth")
    rho_ice = RHO_ICE.magnitude
    return _quantity(rho_ice - (rho_ice - rho_s) * np.exp(-z / z_rho), "kg m^-3")


def holding_capacity(ice_bulk_density: Quantified) -> Quantified:
    """
    Liquid water a snow layer can hold, per mass of its ice (eq. A10).

    Parameters
    ----------
    ice_bulk_density : pint.Quantity or xarray.DataArray
        Mass of ice per volume of the layer.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Mass of liquid per mass of ice, between 0.03 and 0.10.
    """
    gamma_i = _magnitude(ice_bulk_density, "kg m^-3", "ice_bulk_density")
    low, high, gamma_e = 0.03, 0.10, 200.0
    return _quantity(
        _where(gamma_i >= gamma_e, low, low + (high - low) * (gamma_e - gamma_i) / gamma_e), "dimensionless"
    )


# ---------------------------------------------------------------------------
# Liquid water (Appendix A6)
# ---------------------------------------------------------------------------


def potential_infiltration(grain_diameter: Quantified, ice_bulk_density: Quantified) -> Quantified:
    """
    Rate at which a snow layer could pass liquid water downward (eq. A12).

    Parameters
    ----------
    grain_diameter : pint.Quantity or xarray.DataArray
        Diameter of the layer's snow particles.
    ice_bulk_density : pint.Quantity or xarray.DataArray
        Mass of ice per volume of the layer.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Volume flux of water, m s^-1.
    """
    d = _magnitude(grain_diameter, "m", "grain_diameter")
    gamma_i = _magnitude(ice_bulk_density, "kg m^-3", "ice_bulk_density")
    return _quantity(4.2129e5 * d**2 * np.exp(-7.8e-3 * gamma_i), "m s^-1")


def infiltration_rate(
    liquid_mass: Quantified,
    ice_mass: Quantified,
    capacity: Quantified,
    liquid_mass_below: Quantified,
    ice_mass_below: Quantified,
    capacity_below: Quantified,
    potential: Quantified,
    time_step: Quantified,
) -> Quantified:
    """
    Infiltration from a snow layer into the layer below (eq. A11).

    The smallest of three rates: the layer's liquid water above what it can
    hold, the room left in the layer below, and the layer's potential
    infiltration. The paper's expression goes negative for a layer holding
    less water than its capacity; it is floored at zero here.

    Parameters
    ----------
    liquid_mass : pint.Quantity or xarray.DataArray
        Liquid water in the layer, as mass per area.
    ice_mass : pint.Quantity or xarray.DataArray
        Ice in the layer, as mass per area.
    capacity : pint.Quantity or xarray.DataArray
        The layer's :func:`holding_capacity`.
    liquid_mass_below : pint.Quantity or xarray.DataArray
        Liquid water in the layer below.
    ice_mass_below : pint.Quantity or xarray.DataArray
        Ice in the layer below.
    capacity_below : pint.Quantity or xarray.DataArray
        Holding capacity of the layer below; zero for ice.
    potential : pint.Quantity or xarray.DataArray
        The layer's :func:`potential_infiltration`.
    time_step : pint.Quantity or xarray.DataArray
        Time step.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Volume flux of water, m s^-1.
    """
    excess = _excess_liquid(liquid_mass, ice_mass, capacity)
    room = _magnitude(capacity_below, "dimensionless", "capacity_below") * _magnitude(
        ice_mass_below, "kg m^-2", "ice_mass_below"
    ) - _magnitude(liquid_mass_below, "kg m^-2", "liquid_mass_below")
    scale = _RHO_WATER * _magnitude(time_step, "s", "time_step")
    rate = np.minimum(np.minimum(excess, room) / scale, _magnitude(potential, "m s^-1", "potential"))
    return _quantity(np.maximum(rate, 0.0), "m s^-1")


def runoff_rate(
    liquid_mass: Quantified,
    ice_mass: Quantified,
    capacity: Quantified,
    infiltration: Quantified,
    time_step: Quantified,
) -> Quantified:
    """
    Runoff from a snow layer (eq. A13).

    Whatever liquid water the layer holds above its capacity and does not
    pass to the layer below.

    Parameters
    ----------
    liquid_mass : pint.Quantity or xarray.DataArray
        Liquid water in the layer, as mass per area.
    ice_mass : pint.Quantity or xarray.DataArray
        Ice in the layer, as mass per area.
    capacity : pint.Quantity or xarray.DataArray
        The layer's :func:`holding_capacity`.
    infiltration : pint.Quantity or xarray.DataArray
        The layer's :func:`infiltration_rate`.
    time_step : pint.Quantity or xarray.DataArray
        Time step.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Volume flux of water, m s^-1.
    """
    excess = np.maximum(_excess_liquid(liquid_mass, ice_mass, capacity), 0.0)
    scale = _RHO_WATER * _magnitude(time_step, "s", "time_step")
    return _quantity(np.maximum(excess / scale - _magnitude(infiltration, "m s^-1", "infiltration"), 0.0), "m s^-1")


def _excess_liquid(liquid_mass: Quantified, ice_mass: Quantified, capacity: Quantified) -> Any:
    """
    Liquid water in a layer above what it can hold.

    Parameters
    ----------
    liquid_mass : pint.Quantity or xarray.DataArray
        Liquid water in the layer, as mass per area.
    ice_mass : pint.Quantity or xarray.DataArray
        Ice in the layer, as mass per area.
    capacity : pint.Quantity or xarray.DataArray
        The layer's holding capacity.

    Returns
    -------
    array-like
        Excess, kg m^-2; negative when the layer is not full.
    """
    return _magnitude(liquid_mass, "kg m^-2", "liquid_mass") - _magnitude(
        capacity, "dimensionless", "capacity"
    ) * _magnitude(ice_mass, "kg m^-2", "ice_mass")


# ---------------------------------------------------------------------------
# Albedo (section 3.1, Appendix A8)
# ---------------------------------------------------------------------------


def fresh_snow_albedo(grain_diameter: Quantified) -> Quantified:
    """
    Albedo of a deep cover of fresh snow (eq. 19).

    Parameters
    ----------
    grain_diameter : pint.Quantity or xarray.DataArray
        Diameter of the new snow particles.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Albedo, between 0.61 and 0.82.
    """
    d = _magnitude(grain_diameter, "m", "grain_diameter")
    return _quantity(0.61 + 0.21 * np.exp(-d / 1.069e-3), "dimensionless")


def fresh_snow_optical_depth(grain_diameter: Quantified, snowfall_mass: Quantified) -> Quantified:
    """
    The product ``K M_sn`` of eqs. 18 and 20.

    It measures how far a fresh snow cover of a given mass hides what lies
    under it. The paper gives ``K``, which is infinite for no snow; the
    product is returned because it stays finite and goes to zero there.

    Parameters
    ----------
    grain_diameter : pint.Quantity or xarray.DataArray
        Diameter of the new snow particles.
    snowfall_mass : pint.Quantity or xarray.DataArray
        Solid precipitation since the snowfall event began, as mass per area.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        ``K M_sn``, dimensionless.
    """
    d = _magnitude(grain_diameter, "m", "grain_diameter")
    mass = np.maximum(_magnitude(snowfall_mass, "kg m^-2", "snowfall_mass"), 0.0)
    # Paper: the exponent's constant is -0.03 in eq. 20 and garbled in Appendix C.
    exponent = -0.91 * np.exp(-d / 1.06e-4) - 0.03
    return _quantity((2.4 * np.exp(-d / 1.16e-4) + 0.33) * mass ** (1.0 + exponent), "dimensionless")


def new_snow_albedo(fresh_albedo: Quantified, optical_depth: Quantified, previous_albedo: Quantified) -> Quantified:
    """
    Albedo of a surface under dry fresh snow of finite mass (eq. 18).

    Parameters
    ----------
    fresh_albedo : pint.Quantity or xarray.DataArray
        :func:`fresh_snow_albedo`.
    optical_depth : pint.Quantity or xarray.DataArray
        :func:`fresh_snow_optical_depth`.
    previous_albedo : pint.Quantity or xarray.DataArray
        Basic albedo before the snowfall event.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Albedo; the previous albedo for no snow, the fresh albedo for deep snow.
    """
    alpha_fs = _magnitude(fresh_albedo, "dimensionless", "fresh_albedo")
    tau = _magnitude(optical_depth, "dimensionless", "optical_depth")
    alpha_b0 = _magnitude(previous_albedo, "dimensionless", "previous_albedo")
    return _quantity(alpha_fs * (1.0 - np.exp(-tau)) + alpha_b0 * np.exp(-2.0 * tau), "dimensionless")


def sleet_albedo(new_albedo: Quantified, previous_albedo: Quantified, solid_fraction: Quantified) -> Quantified:
    """
    Albedo of the freshly covered surface when part of the precipitation is rain (eq. 17).

    Parameters
    ----------
    new_albedo : pint.Quantity or xarray.DataArray
        :func:`new_snow_albedo`.
    previous_albedo : pint.Quantity or xarray.DataArray
        Basic albedo before the event.
    solid_fraction : pint.Quantity or xarray.DataArray
        Snowfall as a fraction of total precipitation, or in percent.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Albedo; the previous one while at most half the precipitation is
        solid, rising linearly to the new-snow albedo for all snow.
    """
    alpha_0 = _magnitude(new_albedo, "dimensionless", "new_albedo")
    alpha_b0 = _magnitude(previous_albedo, "dimensionless", "previous_albedo")
    solid = _magnitude(solid_fraction, "dimensionless", "solid_fraction")
    weight = np.clip((solid - 0.5) / 0.5, 0.0, 1.0)
    return _quantity(alpha_b0 + (alpha_0 - alpha_b0) * weight, "dimensionless")


def snow_cover_fraction(snowfall_depth: Quantified, half_depth: Quantified = SNOW_COVER_DEPTH) -> Quantified:
    """
    Fraction of the surface that new snow covers (eq. 21).

    Parameters
    ----------
    snowfall_depth : pint.Quantity or xarray.DataArray
        Depth of snow fallen since the event began.
    half_depth : pint.Quantity or xarray.DataArray, optional
        Depth at which half the surface is covered.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Fraction, 0 to 1.
    """
    depth = np.maximum(_magnitude(snowfall_depth, "m", "snowfall_depth"), 0.0)
    return _quantity(depth / (depth + _magnitude(half_depth, "m", "half_depth")), "dimensionless")


def snowfall_basic_albedo(
    covered_albedo: Quantified, previous_albedo: Quantified, cover_fraction: Quantified
) -> Quantified:
    """
    Basic albedo during a snowfall or sleet event (eq. 16).

    Parameters
    ----------
    covered_albedo : pint.Quantity or xarray.DataArray
        :func:`sleet_albedo`, the albedo where fresh snow lies.
    previous_albedo : pint.Quantity or xarray.DataArray
        Basic albedo before the event, which holds where it does not.
    cover_fraction : pint.Quantity or xarray.DataArray
        :func:`snow_cover_fraction`.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Basic albedo.
    """
    alpha_s = _magnitude(covered_albedo, "dimensionless", "covered_albedo")
    alpha_b0 = _magnitude(previous_albedo, "dimensionless", "previous_albedo")
    f_sn = _magnitude(cover_fraction, "dimensionless", "cover_fraction")
    return _quantity(alpha_s * f_sn + alpha_b0 * (1.0 - f_sn), "dimensionless")


def aged_albedo(
    previous_albedo: Quantified,
    time_step: Quantified,
    melting: Any,
    minimum_albedo: Quantified,
    melting_rate: float = 0.24,
    cold_rate: float = 0.008,
) -> Quantified:
    """
    Basic albedo after a time step without snowfall (eq. 22).

    Exponential decay toward the minimum while the surface melts, slow
    linear decay otherwise.

    Parameters
    ----------
    previous_albedo : pint.Quantity or xarray.DataArray
        Basic albedo at the previous time.
    time_step : pint.Quantity or xarray.DataArray
        Time step.
    melting : bool or array-like of bool
        Whether the surface is melting.
    minimum_albedo : pint.Quantity or xarray.DataArray
        Lowest albedo the glacier surface takes; a property of the glacier.
    melting_rate : float, optional
        Decay rate per day while melting, the paper's ``tau_f``.
    cold_rate : float, optional
        Albedo lost per day otherwise, the paper's ``tau_a``.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Basic albedo, never below the minimum.
    """
    alpha_b0 = _magnitude(previous_albedo, "dimensionless", "previous_albedo")
    alpha_min = _magnitude(minimum_albedo, "dimensionless", "minimum_albedo")
    days = _magnitude(time_step, "s", "time_step") / _SECONDS_PER_DAY
    wet = alpha_min + (alpha_b0 - alpha_min) * np.exp(-melting_rate * days)
    dry = np.maximum(alpha_b0 - cold_rate * days, alpha_min)
    return _quantity(_where(melting, wet, dry), "dimensionless")


def cloud_fraction(shortwave_down: Quantified, clear_sky_shortwave: Quantified) -> Quantified:
    """
    Cloud fraction from the shortwave radiation that reaches the surface (eq. A17).

    Parameters
    ----------
    shortwave_down : pint.Quantity or xarray.DataArray
        Downward shortwave radiation at the surface.
    clear_sky_shortwave : pint.Quantity or xarray.DataArray
        What it would be under a clear sky.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Cloud fraction, 0 to 1; zero at night, when both are zero.
    """
    s = _magnitude(shortwave_down, "W m^-2", "shortwave_down")
    clear = _magnitude(clear_sky_shortwave, "W m^-2", "clear_sky_shortwave")
    ratio = s / _where(clear > 0.0, clear, 1.0)
    return _quantity(_where((clear > 0.0) & (s < clear), 1.0 - ratio, 0.0), "dimensionless")


def cloud_albedo_correction(cloud: Quantified) -> Quantified:
    """
    Albedo increase under cloud (eq. 23).

    Parameters
    ----------
    cloud : pint.Quantity or xarray.DataArray
        :func:`cloud_fraction`.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Albedo correction.
    """
    c = _magnitude(cloud, "dimensionless", "cloud")
    return _quantity(0.00449 + 0.097 * c**3, "dimensionless")


def solar_elevation_albedo_correction(solar_elevation: Quantified) -> Quantified:
    """
    Albedo increase at low sun (eq. 24).

    Parameters
    ----------
    solar_elevation : pint.Quantity or xarray.DataArray
        Elevation of the sun above the horizon, as an angle.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Albedo correction; zero above 40 degrees.
    """
    beta = _magnitude(solar_elevation, "degree", "solar_elevation")
    low = -0.019 + 0.248 * np.exp(-np.maximum(beta, 0.0) / 15.5)
    return _quantity(_where(beta <= 40.0, low, 0.0), "dimensionless")


def surface_albedo(
    basic_albedo: Quantified, cloud_correction: Quantified, elevation_correction: Quantified
) -> Quantified:
    """
    Actual surface albedo (eq. 15).

    Parameters
    ----------
    basic_albedo : pint.Quantity or xarray.DataArray
        Clear-sky albedo at nadir.
    cloud_correction : pint.Quantity or xarray.DataArray
        :func:`cloud_albedo_correction`.
    elevation_correction : pint.Quantity or xarray.DataArray
        :func:`solar_elevation_albedo_correction`.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Albedo, kept between 0 and 1.
    """
    total = (
        _magnitude(basic_albedo, "dimensionless", "basic_albedo")
        + _magnitude(cloud_correction, "dimensionless", "cloud_correction")
        + _magnitude(elevation_correction, "dimensionless", "elevation_correction")
    )
    return _quantity(np.clip(total, 0.0, 1.0), "dimensionless")


# ---------------------------------------------------------------------------
# Radiation (eqs. 7-9)
# ---------------------------------------------------------------------------


def shortwave_transmission(mass: Quantified, grain_diameter: Quantified, surface: bool = False) -> Quantified:
    """
    Fraction of the shortwave radiation entering a layer that leaves it below (eq. 8).

    For an internal layer the radiation entering is what the layer above
    passed down. For the surface layer it is the net radiation
    ``(1 - albedo) S``, and a further factor ``exp(-0.8)`` applies.

    Parameters
    ----------
    mass : pint.Quantity or xarray.DataArray
        Total mass of the layer, ice and liquid, per area.
    grain_diameter : pint.Quantity or xarray.DataArray
        Diameter of the layer's snow particles.
    surface : bool, optional
        Whether this is the surface layer.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Transmitted fraction, 0 to 1.
    """
    m = _magnitude(mass, "kg m^-2", "mass")
    d = _magnitude(grain_diameter, "m", "grain_diameter")
    return _quantity(np.exp(-3.795e-3 * m / np.sqrt(d) - (0.8 if surface else 0.0)), "dimensionless")


def net_longwave(longwave_down: Quantified, surface_temperature: Quantified) -> Quantified:
    """
    Net longwave radiation the surface layer absorbs (eq. 9).

    Parameters
    ----------
    longwave_down : pint.Quantity or xarray.DataArray
        Downward longwave radiation at the surface.
    surface_temperature : pint.Quantity or xarray.DataArray
        Temperature of the surface layer.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Net longwave radiation, W m^-2, positive downward.
    """
    down = _magnitude(longwave_down, "W m^-2", "longwave_down")
    t = _magnitude(surface_temperature, "K", "surface_temperature")
    return _quantity(EMISSIVITY.magnitude * (down - STEFAN_BOLTZMANN.magnitude * t**4), "W m^-2")


# ---------------------------------------------------------------------------
# Turbulent fluxes (eqs. 10-11, section 3.3)
# ---------------------------------------------------------------------------


def _kinematic_viscosity(pressure: Any, temperature: Any) -> Any:
    """
    Evaluate eq. 35 on magnitudes.

    Parameters
    ----------
    pressure : array-like
        Air pressure, Pa.
    temperature : array-like
        Air temperature, K.

    Returns
    -------
    array-like
        Kinematic viscosity, m^2 s^-1.
    """
    # Paper: p0 is printed as 1.013e-5 Pa.
    return 1.328e-5 * (1.013e5 / pressure) * (temperature / _T_FREEZE) ** 1.754


def kinematic_viscosity(pressure: Quantified, temperature: Quantified) -> Quantified:
    """
    Kinematic viscosity of air (eq. 35).

    Parameters
    ----------
    pressure : pint.Quantity or xarray.DataArray
        Air pressure.
    temperature : pint.Quantity or xarray.DataArray
        Air temperature.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Kinematic viscosity, m^2 s^-1.
    """
    p = _magnitude(pressure, "Pa", "pressure")
    t = _magnitude(temperature, "K", "temperature")
    return _quantity(_kinematic_viscosity(p, t), "m^2 s^-1")


def _thermal_roughness_length(friction_velocity: Any, temperature_scale: Any, viscosity: Any) -> Any:
    """
    Evaluate eq. 34 on magnitudes.

    Parameters
    ----------
    friction_velocity : array-like
        Friction velocity, m s^-1.
    temperature_scale : array-like
        Friction temperature, K.
    viscosity : array-like
        Kinematic viscosity of air, m^2 s^-1.

    Returns
    -------
    array-like
        Thermal roughness length, m.
    """
    damping = np.exp(-7.2 * np.sqrt(friction_velocity) * np.abs(temperature_scale) ** 0.25)
    return 70.0 * viscosity / friction_velocity * damping


def thermal_roughness_length(
    friction_velocity: Quantified, temperature_scale: Quantified, viscosity: Quantified
) -> Quantified:
    """
    Thermal roughness length of the glacier surface (eq. 34).

    The parameterization of Yang et al. (2008).

    Parameters
    ----------
    friction_velocity : pint.Quantity or xarray.DataArray
        Friction velocity.
    temperature_scale : pint.Quantity or xarray.DataArray
        Friction temperature, a temperature difference; only its size matters.
    viscosity : pint.Quantity or xarray.DataArray
        :func:`kinematic_viscosity`.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Roughness length, m.
    """
    u_star = _magnitude(friction_velocity, "m s^-1", "friction_velocity")
    theta_star = _magnitude(temperature_scale, "delta_degC", "temperature_scale")
    nu = _magnitude(viscosity, "m^2 s^-1", "viscosity")
    return _quantity(_thermal_roughness_length(u_star, theta_star, nu), "m")


def _psi_momentum(zeta: Any) -> Any:
    """
    Integrated stability function for wind, on magnitudes.

    Parameters
    ----------
    zeta : array-like
        Height over Obukhov length.

    Returns
    -------
    array-like
        ``psi_m``; zero for neutral, negative for stable stratification.
    """
    x = (1.0 - 16.0 * np.minimum(zeta, 0.0)) ** 0.25
    unstable = 2.0 * np.log((1.0 + x) / 2.0) + np.log((1.0 + x**2) / 2.0) - 2.0 * np.arctan(x) + np.pi / 2.0
    return _where(zeta < 0.0, unstable, _psi_stable(zeta))


def _psi_heat(zeta: Any) -> Any:
    """
    Integrated stability function for temperature, on magnitudes.

    Parameters
    ----------
    zeta : array-like
        Height over Obukhov length.

    Returns
    -------
    array-like
        ``psi_h``; zero for neutral, negative for stable stratification.
    """
    x = (1.0 - 16.0 * np.minimum(zeta, 0.0)) ** 0.25
    return _where(zeta < 0.0, 2.0 * np.log((1.0 + x**2) / 2.0), _psi_stable(zeta))


def _psi_stable(zeta: Any) -> Any:
    """
    Stable branch of the stability functions (Holtslag and De Bruin, 1988).

    Parameters
    ----------
    zeta : array-like
        Height over Obukhov length; negative values are treated as zero.

    Returns
    -------
    array-like
        ``psi`` for wind and temperature alike.
    """
    z = np.maximum(zeta, 0.0)
    a, b, c, d = 0.7, 0.75, 5.0, 0.35
    return -(a * z + b * (z - c / d) * np.exp(-d * z) + b * c / d)


def stability_function(stability: Quantified, kind: str = "heat") -> Quantified:
    """
    Integrated Monin-Obukhov stability function, ``psi`` of eq. 33.

    The paper cites these without giving them. Paulson (1970) is used for
    unstable stratification, Holtslag and De Bruin (1988) for stable.

    Parameters
    ----------
    stability : pint.Quantity or xarray.DataArray
        Height over Obukhov length; positive when stable.
    kind : {"heat", "momentum"}, optional
        Which profile the function is for.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        ``psi``, dimensionless; zero for neutral stratification.

    Raises
    ------
    ValueError
        If ``kind`` is neither choice.
    """
    zeta = _magnitude(stability, "dimensionless", "stability")
    if kind == "heat":
        return _quantity(_psi_heat(zeta), "dimensionless")
    if kind == "momentum":
        return _quantity(_psi_momentum(zeta), "dimensionless")
    raise ValueError(f"kind must be 'heat' or 'momentum', got {kind!r}")


def heat_transfer_coefficient(
    wind_speed: Quantified,
    air_temperature: Quantified,
    surface_temperature: Quantified,
    pressure: Quantified,
    wind_height: Quantified,
    temperature_height: Quantified,
    roughness_length: Quantified = Z0M,
    iterations: int = 30,
) -> Quantified:
    """
    Turbulent heat-transfer coefficient over the glacier surface (eq. 33).

    The Obukhov length and the thermal roughness length (eq. 34) depend on
    the fluxes the coefficient is for, so they are found by fixed-point
    iteration from neutral stratification, with the inverse Obukhov length
    relaxed by half each step.

    Three numerical guards are not in the paper: the wind speed is at least
    :data:`MIN_WIND_SPEED`, the stability ``z / L`` at the wind height is
    kept within -5 to 5, and each bracket of eq. 33 is at least 0.5.

    Parameters
    ----------
    wind_speed : pint.Quantity or xarray.DataArray
        Wind speed at ``wind_height``.
    air_temperature : pint.Quantity or xarray.DataArray
        Air temperature at ``temperature_height``.
    surface_temperature : pint.Quantity or xarray.DataArray
        Temperature of the surface layer.
    pressure : pint.Quantity or xarray.DataArray
        Air pressure.
    wind_height : pint.Quantity or xarray.DataArray
        Height of the wind speed above the surface.
    temperature_height : pint.Quantity or xarray.DataArray
        Height of the air temperature above the surface.
    roughness_length : pint.Quantity or xarray.DataArray, optional
        Aerodynamic roughness length.
    iterations : int, optional
        Fixed-point steps.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Heat-transfer coefficient, dimensionless.
    """
    u = np.maximum(_magnitude(wind_speed, "m s^-1", "wind_speed"), MIN_WIND_SPEED)
    t_air = _magnitude(air_temperature, "K", "air_temperature")
    t_surface = _magnitude(surface_temperature, "K", "surface_temperature")
    p = _magnitude(pressure, "Pa", "pressure")
    z_m = _magnitude(wind_height, "m", "wind_height")
    z_h = _magnitude(temperature_height, "m", "temperature_height")
    z_0m = _magnitude(roughness_length, "m", "roughness_length")

    difference = t_air - t_surface
    # Prandtl number: 1 for stable, 0.95 for unstable stratification.
    prandtl = _where(difference >= 0.0, 1.0, 0.95)
    viscosity = _kinematic_viscosity(p, t_air)
    limit = 5.0 / z_m

    inverse_length = 0.0 * (difference + u + p)  # 1 / L, neutral to start
    z_0h = 70.0 * viscosity * np.log(z_m / z_0m) / (VON_KARMAN * u)
    bracket_m = bracket_h = None
    for _ in range(iterations + 1):
        bracket_m = np.maximum(
            np.log(z_m / z_0m) - _psi_momentum(z_m * inverse_length) + _psi_momentum(z_0m * inverse_length), 0.5
        )
        bracket_h = np.maximum(
            np.log(z_h / z_0h) - _psi_heat(z_h * inverse_length) + _psi_heat(z_0h * inverse_length), 0.5
        )
        friction_velocity = VON_KARMAN * u / bracket_m
        temperature_scale = VON_KARMAN * difference / (prandtl * bracket_h)
        z_0h = _thermal_roughness_length(friction_velocity, temperature_scale, viscosity)
        update = VON_KARMAN * _GRAVITY * temperature_scale / (t_air * friction_velocity**2)
        inverse_length = np.clip(0.5 * (inverse_length + update), -limit, limit)
    return _quantity(VON_KARMAN**2 / (prandtl * bracket_m * bracket_h), "dimensionless")


def sensible_heat_flux(
    density: Quantified,
    wind_speed: Quantified,
    transfer_coefficient: Quantified,
    air_temperature: Quantified,
    surface_temperature: Quantified,
) -> Quantified:
    """
    Sensible heat flux by the bulk method (eq. 10).

    Parameters
    ----------
    density : pint.Quantity or xarray.DataArray
        :func:`air_density`.
    wind_speed : pint.Quantity or xarray.DataArray
        Wind speed at the reference height.
    transfer_coefficient : pint.Quantity or xarray.DataArray
        :func:`heat_transfer_coefficient`.
    air_temperature : pint.Quantity or xarray.DataArray
        Air temperature at the reference height.
    surface_temperature : pint.Quantity or xarray.DataArray
        Temperature of the surface layer.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Sensible heat flux, W m^-2, positive toward the surface.
    """
    exchange = (
        _magnitude(density, "kg m^-3", "density")
        * _magnitude(wind_speed, "m s^-1", "wind_speed")
        * _magnitude(transfer_coefficient, "dimensionless", "transfer_coefficient")
    )
    difference = _magnitude(air_temperature, "K", "air_temperature") - _magnitude(
        surface_temperature, "K", "surface_temperature"
    )
    return _quantity(exchange * _CP_AIR * difference, "W m^-2")


def latent_heat_flux(
    density: Quantified,
    wind_speed: Quantified,
    transfer_coefficient: Quantified,
    air_humidity: Quantified,
    surface_temperature: Quantified,
    pressure: Quantified,
) -> Quantified:
    """
    Latent heat flux by the bulk method (eq. 11).

    The surface is saturated at its own temperature: over ice with the
    latent heat of sublimation below the freezing point, over water with
    that of vaporization at it.

    Parameters
    ----------
    density : pint.Quantity or xarray.DataArray
        :func:`air_density`.
    wind_speed : pint.Quantity or xarray.DataArray
        Wind speed at the reference height.
    transfer_coefficient : pint.Quantity or xarray.DataArray
        :func:`heat_transfer_coefficient`.
    air_humidity : pint.Quantity or xarray.DataArray
        Specific humidity of the air at the reference height.
    surface_temperature : pint.Quantity or xarray.DataArray
        Temperature of the surface layer.
    pressure : pint.Quantity or xarray.DataArray
        Air pressure.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Latent heat flux, W m^-2, positive toward the surface (condensation
        or deposition).
    """
    exchange = (
        _magnitude(density, "kg m^-3", "density")
        * _magnitude(wind_speed, "m s^-1", "wind_speed")
        * _magnitude(transfer_coefficient, "dimensionless", "transfer_coefficient")
    )
    t_surface = _magnitude(surface_temperature, "K", "surface_temperature")
    q_surface = _magnitude(saturation_specific_humidity(surface_temperature, pressure), "dimensionless")
    latent = _where(t_surface < _T_FREEZE, _L_SUBLIMATION, _L_VAPORIZATION)
    return _quantity(
        exchange * latent * (_magnitude(air_humidity, "dimensionless", "air_humidity") - q_surface), "W m^-2"
    )


def evaporation_rate(latent_flux: Quantified, surface_temperature: Quantified) -> Quantified:
    """
    Mass the surface loses to the air, ``E0`` of eq. 2.

    Parameters
    ----------
    latent_flux : pint.Quantity or xarray.DataArray
        :func:`latent_heat_flux`.
    surface_temperature : pint.Quantity or xarray.DataArray
        Temperature of the surface layer, which decides between
        sublimation and evaporation.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Evaporation or sublimation rate, kg m^-2 s^-1; negative for
        condensation or deposition.
    """
    flux = _magnitude(latent_flux, "W m^-2", "latent_flux")
    t_surface = _magnitude(surface_temperature, "K", "surface_temperature")
    latent = _where(t_surface < _T_FREEZE, _L_SUBLIMATION, _L_VAPORIZATION)
    return _quantity(-flux / latent, "kg m^-2 s^-1")


# ---------------------------------------------------------------------------
# Heat conduction (eq. 12, Appendix A7)
# ---------------------------------------------------------------------------


def snow_thermal_conductivity(density: Quantified, temperature: Quantified, pressure: Quantified) -> Quantified:
    """
    Effective thermal conductivity of a snow layer (eqs. A14-A16).

    The sum of conduction through the snow and the heat that water vapour
    carries as it diffuses and changes phase.

    Parameters
    ----------
    density : pint.Quantity or xarray.DataArray
        Bulk density of the layer.
    temperature : pint.Quantity or xarray.DataArray
        Layer temperature; at most the freezing point.
    pressure : pint.Quantity or xarray.DataArray
        Air pressure.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Conductivity, W m^-1 K^-1.
    """
    rho = _magnitude(density, "kg m^-3", "density")
    t = np.minimum(_magnitude(temperature, "K", "temperature"), _T_FREEZE)
    p = _magnitude(pressure, "hPa", "pressure")
    k_air, k_ice = K_AIR.magnitude, K_ICE.magnitude
    # Paper: eq. A15 prints 1.105e-5; Jordan (1991) has 1.105e-6.
    conduction = k_air + (7.75e-5 * rho + 1.105e-6 * rho**2) * (k_ice - k_air)
    # Paper: eq. A16 prints T - Tf + c; Sun et al. (1999) have T + c.
    vapor = (-0.06023 - 2.5425 / (t - 289.99)) * 1000.0 / p
    return _quantity(conduction + vapor, "W m^-1 K^-1")


def conductive_heat_flux(
    conductivity: Quantified,
    thickness: Quantified,
    temperature: Quantified,
    conductivity_below: Quantified,
    thickness_below: Quantified,
    temperature_below: Quantified,
) -> Quantified:
    """
    Heat conducted from a layer to the layer below it (eq. 12).

    Parameters
    ----------
    conductivity : pint.Quantity or xarray.DataArray
        Thermal conductivity of the layer.
    thickness : pint.Quantity or xarray.DataArray
        Thickness of the layer.
    temperature : pint.Quantity or xarray.DataArray
        Temperature of the layer.
    conductivity_below : pint.Quantity or xarray.DataArray
        Thermal conductivity of the layer below.
    thickness_below : pint.Quantity or xarray.DataArray
        Thickness of the layer below.
    temperature_below : pint.Quantity or xarray.DataArray
        Temperature of the layer below.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Heat flux, W m^-2, positive downward.
    """
    k = _magnitude(conductivity, "W m^-1 K^-1", "conductivity")
    k_below = _magnitude(conductivity_below, "W m^-1 K^-1", "conductivity_below")
    dz = _magnitude(thickness, "m", "thickness")
    dz_below = _magnitude(thickness_below, "m", "thickness_below")
    difference = _magnitude(temperature, "K", "temperature") - _magnitude(temperature_below, "K", "temperature_below")
    return _quantity(2.0 * k * k_below * difference / (k * dz_below + k_below * dz), "W m^-2")


# ---------------------------------------------------------------------------
# Enthalpy (eq. 4, eqs. B11-B13)
# ---------------------------------------------------------------------------


def enthalpy(ice_mass: Quantified, liquid_mass: Quantified, temperature: Quantified) -> Quantified:
    """
    Enthalpy of a layer per area (eq. 4).

    Zero for liquid water at the freezing point.

    Parameters
    ----------
    ice_mass : pint.Quantity or xarray.DataArray
        Ice in the layer, as mass per area.
    liquid_mass : pint.Quantity or xarray.DataArray
        Liquid water in the layer, as mass per area.
    temperature : pint.Quantity or xarray.DataArray
        Layer temperature.

    Returns
    -------
    pint.Quantity or xarray.DataArray
        Enthalpy, J m^-2.
    """
    m_i = _magnitude(ice_mass, "kg m^-2", "ice_mass")
    m_l = _magnitude(liquid_mass, "kg m^-2", "liquid_mass")
    t = _magnitude(temperature, "K", "temperature")
    return _quantity((m_i * _C_ICE + m_l * _C_WATER) * (t - _T_FREEZE) - m_i * _L_FUSION, "J m^-2")


def state_from_enthalpy(layer_enthalpy: Quantified, mass: Quantified) -> tuple[Quantified, Quantified, Quantified]:
    """
    Ice, liquid water and temperature of a layer from its enthalpy (eqs. B11-B13).

    The inverse of :func:`enthalpy`: frozen and colder than the freezing
    point, liquid and warmer, or a mixture at the freezing point.

    Parameters
    ----------
    layer_enthalpy : pint.Quantity or xarray.DataArray
        Enthalpy of the layer per area.
    mass : pint.Quantity or xarray.DataArray
        Total mass of the layer, ice and liquid, per area; positive.

    Returns
    -------
    tuple of pint.Quantity or xarray.DataArray
        Ice mass and liquid mass, kg m^-2, and temperature, K.
    """
    h = _magnitude(layer_enthalpy, "J m^-2", "layer_enthalpy")
    m = _magnitude(mass, "kg m^-2", "mass")
    frozen = h <= -m * _L_FUSION
    liquid = h >= 0.0
    ice_mass = _where(liquid, 0.0, _where(frozen, m, -h / _L_FUSION))
    # Paper: eq. B13 divides by the heat capacity of ice in the all-liquid case.
    temperature = _where(
        liquid,
        _T_FREEZE + h / (m * _C_WATER),
        _where(frozen, _T_FREEZE + (h + m * _L_FUSION) / (m * _C_ICE), _T_FREEZE),
    )
    return _quantity(ice_mass, "kg m^-2"), _quantity(m - ice_mass, "kg m^-2"), _quantity(temperature, "K")
