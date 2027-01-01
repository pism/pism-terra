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
The EBM-Firn column step as a compiled kernel, for many columns at once.

:func:`pism_terra.glacier.ebm_firn_model.step_column` advances one column with
NumPy on arrays of a few layers, and most of its time goes into the calls
and not the arithmetic. This module is the same step written as loops over
the layers of one column, on arrays of a fixed size, with nothing in it
that Numba cannot compile: no units, no xarray and no SciPy. :func:`step_cells`
runs it over every column of a grid, in parallel where Numba is installed.
Without Numba the same code runs as plain Python, slowly, which is enough
to test it.

The physics is that of :mod:`pism_terra.glacier.ebm_firn_model`, statement for
statement, and the tests hold the two against each other. The one thing done
differently is the linear solve of the Newton iteration, which here is the
Thomas algorithm without pivoting.

A column is a row of each array of the state:

``enthalpy``, ``mass``, ``thickness``, ``age``
    Of each layer from the surface down, ``(cells, slots)``; the slots
    past the layers of a column are not used.
``counts``
    ``(cells, 5)`` integers, by the ``N_`` indices: the snow and firn
    layers, whether a snowfall event is under way, the year snow last
    became firn, and how many steps the column has taken.
``state``
    ``(cells, 7)`` numbers, by the ``X_`` indices.
``recent``
    ``(cells, steps)``: the snowfall of the latest steps, as a ring.

The forcing of a step is ``(cells, len(FORCING))`` and the diagnostics
``(cells, len(OUTPUT))``, in the order of those tuples. Everything is in SI
base units. :mod:`pism_terra.glacier.ebm_firn_cells` packs and unpacks all of this.
"""

# The kernel's functions take arrays and numbers only, so that Numba compiles
# them: there is nothing to bundle their arguments in.
# pylint: disable=too-many-positional-arguments

from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False
    prange = range

    def njit(*_args, **_kwargs):
        """
        Stand in for ``numba.njit`` and leave the function as it is.

        Parameters
        ----------
        *_args, **_kwargs
            What ``numba.njit`` takes; ignored.

        Returns
        -------
        callable
            A decorator that returns its function.
        """
        return lambda function: function


# Division by zero gives inf or NaN, as NumPy has it, and does not raise.
_jit = njit(cache=True, error_model="numpy")

#: Fields of the forcing of a step, in the order of its columns; ``albedo`` is NaN to leave it to the model.
FORCING = (
    "air_temperature",
    "air_pressure",
    "wind_speed",
    "humidity",
    "air_density",
    "shortwave_down",
    "longwave_down",
    "snowfall",
    "rainfall",
    "wet_bulb",
    "fresh_density",
    "cloud_correction",
    "sun_correction",
    "albedo",
    "day_of_year",
    "year",
)
(
    F_AIR_TEMPERATURE,
    F_AIR_PRESSURE,
    F_WIND_SPEED,
    F_HUMIDITY,
    F_AIR_DENSITY,
    F_SHORTWAVE_DOWN,
    F_LONGWAVE_DOWN,
    F_SNOWFALL,
    F_RAINFALL,
    F_WET_BULB,
    F_FRESH_DENSITY,
    F_CLOUD_CORRECTION,
    F_SUN_CORRECTION,
    F_ALBEDO,
    F_DAY_OF_YEAR,
    F_YEAR,
) = range(16)

#: Diagnostics of a step, in the order of its columns: the keys of ``ebm_firn_model.OUTPUT_UNITS``.
OUTPUT = (
    "surface_temperature",
    "surface_albedo",
    "snow_depth",
    "snow_mass",
    "firn_depth",
    "firn_mass",
    "surface_height",
    "shortwave_net",
    "longwave_net",
    "sensible_heat_flux",
    "latent_heat_flux",
    "precipitation_heat_flux",
    "surface_accumulation_flux",
    "rainfall",
    "sublimation",
    "surface_melt_flux",
    "refreeze",
    "surface_runoff_flux",
    "climatic_mass_balance",
    "ice_supply",
    "aquifer_storage",
    "aquifer_drainage",
    "water_table_depth",
    "energy_residual",
    "mass_residual",
    "iterations",
)

#: Settings, in the order of the array :func:`pism_terra.glacier.ebm_firn_cells.pack_settings` makes.
SETTINGS = (
    "ice_albedo",
    "minimum_albedo",
    "firn_albedo",
    "roughness_length",
    "wind_height",
    "temperature_height",
    "new_layer_thickness",
    "minimum_layer_mass",
    "maximum_snow_layers",
    "maximum_firn_layers",
    "viscosity",
    "viscosity_temperature",
    "viscosity_density",
    "settling_rate",
    "settling_temperature",
    "settling_density",
    "settling_threshold",
    "wet_settling_factor",
    "firn_age",
    "firn_ice_density",
    "summer_end_day",
    "summer_end_window",
    "new_snow_threshold",
    "event_gap",
    "enthalpy_tolerance",
    "maximum_iterations",
    "transfer_iterations",
    "firn_aquifer",
    "aquifer_rate",
    "trace_snow_mass",
)
(
    S_ICE_ALBEDO,
    S_MINIMUM_ALBEDO,
    S_FIRN_ALBEDO,
    S_ROUGHNESS_LENGTH,
    S_WIND_HEIGHT,
    S_TEMPERATURE_HEIGHT,
    S_NEW_LAYER_THICKNESS,
    S_MINIMUM_LAYER_MASS,
    S_MAXIMUM_SNOW_LAYERS,
    S_MAXIMUM_FIRN_LAYERS,
    S_VISCOSITY,
    S_VISCOSITY_TEMPERATURE,
    S_VISCOSITY_DENSITY,
    S_SETTLING_RATE,
    S_SETTLING_TEMPERATURE,
    S_SETTLING_DENSITY,
    S_SETTLING_THRESHOLD,
    S_WET_SETTLING_FACTOR,
    S_FIRN_AGE,
    S_FIRN_ICE_DENSITY,
    S_SUMMER_END_DAY,
    S_SUMMER_END_WINDOW,
    S_NEW_SNOW_THRESHOLD,
    S_EVENT_GAP,
    S_ENTHALPY_TOLERANCE,
    S_MAXIMUM_ITERATIONS,
    S_TRANSFER_ITERATIONS,
    S_FIRN_AQUIFER,
    S_AQUIFER_RATE,
    S_TRACE_SNOW_MASS,
) = range(30)

#: Columns of ``counts``.
N_SNOW, N_FIRN, N_IN_EVENT, N_FIRN_YEAR, N_STEPS = range(5)

#: Columns of ``state``.
X_ALBEDO, X_SURFACE_TEMPERATURE, X_EVENT_ALBEDO, X_EVENT_MASS, X_EVENT_DEPTH, X_DRY_TIME, X_SURFACE_HEIGHT = range(7)

#: Slots a column needs beyond the most layers it may end a step with: a
#: snowfall adds a layer and the surface layer may be split before the
#: layers are merged down to their number.
SPARE_SLOTS = 2

# The constants of pism_terra.glacier.ebm_firn, as bare numbers.
C_ICE = 2117.27
C_WATER = 4188.0
L_FUSION = 333600.0
L_SUBLIMATION = 2844000.0
L_VAPORIZATION = 2510400.0
T_FREEZE = 273.15
RHO_WATER = 1000.0
RHO_ICE = 917.0
K_AIR = 0.023
K_ICE = 2.29
CP_AIR = 1004.0
EMISSIVITY = 0.99
SIGMA = 5.669e-08
GRAVITY = 9.80665
VON_KARMAN = 0.4
EPSILON = 0.622
MIN_WIND_SPEED = 0.1
ICE_GRAIN = 0.002796
EMPTY = 1e-09


@_jit
def _ice_of(enthalpy, mass):
    """
    Ice in a layer (eq. B11).

    Parameters
    ----------
    enthalpy : float
        Enthalpy of the layer, J m^-2.
    mass : float
        Its mass, kg m^-2.

    Returns
    -------
    float
        Ice, kg m^-2; the rest of the mass is liquid.
    """
    if enthalpy >= 0.0:
        return 0.0
    if enthalpy <= -mass * L_FUSION:
        return mass
    return -enthalpy / L_FUSION


@_jit
def _temperature_of(enthalpy, mass):
    """
    Temperature of a layer (eq. B13).

    Parameters
    ----------
    enthalpy : float
        Enthalpy of the layer, J m^-2.
    mass : float
        Its mass, kg m^-2.

    Returns
    -------
    float
        Temperature, K: the melting point unless the layer is frozen through.
    """
    if enthalpy <= -mass * L_FUSION and mass > 0.0:
        return T_FREEZE + (enthalpy + mass * L_FUSION) / (mass * C_ICE)
    return T_FREEZE


@_jit
def _saturation_humidity(temperature, pressure):
    """
    Specific humidity of saturated air, over ice below the melting point.

    Parameters
    ----------
    temperature : float
        Temperature, K.
    pressure : float
        Pressure, Pa.

    Returns
    -------
    float
        Specific humidity, kg kg^-1.
    """
    celsius = temperature - T_FREEZE
    if celsius < 0.0:
        vapour = 611.21 * np.exp(22.587 * celsius / (273.86 + celsius))
    else:
        vapour = 610.94 * np.exp(17.625 * celsius / (243.04 + celsius))
    return EPSILON * vapour / (pressure - (1.0 - EPSILON) * vapour)


@_jit
def _grain_diameter(dry_density):
    """
    Grain diameter of snow from its dry density (eq. 9).

    Parameters
    ----------
    dry_density : float
        Density, kg m^-3.

    Returns
    -------
    float
        Diameter, m.
    """
    if dry_density >= 400.0:
        return 0.002796
    return 0.00016 + 1.1e-13 * dry_density**4


@_jit
def _holding_capacity(ice_bulk_density):
    """
    Liquid water snow holds against gravity, as a part of its ice (eq. A11).

    Parameters
    ----------
    ice_bulk_density : float
        Ice per volume of the layer, kg m^-3.

    Returns
    -------
    float
        Part of the ice mass.
    """
    if ice_bulk_density >= 200.0:
        return 0.03
    return 0.03 + 0.07 * (200.0 - ice_bulk_density) / 200.0


@_jit
def _potential_infiltration(grain, ice_bulk_density):
    """
    Most water that can move down through snow (eq. A12).

    Parameters
    ----------
    grain : float
        Grain diameter, m.
    ice_bulk_density : float
        Ice per volume of the layer, kg m^-3.

    Returns
    -------
    float
        Rate, m s^-1.
    """
    return 421290.0 * grain**2 * np.exp(-0.0078 * ice_bulk_density)


@_jit
def _psi_stable(zeta):
    """
    Stability function of a stable surface layer.

    Parameters
    ----------
    zeta : float
        Height over the Obukhov length.

    Returns
    -------
    float
        The function, for momentum and heat alike.
    """
    z = max(zeta, 0.0)
    return -(0.7 * z + 0.75 * (z - 5.0 / 0.35) * np.exp(-0.35 * z) + 0.75 * 5.0 / 0.35)


@_jit
def _psi_momentum(zeta):
    """
    Stability function for momentum.

    Parameters
    ----------
    zeta : float
        Height over the Obukhov length.

    Returns
    -------
    float
        The function.
    """
    if zeta < 0.0:
        x = (1.0 - 16.0 * zeta) ** 0.25
        return 2.0 * np.log((1.0 + x) / 2.0) + np.log((1.0 + x**2) / 2.0) - 2.0 * np.arctan(x) + np.pi / 2.0
    return _psi_stable(zeta)


@_jit
def _psi_heat(zeta):
    """
    Stability function for heat.

    Parameters
    ----------
    zeta : float
        Height over the Obukhov length.

    Returns
    -------
    float
        The function.
    """
    if zeta < 0.0:
        x = (1.0 - 16.0 * zeta) ** 0.25
        return 2.0 * np.log((1.0 + x**2) / 2.0)
    return _psi_stable(zeta)


@_jit
def _transfer_coefficient(wind_speed, air_temperature, surface_temperature, pressure, z_m, z_h, z_0m, iterations):
    """
    Bulk transfer coefficient of heat and moisture (section 3.3).

    Parameters
    ----------
    wind_speed : float
        Wind speed, m s^-1.
    air_temperature, surface_temperature : float
        Temperatures, K.
    pressure : float
        Air pressure, Pa.
    z_m, z_h : float
        Heights of the wind and the temperature, m.
    z_0m : float
        Roughness length of momentum, m.
    iterations : int
        Iterations on the Obukhov length.

    Returns
    -------
    float
        The coefficient.
    """
    u = max(wind_speed, MIN_WIND_SPEED)
    difference = air_temperature - surface_temperature
    prandtl = 1.0 if difference >= 0.0 else 0.95
    viscosity = 1.328e-05 * (101300.0 / pressure) * (air_temperature / T_FREEZE) ** 1.754
    limit = 5.0 / z_m
    inverse_length = 0.0
    z_0h = 70.0 * viscosity * np.log(z_m / z_0m) / (VON_KARMAN * u)
    bracket_m = 0.5
    bracket_h = 0.5
    for _ in range(iterations + 1):
        bracket_m = max(
            np.log(z_m / z_0m) - _psi_momentum(z_m * inverse_length) + _psi_momentum(z_0m * inverse_length), 0.5
        )
        bracket_h = max(np.log(z_h / z_0h) - _psi_heat(z_h * inverse_length) + _psi_heat(z_0h * inverse_length), 0.5)
        friction_velocity = VON_KARMAN * u / bracket_m
        temperature_scale = VON_KARMAN * difference / (prandtl * bracket_h)
        damping = np.exp(-7.2 * np.sqrt(friction_velocity) * np.abs(temperature_scale) ** 0.25)
        z_0h = 70.0 * viscosity / friction_velocity * damping
        update = VON_KARMAN * GRAVITY * temperature_scale / (air_temperature * friction_velocity**2)
        inverse_length = min(max(0.5 * (inverse_length + update), -limit), limit)
    return VON_KARMAN**2 / (prandtl * bracket_m * bracket_h)


@_jit
def _evaluate(
    trial, start, mass, absorbed, conductance, layers, step, window, exchange, forcing, residual, temperature, slope
):
    """
    Residual of the energy balance for a trial enthalpy (eqs. B1-B3).

    Parameters
    ----------
    trial : numpy.ndarray
        Enthalpy of each layer, J m^-2.
    start : numpy.ndarray
        Enthalpy at the start of the step, J m^-2.
    mass : numpy.ndarray
        Mass of each layer, kg m^-2.
    absorbed : numpy.ndarray
        Shortwave radiation each layer absorbs, W m^-2.
    conductance : numpy.ndarray
        Heat flux between a layer and the one below per kelvin, W m^-2 K^-1.
    layers : int
        Number of layers.
    step : float
        Time step, s.
    window : float
        Mass over whose melting the latent heat changes, kg m^-2.
    exchange : float
        Air density times wind speed times transfer coefficient, kg m^-2 s^-1.
    forcing : numpy.ndarray
        The step's forcing.
    residual, temperature, slope : numpy.ndarray
        Filled with the residual, J m^-2, the temperature, K, and its
        derivative with respect to enthalpy.

    Returns
    -------
    tuple of float
        The longwave, sensible and latent heat fluxes, W m^-2, the latent
        heat used, J kg^-1, and the part of the derivative of the latent
        heat flux that comes from the latent heat changing.
    """
    for i in range(layers):
        if trial[i] <= -mass[i] * L_FUSION:
            temperature[i] = T_FREEZE + (trial[i] + mass[i] * L_FUSION) / (mass[i] * C_ICE)
            slope[i] = 1.0 / (mass[i] * C_ICE)
        else:
            temperature[i] = T_FREEZE
            slope[i] = 0.0
    # Keep a wild trial step finite; the line search turns it down.
    surface = min(max(temperature[0], 100.0), 400.0)
    melted = min(max((trial[0] + mass[0] * L_FUSION) / (window * L_FUSION), 0.0), 1.0)
    latent_heat = L_SUBLIMATION - (L_SUBLIMATION - L_VAPORIZATION) * melted
    latent_heat_slope = 0.0
    if 0.0 < melted < 1.0:
        latent_heat_slope = -(L_SUBLIMATION - L_VAPORIZATION) / (window * L_FUSION)
    deficit = forcing[F_HUMIDITY] - _saturation_humidity(surface, forcing[F_AIR_PRESSURE])
    longwave = EMISSIVITY * (forcing[F_LONGWAVE_DOWN] - SIGMA * surface**4)
    sensible = exchange * CP_AIR * (forcing[F_AIR_TEMPERATURE] - surface)
    latent = exchange * latent_heat * deficit
    for i in range(layers):
        flux = absorbed[i]
        if i == 0:
            flux += longwave + sensible + latent
        if i < layers - 1:
            flux -= conductance[i] * (temperature[i] - temperature[i + 1])
        if i > 0:
            flux += conductance[i - 1] * (temperature[i - 1] - temperature[i])
        residual[i] = trial[i] - start[i] - step * flux
    return longwave, sensible, latent, latent_heat, exchange * latent_heat_slope * deficit


@_jit
def _largest(values, count):
    """
    Largest magnitude among the first values of an array.

    Parameters
    ----------
    values : numpy.ndarray
        The values.
    count : int
        How many to look at.

    Returns
    -------
    float
        The largest magnitude; NaN if any is NaN.
    """
    worst = 0.0
    for i in range(count):
        magnitude = abs(values[i])
        if not magnitude <= worst:
            worst = magnitude
            if np.isnan(magnitude):
                return magnitude
    return worst


@_jit
def _solve_energy(
    enthalpy, mass, absorbed, conductance, layers, forcing, exchange, step, tolerance, maximum_iterations
):
    """
    Solve the implicit energy balance of a column for its enthalpy.

    Newton's method on the enthalpy of every layer, with the step halved
    while it does not reduce the largest residual; see
    :func:`pism_terra.glacier.ebm_firn_model._solve_energy`.

    Parameters
    ----------
    enthalpy : numpy.ndarray
        Enthalpy of each layer, J m^-2; replaced by that at the end of the step.
    mass : numpy.ndarray
        Mass of each layer, kg m^-2.
    absorbed : numpy.ndarray
        Shortwave radiation each layer absorbs, W m^-2.
    conductance : numpy.ndarray
        Heat flux between a layer and the one below per kelvin, W m^-2 K^-1.
    layers : int
        Number of layers.
    forcing : numpy.ndarray
        The step's forcing.
    exchange : float
        Air density times wind speed times transfer coefficient, kg m^-2 s^-1.
    step : float
        Time step, s.
    tolerance : float
        Largest residual to stop at, J m^-2.
    maximum_iterations : int
        Most iterations.

    Returns
    -------
    tuple of float
        The longwave, sensible and latent heat fluxes, W m^-2; the latent
        heat used, J kg^-1; and the iterations taken, negative if they did
        not converge.
    """
    pressure = forcing[F_AIR_PRESSURE]
    vapour = step * exchange * abs(forcing[F_HUMIDITY] - _saturation_humidity(T_FREEZE, pressure))
    window = max(mass[0], 2.0 * vapour)

    current = enthalpy[:layers].copy()
    start = enthalpy[:layers].copy()
    residual = np.empty(layers)
    temperature = np.empty(layers)
    slope = np.empty(layers)
    trial = np.empty(layers)
    trial_residual = np.empty(layers)
    trial_temperature = np.empty(layers)
    trial_slope = np.empty(layers)
    change = np.empty(layers)
    diagonal = np.empty(layers)
    upper = np.empty(layers)
    right = np.empty(layers)

    fluxes = _evaluate(
        current,
        start,
        mass,
        absorbed,
        conductance,
        layers,
        step,
        window,
        exchange,
        forcing,
        residual,
        temperature,
        slope,
    )
    iterations = -maximum_iterations
    for iteration in range(maximum_iterations + 1):
        worst = _largest(residual, layers)
        if worst < tolerance:
            iterations = iteration
            break
        if iteration == maximum_iterations:
            break
        surface = temperature[0]
        humidity_slope = (
            _saturation_humidity(surface + 0.01, pressure) - _saturation_humidity(surface - 0.01, pressure)
        ) / 0.02
        surface_slope = -(
            4.0 * EMISSIVITY * SIGMA * surface**3 + exchange * CP_AIR + exchange * fluxes[3] * humidity_slope
        )
        # The tridiagonal system, solved as it is set up (Thomas algorithm).
        for i in range(layers):
            flux_slope = surface_slope if i == 0 else 0.0
            if i < layers - 1:
                flux_slope -= conductance[i]
            if i > 0:
                flux_slope -= conductance[i - 1]
            pivot = 1.0 - step * flux_slope * slope[i]
            if i == 0:
                pivot -= step * fluxes[4]
            value = -residual[i]
            if i > 0:
                lower = -step * conductance[i - 1] * slope[i - 1]
                factor = lower / diagonal[i - 1]
                pivot -= factor * upper[i - 1]
                value -= factor * right[i - 1]
            diagonal[i] = pivot
            right[i] = value
            upper[i] = -step * conductance[i] * slope[i + 1] if i < layers - 1 else 0.0
        change[layers - 1] = right[layers - 1] / diagonal[layers - 1]
        for i in range(layers - 2, -1, -1):
            change[i] = (right[i] - upper[i] * change[i + 1]) / diagonal[i]
        # Temperature has a kink in enthalpy where a layer starts to melt, so
        # a full Newton step taken from one side can overshoot on the other.
        scale = 1.0
        for _ in range(30):
            for i in range(layers):
                trial[i] = current[i] + scale * change[i]
            fluxes = _evaluate(
                trial,
                start,
                mass,
                absorbed,
                conductance,
                layers,
                step,
                window,
                exchange,
                forcing,
                trial_residual,
                trial_temperature,
                trial_slope,
            )
            if _largest(trial_residual, layers) < worst:
                break
            scale *= 0.5
        for i in range(layers):
            current[i] = current[i] + scale * change[i]
            residual[i] = trial_residual[i]
            temperature[i] = trial_temperature[i]
            slope[i] = trial_slope[i]
    for i in range(layers):
        enthalpy[i] = current[i]
    return fluxes[0], fluxes[1], fluxes[2], fluxes[3], iterations


@_jit
def _remove(enthalpy, mass, thickness, age, layers, index):
    """
    Take a layer out of the arrays.

    Parameters
    ----------
    enthalpy, mass, thickness, age : numpy.ndarray
        The layers of a column, changed in place.
    layers : int
        Number of layers before.
    index : int
        Index of the layer.
    """
    for i in range(index, layers - 1):
        enthalpy[i] = enthalpy[i + 1]
        mass[i] = mass[i + 1]
        thickness[i] = thickness[i + 1]
        age[i] = age[i + 1]


@_jit
def _merge(enthalpy, mass, thickness, age, layers, upper):
    """
    Merge a layer with the one below it.

    Parameters
    ----------
    enthalpy, mass, thickness, age : numpy.ndarray
        The layers of a column, changed in place.
    layers : int
        Number of layers before.
    upper : int
        Index of the upper of the two layers.
    """
    total = mass[upper] + mass[upper + 1]
    if total > 0.0:
        age[upper + 1] = (age[upper] * mass[upper] + age[upper + 1] * mass[upper + 1]) / total
    enthalpy[upper + 1] += enthalpy[upper]
    mass[upper + 1] += mass[upper]
    thickness[upper + 1] += thickness[upper]
    _remove(enthalpy, mass, thickness, age, layers, upper)


@_jit
def _insert(enthalpy, mass, thickness, age, layers):
    """
    Make room for a layer at the surface.

    Parameters
    ----------
    enthalpy, mass, thickness, age : numpy.ndarray
        The layers of a column, changed in place; the first is left as it was.
    layers : int
        Number of layers before.
    """
    for i in range(layers, 0, -1):
        enthalpy[i] = enthalpy[i - 1]
        mass[i] = mass[i - 1]
        thickness[i] = thickness[i - 1]
        age[i] = age[i - 1]


@_jit
def _interpolate(x, known_x, known_y, count):
    """
    Interpolate linearly, as ``numpy.interp`` does.

    Parameters
    ----------
    x : float
        Where to interpolate.
    known_x, known_y : numpy.ndarray
        The points, ``known_x`` increasing.
    count : int
        Number of points.

    Returns
    -------
    float
        The value at ``x``; that of the nearest end outside the points.
    """
    if x <= known_x[0]:
        return known_y[0]
    if x >= known_x[count - 1]:
        return known_y[count - 1]
    low = 0
    high = count - 1
    while high - low > 1:
        middle = (low + high) // 2
        if known_x[middle] <= x:
            low = middle
        else:
            high = middle
    span = known_x[high] - known_x[low]
    if span <= 0.0:
        return known_y[low]
    return known_y[low] + (known_y[high] - known_y[low]) * (x - known_x[low]) / span


@_jit
def _regrid_ice(enthalpy, mass, first, layers, ice_thickness):
    """
    Put the ice back on its fixed layers, conserving mass and enthalpy.

    Parameters
    ----------
    enthalpy, mass : numpy.ndarray
        The layers of a column; the ice layers are replaced.
    first : int
        Index of the first ice layer.
    layers : int
        Number of layers before.
    ice_thickness : numpy.ndarray
        The fixed layer thicknesses, m.

    Returns
    -------
    tuple of float
        The mass, kg m^-2, and enthalpy, J m^-2, added at the bottom
        (negative when cut off).
    """
    fixed = len(ice_thickness)
    points = layers - first + 2
    depth = np.zeros(points)
    cumulative_mass = np.zeros(points)
    cumulative_enthalpy = np.zeros(points)
    count = 1
    mass_before = 0.0
    enthalpy_before = 0.0
    specific = 0.0
    for i in range(first, layers):
        mass_before += mass[i]
        enthalpy_before += enthalpy[i]
        if mass[i] > EMPTY:
            depth[count] = depth[count - 1] + mass[i] / RHO_ICE
            cumulative_mass[count] = cumulative_mass[count - 1] + mass[i]
            cumulative_enthalpy[count] = cumulative_enthalpy[count - 1] + enthalpy[i]
            specific = enthalpy[i] / mass[i]
            count += 1
    total = 0.0
    for i in range(fixed):
        total += ice_thickness[i]
    if depth[count - 1] < total:
        added = (total - depth[count - 1]) * RHO_ICE
        depth[count] = total
        cumulative_mass[count] = cumulative_mass[count - 1] + added
        cumulative_enthalpy[count] = cumulative_enthalpy[count - 1] + added * specific
        count += 1
    edge = 0.0
    mass_above = _interpolate(0.0, depth, cumulative_mass, count)
    enthalpy_above = _interpolate(0.0, depth, cumulative_enthalpy, count)
    mass_after = 0.0
    enthalpy_after = 0.0
    for i in range(fixed):
        edge = total if i == fixed - 1 else edge + ice_thickness[i]
        mass_below = _interpolate(edge, depth, cumulative_mass, count)
        enthalpy_below = _interpolate(edge, depth, cumulative_enthalpy, count)
        mass[first + i] = mass_below - mass_above
        enthalpy[first + i] = enthalpy_below - enthalpy_above
        mass_after += mass[first + i]
        enthalpy_after += enthalpy[first + i]
        mass_above = mass_below
        enthalpy_above = enthalpy_below
    return mass_after - mass_before, enthalpy_after - enthalpy_before


@_jit
def _aquifer(enthalpy, mass, thickness, porous, squeeze, squeezed, rate, step):
    """
    Let water collect in the firn on the ice, and drain sideways.

    See :func:`pism_terra.glacier.ebm_firn_model._aquifer`.

    Parameters
    ----------
    enthalpy, mass, thickness : numpy.ndarray
        The layers of a column; mass and thickness are changed in place.
    porous : int
        Number of snow and firn layers.
    squeeze : numpy.ndarray
        Part of its thickness each layer is left with by compaction.
    squeezed : int
        For how many layers ``squeeze`` holds.
    rate : float
        Part of the saturated thickness that drains per time, s^-1.
    step : float
        Time step, s.

    Returns
    -------
    tuple of float
        The water that ran off at the surface and the water drained
        sideways, kg m^-2; the water left in the aquifer, kg m^-2; and the
        depth of the water table below the surface, m, NaN without one.
    """
    ice = np.empty(porous)
    liquid = np.empty(porous)
    pores = np.empty(porous)
    free = np.empty(porous)
    filled = np.empty(porous)
    count = min(squeezed, porous)
    for i in range(porous):
        ice[i] = _ice_of(enthalpy[i], mass[i])
        liquid[i] = mass[i] - ice[i]
        if i < count:
            kept = min(liquid[i], _holding_capacity(ice[i] / thickness[i]) * ice[i])
            thickness[i] = max(thickness[i] * squeeze[i], ice[i] / RHO_ICE + kept / RHO_WATER)
        pores[i] = max(RHO_WATER * (thickness[i] - ice[i] / RHO_ICE), 0.0)
    surplus = 0.0
    for i in range(porous - 1, -1, -1):
        liquid[i] += surplus
        surplus = max(liquid[i] - pores[i], 0.0)
        liquid[i] -= surplus
    overflow = surplus

    total = 0.0
    for i in range(porous):
        held = min(_holding_capacity(ice[i] / thickness[i]) * ice[i], pores[i])
        free[i] = max(liquid[i] - held, 0.0)
        room = pores[i] - held
        # A layer without room for free water is as good as full.
        filled[i] = free[i] / max(room, EMPTY) if room > EMPTY else 1.0
        total += thickness[i]
    saturated = 0.0
    top = porous
    for i in range(porous - 1, -1, -1):
        if filled[i] <= 0.0:
            break
        saturated += filled[i] * thickness[i]
        top = i
        if filled[i] < 1.0 - 1e-9:
            break
    storage = 0.0
    for i in range(top, porous):
        storage += free[i]
    drainage = min(RHO_WATER * rate * saturated * step, storage)
    left = drainage
    for i in range(top, porous):
        taken = min(left, free[i])
        liquid[i] -= taken
        left -= taken
        if left <= 0.0:
            break
    for i in range(porous):
        mass[i] = ice[i] + liquid[i]
    water_table = np.nan
    if saturated > 0.0:
        water_table = max(total - saturated, 0.0)
    return overflow, drainage, storage - drainage, water_table


@_jit
def step_cell(enthalpy, mass, thickness, age, counts, state, recent, forcing, step, settings, ice_thickness, output):
    """
    Advance one column by one time step, in place.

    The statements are those of
    :func:`pism_terra.glacier.ebm_firn_model.step_column`, which has the
    references to the paper.

    Parameters
    ----------
    enthalpy, mass, thickness, age : numpy.ndarray
        The layers of the column, from the surface down, with spare slots.
    counts : numpy.ndarray
        The column's integers, by the ``N_`` indices.
    state : numpy.ndarray
        The column's numbers, by the ``X_`` indices.
    recent : numpy.ndarray
        Snowfall of the latest steps, kg m^-2, as a ring.
    forcing : numpy.ndarray
        The step's forcing, in the order of :data:`FORCING`.
    step : float
        Time step, s.
    settings : numpy.ndarray
        The settings, in the order of :data:`SETTINGS`.
    ice_thickness : numpy.ndarray
        Thicknesses of the ice layers, m.
    output : numpy.ndarray
        Filled with the step's diagnostics, in the order of :data:`OUTPUT`.
    """
    fixed = len(ice_thickness)
    snow_layers = counts[N_SNOW]
    firn_layers = counts[N_FIRN]
    porous = snow_layers + firn_layers
    layers = porous + fixed
    slots = len(mass)
    aquifer_on = settings[S_FIRN_AQUIFER] > 0.0
    new_layer = settings[S_NEW_LAYER_THICKNESS]
    minimum_mass = settings[S_MINIMUM_LAYER_MASS]

    enthalpy_start = 0.0
    mass_start = 0.0
    for i in range(layers):
        enthalpy_start += enthalpy[i]
        mass_start += mass[i]
    cover_start = 0.0
    for i in range(porous):
        cover_start += thickness[i]
        age[i] += step
    had_snow = snow_layers > 0

    # Precipitation joins the surface layer or starts a new one.
    snow = forcing[F_SNOWFALL] * step
    rain = forcing[F_RAINFALL] * step
    snow_enthalpy = snow * (C_ICE * (min(forcing[F_WET_BULB], T_FREEZE) - T_FREEZE) - L_FUSION)
    rain_enthalpy = rain * C_WATER * (max(forcing[F_WET_BULB], T_FREEZE) - T_FREEZE)
    snow_depth = snow / forcing[F_FRESH_DENSITY] if snow > 0.0 else 0.0
    ice_before = np.empty(slots)
    for i in range(layers):
        ice_before[i] = _ice_of(enthalpy[i], mass[i])
    if snow > 0.0:
        thick = snow_layers > 0 and thickness[0] > new_layer
        if snow_layers == 0 and snow < settings[S_TRACE_SNOW_MASS]:
            enthalpy[0] += snow_enthalpy
            mass[0] += snow
            ice_before[0] += snow
        elif snow_layers == 0 or (thick and snow >= minimum_mass):
            _insert(enthalpy, mass, thickness, age, layers)
            for i in range(layers, 0, -1):
                ice_before[i] = ice_before[i - 1]
            enthalpy[0] = snow_enthalpy
            mass[0] = snow
            thickness[0] = snow_depth
            age[0] = 0.0
            ice_before[0] = snow
            snow_layers += 1
            porous += 1
            layers += 1
        else:
            age[0] *= mass[0] / (mass[0] + snow)
            enthalpy[0] += snow_enthalpy
            mass[0] += snow
            thickness[0] += snow_depth
            ice_before[0] += snow
    if rain > 0.0:
        enthalpy[0] += rain_enthalpy
        mass[0] += rain

    ice = np.empty(layers)
    liquid = np.empty(layers)
    temperature = np.empty(layers)
    for i in range(layers):
        ice[i] = _ice_of(enthalpy[i], mass[i])
        liquid[i] = mass[i] - ice[i]
        temperature[i] = _temperature_of(enthalpy[i], mass[i])
    underlying = settings[S_FIRN_ALBEDO] if firn_layers > 0 else settings[S_ICE_ALBEDO]

    # Snow and firn compact under metamorphism and their own weight.
    squeeze = np.empty(porous)
    squeezed = porous
    above = 0.0
    for i in range(porous):
        above += mass[i]
        load = GRAVITY * (above - 0.5 * mass[i])
        # The water of an aquifer does not stiffen the firn; see ebm_firn_model.
        water = liquid[i]
        if aquifer_on and firn_layers > 0:
            water = min(water, _holding_capacity(ice[i] / thickness[i]) * ice[i])
        settling = np.exp(
            -settings[S_SETTLING_DENSITY] * max(ice[i] / thickness[i] - settings[S_SETTLING_THRESHOLD], 0.0)
        )
        wet = settings[S_WET_SETTLING_FACTOR] if liquid[i] / thickness[i] > 0.0 else 1.0
        rate = (
            -settings[S_SETTLING_RATE]
            * settling
            * wet
            * np.exp(settings[S_SETTLING_TEMPERATURE] * (temperature[i] - T_FREEZE))
        )
        viscosity = settings[S_VISCOSITY] * np.exp(
            settings[S_VISCOSITY_TEMPERATURE] * (T_FREEZE - temperature[i])
            + settings[S_VISCOSITY_DENSITY] * (ice[i] + water) / thickness[i]
        )
        rate += -load / viscosity
        compacted = max(thickness[i] * np.exp(rate * step), ice[i] / RHO_ICE + water / RHO_WATER)
        thickness[i] = max(compacted, ice[i] / RHO_ICE + liquid[i] / RHO_WATER)
        squeeze[i] = compacted / thickness[i]

    # Albedo.
    melting = liquid[0] > 0.0 or temperature[0] >= T_FREEZE
    basic = state[X_ALBEDO]
    if snow > 0.0:
        if counts[N_IN_EVENT] == 0:
            counts[N_IN_EVENT] = 1
            state[X_EVENT_ALBEDO] = basic if had_snow else underlying
            state[X_EVENT_MASS] = 0.0
            state[X_EVENT_DEPTH] = 0.0
        state[X_EVENT_MASS] += snow
        state[X_EVENT_DEPTH] += snow_depth
        state[X_DRY_TIME] = 0.0
        before = state[X_EVENT_ALBEDO]
        grain = _grain_diameter(forcing[F_FRESH_DENSITY])
        fresh = 0.61 + 0.21 * np.exp(-grain / 0.001069)
        exponent = -0.91 * np.exp(-grain / 0.000106) - 0.03
        optical = (2.4 * np.exp(-grain / 0.000116) + 0.33) * max(state[X_EVENT_MASS], 0.0) ** (1.0 + exponent)
        new = fresh * (1.0 - np.exp(-optical)) + before * np.exp(-2.0 * optical)
        weight = min(max((snow / (snow + rain) - 0.5) / 0.5, 0.0), 1.0)
        covered = before + (new - before) * weight
        depth = max(state[X_EVENT_DEPTH], 0.0)
        cover = depth / (depth + 0.02)
        basic = covered * cover + before * (1.0 - cover)
    else:
        state[X_DRY_TIME] += step
        if state[X_DRY_TIME] > settings[S_EVENT_GAP]:
            counts[N_IN_EVENT] = 0
        if snow_layers > 0:
            lowest = settings[S_MINIMUM_ALBEDO]
            days = step / 86400.0
            if melting:
                basic = lowest + (basic - lowest) * np.exp(-0.24 * days)
            else:
                basic = max(basic - 0.008 * days, lowest)
    if snow_layers == 0:
        basic = underlying
        counts[N_IN_EVENT] = 0
    state[X_ALBEDO] = basic
    albedo = min(max(basic + forcing[F_CLOUD_CORRECTION] + forcing[F_SUN_CORRECTION], 0.0), 1.0)
    # A measured albedo replaces the modelled one in the energy balance.
    if np.isfinite(forcing[F_ALBEDO]):
        albedo = forcing[F_ALBEDO]

    # Turbulent exchange, with the surface temperature of the start of the step.
    coefficient = _transfer_coefficient(
        forcing[F_WIND_SPEED],
        forcing[F_AIR_TEMPERATURE],
        temperature[0],
        forcing[F_AIR_PRESSURE],
        settings[S_WIND_HEIGHT],
        settings[S_TEMPERATURE_HEIGHT],
        settings[S_ROUGHNESS_LENGTH],
        int(settings[S_TRANSFER_ITERATIONS]),
    )
    exchange = forcing[F_AIR_DENSITY] * max(forcing[F_WIND_SPEED], MIN_WIND_SPEED) * coefficient

    # Shortwave radiation each layer absorbs, and the conduction between neighbours.
    shortwave_net = (1.0 - albedo) * forcing[F_SHORTWAVE_DOWN]
    absorbed = np.empty(layers)
    conductivity = np.empty(layers)
    conductance = np.empty(layers)
    passing = shortwave_net
    hectopascal = forcing[F_AIR_PRESSURE] / 100.0
    for i in range(layers):
        grain = ICE_GRAIN
        if i < porous:
            dry_density = ice[i] / thickness[i]
            if dry_density > 0.0:
                grain = _grain_diameter(max(dry_density, 1e-6))
            density = mass[i] / thickness[i]
            conduction = K_AIR + (7.75e-05 * density + 1.105e-06 * density**2) * (K_ICE - K_AIR)
            cold = min(temperature[i], T_FREEZE)
            conductivity[i] = conduction + (-0.06023 - 2.5425 / (cold - 289.99)) * 1000.0 / hectopascal
        else:
            conductivity[i] = K_ICE
        transmission = np.exp(-0.003795 * mass[i] / np.sqrt(grain))
        if i == 0:
            transmission *= np.exp(-0.8)
        absorbed[i] = passing - passing * transmission
        passing = passing * transmission
    for i in range(layers - 1):
        conductance[i] = (
            2.0
            * conductivity[i]
            * conductivity[i + 1]
            / (conductivity[i] * thickness[i + 1] + conductivity[i + 1] * thickness[i])
        )

    longwave, sensible, latent, latent_heat, iterations = _solve_energy(
        enthalpy,
        mass,
        absorbed,
        conductance,
        layers,
        forcing,
        exchange,
        step,
        settings[S_ENTHALPY_TOLERANCE],
        int(settings[S_MAXIMUM_ITERATIONS]),
    )

    # Melt and refreezing, and the thinning of snow that melts.
    melt = 0.0
    refreeze = 0.0
    for i in range(layers):
        after = _ice_of(enthalpy[i], mass[i])
        melt += max(ice_before[i] - after, 0.0)
        refreeze += max(after - ice_before[i], 0.0)
        if i < porous:
            ratio = 1.0
            if after < ice[i] and ice[i] / thickness[i] < 250.0:
                ratio = after / max(ice[i], EMPTY)
            thickness[i] = max(thickness[i] * ratio, after / RHO_ICE + (mass[i] - after) / RHO_WATER)

    # Sublimation and deposition.
    sublimed = min(-latent / latent_heat * step, 0.9 * mass[0])
    mass[0] -= sublimed
    sublimation_enthalpy = sublimed * (latent_heat - L_VAPORIZATION)
    enthalpy[0] += sublimation_enthalpy

    # Firn that has reached the density of ice is ice from here on.
    while firn_layers > 0:
        last = porous - 1
        if _ice_of(enthalpy[last], mass[last]) < settings[S_FIRN_ICE_DENSITY] * thickness[last]:
            break
        firn_layers -= 1
        porous -= 1

    # Liquid water: infiltration and runoff, from the top down.
    runoff = 0.0
    heat_lost = 0.0
    aquifer = aquifer_on and firn_layers > 0
    drainage = 0.0
    storage = 0.0
    water_table = np.nan
    for i in range(layers):
        if enthalpy[i] > 0.0:
            if i + 1 < layers:
                enthalpy[i + 1] += enthalpy[i]
            else:
                heat_lost += enthalpy[i]
            enthalpy[i] = 0.0
        if mass[i] <= 0.0:
            continue
        layer_ice = _ice_of(enthalpy[i], mass[i])
        layer_liquid = mass[i] - layer_ice
        if i >= porous:
            # Ice holds no liquid water: it goes to the aquifer on top of it, or runs off.
            if aquifer:
                mass[porous - 1] += layer_liquid
            else:
                runoff += layer_liquid
            mass[i] -= layer_liquid
            continue
        bulk = layer_ice / thickness[i]
        excess = layer_liquid - _holding_capacity(bulk) * layer_ice
        if excess <= 0.0:
            continue
        grain = _grain_diameter(bulk) if bulk > 0.0 else ICE_GRAIN
        potential = _potential_infiltration(grain, bulk) * RHO_WATER * step
        if aquifer:
            if i + 1 < porous:
                flow = min(excess, potential)
                mass[i] -= flow
                mass[i + 1] += flow
            continue
        infiltration = 0.0
        if i + 1 < porous:
            below_ice = _ice_of(enthalpy[i + 1], mass[i + 1])
            capacity = _holding_capacity(below_ice / thickness[i + 1]) * below_ice
            infiltration = max(min(excess, capacity - (mass[i + 1] - below_ice), potential), 0.0)
            mass[i + 1] += infiltration
        mass[i] -= excess
        runoff += excess - infiltration
    if aquifer:
        overflow, drainage, storage, water_table = _aquifer(
            enthalpy, mass, thickness, porous, squeeze, squeezed, settings[S_AQUIFER_RATE], step
        )
        runoff += overflow + drainage

    # The accumulation season starts once enough snow has fallen within a few
    # days late in the year: the snow of the season before becomes firn.
    recent[counts[N_STEPS] % len(recent)] = snow
    counts[N_STEPS] += 1
    fallen = 0.0
    for amount in recent:
        fallen += amount
    since = (forcing[F_DAY_OF_YEAR] - settings[S_SUMMER_END_DAY]) * 86400.0
    year = int(forcing[F_YEAR])
    if (
        counts[N_FIRN_YEAR] != year
        and 0.0 <= since <= settings[S_SUMMER_END_WINDOW]
        and fallen >= settings[S_NEW_SNOW_THRESHOLD]
    ):
        counts[N_FIRN_YEAR] = year
        old = 0
        while old < snow_layers and age[snow_layers - 1 - old] >= settings[S_FIRN_AGE]:
            old += 1
        if old > 0:
            for _ in range(old - 1):
                _merge(enthalpy, mass, thickness, age, layers, snow_layers - 2)
                snow_layers -= 1
                layers -= 1
            snow_layers -= 1
            firn_layers += 1
    porous = snow_layers + firn_layers

    # Tidy up: empty layers go, and those too light or too many are merged.
    # A lone snow layer too light to be a layer goes too.
    index = 0
    while index < porous:
        if mass[index] <= EMPTY or (index == 0 and snow_layers == 1 and mass[0] < settings[S_TRACE_SNOW_MASS]):
            enthalpy[index + 1] += enthalpy[index]
            mass[index + 1] += mass[index]
            _remove(enthalpy, mass, thickness, age, layers, index)
            if index < snow_layers:
                snow_layers -= 1
            else:
                firn_layers -= 1
            porous -= 1
            layers -= 1
        else:
            index += 1
    index = 0
    while snow_layers > 1 and index < snow_layers:
        if mass[index] < minimum_mass:
            _merge(enthalpy, mass, thickness, age, layers, index if index < snow_layers - 1 else index - 1)
            snow_layers -= 1
            layers -= 1
        else:
            index += 1
    porous = snow_layers + firn_layers
    index = snow_layers
    while firn_layers > 1 and index < porous:
        if mass[index] < minimum_mass:
            _merge(enthalpy, mass, thickness, age, layers, index if index < porous - 1 else index - 1)
            firn_layers -= 1
            porous -= 1
            layers -= 1
        else:
            index += 1
    # The surface layer is kept thin: one grown past twice the new-layer thickness is split in two.
    if snow_layers > 0 and thickness[0] > 2.0 * new_layer and mass[0] > 2.0 * minimum_mass:
        share = new_layer / thickness[0]
        _insert(enthalpy, mass, thickness, age, layers)
        enthalpy[0] = share * enthalpy[1]
        mass[0] = share * mass[1]
        thickness[0] = share * thickness[1]
        enthalpy[1] *= 1.0 - share
        mass[1] *= 1.0 - share
        thickness[1] *= 1.0 - share
        snow_layers += 1
        layers += 1
    most_snow = int(settings[S_MAXIMUM_SNOW_LAYERS])
    while snow_layers > most_snow and snow_layers > 2:
        # Leave the surface layer alone; merge the thinnest pair below it.
        thinnest = 1
        for i in range(2, snow_layers - 1):
            if thickness[i] + thickness[i + 1] < thickness[thinnest] + thickness[thinnest + 1]:
                thinnest = i
        _merge(enthalpy, mass, thickness, age, layers, thinnest)
        snow_layers -= 1
        layers -= 1
    most_firn = max(int(settings[S_MAXIMUM_FIRN_LAYERS]), 1)
    while firn_layers > most_firn:
        thinnest = snow_layers
        for i in range(snow_layers + 1, snow_layers + firn_layers - 1):
            if thickness[i] + thickness[i + 1] < thickness[thinnest] + thickness[thinnest + 1]:
                thinnest = i
        _merge(enthalpy, mass, thickness, age, layers, thinnest)
        firn_layers -= 1
        layers -= 1
    porous = snow_layers + firn_layers

    # No layer thinner than its ice and water, and the ice back on its layers.
    cover = 0.0
    for i in range(porous):
        layer_ice = _ice_of(enthalpy[i], mass[i])
        thickness[i] = max(thickness[i], layer_ice / RHO_ICE + (mass[i] - layer_ice) / RHO_WATER)
        cover += thickness[i]
    supply, supply_enthalpy = _regrid_ice(enthalpy, mass, porous, layers, ice_thickness)
    layers = porous + fixed
    for i in range(fixed):
        thickness[porous + i] = ice_thickness[i]
    surface_temperature = _temperature_of(enthalpy[0], mass[0])
    # The ice keeps its depth, so what it lost at the top is what was added below.
    state[X_SURFACE_HEIGHT] += cover - cover_start - supply / RHO_ICE
    state[X_SURFACE_TEMPERATURE] = surface_temperature
    counts[N_SNOW] = snow_layers
    counts[N_FIRN] = firn_layers

    snow_thickness = 0.0
    snow_mass = 0.0
    firn_thickness = 0.0
    firn_mass = 0.0
    enthalpy_end = 0.0
    mass_end = 0.0
    for i in range(layers):
        enthalpy_end += enthalpy[i]
        mass_end += mass[i]
        if i < snow_layers:
            snow_thickness += thickness[i]
            snow_mass += mass[i]
        elif i < porous:
            firn_thickness += thickness[i]
            firn_mass += mass[i]
    absorbed_total = shortwave_net - passing
    energy_in = (
        step * (absorbed_total + longwave + sensible + latent)
        + snow_enthalpy
        + rain_enthalpy
        + sublimation_enthalpy
        + supply_enthalpy
        - heat_lost
    )
    mass_in = snow + rain - sublimed - runoff + supply
    output[0] = surface_temperature
    output[1] = albedo
    output[2] = snow_thickness
    output[3] = snow_mass
    output[4] = firn_thickness
    output[5] = firn_mass
    output[6] = state[X_SURFACE_HEIGHT]
    output[7] = absorbed_total
    output[8] = longwave
    output[9] = sensible
    output[10] = latent
    output[11] = (snow_enthalpy + rain_enthalpy) / step
    output[12] = snow / step
    output[13] = rain / step
    output[14] = sublimed / step
    output[15] = melt / step
    output[16] = refreeze / step
    output[17] = runoff / step
    output[18] = (snow + rain - sublimed - runoff) / step
    output[19] = supply / step
    output[20] = storage
    output[21] = drainage / step
    output[22] = water_table
    output[23] = enthalpy_end - enthalpy_start - energy_in
    output[24] = mass_end - mass_start - mass_in
    output[25] = iterations


@njit(parallel=True, cache=True, error_model="numpy")
def step_cells(enthalpy, mass, thickness, age, counts, state, recent, forcing, step, settings, ice_thickness, output):
    """
    Advance every column by one time step, in place and in parallel.

    Parameters
    ----------
    enthalpy, mass, thickness, age : numpy.ndarray
        The layers of each column, ``(cells, slots)``.
    counts : numpy.ndarray
        ``(cells, 5)`` integers, by the ``N_`` indices.
    state : numpy.ndarray
        ``(cells, 7)`` numbers, by the ``X_`` indices.
    recent : numpy.ndarray
        ``(cells, steps)``: snowfall of the latest steps, kg m^-2.
    forcing : numpy.ndarray
        ``(cells, len(FORCING))``: the step's forcing.
    step : float
        Time step, s.
    settings : numpy.ndarray
        The settings, in the order of :data:`SETTINGS`.
    ice_thickness : numpy.ndarray
        Thicknesses of the ice layers, m.
    output : numpy.ndarray
        ``(cells, len(OUTPUT))``: filled with the step's diagnostics.
    """
    for cell in prange(enthalpy.shape[0]):  # pylint: disable=not-an-iterable
        step_cell(
            enthalpy[cell],
            mass[cell],
            thickness[cell],
            age[cell],
            counts[cell],
            state[cell],
            recent[cell],
            forcing[cell],
            step,
            settings,
            ice_thickness,
            output[cell],
        )
