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
EBM-Firn on every ice cell of a glacier's grid, forced with daily CARRA2.

:func:`run_distributed` takes a cut-out of
:mod:`pism_terra.glacier.ebm_firn_carra2` and a grid with a surface elevation
and an ice thickness, such as a boot file of ``pism-glacier-stage``, and
runs the model on every cell that carries ice. A day at a time it

1. interpolates the day's CARRA2 to the cells and moves it to the grid's
   surface (:func:`pism_terra.glacier.ebm_firn_regrid.regrid_to_cells`);
2. spreads the day over the steps and works out what the model needs from
   it (:func:`hourly_rows`), by the rules of
   :func:`pism_terra.glacier.ebm_firn_forcing.daily_forcing` and
   :func:`pism_terra.glacier.ebm_firn_model.prepare_forcing`, so a cell gets
   what a stake at its place would;
3. advances every column through the day's steps with the compiled kernel
   (:mod:`pism_terra.glacier.ebm_firn_kernel`);
4. keeps the day's means of the diagnostics, on the grid.

The fields carry the model's names, which are PISM's where PISM has the
quantity (``climatic_mass_balance``, ``surface_melt_flux``,
``surface_runoff_flux``, ``surface_accumulation_flux``, ``surface_albedo``).
Mass fluxes are saved per year, as PISM writes them (kg m^-2 year^-1;
:func:`pism_terra.glacier.ebm_firn_model.saved_units`), not per second. An
output whose name ends in ``.nc`` is written as compressed NetCDF.

The means go to a Zarr store along ``time``, ``y`` and ``x``, a block of
days at a time, so neither the hourly forcing nor the hourly output of the
whole run is ever held: a day of hourly forcing for the 88,621 ice cells
of the Gulkana complex is 270 MB.

Without a spin-up every column starts as
:func:`pism_terra.glacier.ebm_firn_model.initialize` makes it, at the mean air
temperature of the run where that is below freezing: no firn, and no snow
unless the parameters say so. With one (:func:`spin_up_bands`) the cells
are sorted into bands of elevation, one column per band is run through a
reference period of the cut-out over and over until its firn and the
temperature of its ice are steady, as
:func:`pism_terra.glacier.ebm_firn_model.spin_up` does at a stake, and every
cell starts from the column of its band. A spin-up of every cell would
cost the run itself once per loop and year; the bands cost next to nothing.

The sun is that of a flat, open surface: slope, aspect and shading do not
enter.

Run it with ``scripts/ebm_firn_distributed.py``.
"""

from __future__ import annotations

import argparse
import shutil
import time as clock
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pint
import rioxarray  # noqa: F401  # pylint: disable=unused-import
import xarray as xr
import zarr
from pyproj import Transformer
from tqdm.auto import tqdm

from pism_terra.glacier import ebm_firn, ebm_firn_forcing
from pism_terra.glacier import ebm_firn_kernel as kernel
from pism_terra.glacier import ebm_firn_model, ebm_firn_regrid
from pism_terra.glacier.ebm_firn import ureg
from pism_terra.glacier.ebm_firn_cells import Cells, pack_settings

# pylint: disable=too-many-positional-arguments


#: Endings of an output that is written as NetCDF.
_NETCDF = (".nc", ".nc4")

#: Diagnostics saved by default.
VARIABLES = (
    "climatic_mass_balance",
    "surface_melt_flux",
    "refreeze",
    "surface_runoff_flux",
    "surface_accumulation_flux",
    "rainfall",
    "sublimation",
    "surface_albedo",
    "surface_temperature",
    "snow_depth",
)

_FREEZING = 273.15


def hourly_rows(
    daily: dict[str, np.ndarray],
    days: pd.DatetimeIndex,
    latitude: np.ndarray,
    longitude: np.ndarray,
    elevation: np.ndarray,
    step: str = "1h",
    diurnal_amplitude: float = 3.0,
    bias: ebm_firn_forcing.Carra2Bias | None = None,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """
    Spread whole days over the steps, for many cells, as the kernel reads them.

    Parameters
    ----------
    daily : dict
        The fields of :data:`pism_terra.glacier.ebm_firn_forcing.DAILY_UNITS`,
        in those units, ``(days, cells)``, at the cells' own elevation.
    days : pandas.DatetimeIndex
        The days, UTC.
    latitude, longitude : numpy.ndarray
        Positions of the cells, degrees north and east.
    elevation : numpy.ndarray
        Surface elevation of the cells, m.
    step : str, optional
        Time step, as a pandas frequency that divides the day.
    diurnal_amplitude : float, optional
        Half the daily range of air temperature, K.
    bias : Carra2Bias or None, optional
        Coefficients of the correction to CARRA2's 2 m temperature; none when None.

    Returns
    -------
    tuple
        The start of every step, and the forcing ``(steps, cells,
        len(ebm_firn_kernel.FORCING))``; the albedo is NaN, left to the model.

    Raises
    ------
    ValueError
        If the step does not divide the day or a value is not finite.
    """
    seconds = pd.Timedelta(step).total_seconds()
    per_day = int(round(86400.0 / seconds))
    if abs(per_day * seconds - 86400.0) > 1e-6:
        raise ValueError(f"a step of {step} does not divide the day")
    index = pd.DatetimeIndex(np.concatenate([pd.date_range(day, periods=per_day, freq=step) for day in days]))
    cells = len(elevation)
    shape = (len(days), per_day, cells)

    def of_day(name: str) -> np.ndarray:
        """
        Give every step the value of its day.

        Parameters
        ----------
        name : str
            A field of ``daily``.

        Returns
        -------
        numpy.ndarray
            ``(days, steps of a day, cells)``.
        """
        return np.broadcast_to(np.asarray(daily[name], dtype="float64")[:, None, :], shape)

    def by_day(values: np.ndarray) -> np.ndarray:
        """
        Replace the values of every day by their mean.

        Parameters
        ----------
        values : numpy.ndarray
            ``(days, steps of a day, cells)``.

        Returns
        -------
        numpy.ndarray
            The same shape.
        """
        return np.broadcast_to(values.mean(axis=1, keepdims=True), shape)

    middle = index + pd.Timedelta(step) / 2
    sun, distance = ebm_firn_forcing.sun_over_cells(middle, latitude, longitude)
    sun = sun.reshape(shape)
    above = (ebm_firn_forcing.SOLAR_CONSTANT * distance.reshape(len(days), per_day, 1)) * np.maximum(np.sin(sun), 0.0)
    mean_above = above.mean(axis=1, keepdims=True)
    share = np.divide(above, mean_above, out=np.zeros(shape), where=mean_above > 0.0)
    shortwave = of_day("shortwave_down") * share

    middle_hour = np.asarray(index.hour + index.minute / 60.0) + seconds / 7200.0
    local_hour = middle_hour.reshape(len(days), per_day, 1) + np.asarray(longitude, dtype="float64") / 15.0
    temperature = of_day("air_temp") + diurnal_amplitude * np.cos(2.0 * np.pi * (local_hour - 15.0) / 24.0)
    if bias is not None:
        temperature = temperature + ebm_firn_forcing.carra2_bias_values(index, elevation, bias).reshape(shape)
    humidity = np.clip(of_day("relative_humidity") / 100.0, 0.0, 1.0)
    pressure = of_day("surface_pressure")
    precipitation = of_day("precipitation") / 86400.0

    rows = np.full((len(index), cells, len(kernel.FORCING)), np.nan)
    with ebm_firn.si_values():
        wet_bulb = ebm_firn.wet_bulb_temperature(temperature, humidity, pressure)
        snowfall, rainfall = ebm_firn.partition_precipitation(
            precipitation, by_day(wet_bulb), by_day(humidity), np.asarray(elevation, dtype="float64")
        )
        clear = above * (0.75 + 2e-5 * np.asarray(elevation, dtype="float64"))
        cloud = ebm_firn.cloud_fraction(shortwave, clear)
        fields = {
            "air_temperature": temperature,
            "air_pressure": pressure,
            "wind_speed": of_day("wind_speed"),
            "humidity": ebm_firn.specific_humidity(temperature, humidity, pressure),
            "air_density": ebm_firn.air_density(pressure, temperature),
            "shortwave_down": shortwave,
            "longwave_down": of_day("longwave_down"),
            "snowfall": snowfall,
            "rainfall": rainfall,
            "wet_bulb": wet_bulb,
            "fresh_density": ebm_firn.fresh_snow_density(wet_bulb),
            "cloud_correction": ebm_firn.cloud_albedo_correction(cloud),
            "sun_correction": ebm_firn.solar_elevation_albedo_correction(sun),
        }
    fields["day_of_year"] = np.broadcast_to(
        np.asarray(index.day_of_year, dtype="float64").reshape(-1, per_day, 1), shape
    )
    fields["year"] = np.broadcast_to(np.asarray(index.year, dtype="float64").reshape(-1, per_day, 1), shape)
    for name, values in fields.items():
        values = np.asarray(values, dtype="float64").reshape(len(index), cells)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"the forcing gives non-finite {name}")
        rows[:, :, kernel.FORCING.index(name)] = values
    return index, rows


def initial_cells(
    parameters: ebm_firn_model.Parameters, temperature: np.ndarray, step: float, resolution: float = 0.1
) -> Cells:
    """
    Set up a column for every cell.

    Parameters
    ----------
    parameters : pism_terra.glacier.ebm_firn_model.Parameters
        The settings, with the snow and the firn every column starts with.
    temperature : numpy.ndarray
        Temperature each column starts at, K; above freezing it starts at freezing.
    step : float
        Time step, s.
    resolution : float, optional
        The temperatures are rounded to this, K, and one column is made for each that occurs.

    Returns
    -------
    Cells
        The columns, in the order of the temperatures.
    """
    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    kelvin = np.asarray(temperature, dtype="float64")
    # Cells at or above freezing share the level above it, which is then made at freezing.
    rounded = np.where(kelvin >= _FREEZING, np.ceil(_FREEZING / resolution), np.round(kelvin / resolution)).astype(
        "int64"
    )
    levels, which = np.unique(rounded, return_inverse=True)
    columns = [
        ebm_firn_model.initialize(parameters, ureg.Quantity(min(float(level) * resolution, _FREEZING), "K"))
        for level in levels
    ]
    return Cells.from_columns(columns, settings, step).take(which)


def _daily_at(
    cutout: xr.Dataset,
    cells: xr.Dataset,
    days: pd.DatetimeIndex,
    corrections: dict[str, pint.Quantity],
    precipitation_factor: float,
) -> dict[str, np.ndarray]:
    """
    Take days of the cut-out to the cells.

    Parameters
    ----------
    cutout : xarray.Dataset
        The daily CARRA2 cut-out, its times at midnight.
    cells : xarray.Dataset
        The cells, from :func:`pism_terra.glacier.ebm_firn_regrid.ice_cells`.
    days : pandas.DatetimeIndex
        The days.
    corrections : dict
        ``lapse_rate``, ``longwave_gradient`` and ``precipitation_gradient``.
    precipitation_factor : float
        Multiplier of the precipitation.

    Returns
    -------
    dict
        The daily fields, ``(days, cells)``, at the cells' surface.
    """
    moved = ebm_firn_regrid.regrid_to_cells(cutout.sel(time=days), cells, **corrections).pint.dequantify()
    fields = {name: moved[name].transpose("time", "cell").values for name in ebm_firn_forcing.DAILY_UNITS}
    fields["precipitation"] = fields["precipitation"] * precipitation_factor
    return fields


def _mean_air_temperature(
    cutout: xr.Dataset,
    cells: xr.Dataset,
    days: pd.DatetimeIndex,
    lapse_rate: pint.Quantity,
    bias: ebm_firn_forcing.Carra2Bias | None,
) -> np.ndarray:
    """
    Average the air temperature of the days at each cell.

    Parameters
    ----------
    cutout : xarray.Dataset
        The daily CARRA2 cut-out, its times at midnight.
    cells : xarray.Dataset
        The cells.
    days : pandas.DatetimeIndex
        The days.
    lapse_rate : pint.Quantity
        Decrease of air temperature with elevation.
    bias : Carra2Bias or None
        Coefficients of the correction to CARRA2's 2 m temperature; none when None.

    Returns
    -------
    numpy.ndarray
        The mean at the cells' surface, K.
    """
    # Interpolation and the move to the surface are linear in the temperature.
    mean = cutout.sel(time=days[:1]).copy()
    mean["air_temp"] = mean["air_temp"].copy(data=cutout["air_temp"].sel(time=days).mean("time").values[None])
    kelvin = ebm_firn_regrid.regrid_to_cells(mean, cells, lapse_rate=lapse_rate)["air_temp"].pint.dequantify().values[0]
    if bias is not None:
        elevation = np.asarray(cells["surface"].values, dtype="float64")
        kelvin = kelvin + ebm_firn_forcing.carra2_bias_values(days, elevation, bias).mean(axis=0)
    return kelvin


def _firn_and_ice(state: Cells) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read the firn and the temperature of the ice of every column.

    Parameters
    ----------
    state : Cells
        The columns.

    Returns
    -------
    tuple
        The mass of the firn, kg m^-2, and its depth, m, ``(cells,)``, and
        the temperature of the ice layers, K, ``(cells, ice layers)``.
    """
    mass = np.zeros(state.size)
    depth = np.zeros(state.size)
    ice = np.zeros((state.size, state.ice_layers))
    for index in range(state.size):
        first = int(state.counts[index, kernel.N_SNOW])
        porous = first + int(state.counts[index, kernel.N_FIRN])
        mass[index] = state.mass[index, first:porous].sum()
        depth[index] = state.thickness[index, first:porous].sum()
        layers = slice(porous, porous + state.ice_layers)
        ice[index] = ebm_firn_model._phases(  # pylint: disable=protected-access
            state.enthalpy[index, layers], state.mass[index, layers]
        )[2]
    return mass, depth, ice


def spin_up_bands(
    cutout: xr.Dataset,
    cells: xr.Dataset,
    start: str,
    end: str,
    parameters: ebm_firn_model.Parameters | None = None,
    step: str = "1h",
    band_width: pint.Quantity = ureg.Quantity(25.0, "m"),
    lapse_rate: pint.Quantity = ureg.Quantity(6.5, "delta_degC / km"),
    longwave_gradient: pint.Quantity = ureg.Quantity(0.0, "W m^-2 km^-1"),
    precipitation_gradient: pint.Quantity = ureg.Quantity(0.0, "km^-1"),
    precipitation_factor: float = 1.0,
    diurnal_amplitude: pint.Quantity = ureg.Quantity(3.0, "delta_degC"),
    bias: ebm_firn_forcing.Carra2Bias | None = None,
    maximum_loops: int = 30,
    firn_tolerance: float = 0.01,
    temperature_tolerance: pint.Quantity = ureg.Quantity(0.05, "K"),
    block_days: int = 30,
    progress: bool | str = False,
) -> tuple[Cells, xr.Dataset]:
    """
    Spin a column up for every band of elevation and hand it to the band's cells.

    The cells are sorted into bands of ``band_width``. Each band has one
    column, at the mean elevation and the mean place of its cells and
    forced with the mean of their daily CARRA2, which is run through the
    days from ``start`` to ``end`` again and again. Cells of a band that
    are far apart, on a wet and a dry side of a range, so start alike. The loops stop when, from the end of one to
    the end of the next, the mass of the firn and the temperature of every
    ice layer have stopped changing in every band, as in
    :func:`pism_terra.glacier.ebm_firn_model.spin_up`.

    The period should be whole years and end at the time of year the run
    that follows starts.

    Parameters
    ----------
    cutout : xarray.Dataset
        A daily CARRA2 cut-out, its times at midnight.
    cells : xarray.Dataset
        The cells, from :func:`pism_terra.glacier.ebm_firn_regrid.ice_cells`.
    start, end : str
        First day of the reference period and the day after its last, UTC.
    parameters : Parameters or None, optional
        The settings; the defaults when None.
    step : str, optional
        Time step, as a pandas frequency that divides the day.
    band_width : pint.Quantity, optional
        Height of a band.
    lapse_rate : pint.Quantity, optional
        Decrease of air temperature with elevation.
    longwave_gradient : pint.Quantity, optional
        Change of the longwave radiation with elevation.
    precipitation_gradient : pint.Quantity, optional
        Relative change of the precipitation with elevation.
    precipitation_factor : float, optional
        Multiplier of the precipitation.
    diurnal_amplitude : pint.Quantity, optional
        Half the daily range of air temperature.
    bias : Carra2Bias or None, optional
        Coefficients of the correction to CARRA2's 2 m temperature; none when None.
    maximum_loops : int, optional
        Most loops run.
    firn_tolerance : float, optional
        Largest change of a band's firn mass from one loop to the next, as
        a fraction of it, at which the firn counts as steady.
    temperature_tolerance : pint.Quantity, optional
        Largest change of the temperature of an ice layer from one loop to
        the next at which the ice counts as steady.
    block_days : int, optional
        Days of forcing worked out at a time.
    progress : bool or str, optional
        Show a progress bar over the days of each loop; a string is its label.

    Returns
    -------
    tuple
        A column for every cell, and a summary along ``band``: ``elevation``,
        ``cells``, ``firn_depth``, ``firn_mass``, ``ice_temperature`` and
        ``climatic_mass_balance`` (mean of the last loop), and ``steady`` (0
        or 1), with the index of each cell's band as ``band_of_cell`` along
        ``cell`` and the attributes ``loops``, ``converged`` (0 or 1),
        ``years_per_loop`` and ``steps_not_converged``.

    Raises
    ------
    ValueError
        If ``maximum_loops`` is less than one, the band is not higher than
        nothing, or the cut-out lacks a day of the period.
    """
    if maximum_loops < 1:
        raise ValueError(f"maximum_loops has to be at least 1, got {maximum_loops}")
    width = float(band_width.to("m").magnitude)
    if width <= 0.0:
        raise ValueError(f"the bands have to have a height, got {width} m")
    parameters = ebm_firn_model.Parameters() if parameters is None else parameters
    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D", inclusive="left")
    missing = days.difference(pd.DatetimeIndex(cutout["time"].values))
    if len(days) == 0 or len(missing):
        raise ValueError(f"the cut-out lacks {len(missing)} of the {len(days)} days of the spin-up, {start} to {end}")
    seconds = pd.Timedelta(step).total_seconds()

    surface = np.asarray(cells["surface"].values, dtype="float64")
    levels, band_of_cell, members = np.unique(np.floor(surface / width), return_inverse=True, return_counts=True)

    def of_bands(values: np.ndarray) -> np.ndarray:
        """
        Average over the cells of each band.

        Parameters
        ----------
        values : numpy.ndarray
            ``(..., cells)``.

        Returns
        -------
        numpy.ndarray
            ``(..., bands)``.
        """
        flat = np.asarray(values, dtype="float64").reshape(-1, len(surface))
        means = np.stack([np.bincount(band_of_cell, weights=row, minlength=len(levels)) for row in flat]) / members
        return means.reshape(np.shape(values)[:-1] + (len(levels),))

    heights = of_bands(surface)
    east, north = Transformer.from_crs(cells.attrs["crs_wkt"], "EPSG:4326", always_xy=True).transform(
        of_bands(cells["x"].values), of_bands(cells["y"].values)
    )
    corrections = {
        "lapse_rate": lapse_rate,
        "longwave_gradient": longwave_gradient,
        "precipitation_gradient": precipitation_gradient,
    }
    blocks = [days[first : first + block_days] for first in range(0, len(days), block_days)]
    # The daily fields of every band, worked out once for all the loops.
    daily = [
        {
            name: of_bands(values)
            for name, values in _daily_at(cutout, cells, block, corrections, precipitation_factor).items()
        }
        for block in blocks
    ]

    kelvin = np.concatenate([fields["air_temp"] for fields in daily]).mean(axis=0)
    if bias is not None:
        kelvin = kelvin + ebm_firn_forcing.carra2_bias_values(days, heights, bias).mean(axis=0)
    if parameters.initial_temperature is not None:
        kelvin = np.full(len(levels), float(parameters.initial_temperature.to("K").magnitude))
    state = initial_cells(parameters, kelvin, seconds)
    packed = pack_settings(settings)
    ice_thickness = np.ascontiguousarray(settings.ice_thickness, dtype="float64")
    balance_at = kernel.OUTPUT.index("climatic_mass_balance")
    iterations = kernel.OUTPUT.index("iterations")
    tolerance = float(temperature_tolerance.to("delta_degC").magnitude)
    amplitude = float(diurnal_amplitude.to("delta_degC").magnitude)

    label = progress if isinstance(progress, str) else "spin-up"
    steady = np.zeros(len(levels), dtype=bool)
    balance = np.zeros(len(levels))
    failed, loops = 0, 0
    for loop in range(1, maximum_loops + 1):
        loops = loop
        firn_before, _, ice_before = _firn_and_ice(state)
        # The years come round again: let this loop's autumns make firn.
        state.counts[:, kernel.N_FIRN_YEAR] = -1
        balance[:] = 0.0
        steps = 0
        shown = tqdm(
            total=len(days),
            desc=f"{label}, loop {loop} of at most {maximum_loops}",
            unit="day",
            leave=False,
            disable=not progress,
        )
        for block, fields in zip(blocks, daily):
            _, rows = hourly_rows(fields, block, north, east, heights, step, amplitude, bias)
            for row in rows:
                output = state.step(row, seconds, packed, ice_thickness)
                balance += output[:, balance_at]
                failed += int((output[:, iterations] < 0).sum())
            steps += len(rows)
            shown.update(len(block))
        shown.close()
        firn, _, ice = _firn_and_ice(state)
        steady = (np.abs(firn - firn_before) <= firn_tolerance * np.maximum(firn, firn_before)) & (
            np.abs(ice - ice_before).max(axis=1) <= tolerance
        )
        if steady.all():
            break

    firn, depth, ice = _firn_and_ice(state)
    summary = xr.Dataset(
        {
            "elevation": ("band", heights, {"units": "m", "long_name": "mean surface elevation of the band's cells"}),
            "cells": ("band", members, {"units": "1", "long_name": "cells of the band"}),
            "firn_depth": ("band", depth, {"units": "m", "long_name": "depth of firn over the ice"}),
            "firn_mass": ("band", firn, {"units": "kg m^-2", "long_name": "mass of the firn layers"}),
            "ice_temperature": (
                "band",
                np.average(ice, weights=settings.ice_thickness, axis=1),
                {"units": "K", "long_name": "mean temperature of the ice layers"},
            ),
            "climatic_mass_balance": (
                "band",
                balance / steps,
                {"units": "kg m^-2 s^-1", "long_name": "surface mass balance, mean of the last loop"},
            ),
            "steady": ("band", steady.astype("int8"), {"units": "1", "long_name": "whether the band was steady"}),
            "band_of_cell": ("cell", band_of_cell, {"units": "1", "long_name": "index of the cell's band"}),
        },
        coords={"band": np.arange(len(levels))},
        attrs={
            "title": "EBM-Firn spin-up by bands of elevation",
            "loops": loops,
            "converged": int(steady.all()),
            "years_per_loop": len(days) / 365.25,
            "band_width_m": width,
            "steps_not_converged": failed,
            "time_step_s": seconds,
        },
    )
    return state.take(band_of_cell), summary


#: The state saved of each layer, with its units and what it is.
STATE_LAYERS = {
    "layer_temperature": ("K", "temperature of the layer"),
    "layer_liquid_water": ("kg m^-2", "liquid water in the layer"),
    "layer_mass": ("kg m^-2", "mass of the layer, ice and liquid"),
    "layer_thickness": ("m", "thickness of the layer"),
    "layer_density": ("kg m^-3", "mass of the layer over its thickness"),
    "layer_depth": ("m", "depth of the middle of the layer below the surface"),
    "layer_type": ("1", "kind of layer: 0 snow, 1 firn, 2 ice"),
    "layer_age": ("s", "age of the snow or firn of the layer"),
    "layer_enthalpy": ("J m^-2", "enthalpy of the layer relative to liquid water at the freezing point"),
}

#: The state saved of each column beside its layers, with its units and what it is.
STATE_COLUMNS = {
    "state_snow_layers": ("1", "number of snow layers"),
    "state_firn_layers": ("1", "number of firn layers"),
    "state_in_event": ("1", "whether a snowfall event is under way"),
    "state_firn_year": ("1", "year in which snow was last turned to firn; -1 before the first"),
    "state_recent_steps": ("1", "steps of recent snowfall kept"),
    "state_albedo": ("1", "albedo of the snow, before the corrections for cloud and sun"),
    "state_surface_temperature": ("K", "temperature of the surface layer"),
    "state_event_albedo": ("1", "albedo under the snow of the snowfall event"),
    "state_event_mass": ("kg m^-2", "snow of the snowfall event"),
    "state_event_depth": ("m", "depth of the snow of the snowfall event"),
    "state_dry_time": ("s", "time since the last snowfall"),
    "state_surface_height": ("m", "height of the surface above where it was at the start of the run"),
}


def state_block(state: Cells, when: pd.Timestamp, cells: xr.Dataset) -> xr.Dataset:
    """
    Put the state of every column on the grid, ready to write.

    Everything :class:`pism_terra.glacier.ebm_firn_cells.Cells` holds is
    there, with the temperature, liquid water, density, depth and kind of
    each layer worked out from it.

    Parameters
    ----------
    state : Cells
        The columns.
    when : pandas.Timestamp
        The time the state is of.
    cells : xarray.Dataset
        The cells, from :func:`pism_terra.glacier.ebm_firn_regrid.ice_cells`.

    Returns
    -------
    xarray.Dataset
        The variables of :data:`STATE_LAYERS` along ``state_time``,
        ``layer`` (from the surface down; NaN below a column's last
        layer), ``y`` and ``x``, those of :data:`STATE_COLUMNS` along
        ``state_time``, ``y`` and ``x``, and ``state_recent_snowfall``
        along ``state_time``, ``recent_step``, ``y`` and ``x``.
    """
    slots = state.mass.shape[1]
    snow = state.counts[:, kernel.N_SNOW][:, None]
    porous = snow + state.counts[:, kernel.N_FIRN][:, None]
    index = np.arange(slots)[None, :]
    used = index < porous + state.ice_layers
    mass = np.where(used, state.mass, 1.0)
    thickness = np.where(used, state.thickness, 1.0)
    phases = ebm_firn_model._phases  # pylint: disable=protected-access
    _, liquid, temperature, _ = phases(np.where(used, state.enthalpy, 0.0), mass)
    layers = {
        "layer_temperature": temperature,
        "layer_liquid_water": liquid,
        "layer_mass": mass,
        "layer_thickness": thickness,
        "layer_density": mass / thickness,
        "layer_depth": np.cumsum(thickness, axis=1) - 0.5 * thickness,
        "layer_type": np.where(index < snow, 0.0, np.where(index < porous, 1.0, 2.0)),
        "layer_age": np.where(index < porous, state.age, np.nan),
        "layer_enthalpy": state.enthalpy,
    }
    columns = dict(zip(list(STATE_COLUMNS)[:5], state.counts.T.astype("float64")))
    columns.update(zip(list(STATE_COLUMNS)[5:], state.state.T))
    time = pd.DatetimeIndex([when])
    rows, across = cells.sizes["grid_y"], cells.sizes["grid_x"]

    def gridded(values: np.ndarray, along: tuple[str, ...], units: str, long_name: str) -> xr.DataArray:
        """
        Put values along ``cell`` on the grid at the state's time.

        Parameters
        ----------
        values : numpy.ndarray
            ``(cells,)`` or ``(cells, n)``.
        along : tuple of str
            Name of the second dimension, if there is one.
        units : str
            Units.
        long_name : str
            What it is.

        Returns
        -------
        xarray.DataArray
            Along ``state_time``, the second dimension, ``y`` and ``x``.
        """
        array = xr.DataArray(
            np.asarray(values, dtype="float32").T[None],
            dims=("state_time",) + along + ("cell",),
            coords={"state_time": time},
        )
        field = ebm_firn_regrid.to_grid(array, cells)
        field.attrs = {"units": units, "long_name": long_name}
        field.encoding["chunks"] = (1,) * (field.ndim - 2) + (rows, across)
        return field

    block = xr.Dataset(coords={"state_time": time})
    for name, (units, long_name) in STATE_LAYERS.items():
        block[name] = gridded(np.where(used, layers[name], np.nan), ("layer",), units, long_name)
    for name, (units, long_name) in STATE_COLUMNS.items():
        block[name] = gridded(columns[name], (), units, long_name)
    block["state_recent_snowfall"] = gridded(
        state.recent, ("recent_step",), "kg m^-2", "snowfall of the latest steps, in the order the model keeps it"
    )
    return block


def _grid_block(
    means: np.ndarray, days: pd.DatetimeIndex, cells: xr.Dataset, variables: Sequence[str], chunk: int
) -> xr.Dataset:
    """
    Put a block of daily means on the grid, ready to write.

    Parameters
    ----------
    means : numpy.ndarray
        ``(days, cells, variables + 1)``: the daily means, and last the
        number of steps of the day whose energy solve failed.
    days : pandas.DatetimeIndex
        The days.
    cells : xarray.Dataset
        The cells, from :func:`pism_terra.glacier.ebm_firn_regrid.ice_cells`.
    variables : sequence of str
        Names of the variables.
    chunk : int
        Days in a chunk of the store.

    Returns
    -------
    xarray.Dataset
        The variables and ``steps_not_converged`` along ``time``, ``y`` and ``x``.
    """
    block = xr.Dataset(coords={"time": days})
    for position, name in enumerate(variables):
        units, factor = ebm_firn_model.saved_units(ebm_firn_model.OUTPUT_UNITS[name])
        along = xr.DataArray(
            (means[:, :, position] * factor).astype("float32"), dims=("time", "cell"), coords={"time": days}
        )
        gridded = ebm_firn_regrid.to_grid(along, cells)
        gridded.attrs = {
            "units": units,
            "long_name": ebm_firn_model._LONG_NAMES[name],  # pylint: disable=protected-access
            "cell_methods": "time: mean",
        }
        gridded.encoding["chunks"] = (chunk, cells.sizes["grid_y"], cells.sizes["grid_x"])
        block[name] = gridded
    along = xr.DataArray(means[:, :, -1].astype("float32"), dims=("time", "cell"), coords={"time": days})
    gridded = ebm_firn_regrid.to_grid(along, cells)
    gridded.attrs = {
        "units": "1",
        "long_name": "steps of the day in which the energy solve did not converge",
        "cell_methods": "time: sum",
    }
    gridded.encoding["chunks"] = (chunk, cells.sizes["grid_y"], cells.sizes["grid_x"])
    block["steps_not_converged"] = gridded
    return block


def run_distributed(
    cutout: xr.Dataset | Path | str,
    grid: xr.Dataset | Path | str,
    start: str,
    end: str,
    store: Path | str,
    parameters: ebm_firn_model.Parameters | None = None,
    step: str = "1h",
    variables: Sequence[str] = VARIABLES,
    lapse_rate: pint.Quantity = ureg.Quantity(6.5, "delta_degC / km"),
    longwave_gradient: pint.Quantity = ureg.Quantity(0.0, "W m^-2 km^-1"),
    precipitation_gradient: pint.Quantity = ureg.Quantity(0.0, "km^-1"),
    precipitation_factor: float = 1.0,
    diurnal_amplitude: pint.Quantity = ureg.Quantity(3.0, "delta_degC"),
    bias: ebm_firn_forcing.Carra2Bias | None = None,
    write_days: int = 30,
    progress: bool | str = False,
    spin_up: tuple[str, str] | None = None,
    spin_up_loops: int = 30,
    band_width: pint.Quantity = ureg.Quantity(25.0, "m"),
    save_state: bool = False,
) -> xr.Dataset:
    """
    Run EBM-Firn on the ice of a grid and save daily means as Zarr.

    Parameters
    ----------
    cutout : xarray.Dataset or Path or str
        A daily CARRA2 cut-out of :mod:`pism_terra.glacier.ebm_firn_carra2`, or its file.
    grid : xarray.Dataset or Path or str
        A grid with ``surface`` and ``thickness`` along ``y`` and ``x`` and a
        reference system, or its file.
    start, end : str
        First day and the day after the last, UTC.
    store : Path or str
        The Zarr store to write, or, if it ends in ``.nc``, the NetCDF
        file; what is there is replaced. A NetCDF file is made from a
        Zarr store beside it that is removed afterwards.
    parameters : Parameters or None, optional
        The settings; the defaults when None.
    step : str, optional
        Time step, as a pandas frequency that divides the day; three hours at most.
    variables : sequence of str, optional
        Diagnostics to save, from :data:`pism_terra.glacier.ebm_firn_model.OUTPUT_UNITS`.
    lapse_rate : pint.Quantity, optional
        Decrease of air temperature with elevation.
    longwave_gradient : pint.Quantity, optional
        Change of the longwave radiation with elevation.
    precipitation_gradient : pint.Quantity, optional
        Relative change of the precipitation with elevation.
    precipitation_factor : float, optional
        Multiplier of the precipitation.
    diurnal_amplitude : pint.Quantity, optional
        Half the daily range of air temperature.
    bias : Carra2Bias or None, optional
        Coefficients of the correction to CARRA2's 2 m temperature; none when None.
    write_days : int, optional
        Days held before they are written; also the chunk of the store along ``time``.
    progress : bool or str, optional
        Show a progress bar over the days; a string is its label.
    spin_up : tuple of str or None, optional
        First day of a reference period of the cut-out and the day after
        its last: the columns are spun up on it by :func:`spin_up_bands`
        before the run. No spin-up when None.
    spin_up_loops : int, optional
        Most loops of the spin-up.
    band_width : pint.Quantity, optional
        Height of the spin-up's bands of elevation.
    save_state : bool, optional
        Also save the state of every column, layer by layer
        (:func:`state_block`), each time the days held are written: every
        ``write_days`` days and at the end of the run, along ``state_time``.

    Returns
    -------
    xarray.Dataset
        The store or file, opened: the daily means of ``variables`` along ``time``
        (the day), ``y`` and ``x``, NaN where there is no ice, the number of
        steps of each day whose energy solve failed at each cell as
        ``steps_not_converged``, the grid's ``surface`` and, after a
        spin-up, the ``firn_depth_at_start``.

    Raises
    ------
    ValueError
        If a variable is unknown or the cut-out lacks a day.
    """
    unknown = [name for name in variables if name not in kernel.OUTPUT]
    if unknown:
        raise ValueError(f"no output called {unknown}; there are {list(kernel.OUTPUT)}")
    parameters = ebm_firn_model.Parameters() if parameters is None else parameters
    settings = ebm_firn_model._Settings.from_parameters(parameters)  # pylint: disable=protected-access
    if not isinstance(cutout, xr.Dataset):
        with xr.open_dataset(cutout, decode_coords="all") as opened:
            cutout = opened.load()
    if not isinstance(grid, xr.Dataset):
        with xr.open_dataset(grid, decode_coords="all") as opened:
            grid = opened[["surface", "thickness"]].load()
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D", inclusive="left")
    cutout = cutout.assign_coords(time=pd.DatetimeIndex(cutout["time"].values).normalize())
    missing = days.difference(pd.DatetimeIndex(cutout["time"].values))
    if len(days) == 0 or len(missing):
        raise ValueError(f"the cut-out lacks {len(missing)} of the {len(days)} days from {start} to {end}")
    seconds = pd.Timedelta(step).total_seconds()

    cells = ebm_firn_regrid.ice_cells(grid)
    count = cells.sizes["cell"]
    east, north = Transformer.from_crs(cells.attrs["crs_wkt"], "EPSG:4326", always_xy=True).transform(
        cells["x"].values, cells["y"].values
    )
    elevation = np.asarray(cells["surface"].values, dtype="float64")
    corrections = {
        "lapse_rate": lapse_rate,
        "longwave_gradient": longwave_gradient,
        "precipitation_gradient": precipitation_gradient,
    }

    began = clock.time()
    spun: dict[str, int | float | str] = {"spin_up": 0}
    firn_at_start = None
    if spin_up is None:
        kelvin = _mean_air_temperature(cutout, cells, days, lapse_rate, bias)
        if parameters.initial_temperature is not None:
            kelvin = np.full(count, float(parameters.initial_temperature.to("K").magnitude))
        state = initial_cells(parameters, kelvin, seconds)
    else:
        state, bands = spin_up_bands(
            cutout,
            cells,
            spin_up[0],
            spin_up[1],
            parameters,
            step,
            band_width,
            precipitation_factor=precipitation_factor,
            diurnal_amplitude=diurnal_amplitude,
            bias=bias,
            maximum_loops=spin_up_loops,
            progress=progress,
            **corrections,
        )
        firn_at_start = xr.DataArray(
            bands["firn_depth"].values[bands["band_of_cell"].values].astype("float32"),
            dims="cell",
            attrs={"units": "m", "long_name": "depth of firn over the ice after the spin-up"},
        )
        spun = {
            "spin_up": 1,
            "spin_up_start": str(pd.Timestamp(spin_up[0]).date()),
            "spin_up_end": str(pd.Timestamp(spin_up[1]).date()),
            "spin_up_loops": int(bands.attrs["loops"]),
            "spin_up_converged": int(bands.attrs["converged"]),
            "spin_up_bands": int(bands.sizes["band"]),
            "spin_up_band_width_m": float(bands.attrs["band_width_m"]),
            "spin_up_steps_not_converged": int(bands.attrs["steps_not_converged"]),
            "spin_up_time_s": round(clock.time() - began, 1),
        }

    packed = pack_settings(settings)
    ice_thickness = np.ascontiguousarray(settings.ice_thickness, dtype="float64")
    picked = [kernel.OUTPUT.index(name) for name in variables]
    iterations = kernel.OUTPUT.index("iterations")
    target = Path(store)
    # NetCDF cannot be appended to a block at a time as simply: gather in Zarr, convert at the end.
    store = target.with_name(target.name + ".zarr") if target.suffix in _NETCDF else target
    if store.exists():
        shutil.rmtree(store)
    described = {
        "title": "EBM-Firn, daily means on the ice of the grid",
        "time_step_s": seconds,
        "cells": count,
        "precipitation_factor": precipitation_factor,
        "lapse_rate_K_per_km": float(lapse_rate.to("delta_degC / km").magnitude),
        "diurnal_amplitude_K": float(diurnal_amplitude.to("delta_degC").magnitude),
        "carra2_bias": int(bias is not None),
        **spun,
    }
    held: list[np.ndarray] = []
    held_days: list[pd.Timestamp] = []
    states: list[pd.Timestamp] = []
    failed, written, began = 0, False, clock.time()

    def flush() -> None:
        """
        Write the days held to the store and let go of them.
        """
        nonlocal written
        block = _grid_block(np.stack(held), pd.DatetimeIndex(held_days), cells, variables, write_days)
        # Appending replaces the store's attributes, so every block carries them.
        block.attrs = described
        if written:
            block.drop_vars("spatial_ref").to_zarr(store, append_dim="time")
        else:
            block["surface"] = ebm_firn_regrid.to_grid(cells["surface"], cells)
            if firn_at_start is not None:
                block["firn_depth_at_start"] = ebm_firn_regrid.to_grid(firn_at_start, cells).assign_attrs(
                    firn_at_start.attrs
                )
            block.to_zarr(store, mode="w")
            written = True
        if save_state:
            snapshot = state_block(state, held_days[-1] + pd.Timedelta(days=1), cells).drop_vars("spatial_ref")
            snapshot.attrs = described
            snapshot.to_zarr(store, **({"append_dim": "state_time"} if states else {"mode": "a"}))
            states.append(held_days[-1])
        held.clear()
        held_days.clear()

    label = progress if isinstance(progress, str) else "EBM-Firn"
    for day in tqdm(days, desc=label, unit="day", disable=not progress):
        _, rows = hourly_rows(
            _daily_at(cutout, cells, pd.DatetimeIndex([day]), corrections, precipitation_factor),
            pd.DatetimeIndex([day]),
            north,
            east,
            elevation,
            step,
            float(diurnal_amplitude.to("delta_degC").magnitude),
            bias,
        )
        total = np.zeros((count, len(variables)))
        lost = np.zeros(count)
        for row in rows:
            output = state.step(row, seconds, packed, ice_thickness)
            total += output[:, picked]
            lost += output[:, iterations] < 0
        failed += int(lost.sum())
        held.append(np.column_stack([total / len(rows), lost]))
        held_days.append(day)
        if len(held) == write_days:
            flush()
    if held:
        flush()

    summary = {
        "steps_not_converged": failed,
        "cell_steps": int(count * len(days) * round(86400.0 / seconds)),
        "run_time_s": round(clock.time() - began, 1),
    }
    zarr.open_group(store, mode="r+").attrs.update(summary)
    zarr.consolidate_metadata(store)
    if store == target:
        return xr.open_zarr(store, decode_coords="all")
    with xr.open_zarr(store, decode_coords="all") as gathered:
        for name in gathered.variables:
            gathered[name].encoding.pop("chunks", None)
            gathered[name].encoding.pop("preferred_chunks", None)
        # A chunk is one field on the grid: a day, or a layer of a state.
        packing = {
            name: {
                "zlib": True,
                "complevel": ebm_firn_model.COMPRESSION_LEVEL,
                "shuffle": True,
                "chunksizes": (1,) * (gathered[name].ndim - 2) + gathered[name].shape[-2:],
                "grid_mapping": "spatial_ref",
            }
            for name in gathered.data_vars
            if gathered[name].dims[-2:] == ("y", "x")
        }
        target.unlink(missing_ok=True)
        gathered.to_netcdf(target, encoding=packing)
    shutil.rmtree(store)
    return xr.open_dataset(target, decode_coords="all")


def main(argv: Sequence[str] | None = None) -> None:
    """
    Run EBM-Firn on a glacier's grid from the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(
        description="Run EBM-Firn on every ice cell of a grid with daily CARRA2, and save daily means as Zarr. "
        "Without --spin-up every column starts as bare ice at the run's mean air temperature."
    )
    parser.add_argument("cutout", type=Path, help="Daily CARRA2 cut-out of scripts/ebm_firn_carra2_cutout.py.")
    parser.add_argument("grid", type=Path, help="NetCDF with surface and thickness, e.g. a boot file.")
    parser.add_argument("--start", required=True, help="First day, UTC.")
    parser.add_argument("--end", required=True, help="Day after the last, UTC.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Zarr store, or a NetCDF file if it ends in .nc; ebm_firn_<grid's name>_<start>_<end>.zarr by default.",
    )
    parser.add_argument("--step", default="1h", help="Time step, a pandas frequency that divides the day.")
    parser.add_argument("--variables", nargs="+", default=list(VARIABLES), help="Diagnostics to save.")
    parser.add_argument("--lapse-rate", type=float, default=6.5, help="K per km.")
    parser.add_argument("--longwave-gradient", type=float, default=0.0, help="W m^-2 per km.")
    parser.add_argument("--precipitation-gradient", type=float, default=0.0, help="Relative change per km.")
    parser.add_argument("--precipitation-factor", type=float, default=1.0, help="Multiplier of the precipitation.")
    parser.add_argument("--diurnal-amplitude", type=float, default=3.0, help="Half the daily temperature range, K.")
    parser.add_argument(
        "--carra2-bias", action="store_true", help="Add the S4F correction to CARRA2's 2 m temperature."
    )
    parser.add_argument(
        "--minimum-albedo", type=float, default=0.5, help="Lowest albedo ageing snow decays to; the ice's if below it."
    )
    parser.add_argument("--initial-snow-depth", type=float, default=0.0, help="Metres of snow on every cell.")
    parser.add_argument("--initial-snow-density", type=float, default=400.0, help="Density of that snow, kg m^-3.")
    parser.add_argument("--write-days", type=int, default=30, help="Days held in memory between writes.")
    parser.add_argument(
        "--save-state",
        action="store_true",
        help="Also save the state of every column, layer by layer (temperature, liquid water, density, ...), "
        "at each write: every --write-days days and at the end of the run.",
    )
    parser.add_argument(
        "--spin-up",
        nargs=2,
        metavar=("START", "END"),
        help="Spin the columns up by repeating these days of the cut-out (first day, day after the last): "
        "whole years that end at the time of year the run starts.",
    )
    parser.add_argument("--spin-up-loops", type=int, default=30, help="Most repetitions of the spin-up.")
    parser.add_argument("--spin-up-band", type=float, default=25.0, help="Height of the spin-up's bands, m.")
    parser.add_argument("--no-progress", action="store_true", help="Show no progress bar.")
    args = parser.parse_args(argv)

    output = args.output or Path(f"ebm_firn_{args.grid.stem}_{args.start}_{args.end}.zarr")
    parameters = ebm_firn_model.Parameters(
        minimum_albedo=ureg.Quantity(args.minimum_albedo, "dimensionless"),
        initial_snow_depth=ureg.Quantity(args.initial_snow_depth, "m"),
        initial_snow_density=ureg.Quantity(args.initial_snow_density, "kg m^-3"),
    )
    try:
        result = run_distributed(
            args.cutout,
            args.grid,
            args.start,
            args.end,
            output,
            parameters,
            step=args.step,
            variables=args.variables,
            lapse_rate=ureg.Quantity(args.lapse_rate, "delta_degC / km"),
            longwave_gradient=ureg.Quantity(args.longwave_gradient, "W m^-2 km^-1"),
            precipitation_gradient=ureg.Quantity(args.precipitation_gradient, "km^-1"),
            precipitation_factor=args.precipitation_factor,
            diurnal_amplitude=ureg.Quantity(args.diurnal_amplitude, "delta_degC"),
            bias=ebm_firn_forcing.Carra2Bias() if args.carra2_bias else None,
            write_days=args.write_days,
            progress=not args.no_progress,
            spin_up=tuple(args.spin_up) if args.spin_up else None,
            spin_up_loops=args.spin_up_loops,
            band_width=ureg.Quantity(args.spin_up_band, "m"),
            save_state=args.save_state,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    attrs = result.attrs
    print(
        f"{attrs['cells']} cells, {result.sizes['time']} days in {attrs['run_time_s']:.0f} s; "
        f"the energy solve failed in {attrs['steps_not_converged']} of {attrs['cell_steps']} cell-steps"
    )
    if attrs["spin_up"]:
        steady = "steady" if attrs["spin_up_converged"] else "not steady"
        print(
            f"spin-up of {attrs['spin_up_bands']} bands: {steady} after {attrs['spin_up_loops']} loops "
            f"in {attrs['spin_up_time_s']:.0f} s"
        )
    if "climatic_mass_balance" in result:
        balance_units = result["climatic_mass_balance"].attrs["units"]
        # Daily means of a rate, each lasting a day; a metre of water is 1000 kg m^-2.
        rate = ureg.Quantity(float(result["climatic_mass_balance"].mean(("y", "x")).sum()), balance_units)
        balance = float((rate * ureg.Quantity(1.0, "day")).to("kg m^-2").magnitude) / 1000.0
        print(f"mean surface mass balance of the ice over the run: {balance:+.2f} m w.e.")
    saved = [name for name in result.data_vars if result[name].dims == ("time", "y", "x")]
    print(f"daily means of {', '.join(saved)} in {output}")
    if "state_time" in result.dims:
        print(f"the state of every column at {result.sizes['state_time']} times along state_time")
