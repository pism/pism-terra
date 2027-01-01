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
Forcing for the EBM-Firn column model.

EBM-Firn is driven by seven series at a step of three hours or less: air
temperature, relative humidity, air pressure, wind speed, precipitation and
downward shortwave and longwave radiation (:data:`FORCING_UNITS`). This
module supplies what the model needs around them:

- the position of the sun and the clear-sky shortwave radiation, which the
  albedo scheme needs for its solar-elevation and cloud corrections;
- :func:`carra2_point`, which reads one cell of a monthly CARRA2 file;
- :func:`carra2_bias`, the correction PISM's ``carra2_bias`` atmosphere
  model adds to CARRA2's 2 m air temperature;
- :func:`synthetic_forcing`, which turns that monthly series into a
  complete sub-daily forcing;
- :func:`carra2_daily_point` and :func:`daily_forcing`, which read one cell
  of a daily CARRA2 cut-out (:mod:`pism_terra.glacier.ebm_firn_carra2`) and
  spread its days over the hours;
- :func:`read_usgs_station` and :func:`station_forcing`, which build the
  forcing from the hourly records of a USGS glacier-adjacent weather
  station (https://doi.org/10.5066/P9EUXIPE). No station measures all
  seven series; what is missing is estimated and marked as such;
- :func:`read_tarfala_station`, which reads the records of the station on
  Storglaciaren (https://doi.org/10.17043/tarfala-storglaciaren-meteorological-3)
  into the same form.

**The synthetic forcing is a placeholder.** The monthly CARRA2 files hold
air temperature and precipitation only. Everything else -- humidity, wind,
pressure, both radiation streams, and all variability within a month -- is
made up from simple rules so the model can be run and tested before the
real fields are downloaded. Every variable it makes up carries
``source = "synthetic"``; none of it should be read as a result.

The clear-sky radiation is the FAO-56 form, top-of-atmosphere radiation
times ``0.75 + 2e-5 z``. The paper uses the scheme of Yang et al. (2006),
which is not reproduced here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pint
import pint_xarray  # noqa: F401  # pylint: disable=unused-import
import xarray as xr
from pyproj import CRS, Transformer

from pism_terra.glacier import ebm_firn
from pism_terra.glacier.ebm_firn import ureg

#: The variables the model is forced with, and the units they are converted to.
FORCING_UNITS = {
    "air_temperature": "K",
    "relative_humidity": "dimensionless",
    "air_pressure": "Pa",
    "wind_speed": "m s^-1",
    "precipitation": "kg m^-2 s^-1",
    "shortwave_down": "W m^-2",
    "longwave_down": "W m^-2",
}

#: Solar constant, W m^-2.
SOLAR_CONSTANT = 1361.0


def _time_index(time: xr.DataArray | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Read times as a pandas index.

    Parameters
    ----------
    time : xarray.DataArray or pandas.DatetimeIndex
        Times, UTC.

    Returns
    -------
    pandas.DatetimeIndex
        The same times.
    """
    return pd.DatetimeIndex(time.values if isinstance(time, xr.DataArray) else time)


def _time_array(values: np.ndarray, index: pd.DatetimeIndex, units: str) -> xr.DataArray:
    """
    Wrap a series as a quantified DataArray along ``time``.

    Parameters
    ----------
    values : numpy.ndarray
        One value per time.
    index : pandas.DatetimeIndex
        The times.
    units : str
        Units of the values.

    Returns
    -------
    xarray.DataArray
        The quantified series.
    """
    return xr.DataArray(values, dims="time", coords={"time": index}).pint.quantify(units)


def _orbit(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solar declination, equation of time and Earth-Sun distance factor (Spencer, 1971).

    Parameters
    ----------
    index : pandas.DatetimeIndex
        Times, UTC.

    Returns
    -------
    tuple of numpy.ndarray
        Declination in radians, equation of time in hours, and the factor
        by which the solar constant varies over the year.
    """
    hours = index.hour + index.minute / 60.0 + index.second / 3600.0
    angle = 2.0 * np.pi * (index.day_of_year - 1 + hours / 24.0) / 365.0
    declination = (
        0.006918
        - 0.399912 * np.cos(angle)
        + 0.070257 * np.sin(angle)
        - 0.006758 * np.cos(2 * angle)
        + 0.000907 * np.sin(2 * angle)
        - 0.002697 * np.cos(3 * angle)
        + 0.00148 * np.sin(3 * angle)
    )
    equation_of_time = (
        229.18
        * (
            0.000075
            + 0.001868 * np.cos(angle)
            - 0.032077 * np.sin(angle)
            - 0.014615 * np.cos(2 * angle)
            - 0.040849 * np.sin(2 * angle)
        )
        / 60.0
    )
    distance = (
        1.00011
        + 0.034221 * np.cos(angle)
        + 0.00128 * np.sin(angle)
        + 0.000719 * np.cos(2 * angle)
        + 0.000077 * np.sin(2 * angle)
    )
    return np.asarray(declination), np.asarray(equation_of_time), np.asarray(distance)


def solar_elevation(
    time: xr.DataArray | pd.DatetimeIndex, latitude: pint.Quantity, longitude: pint.Quantity
) -> xr.DataArray:
    """
    Elevation of the sun above the horizon.

    Parameters
    ----------
    time : xarray.DataArray or pandas.DatetimeIndex
        Times, UTC.
    latitude : pint.Quantity
        Latitude, positive north.
    longitude : pint.Quantity
        Longitude, positive east.

    Returns
    -------
    xarray.DataArray
        Elevation along ``time``, degrees; negative below the horizon.
    """
    index = _time_index(time)
    phi = latitude.to("radian").magnitude
    declination, equation_of_time, _ = _orbit(index)
    hours = index.hour + index.minute / 60.0 + index.second / 3600.0
    solar_time = np.asarray(hours) + longitude.to("degree").magnitude / 15.0 + equation_of_time
    hour_angle = np.deg2rad(15.0 * (solar_time - 12.0))
    sine = np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(hour_angle)
    return _time_array(np.rad2deg(np.arcsin(np.clip(sine, -1.0, 1.0))), index, "degree")


def sun_over_cells(
    index: pd.DatetimeIndex, latitude: np.ndarray, longitude: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate the sun's path at many places at once, on bare numbers.

    The same formulas as :func:`solar_elevation` and :func:`top_of_atmosphere_shortwave`.

    Parameters
    ----------
    index : pandas.DatetimeIndex
        Times, UTC.
    latitude, longitude : numpy.ndarray
        Positions, degrees north and east.

    Returns
    -------
    tuple of numpy.ndarray
        The elevation of the sun in radians, ``(times, places)``, and the
        factor of the sun's distance along the times.
    """
    phi = np.deg2rad(np.asarray(latitude, dtype="float64"))[None, :]
    declination, equation_of_time, distance = _orbit(index)
    hours = np.asarray(index.hour + index.minute / 60.0 + index.second / 3600.0)
    solar_time = (hours + equation_of_time)[:, None] + np.asarray(longitude, dtype="float64")[None, :] / 15.0
    hour_angle = np.deg2rad(15.0 * (solar_time - 12.0))
    declination = np.asarray(declination)[:, None]
    sine = np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(hour_angle)
    return np.arcsin(np.clip(sine, -1.0, 1.0)), np.asarray(distance)


def top_of_atmosphere_shortwave(time: xr.DataArray | pd.DatetimeIndex, elevation_angle: xr.DataArray) -> xr.DataArray:
    """
    Shortwave radiation on a horizontal surface at the top of the atmosphere.

    Parameters
    ----------
    time : xarray.DataArray or pandas.DatetimeIndex
        Times, UTC.
    elevation_angle : xarray.DataArray
        :func:`solar_elevation` at those times.

    Returns
    -------
    xarray.DataArray
        Radiation along ``time``, W m^-2; zero with the sun below the horizon.
    """
    index = _time_index(time)
    _, _, distance = _orbit(index)
    sine = np.sin(elevation_angle.pint.to("radian").pint.dequantify().values)
    return _time_array(SOLAR_CONSTANT * distance * np.maximum(sine, 0.0), index, "W m^-2")


def clear_sky_shortwave(
    time: xr.DataArray | pd.DatetimeIndex, elevation_angle: xr.DataArray, elevation: pint.Quantity
) -> xr.DataArray:
    """
    Downward shortwave radiation at the surface under a clear sky.

    The FAO-56 form: the radiation at the top of the atmosphere times
    ``0.75 + 2e-5 z``, with ``z`` the surface elevation in metres.

    Parameters
    ----------
    time : xarray.DataArray or pandas.DatetimeIndex
        Times, UTC.
    elevation_angle : xarray.DataArray
        :func:`solar_elevation` at those times.
    elevation : pint.Quantity
        Surface elevation.

    Returns
    -------
    xarray.DataArray
        Radiation along ``time``, W m^-2.
    """
    transmissivity = 0.75 + 2e-5 * elevation.to("m").magnitude
    return top_of_atmosphere_shortwave(time, elevation_angle) * transmissivity


def longwave_down_estimate(
    air_temperature: xr.DataArray, relative_humidity: xr.DataArray, cloud_cover: xr.DataArray
) -> xr.DataArray:
    """
    Downward longwave radiation from screen-level air and cloud cover.

    Brutsaert's (1975) clear-sky emissivity, ``1.24 (e / T)^(1/7)`` with
    the vapour pressure in hPa, blended toward 0.976 under cloud with the
    square of the cloud cover (Konzelmann et al., 1994, in spirit).

    Parameters
    ----------
    air_temperature : xarray.DataArray
        Air temperature.
    relative_humidity : xarray.DataArray
        Relative humidity.
    cloud_cover : xarray.DataArray
        Cloud cover, 0 to 1.

    Returns
    -------
    xarray.DataArray
        Longwave radiation, W m^-2.
    """
    kelvin = air_temperature.pint.to("K").pint.dequantify()
    vapor = (
        relative_humidity.pint.to("dimensionless").pint.dequantify()
        * ebm_firn.saturation_vapor_pressure(air_temperature, "water").pint.to("hPa").pint.dequantify()
    )
    cloud = cloud_cover.pint.to("dimensionless").pint.dequantify()
    clear = 1.24 * (vapor / kelvin) ** (1.0 / 7.0)
    emissivity = clear * (1.0 - cloud**2) + 0.976 * cloud**2
    result = emissivity * ebm_firn.STEFAN_BOLTZMANN.magnitude * kelvin**4
    result.attrs = {}
    return result.pint.quantify("W m^-2")


@dataclass(frozen=True)
class Carra2Bias:  # pylint: disable=too-many-instance-attributes
    """
    Coefficients of the correction to CARRA2's 2 m air temperature.

    The same numbers as PISM's ``atmosphere.carra2_bias.*`` options, which
    ``pism-carra2-bias-correction`` fits; see :func:`carra2_bias`. The
    defaults are the best S4F calibration of December 2026.

    Attributes
    ----------
    background : pint.Quantity
        Bias far above the lowest terrain.
    excess : pint.Quantity
        Bias in excess of the background at sea level.
    scale_height : pint.Quantity
        Elevation over which the excess falls by a factor of e.
    cos, sin : pint.Quantity
        Coefficients of the annual cosine and sine at sea level.
    cos_gradient, sin_gradient : pint.Quantity
        Their change with elevation.
    z_min, z_max : pint.Quantity
        Outside this range of elevation the bias is evaluated at the nearer end.
    """

    background: pint.Quantity = ureg.Quantity(2.22, "delta_degC")
    excess: pint.Quantity = ureg.Quantity(3.09, "delta_degC")
    scale_height: pint.Quantity = ureg.Quantity(1250.0, "m")
    cos: pint.Quantity = ureg.Quantity(-1.45, "delta_degC")
    sin: pint.Quantity = ureg.Quantity(-0.57, "delta_degC")
    cos_gradient: pint.Quantity = ureg.Quantity(0.53, "delta_degC / km")
    sin_gradient: pint.Quantity = ureg.Quantity(0.12, "delta_degC / km")
    z_min: pint.Quantity = ureg.Quantity(625.0, "m")
    z_max: pint.Quantity = ureg.Quantity(5125.0, "m")


def carra2_bias(
    time: pd.DatetimeIndex, elevation: pint.Quantity, coefficients: Carra2Bias | None = None
) -> xr.DataArray:
    """
    Evaluate the correction to CARRA2's 2 m air temperature.

    As PISM's ``carra2_bias`` atmosphere model does, with ``z`` the surface
    elevation held within ``[z_min, z_max]`` and ``t`` the fraction of the
    calendar year::

        b = background + excess exp(-z / scale_height)
            + (cos + cos_gradient z) cos(2 pi t) + (sin + sin_gradient z) sin(2 pi t)

    The bias is added to the 2 m temperature.

    Parameters
    ----------
    time : pandas.DatetimeIndex
        Times at which to evaluate the bias.
    elevation : pint.Quantity
        Surface elevation.
    coefficients : Carra2Bias or None, optional
        The coefficients; the defaults of :class:`Carra2Bias` when None.

    Returns
    -------
    xarray.DataArray
        The bias along ``time``, a temperature difference.
    """
    index = pd.DatetimeIndex(time)
    bias = carra2_bias_values(index, float(elevation.to("m").magnitude), coefficients)
    return xr.DataArray(bias, dims="time", coords={"time": index}, name="carra2_bias").pint.quantify("delta_degC")


def carra2_bias_values(
    index: pd.DatetimeIndex, elevation: float | np.ndarray, coefficients: Carra2Bias | None = None
) -> np.ndarray:
    """
    Evaluate :func:`carra2_bias` on bare numbers, for one elevation or many.

    Parameters
    ----------
    index : pandas.DatetimeIndex
        Times, UTC.
    elevation : float or numpy.ndarray
        Surface elevation, m; an array gives a column for each.
    coefficients : Carra2Bias or None, optional
        The coefficients; the S4F calibration when None.

    Returns
    -------
    numpy.ndarray
        The bias, K, along the times, and along the elevations if they are an array.
    """
    c = coefficients or Carra2Bias()
    z = np.clip(np.asarray(elevation, dtype="float64"), c.z_min.to("m").magnitude, c.z_max.to("m").magnitude)
    year_start = pd.DatetimeIndex(index.year.astype(str) + "-01-01")
    year_seconds = np.where(index.is_leap_year, 366.0, 365.0) * 86400.0
    phase = 2.0 * np.pi * np.asarray((index - year_start).total_seconds()) / year_seconds
    phase = phase.reshape(phase.shape + (1,) * z.ndim)
    unit = "delta_degC"
    return (
        c.background.to(unit).magnitude
        + c.excess.to(unit).magnitude * np.exp(-z / c.scale_height.to("m").magnitude)
        + (c.cos.to(unit).magnitude + c.cos_gradient.to("delta_degC / m").magnitude * z) * np.cos(phase)
        + (c.sin.to(unit).magnitude + c.sin_gradient.to("delta_degC / m").magnitude * z) * np.sin(phase)
    )


def carra2_point(
    path: Path | str, x: float | None = None, y: float | None = None
) -> tuple[xr.Dataset, pint.Quantity, pint.Quantity, pint.Quantity]:
    """
    Read one cell of a monthly CARRA2 file made by the staging step.

    Parameters
    ----------
    path : Path or str
        A ``carra2_<rgi id>.nc`` file with ``air_temp``, ``precipitation``
        and ``orography`` on CARRA2's projected grid.
    x, y : float or None, optional
        Projected coordinates of the point, metres; the nearest cell is
        taken. The cell at the centre of the file when None.

    Returns
    -------
    tuple
        The cell's monthly series as a quantified dataset, and its
        latitude, longitude and elevation.
    """
    with xr.open_dataset(path, decode_coords="all") as ds:
        x = float(ds["x"].values[ds.sizes["x"] // 2]) if x is None else x
        y = float(ds["y"].values[ds.sizes["y"] // 2]) if y is None else y
        point = ds.sel(x=x, y=y, method="nearest").load()
        crs = CRS.from_wkt(ds["spatial_ref"].attrs["crs_wkt"])
    longitude, latitude = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(
        float(point["x"]), float(point["y"])
    )
    elevation = ureg.Quantity(float(point["orography"]), point["orography"].attrs.get("units", "m"))
    variables = [name for name in ("air_temp", "precipitation", "snowfall", "surface_albedo") if name in point]
    monthly = point[variables].drop_vars([c for c in point.coords if c != "time"], errors="ignore")
    for name in variables:
        monthly[name].attrs = {"units": point[name].attrs["units"]}
    return monthly.pint.quantify(), ureg.Quantity(latitude, "degree"), ureg.Quantity(longitude, "degree"), elevation


def synthetic_forcing(
    monthly: xr.Dataset,
    latitude: pint.Quantity,
    longitude: pint.Quantity,
    elevation: pint.Quantity,
    start: str,
    end: str,
    step: str = "1h",
    seed: int = 0,
    wet_days: int = 12,
    wind_speed: pint.Quantity = ureg.Quantity(4.0, "m s^-1"),
    diurnal_amplitude: pint.Quantity = ureg.Quantity(3.0, "delta_degC"),
    daily_spread: pint.Quantity = ureg.Quantity(3.0, "delta_degC"),
    source_elevation: pint.Quantity | None = None,
    lapse_rate: pint.Quantity = ureg.Quantity(6.5, "delta_degC / km"),
    bias: Carra2Bias | None = None,
) -> xr.Dataset:
    """
    Make up a complete sub-daily forcing from monthly temperature and precipitation.

    A placeholder for testing; see the module docstring. The rules:

    - **Air temperature**: the monthly means interpolated in time, plus a
      daily anomaly (a first-order autoregressive series, lag-one
      correlation 0.7) and a diurnal cycle that peaks at 15:00 local solar
      time. Neither changes the long-term mean. With ``source_elevation``
      the monthly means are first moved from there to the site with a
      constant lapse rate, and with ``bias`` :func:`carra2_bias` at the
      site's elevation is added, as PISM's ``elevation_change`` and
      ``carra2_bias`` atmosphere models do.
    - **Precipitation**: each month's total falls on ``wet_days`` days
      drawn at random, at an even rate, so the monthly total is kept.
    - **Relative humidity**: 90 % on wet days, 70 % on dry days.
    - **Cloud cover**: 0.9 on wet days, 0.4 on dry days.
    - **Air pressure**: the barometric formula at the site's elevation,
      with a constant scale height of 8 km.
    - **Wind speed**: constant.
    - **Shortwave down**: clear-sky radiation, at the middle of each step,
      reduced by ``1 - 0.75 C^3.4`` (Kasten and Czeplak, 1980).
    - **Longwave down**: :func:`longwave_down_estimate`.

    Parameters
    ----------
    monthly : xarray.Dataset
        Quantified monthly ``air_temp`` and ``precipitation`` along
        ``time``, as :func:`carra2_point` returns.
    latitude, longitude : pint.Quantity
        Position of the site.
    elevation : pint.Quantity
        Surface elevation of the site.
    start, end : str
        First time and the time after the last step, e.g. ``"1990-01-01"``.
    step : str, optional
        Time step, as a pandas frequency; three hours at most.
    seed : int, optional
        Seed of the random numbers, so a forcing can be made again.
    wet_days : int, optional
        Days with precipitation per month.
    wind_speed : pint.Quantity, optional
        The constant wind speed.
    diurnal_amplitude : pint.Quantity, optional
        Half the daily temperature range.
    daily_spread : pint.Quantity, optional
        Standard deviation of the daily temperature anomaly.
    source_elevation : pint.Quantity or None, optional
        Elevation the monthly temperature refers to, e.g. that of the CARRA2
        cell; the site's elevation when None.
    lapse_rate : pint.Quantity, optional
        Decrease of air temperature with elevation, used with ``source_elevation``.
    bias : Carra2Bias or None, optional
        Coefficients of the correction to CARRA2's 2 m temperature; none is
        applied when None.

    Returns
    -------
    xarray.Dataset
        The variables of :data:`FORCING_UNITS`, quantified, along ``time``
        (the start of each step, UTC), each marked ``source = "synthetic"``
        or ``"CARRA2 monthly, disaggregated"``.

    Raises
    ------
    ValueError
        If the monthly series does not cover the requested period.
    """
    index = pd.date_range(start, end, freq=step, inclusive="left")
    step_seconds = pd.Timedelta(step).total_seconds()
    rng = np.random.default_rng(seed)

    monthly_time = pd.DatetimeIndex(monthly["time"].values)
    monthly_period = monthly_time.to_period("M")
    wanted = index.to_period("M")
    missing = wanted.unique().difference(monthly_period)
    if len(missing):
        raise ValueError(f"the monthly series lacks {missing[0]} .. {missing[-1]}")
    month_of_step = monthly_period.get_indexer(wanted)

    # Air temperature: interpolate between the middles of the months.
    monthly_kelvin = monthly["air_temp"].pint.to("K").pint.dequantify().values
    middle = monthly_period.start_time + (monthly_period.end_time - monthly_period.start_time) / 2
    origin = pd.Timestamp("1970-01-01")
    kelvin = np.interp((index - origin).total_seconds(), (middle - origin).total_seconds(), monthly_kelvin)
    if source_elevation is not None:
        kelvin = kelvin + (lapse_rate * (source_elevation - elevation)).to("delta_degC").magnitude
    if bias is not None:
        kelvin = kelvin + carra2_bias(index, elevation, bias).pint.dequantify().values
    days = index.normalize()
    unique_days, day_of_step = np.unique(days, return_inverse=True)
    anomaly = np.zeros(len(unique_days))
    noise = rng.standard_normal(len(unique_days)) * daily_spread.to("delta_degC").magnitude
    for i in range(1, len(unique_days)):
        anomaly[i] = 0.7 * anomaly[i - 1] + np.sqrt(1.0 - 0.7**2) * noise[i]
    middle_hour = index.hour + index.minute / 60.0 + step_seconds / 7200.0
    local_hour = np.asarray(middle_hour) + longitude.to("degree").magnitude / 15.0
    diurnal = diurnal_amplitude.to("delta_degC").magnitude * np.cos(2.0 * np.pi * (local_hour - 15.0) / 24.0)
    kelvin = kelvin + anomaly[day_of_step] + diurnal

    # Precipitation: the month's total on a few wet days.
    monthly_rate = monthly["precipitation"].pint.to("kg m^-2 s^-1").pint.dequantify().values
    wet = np.zeros(len(unique_days), dtype=bool)
    weight = np.zeros(len(unique_days))
    day_period = pd.DatetimeIndex(unique_days).to_period("M")
    for period in day_period.unique():
        members = np.flatnonzero(day_period == period)
        chosen = rng.choice(members, size=min(wet_days, len(members)), replace=False)
        wet[chosen] = True
        # Whole months keep their total; a month cut by start or end keeps its rate.
        weight[chosen] = len(members) / len(chosen)
    precipitation = monthly_rate[month_of_step] * weight[day_of_step]

    wet_step = wet[day_of_step]
    humidity = np.where(wet_step, 0.9, 0.7)
    cloud = np.where(wet_step, 0.9, 0.4)
    pressure = np.full(len(index), 101325.0 * np.exp(-elevation.to("m").magnitude / 8000.0))

    air_temperature = _time_array(kelvin, index, "K")
    relative_humidity = _time_array(humidity, index, "dimensionless")
    cloud_cover = _time_array(cloud, index, "dimensionless")
    sun = solar_elevation(index + pd.Timedelta(step) / 2, latitude, longitude).assign_coords(time=index)
    shortwave = clear_sky_shortwave(index, sun, elevation) * (1.0 - 0.75 * cloud_cover**3.4)

    forcing = xr.Dataset(
        {
            "air_temperature": air_temperature,
            "relative_humidity": relative_humidity,
            "air_pressure": _time_array(pressure, index, "Pa"),
            "wind_speed": _time_array(np.full(len(index), wind_speed.to("m s^-1").magnitude), index, "m s^-1"),
            "precipitation": _time_array(precipitation, index, "kg m^-2 s^-1"),
            "shortwave_down": shortwave,
            "longwave_down": longwave_down_estimate(air_temperature, relative_humidity, cloud_cover),
        }
    )
    for name in forcing.data_vars:
        disaggregated = name in ("air_temperature", "precipitation")
        forcing[name].attrs["source"] = "CARRA2 monthly, disaggregated" if disaggregated else "synthetic"
    forcing.attrs["seed"] = seed
    return forcing


#: Fields of a daily CARRA2 cut-out the forcing is made from, and the units they are read in.
DAILY_UNITS = {
    "air_temp": "K",
    "relative_humidity": "percent",
    "surface_pressure": "Pa",
    "wind_speed": "m s^-1",
    "precipitation": "kg m^-2 day^-1",
    "shortwave_down": "W m^-2",
    "longwave_down": "W m^-2",
}


def carra2_daily_point(
    path: Path | str, latitude: pint.Quantity, longitude: pint.Quantity
) -> tuple[xr.Dataset, pint.Quantity, pint.Quantity, pint.Quantity]:
    """
    Read the cell nearest a site of a daily CARRA2 cut-out.

    Parameters
    ----------
    path : Path or str
        A file ``scripts/ebm_firn_carra2_cutout.py`` wrote, with the fields of
        :data:`DAILY_UNITS` and ``orography`` on CARRA2's projected grid.
    latitude, longitude : pint.Quantity
        Position of the site.

    Returns
    -------
    tuple
        The cell's daily series as a quantified dataset, and its latitude,
        longitude and elevation.

    Raises
    ------
    ValueError
        If the file does not cover the site.
    """
    north, east = float(latitude.to("degree").magnitude), float(longitude.to("degree").magnitude)
    with xr.open_dataset(path, decode_coords="all") as ds:
        crs = CRS.from_wkt(ds["spatial_ref"].attrs["crs_wkt"])
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(east, north)
        grid_x, grid_y = ds["x"].values, ds["y"].values
        half = 0.5 * abs(float(grid_x[1] - grid_x[0]))
        if not (grid_x.min() - half <= x <= grid_x.max() + half and grid_y.min() - half <= y <= grid_y.max() + half):
            raise ValueError(f"{path} does not cover {north:.3f} N, {east:.3f} E")
        point = ds.sel(x=x, y=y, method="nearest").load()
    cell_east, cell_north = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(
        float(point["x"]), float(point["y"])
    )
    daily = xr.Dataset(coords={"time": point["time"].values})
    for name, units in DAILY_UNITS.items():
        # The units are CF's ("W m-2") and the CDS's ("m s**-1", "%"), which cf_xarray teaches pint to read.
        daily[name] = ("time", point[name].values.astype("float64"), {"units": point[name].attrs["units"]})
    daily = daily.pint.quantify()
    for name, units in DAILY_UNITS.items():
        daily[name] = daily[name].pint.to(units)
    elevation = ureg.Quantity(float(point["orography"]), point["orography"].attrs.get("units", "m"))
    return daily, ureg.Quantity(cell_north, "degree"), ureg.Quantity(cell_east, "degree"), elevation


def _metres(elevation: pint.Quantity | xr.DataArray) -> float | xr.DataArray:
    """
    Strip an elevation of its units.

    Parameters
    ----------
    elevation : pint.Quantity or xarray.DataArray
        One elevation, or a quantified array of them.

    Returns
    -------
    float or xarray.DataArray
        Metres.
    """
    if isinstance(elevation, xr.DataArray):
        return elevation.pint.to("m").pint.dequantify()
    return float(elevation.to("m").magnitude)


def move_to_elevation(
    daily: xr.Dataset,
    source_elevation: pint.Quantity | xr.DataArray,
    elevation: pint.Quantity | xr.DataArray,
    lapse_rate: pint.Quantity = ureg.Quantity(6.5, "delta_degC / km"),
    longwave_gradient: pint.Quantity = ureg.Quantity(0.0, "W m^-2 km^-1"),
    precipitation_gradient: pint.Quantity = ureg.Quantity(0.0, "km^-1"),
) -> xr.Dataset:
    """
    Move the weather of one elevation to another.

    - **Air temperature** falls with elevation at ``lapse_rate``.
    - **Air pressure** falls with a scale height of 8 km.
    - **Longwave down** changes by ``longwave_gradient`` per unit of elevation.
    - **Precipitation** is multiplied by ``1 + precipitation_gradient *
      rise`` and is never negative.
    - **Relative humidity, wind speed, shortwave down** stay as they are.

    Parameters
    ----------
    daily : xarray.Dataset
        Quantified fields of :data:`DAILY_UNITS`.
    source_elevation : pint.Quantity or xarray.DataArray
        Elevation the fields refer to; an array is matched to them by its dimensions.
    elevation : pint.Quantity or xarray.DataArray
        Elevation they are moved to.
    lapse_rate : pint.Quantity, optional
        Decrease of air temperature with elevation.
    longwave_gradient : pint.Quantity, optional
        Change of the longwave radiation with elevation; negative where it falls.
    precipitation_gradient : pint.Quantity, optional
        Relative change of the precipitation with elevation.

    Returns
    -------
    xarray.Dataset
        The same fields at ``elevation``, quantified.
    """
    rise = _metres(elevation) - _metres(source_elevation)
    moved = daily.copy()

    def bare(name: str) -> xr.DataArray:
        """
        Return a field without its units.

        Parameters
        ----------
        name : str
            A field of :data:`DAILY_UNITS`.

        Returns
        -------
        xarray.DataArray
            The values, in the units of :data:`DAILY_UNITS`.
        """
        return daily[name].pint.to(DAILY_UNITS[name]).pint.dequantify()

    def put(name: str, values: xr.DataArray) -> None:
        """
        Store a field with its units.

        Parameters
        ----------
        name : str
            A field of :data:`DAILY_UNITS`.
        values : xarray.DataArray
            The values, in the units of :data:`DAILY_UNITS`.
        """
        values = values.transpose(*daily[name].dims, ...).astype(daily[name].dtype)
        moved[name] = values.assign_attrs(daily[name].attrs).pint.quantify(DAILY_UNITS[name])

    put("air_temp", bare("air_temp") - lapse_rate.to("delta_degC / m").magnitude * rise)
    put("surface_pressure", bare("surface_pressure") * np.exp(-rise / 8000.0))
    gradient = longwave_gradient.to("W m^-2 m^-1").magnitude
    if gradient:
        put("longwave_down", (bare("longwave_down") + gradient * rise).clip(min=0.0))
    gradient = precipitation_gradient.to("m^-1").magnitude
    if gradient:
        put("precipitation", bare("precipitation") * (1.0 + gradient * rise).clip(min=0.0))
    return moved


def daily_forcing(
    daily: xr.Dataset,
    latitude: pint.Quantity,
    longitude: pint.Quantity,
    elevation: pint.Quantity,
    start: str,
    end: str,
    step: str = "1h",
    diurnal_amplitude: pint.Quantity = ureg.Quantity(3.0, "delta_degC"),
    source_elevation: pint.Quantity | None = None,
    lapse_rate: pint.Quantity = ureg.Quantity(6.5, "delta_degC / km"),
    bias: Carra2Bias | None = None,
    precipitation_factor: float = 1.0,
) -> xr.Dataset:
    """
    Spread daily means over the hours to make a sub-daily forcing.

    Every step takes the values of its day, in UTC as the daily means are. The rules:

    - **Shortwave down**: the day's mean is spread as the radiation at the
      top of the atmosphere is, at the middle of each step, so the sun
      rises and sets and the day's total is kept.
    - **Air temperature**: the day's mean plus a cycle that peaks at 15:00
      local solar time, as in :func:`synthetic_forcing`; its mean over a
      day is zero. With ``bias`` :func:`carra2_bias` at the site's
      elevation is added.
    - **Air temperature and pressure**: with ``source_elevation`` the means
      are first moved from there to the site by :func:`move_to_elevation`.
    - **Precipitation**: the day's total at an even rate, times ``precipitation_factor``.
    - **Relative humidity, wind speed, longwave down**: the day's mean in
      every step, at the site as at ``source_elevation``.

    Parameters
    ----------
    daily : xarray.Dataset
        Quantified daily fields of :data:`DAILY_UNITS` along ``time``, as
        :func:`carra2_daily_point` returns.
    latitude, longitude : pint.Quantity
        Position of the site.
    elevation : pint.Quantity
        Surface elevation of the site.
    start, end : str
        First time and the time after the last step, UTC.
    step : str, optional
        Time step, as a pandas frequency; three hours at most.
    diurnal_amplitude : pint.Quantity, optional
        Half the daily temperature range.
    source_elevation : pint.Quantity or None, optional
        Elevation the daily fields refer to, e.g. that of the CARRA2 cell;
        the site's elevation when None.
    lapse_rate : pint.Quantity, optional
        Decrease of air temperature with elevation, used with ``source_elevation``.
    bias : Carra2Bias or None, optional
        Coefficients of the correction to CARRA2's 2 m temperature; none is
        applied when None.
    precipitation_factor : float, optional
        Multiplier of the precipitation.

    Returns
    -------
    xarray.Dataset
        The variables of :data:`FORCING_UNITS`, quantified, along ``time``
        (the start of each step, UTC), each with a ``source``.

    Raises
    ------
    ValueError
        If the daily series does not cover the requested period.
    """
    index = pd.date_range(start, end, freq=step, inclusive="left")
    step_seconds = pd.Timedelta(step).total_seconds()
    days = pd.DatetimeIndex(daily["time"].values).normalize()
    day_of_step = days.get_indexer(index.normalize())
    if (day_of_step < 0).any():
        missing = index.normalize()[day_of_step < 0]
        raise ValueError(f"the daily series lacks {missing[0]:%Y-%m-%d} .. {missing[-1]:%Y-%m-%d}")

    def of_day(name: str) -> np.ndarray:
        """
        Give every step the value of its day.

        Parameters
        ----------
        name : str
            A field of :data:`DAILY_UNITS`.

        Returns
        -------
        numpy.ndarray
            The values, in the units of :data:`DAILY_UNITS`.
        """
        return daily[name].pint.to(DAILY_UNITS[name]).pint.dequantify().values[day_of_step]

    if source_elevation is not None:
        daily = move_to_elevation(daily, source_elevation, elevation, lapse_rate)
    kelvin = of_day("air_temp")
    if bias is not None:
        kelvin = kelvin + carra2_bias(index, elevation, bias).pint.dequantify().values
    middle_hour = index.hour + index.minute / 60.0 + step_seconds / 7200.0
    local_hour = np.asarray(middle_hour) + longitude.to("degree").magnitude / 15.0
    kelvin = kelvin + diurnal_amplitude.to("delta_degC").magnitude * np.cos(2.0 * np.pi * (local_hour - 15.0) / 24.0)

    # The sun over whole days, so that a first or last day that is cut keeps its share.
    whole = pd.date_range(
        index[0].normalize(), index[-1].normalize() + pd.Timedelta(days=1), freq=step, inclusive="left"
    )
    sun = solar_elevation(whole + pd.Timedelta(step) / 2, latitude, longitude)
    above = pd.Series(top_of_atmosphere_shortwave(whole, sun).pint.dequantify().values, index=whole)
    mean_of_day = above.groupby(whole.normalize()).transform("mean")
    share = (above / mean_of_day.where(mean_of_day > 0.0)).fillna(0.0).reindex(index).to_numpy()

    forcing = xr.Dataset(
        {
            "air_temperature": _time_array(kelvin, index, "K"),
            "relative_humidity": _time_array(
                np.clip(of_day("relative_humidity") / 100.0, 0.0, 1.0), index, "dimensionless"
            ),
            "air_pressure": _time_array(of_day("surface_pressure"), index, "Pa"),
            "wind_speed": _time_array(of_day("wind_speed"), index, "m s^-1"),
            "precipitation": _time_array(
                of_day("precipitation") * precipitation_factor / 86400.0, index, "kg m^-2 s^-1"
            ),
            "shortwave_down": _time_array(of_day("shortwave_down") * share, index, "W m^-2"),
            "longwave_down": _time_array(of_day("longwave_down"), index, "W m^-2"),
        }
    )
    sources = {
        "air_temperature": "daily mean, moved to the site, with a daily cycle",
        "air_pressure": "daily mean, moved to the site",
        "precipitation": "daily total at an even rate",
        "shortwave_down": "daily mean, spread as the sun at the top of the atmosphere",
    }
    for name in forcing.data_vars:
        forcing[name].attrs["source"] = sources.get(str(name), "daily mean")
    return forcing


#: Columns of the hourly level-2 files of the USGS weather-station release,
#: the names they get here, and the factor that turns them into the units of
#: :data:`STATION_UNITS`.
USGS_COLUMNS = {
    "site_temp_USGS": ("air_temperature", 1.0),
    "RelHum": ("relative_humidity", 0.01),
    "Barom": ("air_pressure", 1000.0),
    "WindSpeed": ("wind_speed", 1.0),
    "ShortwaveIn": ("shortwave_down", 1.0),
    "LongwaveIn": ("longwave_down", 1.0),
    "Precip_Weighing_Incremental": ("precipitation_weighing", 1.0),
    "Precip_Stage_Incremental": ("precipitation_stage", 1.0),
    "Precip_Disdrometer_Incremental": ("precipitation_disdrometer", 1.0),
}

#: Units of what :func:`read_usgs_station` returns; precipitation is the amount in the hour.
STATION_UNITS = {
    "air_temperature": "degC",
    "relative_humidity": "dimensionless",
    "air_pressure": "Pa",
    "wind_speed": "m s^-1",
    "shortwave_down": "W m^-2",
    "longwave_down": "W m^-2",
    "precipitation": "kg m^-2",
}


def read_usgs_station(directory: Path | str, utc_offset: float | None = None, hour_ending: bool = True) -> pd.DataFrame:
    """
    Read the hourly level-2 files of one USGS glacier-adjacent weather station.

    Parameters
    ----------
    directory : Path or str
        A station's ``LVL2`` directory, with its ``*_hourly_LVL2_<year>.csv`` files.
    utc_offset : float or None, optional
        Hours to add to ``local_time`` to get UTC, for a station whose files
        have no ``UTC_time`` column (Wolverine 1420 m: 9, Alaska Standard
        Time all year). With None the ``UTC_time`` column is used.
    hour_ending : bool, optional
        Take a time stamp as the end of the hour it stands for, and move it
        to the start. The release does not say which it is; the shortwave
        radiation at Wolverine 1420 m follows the sun best as hour-ending.

    Returns
    -------
    pandas.DataFrame
        The columns of :data:`USGS_COLUMNS` the station has, renamed and in
        the units of :data:`STATION_UNITS`, on an hourly UTC index of the
        start of each hour, without gaps; hours the files lack are NaN.

    Raises
    ------
    FileNotFoundError
        If the directory holds no hourly file.
    ValueError
        If the files have no ``UTC_time`` and no offset is given.
    """
    files = sorted(Path(directory).glob("*_hourly_LVL2_*.csv"))
    if not files:
        raise FileNotFoundError(f"no *_hourly_LVL2_*.csv in {directory}")
    raw = pd.concat([pd.read_csv(file, low_memory=False) for file in files], ignore_index=True)
    if utc_offset is not None:
        time = pd.to_datetime(raw["local_time"], format="mixed") + pd.Timedelta(hours=utc_offset)
    elif "UTC_time" in raw:
        time = pd.to_datetime(raw["UTC_time"], format="mixed")
    else:
        raise ValueError(f"the files in {directory} have no UTC_time; give utc_offset")
    if hour_ending:
        time = time - pd.Timedelta(hours=1)
    keep = time.notna().to_numpy()
    station = pd.DataFrame(
        {
            name: raw[column].to_numpy()[keep] * factor
            for column, (name, factor) in USGS_COLUMNS.items()
            if column in raw
        },
        index=pd.DatetimeIndex(time[keep], name="time"),
    )
    station = station[~station.index.duplicated()].sort_index()
    return station.reindex(pd.date_range(station.index[0], station.index[-1], freq="1h", name="time"))


def station_forcing(
    station: pd.DataFrame,
    latitude: pint.Quantity,
    longitude: pint.Quantity,
    elevation: pint.Quantity,
    start: str,
    end: str,
    precipitation: str = "precipitation_weighing",
    shortwave: pd.Series | None = None,
    maximum_gap: int = 24,
) -> xr.Dataset:
    """
    Build the model's hourly forcing from a weather-station record.

    Measured series are taken as they are; gaps of up to ``maximum_gap``
    hours are filled by interpolating in time, and hours without a
    precipitation record count as dry. What the station does not measure is
    estimated:

    - **Air pressure**: the barometric formula at the site's elevation,
      with a scale height of 8 km.
    - **Longwave down**: :func:`longwave_down_estimate`, with the cloud
      cover of each day from the measured shortwave radiation: one minus the
      ratio of the day's sum to that under a clear sky, counting hours with
      the sun more than 5 degrees up. Days without such hours take the cloud
      cover of the nearest day that has them.

    Each variable carries ``source`` (``"measured"`` or ``"estimated"``)
    and ``filled``, the number of hours filled in.

    Parameters
    ----------
    station : pandas.DataFrame
        An hourly record, as :func:`read_usgs_station` returns.
    latitude, longitude : pint.Quantity
        Position of the station.
    elevation : pint.Quantity
        Its elevation.
    start, end : str
        First hour and the hour after the last, UTC.
    precipitation : str, optional
        The column to take precipitation from. The release's gauges catch
        snow differently and are not to be merged.
    shortwave : pandas.Series or None, optional
        Downward shortwave radiation from elsewhere, W m^-2 on an hourly UTC
        index, e.g. from a second station nearby; ``station`` has to have
        ``shortwave_down`` when None.
    maximum_gap : int, optional
        Longest gap, in hours, that is filled by interpolation.

    Returns
    -------
    xarray.Dataset
        The variables of :data:`FORCING_UNITS`, quantified, along ``time``.

    Raises
    ------
    ValueError
        If a variable is not there at all or has a gap longer than ``maximum_gap``.
    """
    index = pd.date_range(start, end, freq="1h", inclusive="left", name="time")
    record = station.reindex(index)
    if shortwave is not None:
        record["shortwave_down"] = shortwave.reindex(index)
    filled: dict[str, int] = {}

    def series(name: str) -> np.ndarray:
        """
        One measured series over the period, its short gaps filled.

        Parameters
        ----------
        name : str
            The column.

        Returns
        -------
        numpy.ndarray
            The values.
        """
        if name not in record or record[name].notna().sum() == 0:
            raise ValueError(f"the station has no {name} between {start} and {end}")
        values = record[name]
        missing = values.isna()
        run = missing.groupby((~missing).cumsum()).sum()
        if run.max() > maximum_gap:
            first = values.index[int(np.flatnonzero(missing.to_numpy())[0])]
            raise ValueError(f"{name} has a gap of {int(run.max())} hours; the first hour missing is {first}")
        filled[name] = int(missing.sum())
        return values.interpolate(limit_direction="both").to_numpy()

    kelvin = series("air_temperature") + 273.15
    humidity = np.clip(series("relative_humidity"), 0.0, 1.0)
    wind = np.maximum(series("wind_speed"), 0.0)
    sun = solar_elevation(index + pd.Timedelta("30min"), latitude, longitude).assign_coords(time=index)
    clear = clear_sky_shortwave(index, sun, elevation).pint.dequantify().to_series()
    high_sun = sun.pint.to("degree").pint.dequantify().to_series() > 5.0
    measured_shortwave = np.maximum(series("shortwave_down"), 0.0)
    shortwave_down = np.where(clear.to_numpy() > 0.0, measured_shortwave, 0.0)

    if precipitation not in record or record[precipitation].notna().sum() == 0:
        raise ValueError(f"the station has no {precipitation} between {start} and {end}")
    filled["precipitation"] = int(record[precipitation].isna().sum())
    amount = np.maximum(record[precipitation].fillna(0.0).to_numpy(), 0.0)

    if "air_pressure" in record and record["air_pressure"].notna().sum() > 0:
        pressure, pressure_source = series("air_pressure"), "measured"
    else:
        pressure = np.full(len(index), 101325.0 * np.exp(-elevation.to("m").magnitude / 8000.0))
        pressure_source = "estimated"

    air_temperature = _time_array(kelvin, index, "K")
    relative_humidity = _time_array(humidity, index, "dimensionless")
    if "longwave_down" in record and record["longwave_down"].notna().sum() > 0:
        longwave, longwave_source = _time_array(series("longwave_down"), index, "W m^-2"), "measured"
    else:
        day = index.normalize()
        seen = pd.Series(np.where(high_sun, shortwave_down, 0.0), index=index).groupby(day).sum()
        possible = pd.Series(np.where(high_sun, clear, 0.0), index=index).groupby(day).sum()
        cloud = (1.0 - seen / possible.where(possible > 0.0)).clip(0.0, 1.0)
        cloud = cloud.interpolate(method="nearest").bfill().ffill().fillna(0.5)
        cloud_cover = _time_array(cloud.reindex(day).to_numpy(), index, "dimensionless")
        longwave = longwave_down_estimate(air_temperature, relative_humidity, cloud_cover)
        longwave_source = "estimated"

    forcing = xr.Dataset(
        {
            "air_temperature": air_temperature,
            "relative_humidity": relative_humidity,
            "air_pressure": _time_array(pressure, index, "Pa"),
            "wind_speed": _time_array(wind, index, "m s^-1"),
            "precipitation": _time_array(amount / 3600.0, index, "kg m^-2 s^-1"),
            "shortwave_down": _time_array(shortwave_down, index, "W m^-2"),
            "longwave_down": longwave,
        }
    )
    sources = {"air_pressure": pressure_source, "longwave_down": longwave_source}
    for name in forcing.data_vars:
        forcing[name].attrs["source"] = sources.get(name, "measured")
        forcing[name].attrs["filled"] = filled.get(name, 0)
    forcing["precipitation"].attrs["gauge"] = precipitation
    return forcing


#: Columns of the season files of the weather station on Storglaciaren, in
#: lower case, and the names they get here.
TARFALA_COLUMNS = {
    "airt2_avg": "air_temperature",
    "rh2": "relative_humidity",
    "wspeed": "wind_speed",
    "swin_avg": "shortwave_down",
    "swout_avg": "shortwave_up",
    "lwin_avg": "longwave_down",
    "lwout_avg": "longwave_up",
    "rain_tot": "precipitation",
}


def read_tarfala_station(
    directory: Path | str, utc_offset: float = 1.0, maximum_rain: float = 10.0, calm_limit: int = 6
) -> pd.DataFrame:
    """
    Read the records of the weather station on Storglaciaren.

    The station stands on the ice near stake 15C and is run from spring to
    autumn; each season is one file of 10 or 15 minute records, stamped in
    UTC+1. They are averaged over each hour (the rain is summed), taking a
    time stamp as the end of its interval; an hour with fewer than three
    records is missing. What the files hold is not all measurement:

    - **Longwave radiation** is absolute until 2020. From 2022 the files
      hold the signal of the thermopile, the radiation less what the sensor
      itself emits, with medians near -30 W m^-2. The sensor's emission at
      the air temperature is added to those, which puts the upward stream
      of the later seasons where that of the earlier ones is, near
      315 W m^-2 over melting ice.
    - **Relative humidity** under 5 percent is taken as missing: the sensor
      reads about 0.3 from late August 2025 on.
    - **Rain** over ``maximum_rain`` in one record is taken as missing; the
      2022 file has hundreds of records of up to 357 mm in ten minutes.
    - **Wind** that is exactly zero for more than ``calm_limit`` hours on
      end is taken as missing; the sensor stood still for a third of 2022.

    The gauge is a tipping bucket and records rain only, so snowfall is
    missing from ``precipitation``.

    Parameters
    ----------
    directory : Path or str
        Folder with the season files, ``*.csv``.
    utc_offset : float, optional
        Hours the time stamps are ahead of UTC.
    maximum_rain : float, optional
        Largest rain in one record that is believed, mm.
    calm_limit : int, optional
        Longest run of hours without wind that is believed.

    Returns
    -------
    pandas.DataFrame
        The series of :data:`TARFALA_COLUMNS` in the units of
        :data:`STATION_UNITS`, with the upward radiation streams in
        W m^-2, on an hourly UTC index of the start of each hour, without
        gaps; hours without records, the winters among them, are NaN.

    Raises
    ------
    FileNotFoundError
        If the directory holds no season file.
    """
    files = sorted(Path(directory).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no *.csv in {directory}")
    seasons = []
    for file in files:
        raw = pd.read_csv(file, na_values=["NaN", "NAN"], low_memory=False)
        raw.columns = [column.strip().lower() for column in raw.columns]
        time = pd.to_datetime(raw["timestamp"], errors="coerce") - pd.Timedelta(hours=utc_offset)
        season = pd.DataFrame(
            {
                name: pd.to_numeric(raw[column], errors="coerce").to_numpy()
                for column, name in TARFALA_COLUMNS.items()
                if column in raw
            },
            index=pd.DatetimeIndex(time, name="time"),
        )
        season = season[season.index.notna()]
        for name in ("longwave_down", "longwave_up"):
            if name in season and season[name].median() < 100.0:
                season[name] += ebm_firn.STEFAN_BOLTZMANN.magnitude * (season["air_temperature"] + 273.15) ** 4
        seasons.append(season)
    records = pd.concat(seasons)
    records = records[~records.index.duplicated()].sort_index()
    records["relative_humidity"] = (
        0.01 * records["relative_humidity"].where(records["relative_humidity"] >= 5.0)
    ).clip(upper=1.0)
    records["precipitation"] = records["precipitation"].where(records["precipitation"] <= maximum_rain)
    for name in ("shortwave_down", "shortwave_up"):
        records[name] = records[name].clip(lower=0.0)

    hours = records.resample("1h", closed="right", label="left")
    station = hours.mean().where(hours.count() >= 3)
    station["precipitation"] = hours["precipitation"].sum(min_count=3)
    station = station.reindex(pd.date_range(station.index[0], station.index[-1], freq="1h", name="time"))
    calm = station["wind_speed"] == 0.0
    run = calm.groupby((~calm).cumsum()).transform("sum")
    station["wind_speed"] = station["wind_speed"].where(~(calm & (run > calm_limit)))
    return station
