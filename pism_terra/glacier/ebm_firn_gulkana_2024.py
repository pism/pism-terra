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
Run EBM-Firn at site B of Gulkana Glacier over the 2024 melt season.

Wilson et al. (2026, doi:10.1017/jog.2026.10154) validate PEBSI with a
weather station they ran on the ice at site B from April to August 2024,
and with the surface height, albedo and snow temperature measured beside
it (doi:10.5281/zenodo.17912539). This runs EBM-Firn with the same forcing
and sets it against the same measurements:

- the forcing is ``1_meteo/single_summer_sim_data.csv``, the hourly series
  PEBSI was run with: the station's air temperature, humidity, pressure,
  wind speed and incoming shortwave radiation, and the incoming longwave
  radiation of the USGS station on the nunatak, as the station's own
  failed. There is **no precipitation**: the station did not measure it,
  the USGS gauge has no record that summer, and PEBSI took it from MERRA-2,
  which is not used here. Summer snowfall, which raises the albedo and the
  surface, is therefore missing;
- the run starts from the snow depth and density the USGS measured at the
  site on its spring date, at the mean temperature of the snow temperature
  sensors when they were put in, and with the first albedo the station
  measured;
- the summer balance is compared with the USGS stake, the daily surface
  height with GNSS reflectometry and the time-lapse camera, the daily
  albedo with the station's, the day the ice came out with the camera's,
  and the day each snow temperature sensor reached the melting point with
  the model's temperature at its depth.

With ``--measured-albedo`` the station's daily albedo replaces the model's.
With ``--spin-up`` and a monthly CARRA2 file of the staging step the run
starts from a column spun up with a forcing made from the ten years of
CARRA2 before it (see :mod:`pism_terra.glacier.ebm_firn_stakes`); the snow the
spin-up leaves is replaced by the measured one.

:func:`main` is what ``scripts/ebm_firn_gulkana_2024.py`` runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from pism_terra.glacier import ebm_firn_model, ebm_firn_stakes
from pism_terra.glacier.ebm_firn import ureg

#: Latitude, longitude and elevation of the station at site B, from ``site_locations.csv``.
SITE_B = (63.285514, -145.410336, 1682.0)

#: Hours the local time the data release uses is behind UTC.
LOCAL_OFFSET = 8

#: Columns of the forcing file, the names they get here, and the factor that
#: turns them into the units of ``FORCING_UNITS`` but for the temperature, in degC.
FORCING_COLUMNS = {
    "temp": ("air_temperature", 1.0),
    "rh": ("relative_humidity", 0.01),
    "sp": ("air_pressure", 1.0),
    "wind": ("wind_speed", 1.0),
    "SWin": ("shortwave_down", 1.0 / 3600.0),
    "LWin": ("longwave_down", 1.0 / 3600.0),
}


def read_forcing(data: Path | str) -> xr.Dataset:
    """
    Read the hourly forcing PEBSI was run with.

    Parameters
    ----------
    data : Path or str
        The folder ``gulkana_2024_data`` of the data release.

    Returns
    -------
    xarray.Dataset
        The variables of ``FORCING_UNITS`` along ``time`` (UTC, the start of
        each hour), with ``units`` and ``source`` attributes; the
        precipitation is zero.

    Raises
    ------
    ValueError
        If the series has gaps.
    """
    table = pd.read_csv(Path(data) / "1_meteo" / "single_summer_sim_data.csv")
    index = pd.DatetimeIndex(pd.to_datetime(table["TIMESTAMP"], format="%m/%d/%Y %H:%M"), name="time")
    if table[list(FORCING_COLUMNS)].isna().any().any() or not (np.diff(index) == np.timedelta64(1, "h")).all():
        raise ValueError("the forcing of the data release has gaps")
    units = {
        "air_temperature": "degC",
        "relative_humidity": "dimensionless",
        "air_pressure": "Pa",
        "wind_speed": "m s^-1",
        "shortwave_down": "W m^-2",
        "longwave_down": "W m^-2",
    }
    forcing = xr.Dataset(coords={"time": index})
    for column, (name, factor) in FORCING_COLUMNS.items():
        source = "USGS station at 1725 m" if name == "longwave_down" else "station on the ice at site B"
        forcing[name] = ("time", table[column].to_numpy() * factor, {"units": units[name], "source": source})
    forcing["precipitation"] = ("time", np.zeros(len(index)), {"units": "kg m^-2 s^-1", "source": "none: not measured"})
    return forcing


def read_albedo(data: Path | str) -> pd.Series:
    """
    Read the daily albedo of the station.

    Parameters
    ----------
    data : Path or str
        The folder ``gulkana_2024_data`` of the data release.

    Returns
    -------
    pandas.Series
        Albedo by local day, the mean of 10:00 to 14:00 local time.
    """
    table = pd.read_csv(Path(data) / "5_albedo" / "gulkanaB_daily_albedo_2024.csv", parse_dates=["date"])
    return table.set_index("date")["albedo"]


def read_surface_height(data: Path | str, site: str = "B") -> pd.DataFrame:
    """
    Read the daily surface height of a site.

    Parameters
    ----------
    data : Path or str
        The folder ``gulkana_2024_data`` of the data release.
    site : str, optional
        Name of the site.

    Returns
    -------
    pandas.DataFrame
        By day: ``gnss`` and its error ``gnss_sigma`` from GNSS
        reflectometry, ``camera`` from the time-lapse camera at the stake,
        all in metres relative to 18 April 2024, and ``surface``, what the
        camera saw (``Snow``, ``Ice`` or ``No Data``). Whatever a site lacks
        is left out.
    """
    folder = Path(data) / "3_surface_height_change"
    parts = []
    gnss = folder / f"gulkana{site}_GNSSIR_2024.csv"
    if gnss.exists():
        table = pd.read_csv(gnss, parse_dates=["Date"]).set_index("Date")
        parts.append(table.rename(columns={"CMB": "gnss", "sigma": "gnss_sigma"}))
    camera = folder / f"gulkana{site}_stake_2024.csv"
    if camera.exists():
        table = pd.read_csv(camera, parse_dates=["Date"]).set_index("Date")
        # The release spells the column sfc_tye.
        table.columns = ["camera", "surface"][: len(table.columns)]
        parts.append(table)
    heights = pd.concat(parts, axis=1).sort_index()
    heights.index.name = "date"
    return heights


def read_snow_temperature(data: Path | str) -> pd.DataFrame:
    """
    Read the snow temperature sensors of site B.

    Parameters
    ----------
    data : Path or str
        The folder ``gulkana_2024_data`` of the data release.

    Returns
    -------
    pandas.DataFrame
        Temperature, degC, by time (UTC); the columns are the height of
        each sensor above the ice when it was put in, m, the highest first.
    """
    table = pd.read_csv(Path(data) / "2_snow_temperature" / "gulkanaB_iButtons_2024.csv")
    table.index = pd.DatetimeIndex(pd.to_datetime(table.pop("TIMESTAMP"), format="%m/%d/%Y %H:%M"), name="time")
    table.columns = pd.Index([float(name.split()[0]) / 100.0 for name in table.columns], name="sensor_height")
    return table


def temperature_at_heights(output: xr.Dataset, heights: Sequence[float]) -> xr.DataArray:
    """
    Read the modelled temperature at fixed heights above the ice.

    Parameters
    ----------
    output : xarray.Dataset
        The model's output.
    heights : sequence of float
        Heights above the base of the snow, m.

    Returns
    -------
    xarray.DataArray
        Temperature, degC, along ``time`` and ``sensor_height``,
        interpolated between the middles of the layers; NaN once the snow
        has melted down past a height.
    """
    # The sensors stood on what the winter's snow lay on, ice or firn.
    cover = output["snow_depth"].to_numpy()
    depth = output["layer_depth"].to_numpy()
    kelvin = output["layer_temperature"].to_numpy()
    values = np.full((output.sizes["time"], len(heights)), np.nan)
    for index in range(output.sizes["time"]):
        there = np.isfinite(depth[index])
        for column, height in enumerate(heights):
            below = cover[index] - height
            if below >= 0.0:
                values[index, column] = np.interp(below, depth[index][there], kelvin[index][there]) - 273.15
    return xr.DataArray(
        values,
        dims=("time", "sensor_height"),
        coords={"time": output["time"].values, "sensor_height": ("sensor_height", list(heights), {"units": "m"})},
        attrs={"units": "degC", "long_name": "modelled temperature at the height of each snow temperature sensor"},
    )


def first_reaching(series: pd.Series, threshold: float = -0.25) -> pd.Timestamp | None:
    """
    Find when a temperature first reaches the melting point.

    Parameters
    ----------
    series : pandas.Series
        Temperature, degC, by time.
    threshold : float, optional
        What counts as the melting point; the sensors are good to 0.5 degC.

    Returns
    -------
    pandas.Timestamp or None
        The first time at or above the threshold; None if there is none.
    """
    reached = series[series >= threshold]
    return reached.index[0] if len(reached) else None


def daily_albedo(output: xr.Dataset) -> pd.Series:
    """
    Average the modelled albedo as the station's daily albedo is.

    Parameters
    ----------
    output : xarray.Dataset
        The model's output.

    Returns
    -------
    pandas.Series
        Albedo by local day, the mean of 10:00 to 14:00 local time.
    """
    albedo = output["surface_albedo"].to_series()
    albedo.index = albedo.index - pd.Timedelta(hours=LOCAL_OFFSET)
    midday = albedo[(albedo.index.hour >= 10) & (albedo.index.hour < 14)]
    return midday.groupby(midday.index.normalize()).mean()


def compare(model: pd.Series, measured: pd.Series) -> dict[str, float]:
    """
    Sum up how a modelled series fits a measured one.

    Parameters
    ----------
    model : pandas.Series
        The modelled values.
    measured : pandas.Series
        The measured values, on the same kind of index.

    Returns
    -------
    dict
        The number of values both have, the mean of model less measured,
        the root-mean-square difference, and the coefficient of
        determination, which is negative when the mean of the measurements
        would predict them better than the model.
    """
    both = pd.concat([model, measured], axis=1, keys=["model", "measured"]).dropna()
    difference = both["model"] - both["measured"]
    spread = float(((both["measured"] - both["measured"].mean()) ** 2).sum())
    return {
        "n": float(len(both)),
        "bias": float(difference.mean()),
        "rmse": float(np.sqrt((difference**2).mean())),
        "r2": 1.0 - float((difference**2).sum()) / spread if spread > 0.0 else float("nan"),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """
    Run site B over the 2024 melt season and compare it with the measurements.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(
        description="Run EBM-Firn at site B of Gulkana Glacier over the 2024 melt season with the forcing of "
        "Wilson et al. (2026) and compare it with their measurements."
    )
    parser.add_argument(
        "--data", type=Path, default=Path("gulkana_2024/data/gulkana_2024_data"), help="Folder of the data release."
    )
    parser.add_argument(
        "--glaciology", type=Path, default=ebm_firn_stakes.GULKANA.glaciology, help="The USGS glaciological data."
    )
    parser.add_argument(
        "--snow-depth", type=float, help="Snow at the start, m; the USGS spring measurement by default."
    )
    parser.add_argument("--snow-density", type=float, help="Its density, kg m^-3; the USGS measurement by default.")
    parser.add_argument(
        "--initial-temperature", type=float, help="Temperature at the start, degC; that of the snow sensors by default."
    )
    parser.add_argument("--measured-albedo", action="store_true", help="Use the station's daily albedo.")
    parser.add_argument(
        "--initial-albedo", type=float, help="Albedo of the snow at the start; the station's first by default."
    )
    parser.add_argument("--minimum-albedo", type=float, help="Lowest albedo of ageing snow; the model's default.")
    parser.add_argument("--ice-albedo", type=float, help="Albedo of bare ice; the model's default.")
    parser.add_argument(
        "--lapse-rate", type=float, default=6.5, help="K per km, from the CARRA2 cell to the site, for the spin-up."
    )
    ebm_firn_stakes.add_spin_up_arguments(parser)
    parser.add_argument("--output-dir", type=Path, default=Path("ebm_firn_gulkana_2024"))
    parser.add_argument("--no-progress", action="store_true", help="Show no progress bar.")
    args = parser.parse_args(argv)

    try:
        forcing = read_forcing(args.data)
    except FileNotFoundError as error:
        raise SystemExit(f"{error}; run scripts/ebm_firn_download_gulkana_2024.py or give --data") from error
    stake = ebm_firn_stakes.stake_record(args.glaciology, "B", 2024)
    if stake is None:
        raise SystemExit(f"{args.glaciology} has no record of site B in 2024")
    sensors = read_snow_temperature(args.data)
    heights = read_surface_height(args.data)
    measured_albedo = read_albedo(args.data)
    time = forcing.indexes["time"]

    if args.measured_albedo:
        local_day = (time - pd.Timedelta(hours=LOCAL_OFFSET)).normalize()
        given = measured_albedo.reindex(local_day).to_numpy()
        forcing["albedo"] = ("time", given, {"units": "1", "source": "station, by day"})

    depth = float(stake["bw_snow_depth"]) if args.snow_depth is None else args.snow_depth
    density = float(stake["bw_density"]) if args.snow_density is None else args.snow_density
    start = float(sensors.iloc[0].mean()) if args.initial_temperature is None else args.initial_temperature
    first_albedo = float(measured_albedo.iloc[0]) if args.initial_albedo is None else args.initial_albedo
    albedos = {"initial_albedo": ureg.Quantity(first_albedo, "dimensionless")}
    if args.minimum_albedo is not None:
        albedos["minimum_albedo"] = ureg.Quantity(args.minimum_albedo, "dimensionless")
    if args.ice_albedo is not None:
        albedos["ice_albedo"] = ureg.Quantity(args.ice_albedo, "dimensionless")
    parameters = ebm_firn_model.Parameters(
        **albedos,
        initial_snow_depth=ureg.Quantity(depth, "m"),
        initial_snow_density=ureg.Quantity(density, "kg m^-3"),
        initial_temperature=ureg.Quantity(min(start, 0.0), "degC"),
        # Heights of the sensors over the surface, from the data release.
        wind_height=ureg.Quantity(2.3, "m"),
        temperature_height=ureg.Quantity(2.0, "m"),
    )
    position = (
        ureg.Quantity(SITE_B[0], "degree"),
        ureg.Quantity(SITE_B[1], "degree"),
        ureg.Quantity(SITE_B[2], "m"),
    )
    column, spun = None, None
    if args.spin_up:
        # The ice, and firn if any forms, are the spin-up's; the snow is the measured one.
        column, spun = ebm_firn_stakes.spin_up_at(
            args, position, time[0], parameters, not args.no_progress and "site B spin-up"
        )
        ebm_firn_model.set_snow(
            column, parameters.initial_snow_depth, parameters.initial_snow_density, parameters.initial_temperature
        )
        column.albedo = first_albedo
    output = ebm_firn_model.run(
        forcing, *position, parameters, column=column, progress=not args.no_progress and "site B"
    )
    output["sensor_temperature"] = temperature_at_heights(output, list(sensors.columns))
    output.attrs.update(
        glacier="Gulkana",
        site="B",
        initial_snow_depth_m=depth,
        initial_snow_density_kg_m3=density,
        initial_temperature_degC=min(start, 0.0),
        measured_albedo=int(args.measured_albedo),
        spin_up=int(spun is not None),
        initial_albedo=first_albedo,
        minimum_albedo=float((parameters.minimum_albedo or parameters.ice_albedo).to("dimensionless").magnitude),
        ice_albedo=float(parameters.ice_albedo.to("dimensionless").magnitude),
        forcing="Wilson et al. (2026), doi:10.5281/zenodo.17912539; no precipitation",
    )

    # The measurements, on their own axes: by day, and by the time of the snow sensors.
    daily = heights.join(measured_albedo.rename("albedo"), how="outer")
    daily.index.name = "date"
    observed = xr.Dataset.from_dataframe(daily)
    observed["snow_temperature"] = xr.DataArray(
        sensors.to_numpy(),
        dims=("time", "sensor_height"),
        coords={"time": sensors.index, "sensor_height": list(sensors.columns)},
        attrs={"units": "degC"},
    )
    observed.attrs["references"] = "doi:10.5281/zenodo.17912539"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "ebm_firn_gulkana_B_2024" + ("_measured_albedo" if args.measured_albedo else "")
    stem += "_spin_up" if spun is not None else ""
    ebm_firn_model.write_netcdf(ebm_firn_model.per_year(output), args.output_dir / f"{stem}.nc")
    ebm_firn_model.write_netcdf(forcing, args.output_dir / f"{stem}_forcing.nc")
    ebm_firn_model.write_netcdf(observed, args.output_dir / "gulkana_B_2024_observations.nc")
    if spun is not None:
        ebm_firn_model.write_netcdf(ebm_firn_model.per_year(spun), args.output_dir / f"{stem}_spin_up.nc")

    print(f"site B, {SITE_B[2]:.0f} m, {time[0]} to {time[-1]}, {depth:.2f} m of snow at {density:.0f} kg m^-3")
    print(
        f"  start at {min(start, 0.0):.1f} degC; no precipitation; {output.attrs['steps_not_converged']} steps not converged"
    )
    if spun is not None:
        row = ebm_firn_stakes.spin_up_row(spun)
        final = spun.isel(loop=-1)
        print(
            f"  spin-up {spun.attrs['spin_up_start']} to {spun.attrs['spin_up_end']}: {row['spin up loops']} loops, "
            f"{'steady' if row['spin up steady'] else 'not steady'}, {row['firn depth']:.2f} m of firn, "
            f"ice at {float(final['ice_temperature']) - 273.15:.1f} degC"
        )
    summer = ebm_firn_stakes.balance_at(output, str(stake["fall_date"]))
    print(f"summer balance, m w.e.: model {summer:.2f}, stake {stake['ba'] - stake['bw']:.2f}")

    # Surface height, as the measurements have it: daily, relative to 18 April.
    surface = output["surface_height"].to_series()
    surface = surface.groupby(surface.index.normalize()).mean()
    surface = surface - surface.get(pd.Timestamp("2024-04-18"), surface.iloc[0])
    for name in ("gnss", "camera"):
        if name in heights:
            fit = compare(surface, heights[name])
            print(
                f"surface height against {name}, {fit['n']:.0f} days: bias {fit['bias']:.2f} m, "
                f"rmse {fit['rmse']:.2f} m, R2 {fit['r2']:.2f}"
            )
    fit = compare(daily_albedo(output), measured_albedo)
    print(f"albedo, {fit['n']:.0f} days: bias {fit['bias']:.2f}, rmse {fit['rmse']:.2f}")

    bare = output["snow_depth"].to_series()
    bare = bare[bare <= 0.0]
    seen = heights.index[heights.get("surface", pd.Series(dtype=str)) == "Ice"]
    print(
        f"ice out: model {bare.index[0]:%m-%d} " if len(bare) else "ice out: model never ",
        f"camera {seen[0]:%m-%d}" if len(seen) else "camera never",
        sep="",
    )
    print("snow at the melting point, by sensor height above the ice:")
    for height in sensors.columns:
        modelled = first_reaching(output["sensor_temperature"].sel(sensor_height=height).to_series())
        measured = first_reaching(sensors[height])
        print(
            f"  {height:.2f} m: model {modelled:%m-%d}" if modelled is not None else f"  {height:.2f} m: model never",
            f"sensor {measured:%m-%d}" if measured is not None else "sensor never",
            sep=", ",
        )
    print(f"{stem}.nc, {stem}_forcing.nc and gulkana_B_2024_observations.nc in {args.output_dir}/")
