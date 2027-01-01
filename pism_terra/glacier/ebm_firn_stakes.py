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
Run EBM-Firn at mass-balance stakes of a USGS benchmark glacier with its station weather.

Each benchmark glacier has two weather stations beside it, and they do not
measure the same things in every year. For each stake and period the weather
is put together from whatever the two records hold, moved to the stake's
elevation:

- air temperature: interpolated (or extrapolated) in elevation between the
  two stations, hour by hour; where only one has a record, that one with a
  fixed lapse rate;
- air pressure: the record of the station nearest in elevation that has
  one, reduced with a scale height of 8 km; estimated from the elevation
  when neither has;
- relative humidity, wind speed and shortwave down: the record of the
  station nearest in elevation that has one without long gaps, unchanged;
  a constant relative humidity when neither station measures it, as at
  Gulkana in most years;
- precipitation: the gauge with the most hours on record, times a factor;
- longwave down: measured if a station has it, else estimated from
  temperature, humidity and cloud cover.

:func:`main` is what ``scripts/ebm_firn_wolverine_stakes.py`` and
``scripts/ebm_firn_gulkana_stakes.py`` run. It writes two NetCDF files, the
forcing and the model's output, and prints which station each
variable came from and the modelled balances at the stake's spring and fall
dates beside the measured ones. The stakes of a run share the two files,
along ``stake_id``, with their names in ``stake_name``.

:func:`add_spin_up_arguments` and :func:`spin_up_at` give a stake script
``--spin-up``: each stake then starts from a column spun up with a forcing
made from monthly CARRA2, and the record of the loops goes to a third file.
:func:`add_aquifer_arguments` gives it ``--firn-aquifer``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pint
import xarray as xr
from pyproj import CRS, Transformer

from pism_terra.glacier import ebm_firn_forcing, ebm_firn_model
from pism_terra.glacier.ebm_firn import ureg

#: Scale height of the pressure reduction, m.
SCALE_HEIGHT = 8000.0

#: Hours a station's clock is behind UTC when its files have no UTC column: Alaska Standard Time.
UTC_OFFSET = 9

WATER_DENSITY = 1000.0

#: Series taken from one station as they are.
UNCHANGED = ("relative_humidity", "wind_speed", "shortwave_down", "longwave_down")


@dataclass(frozen=True)
class Glacier:
    """
    A benchmark glacier and its weather stations.

    Attributes
    ----------
    name : str
        Name, as in the file names of the glaciological data.
    stations : tuple
        Elevation (m), latitude and longitude of each station
        (``weatherStationLocations.csv``); the station's files are in the
        folder named after its elevation.
    weather : str
        Default folder of the station files.
    """

    name: str
    stations: tuple[tuple[int, float, float], ...]
    weather: str

    @property
    def glaciology(self) -> Path:
        """
        Return the default path of the glaciological data.

        Returns
        -------
        pathlib.Path
            ``Input_<name>_Glaciological_Data.csv`` in the benchmark folder.
        """
        return Path(f"usgs_benchmark/glacier_massBalance_data/{self.name}/Input_{self.name}_Glaciological_Data.csv")


WOLVERINE = Glacier(
    "Wolverine",
    ((990, 60.38192, -148.93966), (1420, 60.39486, -148.94524)),
    "usgs_benchmark/weather/wolverine",
)
GULKANA = Glacier(
    "Gulkana",
    ((1480, 63.26137, -145.41021), (1725, 63.28180, -145.42631)),
    "usgs_benchmark/weather/gulkana",
)


def read_stations(weather: Path, glacier: Glacier) -> dict[int, pd.DataFrame]:
    """
    Read the hourly records of a glacier's stations.

    Parameters
    ----------
    weather : pathlib.Path
        Folder with one folder per station, named after its elevation, each
        with an ``LVL2`` folder of hourly files.
    glacier : Glacier
        The glacier.

    Returns
    -------
    dict
        Station elevation to its record, as
        :func:`pism_terra.glacier.ebm_firn_forcing.read_usgs_station` returns.
        A station whose files have no UTC column is taken to keep Alaska
        Standard Time.
    """
    records = {}
    for elevation, _, _ in glacier.stations:
        folder = Path(weather).expanduser() / str(elevation) / "LVL2"
        try:
            records[elevation] = ebm_firn_forcing.read_usgs_station(folder)
        except ValueError as error:
            if "utc_offset" not in str(error):
                raise
            records[elevation] = ebm_firn_forcing.read_usgs_station(folder, utc_offset=UTC_OFFSET)
        except FileNotFoundError as error:
            raise SystemExit(f"{error}; give the folder that holds the station folders with --weather") from error
    return records


def longest_gap(series: pd.Series) -> int:
    """
    Return the length of the longest run of missing values.

    Parameters
    ----------
    series : pandas.Series
        A series.

    Returns
    -------
    int
        Steps; the length of the series when it holds nothing.
    """
    missing = series.isna().to_numpy()
    if not missing.any():
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], missing.astype(int), [0]])))
    return int((edges[1::2] - edges[::2]).max())


def weather_at(
    records: dict[int, pd.DataFrame], elevation: float, start: str, end: str, args: argparse.Namespace
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Put a weather record for a site together from the stations.

    Parameters
    ----------
    records : dict
        Station elevation to its record.
    elevation : float
        Elevation of the site, m.
    start, end : str
        First hour and the hour after the last, UTC.
    args : argparse.Namespace
        ``lapse_rate`` (K km^-1), ``precipitation_factor``, ``gauge`` (a
        column, or None for the one with the most hours), ``maximum_gap``
        (hours) and ``relative_humidity`` (0 to 1, used when no station
        measures it).

    Returns
    -------
    tuple
        The record over the period, for
        :func:`pism_terra.glacier.ebm_firn_forcing.station_forcing`, and where
        each of its columns came from.
    """
    index = pd.date_range(start, end, freq="1h", inclusive="left", name="time")
    period = {z: record.reindex(index) for z, record in records.items()}
    nearest = sorted(period, key=lambda z: abs(z - elevation))

    def usable(name: str) -> list[int]:
        """
        List the stations that have a series without long gaps, nearest first.

        Parameters
        ----------
        name : str
            The column.

        Returns
        -------
        list of int
            Station elevations.
        """
        return [z for z in nearest if name in period[z] and longest_gap(period[z][name]) <= args.maximum_gap]

    record = pd.DataFrame(index=index)
    sources: dict[str, str] = {}

    have = usable("air_temperature")
    if not have:
        raise SystemExit(f"no station has air temperature from {start} to {end} without gaps over {args.maximum_gap} h")
    base = have[0]
    gradient = pd.Series(-args.lapse_rate / 1000.0, index=index)
    sources["air_temperature"] = f"{base} m with {args.lapse_rate} K/km"
    others = [z for z in period if z != base and "air_temperature" in period[z]]
    if others:
        other = others[0]
        measured = (period[other]["air_temperature"] - period[base]["air_temperature"]) / (other - base)
        both = int(measured.notna().sum())
        if both:
            gradient = measured.fillna(gradient)
            sources["air_temperature"] = f"{base} m and {other} m, both in {both} of {len(index)} h"
    record["air_temperature"] = period[base]["air_temperature"] + gradient * (elevation - base)

    have = usable("air_pressure")
    if have:
        record["air_pressure"] = period[have[0]]["air_pressure"] * np.exp(-(elevation - have[0]) / SCALE_HEIGHT)
        sources["air_pressure"] = f"{have[0]} m, reduced"
    else:
        sources["air_pressure"] = "estimated from the elevation"

    for name in UNCHANGED:
        have = usable(name)
        if have:
            record[name] = period[have[0]][name]
            sources[name] = f"{have[0]} m"
        elif name == "longwave_down":
            sources[name] = "estimated"
        elif name == "relative_humidity":
            record[name] = args.relative_humidity
            sources[name] = f"assumed {args.relative_humidity}: no station measures it"
        else:
            raise SystemExit(f"no station has {name} from {start} to {end} without gaps over {args.maximum_gap} h")

    gauges = {
        (z, name): int(frame[name].notna().sum())
        for z, frame in period.items()
        for name in frame
        if name.startswith("precipitation") and (args.gauge is None or name == args.gauge)
    }
    gauges = {key: hours for key, hours in gauges.items() if hours}
    if not gauges:
        raise SystemExit(f"no station has a precipitation record ({args.gauge or 'any gauge'}) from {start} to {end}")
    (z, name), hours = max(gauges.items(), key=lambda item: item[1])
    record["precipitation"] = period[z][name] * args.precipitation_factor
    sources["precipitation"] = f"{z} m {name}, {hours} of {len(index)} h, times {args.precipitation_factor}"
    return record, sources


def carra2_daily_at(
    args: argparse.Namespace,
    position: tuple[pint.Quantity, pint.Quantity, pint.Quantity],
    start: str,
    end: str,
) -> tuple[xr.Dataset, dict[str, str]]:
    """
    Make the forcing of a site from a daily CARRA2 cut-out.

    Parameters
    ----------
    args : argparse.Namespace
        ``carra2_daily`` (the file), ``lapse_rate`` (K km^-1),
        ``precipitation_factor``, ``diurnal_amplitude`` (K) and ``carra2_bias``.
    position : tuple of pint.Quantity
        Latitude, longitude and elevation of the site.
    start, end : str
        First hour and the hour after the last, UTC.

    Returns
    -------
    tuple
        The forcing, from :func:`pism_terra.glacier.ebm_firn_forcing.daily_forcing`
        of the cell nearest the site, and where each of its variables came from.

    Raises
    ------
    SystemExit
        If the file does not cover the site or the period.
    """
    latitude, longitude, elevation = position
    try:
        daily, _, _, cell = ebm_firn_forcing.carra2_daily_point(args.carra2_daily, latitude, longitude)
        forcing = ebm_firn_forcing.daily_forcing(
            daily,
            latitude,
            longitude,
            elevation,
            start,
            end,
            diurnal_amplitude=ureg.Quantity(args.diurnal_amplitude, "delta_degC"),
            source_elevation=cell,
            lapse_rate=ureg.Quantity(args.lapse_rate, "delta_degC / km"),
            bias=ebm_firn_forcing.Carra2Bias() if args.carra2_bias else None,
            precipitation_factor=args.precipitation_factor,
        )
    except ValueError as error:
        raise SystemExit(f"{args.carra2_daily}: {error}") from error
    where = f"CARRA2 cell at {float(cell.to('m').magnitude):.0f} m"
    sources = {str(name): f"{where}, {forcing[name].attrs['source']}" for name in forcing.data_vars}
    sources["air_temperature"] += f", {args.lapse_rate} K/km" + (", bias corrected" if args.carra2_bias else "")
    sources["precipitation"] += f", times {args.precipitation_factor}"
    return forcing, sources


def stake_record(glaciology: Path, stake: str, year: int) -> pd.Series | None:
    """
    Return a stake's row of the glaciological data.

    Parameters
    ----------
    glaciology : pathlib.Path
        ``Input_<glacier>_Glaciological_Data.csv``.
    stake : str
        Site name, e.g. ``"B"``.
    year : int
        Balance year.

    Returns
    -------
    pandas.Series or None
        The row, with ``elevation``, ``spring_date``, ``fall_date``, ``bw``
        and ``ba``; None when the stake has no record that year.
    """
    table = pd.read_csv(Path(glaciology).expanduser())
    rows = table[(table["Year"] == year) & (table["site_name"] == stake)]
    return rows.iloc[0] if len(rows) == 1 else None


def stakes_of(glaciology: Path, year: int) -> list[str]:
    """
    Return the stakes measured in a year, from the lowest up.

    Parameters
    ----------
    glaciology : pathlib.Path
        ``Input_<glacier>_Glaciological_Data.csv``.
    year : int
        Balance year.

    Returns
    -------
    list of str
        The site names that have exactly one record that year.
    """
    table = pd.read_csv(Path(glaciology).expanduser())
    table = table[table["Year"] == year].sort_values("elevation")
    return [str(name) for name in table["site_name"].drop_duplicates(keep=False)]


def balance_at(output: xr.Dataset, date: object) -> float:
    """
    Return the modelled balance from the start of the run to a date.

    Parameters
    ----------
    output : xarray.Dataset
        The model's output.
    date : str or float
        The date, whose whole day is included; NaN when it was not recorded.

    Returns
    -------
    float
        Metres water equivalent; NaN without a date.
    """
    if not isinstance(date, str):
        return float("nan")
    rate = output["climatic_mass_balance"].sel(time=slice(None, pd.Timestamp(date) + pd.Timedelta(hours=23)))
    return float(rate.sum()) * output.attrs["time_step_s"] / WATER_DENSITY


def combine_stakes(runs: Sequence[xr.Dataset], stake_ids: Sequence[int], table: pd.DataFrame) -> xr.Dataset:
    """
    Put the runs of several stakes into one dataset along ``stake_id``.

    The layout is that of the basin-wise output of the postprocessing,
    where ``glacier_id`` is the axis and ``glacier_id_name`` labels it:
    here ``stake_id`` is the axis and ``stake_name`` the label. Stakes run
    over different periods share the union of their times, and are NaN
    outside their own.

    Parameters
    ----------
    runs : sequence of xarray.Dataset
        One dataset per stake, without units attached.
    stake_ids : sequence of int
        The identifier of each stake.
    table : pandas.DataFrame
        One row per stake, in the same order: ``stake``, its name, and what
        else is known of each stake. ``elevation``, ``latitude`` and
        ``longitude`` become coordinates, the other columns variables; a
        space in a column's name becomes an underscore.

    Returns
    -------
    xarray.Dataset
        The runs along ``stake_id``, with ``stake_name`` and the table's
        columns. Attributes that differ between the runs are dropped; the
        table is where they belong.
    """
    combined = xr.concat(
        [run.expand_dims(stake_id=[int(stake_id)]) for run, stake_id in zip(runs, stake_ids)],
        dim="stake_id",
        join="outer",
        combine_attrs="drop_conflicts",
    )
    combined = combined.assign_coords(stake_name=("stake_id", table["stake"].astype(str).to_numpy()))
    for column in table.columns.drop("stake"):
        combined[column.replace(" ", "_")] = ("stake_id", table[column].to_numpy())
    combined = combined.set_coords([name for name in ("elevation", "latitude", "longitude") if name in combined])
    # Counted per stake in the table; one number for the file would be read as the total.
    combined.attrs.pop("steps_not_converged", None)
    combined["stake_id"].attrs["long_name"] = "identifier of the stake"
    combined["stake_name"].attrs["long_name"] = "name of the stake"
    return combined


def add_spin_up_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add the options of the spin-up to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser of a stake script.
    """
    group = parser.add_argument_group(
        "spin-up",
        "Start each stake from a column spun up with a forcing made from monthly CARRA2, repeated until the firn "
        "and the temperature of the ice are steady. Only the monthly air temperature and precipitation are "
        "CARRA2's; everything else of that forcing is synthetic.",
    )
    group.add_argument("--spin-up", type=Path, metavar="FILE", help="A carra2_<rgi id>.nc file of the staging step.")
    group.add_argument("--spin-up-years", type=int, default=10, help="Years repeated, those up to the start.")
    group.add_argument("--spin-up-loops", type=int, default=30, help="Most repetitions.")
    group.add_argument("--spin-up-step", default="3h", help="Time step of the spin-up, a pandas frequency.")
    group.add_argument(
        "--spin-up-precipitation-factor", type=float, default=1.0, help="Multiplier of CARRA2's precipitation."
    )
    group.add_argument(
        "--spin-up-carra2-bias",
        action="store_true",
        help="Add the correction of CARRA2's 2 m temperature that was fitted for Alaska.",
    )


def add_aquifer_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add the options of the firn aquifer to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser of a stake script.
    """
    defaults = ebm_firn_model.Parameters()
    group = parser.add_argument_group(
        "firn aquifer", "Let water collect in the firn on the ice and drain sideways, where a stake has firn."
    )
    group.add_argument("--firn-aquifer", action="store_true", help="Turn the aquifer on.")
    group.add_argument(
        "--aquifer-conductivity",
        type=float,
        default=float(defaults.aquifer_conductivity.to("m s^-1").magnitude),
        help="Hydraulic conductivity of the saturated firn, m s^-1.",
    )
    group.add_argument(
        "--aquifer-slope",
        type=float,
        default=float(defaults.aquifer_slope.to("dimensionless").magnitude),
        help="Slope of the water table, as the sine of its angle.",
    )
    group.add_argument(
        "--aquifer-length",
        type=float,
        default=float(defaults.aquifer_length.to("m").magnitude),
        help="Distance over which the aquifer drains, m.",
    )


def aquifer_parameters(args: argparse.Namespace) -> dict[str, Any]:
    """
    Turn the options of :func:`add_aquifer_arguments` into model settings.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    dict
        Keyword arguments of :class:`pism_terra.glacier.ebm_firn_model.Parameters`.
    """
    return {
        "firn_aquifer": args.firn_aquifer,
        "aquifer_conductivity": ureg.Quantity(args.aquifer_conductivity, "m s^-1"),
        "aquifer_slope": ureg.Quantity(args.aquifer_slope, "dimensionless"),
        "aquifer_length": ureg.Quantity(args.aquifer_length, "m"),
    }


def spin_up_at(
    args: argparse.Namespace,
    position: tuple[pint.Quantity, pint.Quantity, pint.Quantity],
    start: object,
    parameters: ebm_firn_model.Parameters,
    progress: bool | str = False,
) -> tuple[ebm_firn_model.Column, xr.Dataset]:
    """
    Spin a column up at a stake with the options of :func:`add_spin_up_arguments`.

    The forcing is :func:`pism_terra.glacier.ebm_firn_forcing.synthetic_forcing`
    of the CARRA2 cell nearest the stake, with the air temperature moved
    from the cell's elevation to the stake's with ``args.lapse_rate``. It
    covers the ``args.spin_up_years`` years that end on the day the run
    starts, or on that day of the last year the file reaches.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments, with ``lapse_rate`` and those of the spin-up.
    position : tuple of pint.Quantity
        Latitude, longitude and elevation of the stake.
    start : object
        The time the run starts, anything ``pandas.Timestamp`` reads.
    parameters : pism_terra.glacier.ebm_firn_model.Parameters
        The settings of the model.
    progress : bool or str, optional
        Show a progress bar over the steps of each loop; a string is its label.

    Returns
    -------
    tuple
        The column, and the record of the loops as
        :func:`pism_terra.glacier.ebm_firn_model.spin_up` returns it, with the
        period in its attributes.

    Raises
    ------
    SystemExit
        If the file does not cover the stake or does not hold the years asked for.
    """
    latitude, longitude, elevation = position
    with xr.open_dataset(args.spin_up, decode_coords="all") as ds:
        crs = CRS.from_wkt(ds["spatial_ref"].attrs["crs_wkt"])
        last = pd.Timestamp(ds["time"].values[-1]).to_period("M").end_time
        grid_x, grid_y = ds["x"].values, ds["y"].values
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        float(longitude.to("degree").magnitude), float(latitude.to("degree").magnitude)
    )
    # The nearest cell of a file of another glacier would be taken without a word.
    half = 0.5 * abs(float(grid_x[1] - grid_x[0])) if len(grid_x) > 1 else 0.0
    if not (grid_x.min() - half <= x <= grid_x.max() + half and grid_y.min() - half <= y <= grid_y.max() + half):
        raise SystemExit(
            f"{args.spin_up} does not cover {float(latitude.to('degree').magnitude):.3f} N, "
            f"{float(longitude.to('degree').magnitude):.3f} E"
        )
    monthly, _, _, cell = ebm_firn_forcing.carra2_point(args.spin_up, x, y)
    monthly["precipitation"] = monthly["precipitation"] * args.spin_up_precipitation_factor
    end = pd.Timestamp(start).normalize()
    while end > last:
        end -= pd.DateOffset(years=1)
    begin = end - pd.DateOffset(years=args.spin_up_years)
    try:
        forcing = ebm_firn_forcing.synthetic_forcing(
            monthly,
            latitude,
            longitude,
            elevation,
            begin.strftime("%Y-%m-%d"),
            end.strftime("%Y-%m-%d"),
            step=args.spin_up_step,
            source_elevation=cell,
            lapse_rate=ureg.Quantity(args.lapse_rate, "delta_degC / km"),
            bias=ebm_firn_forcing.Carra2Bias() if args.spin_up_carra2_bias else None,
        )
    except ValueError as error:
        raise SystemExit(f"spin-up from {begin:%Y-%m-%d} to {end:%Y-%m-%d}: {error}") from error
    column, summary = ebm_firn_model.spin_up(
        forcing, latitude, longitude, elevation, parameters, maximum_loops=args.spin_up_loops, progress=progress
    )
    summary.attrs.update(
        spin_up_start=begin.strftime("%Y-%m-%d"),
        spin_up_end=end.strftime("%Y-%m-%d"),
        carra2_cell_elevation_m=float(cell.to("m").magnitude),
        spin_up_precipitation_factor=args.spin_up_precipitation_factor,
    )
    return column, summary


def spin_up_row(summary: xr.Dataset) -> dict[str, Any]:
    """
    Sum a spin-up up for the table of a stake script.

    Parameters
    ----------
    summary : xarray.Dataset
        The record of the loops.

    Returns
    -------
    dict
        The loops run, whether they ended steady, and the firn they left.
    """
    final = summary.isel(loop=-1)
    return {
        "spin up loops": int(summary.attrs["loops"]),
        "spin up steady": int(summary.attrs["converged"]),
        "firn depth": float(final["firn_depth"]),
        "firn density": float(final["firn_mass"] / final["firn_depth"]) if float(final["firn_depth"]) > 0 else np.nan,
    }


def main(glacier: Glacier, argv: Sequence[str] | None = None) -> None:
    """
    Run the stakes of a glacier.

    Parameters
    ----------
    glacier : Glacier
        The glacier.
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    name = glacier.name.lower()
    parser = argparse.ArgumentParser(
        description=f"Run EBM-Firn at mass-balance stakes of {glacier.name} Glacier with the USGS station weather, "
        "and save the forcing and the output of each stake as NetCDF."
    )
    parser.add_argument(
        "--stakes",
        nargs="+",
        help="Site names of the glaciological data. By default every site with one record in the year; "
        "those that cannot be run are then skipped, with the reason.",
    )
    parser.add_argument("--year", type=int, default=2018, help="Balance year.")
    parser.add_argument(
        "--start", help="First hour, UTC. By default the stake's fall date of the year before, or 1 October of it."
    )
    parser.add_argument("--end", help="Hour after the last, UTC; 1 October of the year by default.")
    parser.add_argument("--precipitation-factor", type=float, default=1.0, help="Multiplier of the gauge record.")
    parser.add_argument("--gauge", help="Precipitation column to use; the one with the most hours by default.")
    parser.add_argument("--lapse-rate", type=float, default=6.5, help="K per km, where only one station has a record.")
    parser.add_argument(
        "--relative-humidity", type=float, default=0.75, help="Relative humidity, 0 to 1, when no station measures it."
    )
    parser.add_argument("--maximum-gap", type=int, default=24, help="Longest gap filled by interpolation, hours.")
    parser.add_argument(
        "--initial-firn-depth", type=float, default=0.0, help="Metres of firn under the stake at the start."
    )
    parser.add_argument("--initial-firn-density", type=float, default=700.0, help="Density of that firn, kg m^-3.")
    parser.add_argument(
        "--minimum-albedo", type=float, default=0.5, help="Lowest albedo ageing snow decays to; the ice's if below it."
    )
    parser.add_argument(
        "--carra2-daily",
        type=Path,
        metavar="FILE",
        help="Daily CARRA2 cut-out of scripts/ebm_firn_carra2_cutout.py to take the weather from, in place of the "
        "stations: the cell nearest the station nearest the stake in elevation, moved to the stake's elevation.",
    )
    parser.add_argument(
        "--diurnal-amplitude", type=float, default=3.0, help="Half the daily range of air temperature, K, with CARRA2."
    )
    parser.add_argument(
        "--carra2-bias", action="store_true", help="Add the S4F correction to CARRA2's 2 m temperature."
    )
    add_spin_up_arguments(parser)
    add_aquifer_arguments(parser)
    parser.add_argument("--weather", type=Path, default=Path(glacier.weather), help="Folder of the station files.")
    parser.add_argument("--glaciology", type=Path, default=glacier.glaciology, help="The glaciological data.")
    parser.add_argument("--output-dir", type=Path, default=Path(f"ebm_firn_{name}"))
    parser.add_argument("--no-progress", action="store_true", help="Show no progress bars.")
    args = parser.parse_args(argv)
    end = args.end or f"{args.year}-10-01"

    records = {} if args.carra2_daily else read_stations(args.weather, glacier)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parameters = ebm_firn_model.Parameters(
        initial_firn_depth=ureg.Quantity(args.initial_firn_depth, "m"),
        initial_firn_density=ureg.Quantity(args.initial_firn_density, "kg m^-3"),
        minimum_albedo=ureg.Quantity(args.minimum_albedo, "dimensionless"),
        **aquifer_parameters(args),
    )

    rows, origins, outputs, forcings, spin_ups = [], [], [], [], []
    stakes = args.stakes or stakes_of(args.glaciology, args.year)
    if not stakes:
        raise SystemExit(f"{args.glaciology} has no stake in {args.year}")
    skipped: list[str] = []
    for stake in stakes:
        try:
            site = stake_record(args.glaciology, stake, args.year)
            if site is None:
                raise SystemExit(f"stake {stake!r} has no single record in {args.year} in {args.glaciology}")
            elevation = float(site["elevation"])
            # The stakes' coordinates are not in the table; the position only
            # enters through the sun's path, so the nearest station's will do.
            offsets = [abs(station[0] - elevation) for station in glacier.stations]
            _, latitude, longitude = glacier.stations[int(np.argmin(offsets))]
            position = (
                ureg.Quantity(latitude, "degree"),
                ureg.Quantity(longitude, "degree"),
                ureg.Quantity(elevation, "m"),
            )

            # From the end of the stake's last balance year, if the weather is there.
            before = stake_record(args.glaciology, stake, args.year - 1)
            starts = [args.start] if args.start else [f"{args.year - 1}-10-01"]
            if not args.start and before is not None and isinstance(before["fall_date"], str):
                starts.insert(0, pd.Timestamp(before["fall_date"]).strftime("%Y-%m-%d"))
            for attempt, start in enumerate(starts):
                try:
                    if args.carra2_daily:
                        forcing, sources = carra2_daily_at(args, position, start, end)
                    else:
                        record, sources = weather_at(records, elevation, start, end, args)
                        forcing = ebm_firn_forcing.station_forcing(
                            record, *position, start, end, precipitation="precipitation", maximum_gap=args.maximum_gap
                        )
                    break
                except (SystemExit, ValueError) as error:
                    if attempt == len(starts) - 1:
                        raise SystemExit(f"stake {stake}, {start} to {end}: {error}") from error
                    print(f"stake {stake}: not from {start} ({error}); trying {starts[attempt + 1]}")

            column, spun = None, {}
            if args.spin_up:
                column, summary = spin_up_at(
                    args, position, start, parameters, not args.no_progress and f"stake {stake} spin-up"
                )
                spin_ups.append(summary)
                spun = spin_up_row(summary)
            output = ebm_firn_model.run(
                forcing, *position, parameters, column=column, progress=not args.no_progress and f"stake {stake}"
            )
            output.attrs.update(
                glacier=glacier.name,
                balance_year=args.year,
                precipitation_factor=args.precipitation_factor,
                initial_firn_depth_m=args.initial_firn_depth,
                initial_firn_density_kg_m3=args.initial_firn_density,
                firn_aquifer=int(args.firn_aquifer),
            )
            outputs.append(output)
            forcings.append(forcing.pint.dequantify())
            origins.append({f"source_{variable}": source for variable, source in sources.items()})

            print(f"stake {stake}, {elevation:.0f} m, {start} to {end}")
            for variable, source in sources.items():
                print(f"  {variable:18s} {source}")
            winter, annual = balance_at(output, site["spring_date"]), balance_at(output, site["fall_date"])
            rows.append(
                {
                    "stake": stake,
                    "elevation": elevation,
                    "from": start,
                    "bw model": winter,
                    "bw stake": site["bw"],
                    "bs model": annual - winter,
                    "bs stake": site["ba"] - site["bw"],
                    "ba model": annual,
                    "ba stake": site["ba"],
                    "not converged": output.attrs["steps_not_converged"],
                    **spun,
                }
            )
        except SystemExit as error:
            if args.stakes:
                raise
            skipped.append(f"{stake}: {error}")
            print(f"stake {stake} skipped: {error}")
    if not rows:
        raise SystemExit(f"none of the {len(stakes)} stakes of {args.year} could be run")

    table = pd.DataFrame(rows)
    # The glaciological data have no number for a site, so the stakes are counted in the order asked for.
    stake_ids = range(len(rows))
    described = table.join(pd.DataFrame(origins))
    stem = f"ebm_firn_{name}_{args.year}" + ("_carra2" if args.carra2_daily else "")
    ebm_firn_model.write_netcdf(
        combine_stakes(forcings, stake_ids, described[["stake", "elevation"]]), args.output_dir / f"{stem}_forcing.nc"
    )
    combined = combine_stakes(outputs, stake_ids, described)
    combined.attrs["stakes_skipped"] = "; ".join(skipped)
    ebm_firn_model.write_netcdf(ebm_firn_model.per_year(combined), args.output_dir / f"{stem}.nc")
    if spin_ups:
        ebm_firn_model.write_netcdf(
            ebm_firn_model.per_year(combine_stakes(spin_ups, stake_ids, described[["stake", "elevation"]])),
            args.output_dir / f"{stem}_spin_up.nc",
        )
    print("m w.e.; winter to the spring date, annual to the fall date of each stake")
    print(table.set_index("stake").round(2).to_string())
    if skipped:
        print(f"skipped {len(skipped)} of {len(stakes)} stakes: " + ", ".join(entry.split(":")[0] for entry in skipped))
    files = f"{stem}.nc, {stem}_forcing.nc" + (f", {stem}_spin_up.nc" if spin_ups else "")
    print(f"{files} in {args.output_dir}/, the stakes along stake_id")
