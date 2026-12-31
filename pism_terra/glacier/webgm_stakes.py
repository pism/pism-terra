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
Run WEB-GM at mass-balance stakes of a USGS benchmark glacier with its station weather.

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

:func:`main` is what ``scripts/webgm_wolverine_stakes.py`` and
``scripts/webgm_gulkana_stakes.py`` run. It writes two NetCDF files, the
forcing and the model's output, and prints which station each
variable came from and the modelled balances at the stake's spring and fall
dates beside the measured ones. The stakes of a run share the two files,
along ``stake_id``, with their names in ``stake_name``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from pism_terra.glacier import webgm_forcing, webgm_model
from pism_terra.glacier.webgm import ureg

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
        :func:`pism_terra.glacier.webgm_forcing.read_usgs_station` returns.
        A station whose files have no UTC column is taken to keep Alaska
        Standard Time.
    """
    records = {}
    for elevation, _, _ in glacier.stations:
        folder = Path(weather).expanduser() / str(elevation) / "LVL2"
        try:
            records[elevation] = webgm_forcing.read_usgs_station(folder)
        except ValueError as error:
            if "utc_offset" not in str(error):
                raise
            records[elevation] = webgm_forcing.read_usgs_station(folder, utc_offset=UTC_OFFSET)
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
        :func:`pism_terra.glacier.webgm_forcing.station_forcing`, and where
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
    rate = output["surface_mass_balance"].sel(time=slice(None, pd.Timestamp(date) + pd.Timedelta(hours=23)))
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
        description=f"Run WEB-GM at mass-balance stakes of {glacier.name} Glacier with the USGS station weather, "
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
    parser.add_argument("--weather", type=Path, default=Path(glacier.weather), help="Folder of the station files.")
    parser.add_argument("--glaciology", type=Path, default=glacier.glaciology, help="The glaciological data.")
    parser.add_argument("--output-dir", type=Path, default=Path(f"webgm_{name}"))
    args = parser.parse_args(argv)
    end = args.end or f"{args.year}-10-01"

    records = read_stations(args.weather, glacier)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parameters = webgm_model.Parameters(
        initial_firn_depth=ureg.Quantity(args.initial_firn_depth, "m"),
        initial_firn_density=ureg.Quantity(args.initial_firn_density, "kg m^-3"),
    )

    rows, origins, outputs, forcings = [], [], [], []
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
                    record, sources = weather_at(records, elevation, start, end, args)
                    forcing = webgm_forcing.station_forcing(
                        record, *position, start, end, precipitation="precipitation", maximum_gap=args.maximum_gap
                    )
                    break
                except (SystemExit, ValueError) as error:
                    if attempt == len(starts) - 1:
                        raise SystemExit(f"stake {stake}, {start} to {end}: {error}") from error
                    print(f"stake {stake}: not from {start} ({error}); trying {starts[attempt + 1]}")

            output = webgm_model.run(forcing, *position, parameters)
            output.attrs.update(
                glacier=glacier.name,
                balance_year=args.year,
                precipitation_factor=args.precipitation_factor,
                initial_firn_depth_m=args.initial_firn_depth,
                initial_firn_density_kg_m3=args.initial_firn_density,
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
    stem = f"webgm_{name}_{args.year}"
    combine_stakes(forcings, stake_ids, described[["stake", "elevation"]]).to_netcdf(
        args.output_dir / f"{stem}_forcing.nc"
    )
    combined = combine_stakes(outputs, stake_ids, described)
    combined.attrs["stakes_skipped"] = "; ".join(skipped)
    combined.to_netcdf(args.output_dir / f"{stem}.nc")
    print("m w.e.; winter to the spring date, annual to the fall date of each stake")
    print(table.set_index("stake").round(2).to_string())
    if skipped:
        print(f"skipped {len(skipped)} of {len(stakes)} stakes: " + ", ".join(entry.split(":")[0] for entry in skipped))
    print(f"{stem}.nc and {stem}_forcing.nc in {args.output_dir}/, the stakes along stake_id")
