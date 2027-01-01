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
Run EBM-Firn over the summer at stakes of a glacier in the WGMS database.

This is for a glacier whose weather station is run only from spring to
autumn, as the one on Storglaciaren is. A balance year cannot be run from
such a record, so each run is one ablation season:

- it starts on the spring date of the stake, with a snowpack that holds the
  stake's measured winter balance at the density the observers used;
- it ends on the fall date, and the modelled change is compared with the
  stake's summer balance, the annual less the winter balance.

The measurements are those of the *Fluctuations of Glaciers* database of the
World Glacier Monitoring Service, table ``mass_balance_point``, in metres
water equivalent. Storglaciaren has annual stake balances from 2016 and
winter balances, mostly from probing, from 2020. A stake's winter balance is
the one with its name, else that of the nearest probe point; before 2020 it
has to be given. Two seasons carry dates that cannot be right (the annual
balances of 2023 end in March, the winter balances of 2024 in September);
there the glacier-wide dates of table ``mass_balance`` are used, and the
output says so.

With ``--measured-albedo`` the albedo the station measured each day, the
ratio of the day's reflected to its incoming shortwave radiation, replaces
the model's. That takes the albedo scheme out of the comparison, at the
stakes that share the station's surface.

The weather is that of the one station, unchanged but for the air
temperature, which is moved to the stake's elevation with a fixed lapse
rate. Air pressure is estimated from the elevation. The gauge records rain
only, so no snow falls in these runs.

With ``--spin-up`` and a monthly CARRA2 file of the staging step each stake
starts from a column that was spun up: a forcing made from the ten years of
CARRA2 before the run is repeated until the firn and the temperature of the
ice are steady. The snow the spin-up leaves is replaced by the measured
winter balance. Of that forcing only the monthly air temperature and
precipitation are CARRA2's, the rest is synthetic, so the firn it leaves is
a first guess. ``--firn-aquifer`` lets water collect in the firn on the ice.

The stakes of a run share one output and one forcing file, along
``stake_id``, the number of the stake's point in the database, with the
names in ``stake_name``.

:func:`main` is what ``scripts/ebm_firn_storglaciaren_stakes.py`` runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pism_terra.glacier import ebm_firn_forcing, ebm_firn_model
from pism_terra.glacier.ebm_firn import ureg
from pism_terra.glacier.ebm_firn_stakes import (
    WATER_DENSITY,
    add_aquifer_arguments,
    add_spin_up_arguments,
    aquifer_parameters,
    balance_at,
    combine_stakes,
    spin_up_at,
    spin_up_row,
)


@dataclass(frozen=True)
class Site:
    """
    A glacier of the WGMS database with a weather station on it.

    Attributes
    ----------
    name : str
        Name of the glacier.
    glacier_id : int
        Its identifier in the database.
    station : tuple of float
        Elevation (m), latitude and longitude (degrees) of the weather station.
    weather : str
        Folder the station's files are in by default.
    wgms : str
        Folder the tables of the database are in by default.
    """

    name: str
    glacier_id: int
    station: tuple[float, float, float]
    weather: str
    wgms: str


#: The station's position is that of its data set; the elevation given
#: there, "c. 1530 m", is not that of this position: stake 15C stands on it
#: at 1356 m, and the Copernicus DEM has 1358 m.
STORGLACIAREN = Site(
    "Storglaciaren",
    332,
    (1356.0, 67.903484, 18.575605),
    "tarfala/weather/storglaciaren",
    "wgms/DOI-WGMS-FoG-2026-02-10/data",
)


def read_points(wgms: Path | str, glacier_id: int) -> pd.DataFrame:
    """
    Read the point balances of a glacier.

    Parameters
    ----------
    wgms : Path or str
        Folder with the tables of the database.
    glacier_id : int
        The glacier.

    Returns
    -------
    pandas.DataFrame
        Its rows of ``mass_balance_point.csv``, the dates parsed.
    """
    file = Path(wgms) / "mass_balance_point.csv"
    if not file.exists():
        raise SystemExit(f"{file} is not there; run scripts/ebm_firn_download_storglaciaren.py or give --wgms")
    points = pd.read_csv(file, low_memory=False)
    points = points[points["glacier_id"] == glacier_id].copy()
    for column in ("begin_date", "end_date"):
        points[column] = pd.to_datetime(points[column], errors="coerce")
    points["original_id"] = points["original_id"].astype(str)
    return points


def read_seasons(wgms: Path | str, glacier_id: int) -> pd.DataFrame:
    """
    Read the glacier-wide balances of a glacier, for their dates.

    Parameters
    ----------
    wgms : Path or str
        Folder with the tables of the database.
    glacier_id : int
        The glacier.

    Returns
    -------
    pandas.DataFrame
        Its rows of ``mass_balance.csv`` by year, the dates parsed; empty
        when the table is not there.
    """
    file = Path(wgms) / "mass_balance.csv"
    if not file.exists():
        return pd.DataFrame(columns=["midseason_date", "end_date"])
    seasons = pd.read_csv(file, low_memory=False)
    seasons = seasons[seasons["glacier_id"] == glacier_id].drop_duplicates("year").set_index("year")
    for column in ("midseason_date", "end_date"):
        seasons[column] = pd.to_datetime(seasons[column], errors="coerce")
    return seasons


def stakes_of(points: pd.DataFrame, year: int) -> list[str]:
    """
    Return the stakes with an annual balance in a year, from the lowest up.

    Parameters
    ----------
    points : pandas.DataFrame
        The glacier's point balances, from :func:`read_points`.
    year : int
        Balance year.

    Returns
    -------
    list of str
        The names that have exactly one annual balance that year.
    """
    annual = points[(points["year"] == year) & (points["balance_code"] == "annual")].sort_values("elevation")
    return [str(name) for name in annual["original_id"].drop_duplicates(keep=False)]


def stake_season(
    points: pd.DataFrame,
    seasons: pd.DataFrame,
    stake: str,
    year: int,
    *,
    winter_balance: float | None = None,
    maximum_distance: float = 150.0,
) -> dict:
    """
    Put together what was measured at a stake in one year.

    Parameters
    ----------
    points : pandas.DataFrame
        The glacier's point balances, from :func:`read_points`.
    seasons : pandas.DataFrame
        Its glacier-wide balances, from :func:`read_seasons`.
    stake : str
        The stake's name, ``original_id`` in the database.
    year : int
        Balance year.
    winter_balance : float or None, optional
        Winter balance to use in place of a measured one, m w.e.
    maximum_distance : float, optional
        How far away, in metres, a winter point may be to stand for the stake.

    Returns
    -------
    dict
        ``id`` (the point's number in the database), ``latitude``,
        ``longitude``, ``elevation``, ``annual`` and
        ``winter`` (m w.e.), ``density`` (of the winter snow, kg m^-3, NaN
        if not given), ``spring`` and ``fall`` (dates), and ``notes``, a
        list of what was not taken from the stake's own records.
    """
    of_year = points[points["year"] == year]
    annual = of_year[(of_year["balance_code"] == "annual") & (of_year["original_id"] == stake)]
    if len(annual) != 1:
        names = sorted(of_year.loc[of_year["balance_code"] == "annual", "original_id"].unique())
        raise SystemExit(f"stake {stake!r} has {len(annual)} annual balances in {year}; that year has {names}")
    row = annual.iloc[0]
    notes: list[str] = []

    winters = of_year[of_year["balance_code"] == "winter"]
    own = winters[winters["original_id"] == stake]
    density, spring = float("nan"), pd.NaT
    if winter_balance is not None:
        winter = winter_balance
        notes.append(f"winter balance {winter} m w.e. as given")
    elif len(own) == 1:
        winter, density, spring = float(own.iloc[0]["balance"]), float(own.iloc[0]["density"]), own.iloc[0]["end_date"]
    else:
        north = (winters["latitude"] - row["latitude"]) * 111_195.0
        east = (winters["longitude"] - row["longitude"]) * 111_195.0 * np.cos(np.radians(row["latitude"]))
        distance = pd.Series(np.hypot(north, east), index=winters.index)
        if winters.empty or distance.min() > maximum_distance:
            raise SystemExit(
                f"stake {stake}, {year}: no winter balance within {maximum_distance:.0f} m; give --winter-balance"
            )
        near = winters.loc[distance.idxmin()]
        winter, density, spring = float(near["balance"]), float(near["density"]), near["end_date"]
        notes.append(f"winter balance of point {near['original_id']}, {distance.min():.0f} m away")

    wide = seasons.loc[year] if year in seasons.index else None
    if pd.isna(spring) or not pd.Timestamp(year, 2, 1) <= spring <= pd.Timestamp(year, 7, 31):
        given = spring
        spring = wide["midseason_date"] if wide is not None else pd.NaT
        if pd.isna(spring):
            raise SystemExit(f"stake {stake}, {year}: no usable spring date in the database; give --start")
        notes.append(
            f"spring date {spring:%Y-%m-%d} is the glacier-wide one"
            + ("" if pd.isna(given) else f"; the point has {given:%Y-%m-%d}")
        )
    fall = row["end_date"]
    if pd.isna(fall) or fall < pd.Timestamp(year, 8, 1):
        given = fall
        fall = wide["end_date"] if wide is not None else pd.NaT
        if pd.isna(fall):
            raise SystemExit(f"stake {stake}, {year}: no usable fall date in the database; give --end")
        notes.append(
            f"fall date {fall:%Y-%m-%d} is the glacier-wide one"
            + ("" if pd.isna(given) else f"; the stake has {given:%Y-%m-%d}")
        )
    return {
        "id": int(row["id"]),
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "elevation": float(row["elevation"]),
        "annual": float(row["balance"]),
        "winter": winter,
        "density": density,
        "spring": spring,
        "fall": fall,
        "notes": notes,
    }


def daily_albedo(station: pd.DataFrame, threshold: float = 50.0, least: float = 0.05, most: float = 0.95) -> pd.Series:
    """
    Return the albedo the station measured on each day, for every hour of it.

    The ratio of two radiometers is noisy hour by hour, with the sun low,
    with rime or snow on the upper dome, and when one of the two is tilted.
    The ratio of the day's sums is not: it is dominated by the hours around
    noon.

    Parameters
    ----------
    station : pandas.DataFrame
        Hourly ``shortwave_down`` and ``shortwave_up``, W m^-2.
    threshold : float, optional
        Hours with less incoming radiation, or without both streams, are left out.
    least, most : float, optional
        Bounds the day's albedo is clipped to.

    Returns
    -------
    pandas.Series
        Albedo on the station's hourly index; NaN on days with fewer than
        three hours to go by.
    """
    use = (station["shortwave_down"] > threshold) & station["shortwave_up"].notna()
    day = station.index.normalize()
    incoming = station["shortwave_down"].where(use).groupby(day).sum()
    reflected = station["shortwave_up"].where(use).groupby(day).sum()
    albedo = (reflected / incoming).where(use.groupby(day).sum() >= 3).clip(least, most)
    return pd.Series(albedo.reindex(day).to_numpy(), index=station.index, name="albedo")


def mean_albedo(shortwave: np.ndarray, reflected: np.ndarray, threshold: float = 100.0) -> float:
    """
    Return the albedo of a period, weighted by the incoming radiation.

    Parameters
    ----------
    shortwave : numpy.ndarray
        Downward shortwave radiation, W m^-2.
    reflected : numpy.ndarray
        Upward shortwave radiation, W m^-2.
    threshold : float, optional
        Hours with less incoming radiation, or without both, are left out.

    Returns
    -------
    float
        Reflected over incoming; NaN without such hours.
    """
    use = (shortwave > threshold) & np.isfinite(reflected)
    return float(reflected[use].sum() / shortwave[use].sum()) if use.any() else float("nan")


def main(site: Site, argv: Sequence[str] | None = None) -> None:
    """
    Run the stakes of a glacier over one summer.

    Parameters
    ----------
    site : Site
        The glacier.
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    name = site.name.lower()
    parser = argparse.ArgumentParser(
        description=f"Run EBM-Firn over the summer at mass-balance stakes of {site.name} with the weather of the "
        "station on the glacier, starting from the measured winter snow, and save the forcing and the output."
    )
    parser.add_argument(
        "--stakes",
        nargs="+",
        help="Stake names, original_id in the WGMS database. By default every stake with one annual balance in "
        "the year; those that cannot be run are then skipped, with the reason.",
    )
    parser.add_argument("--year", type=int, default=2020, help="Balance year.")
    parser.add_argument("--start", help="First day, UTC; the spring date of the winter balance by default.")
    parser.add_argument("--end", help="Last day, UTC; the fall date of the stake by default.")
    parser.add_argument("--winter-balance", type=float, help="Winter balance, m w.e., in place of a measured one.")
    parser.add_argument(
        "--snow-density", type=float, help="Density of the winter snow, kg m^-3; the observers' by default, else 400."
    )
    parser.add_argument(
        "--initial-firn-depth", type=float, default=0.0, help="Metres of firn under the stake at the start."
    )
    parser.add_argument("--initial-firn-density", type=float, default=700.0, help="Density of that firn, kg m^-3.")
    parser.add_argument("--lapse-rate", type=float, default=6.5, help="K per km, from the station to the stake.")
    parser.add_argument("--precipitation-factor", type=float, default=1.0, help="Multiplier of the rain gauge.")
    parser.add_argument("--maximum-gap", type=int, default=24, help="Longest gap filled by interpolation, hours.")
    parser.add_argument("--sensor-height", type=float, default=2.0, help="Height of the sensors over the surface, m.")
    parser.add_argument(
        "--measured-albedo",
        action="store_true",
        help="Use the albedo the station measured each day in place of the model's. It is that of the station's "
        "own surface, so it only suits stakes beside it.",
    )
    parser.add_argument(
        "--minimum-albedo", type=float, default=0.5, help="Lowest albedo ageing snow decays to; the ice's if below it."
    )
    add_spin_up_arguments(parser)
    add_aquifer_arguments(parser)
    parser.add_argument("--weather", type=Path, default=Path(site.weather), help="Folder of the station files.")
    parser.add_argument("--wgms", type=Path, default=Path(site.wgms), help="Folder of the WGMS tables.")
    parser.add_argument("--output-dir", type=Path, default=Path(f"ebm_firn_{name}"))
    parser.add_argument("--no-progress", action="store_true", help="Show no progress bars.")
    args = parser.parse_args(argv)

    try:
        station = ebm_firn_forcing.read_tarfala_station(args.weather)
    except FileNotFoundError as error:
        raise SystemExit(f"{error}; run scripts/ebm_firn_download_storglaciaren.py or give --weather") from error
    points, seasons = read_points(args.wgms, site.glacier_id), read_seasons(args.wgms, site.glacier_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    station_elevation = site.station[0]

    rows, described, outputs, forcings, spin_ups = [], [], [], [], []
    stakes = args.stakes or stakes_of(points, args.year)
    if not stakes:
        raise SystemExit(f"{site.name} has no annual point balance in {args.year} in {args.wgms}")
    skipped: list[str] = []
    for stake in stakes:
        try:
            measured = stake_season(points, seasons, stake, args.year, winter_balance=args.winter_balance)
            notes = measured["notes"]
            spring = pd.Timestamp(args.start) if args.start else measured["spring"]
            fall = pd.Timestamp(args.end) if args.end else measured["fall"]
            last = fall + pd.Timedelta(days=1)
            recorded = station["air_temperature"].loc[spring:last].dropna().index
            if recorded.empty:
                raise SystemExit(
                    f"stake {stake}: the station has no air temperature from {spring:%Y-%m-%d} to {fall:%Y-%m-%d}"
                )
            first = recorded[0]
            if first > spring:
                notes.append(
                    f"the station's record starts {first:%Y-%m-%d %H:%M}, {(first - spring).days} days after the spring date"
                )
            if recorded[-1] + pd.Timedelta(hours=1) < last:
                last = recorded[-1] + pd.Timedelta(hours=1)
                notes.append(f"the station's record ends {last:%Y-%m-%d %H:%M}, before the end of the fall date")
            start, end = first.strftime("%Y-%m-%d %H:%M"), last.strftime("%Y-%m-%d %H:%M")

            elevation = measured["elevation"]
            record = station.copy()
            record["air_temperature"] += 1e-3 * args.lapse_rate * (station_elevation - elevation)
            record["precipitation"] *= args.precipitation_factor
            position = (
                ureg.Quantity(measured["latitude"], "degree"),
                ureg.Quantity(measured["longitude"], "degree"),
                ureg.Quantity(elevation, "m"),
            )
            try:
                forcing = ebm_firn_forcing.station_forcing(
                    record, *position, start, end, precipitation="precipitation", maximum_gap=args.maximum_gap
                )
            except ValueError as error:
                raise SystemExit(f"stake {stake}, {start} to {end}: {error}") from error

            if args.measured_albedo:
                given = daily_albedo(station).reindex(forcing.indexes["time"])
                forcing["albedo"] = ("time", given.to_numpy(), {"units": "1", "source": "measured, by day"})
                notes.append(f"albedo of the station on {int(given.notna().sum())} of {len(given)} h")

            density = args.snow_density or (measured["density"] if np.isfinite(measured["density"]) else 400.0)
            depth = max(measured["winter"], 0.0) * WATER_DENSITY / density
            height = ureg.Quantity(args.sensor_height, "m")
            parameters = ebm_firn_model.Parameters(
                initial_snow_depth=ureg.Quantity(depth, "m"),
                initial_snow_density=ureg.Quantity(density, "kg m^-3"),
                initial_firn_depth=ureg.Quantity(args.initial_firn_depth, "m"),
                initial_firn_density=ureg.Quantity(args.initial_firn_density, "kg m^-3"),
                wind_height=height,
                temperature_height=height,
                minimum_albedo=ureg.Quantity(args.minimum_albedo, "dimensionless"),
                **aquifer_parameters(args),
            )
            column, spun = None, {}
            if args.spin_up:
                # The firn and the ice are the spin-up's; the snow is the measured winter balance.
                column, summary = spin_up_at(
                    args, position, first, parameters, not args.no_progress and f"stake {stake} spin-up"
                )
                ebm_firn_model.set_snow(column, parameters.initial_snow_depth, parameters.initial_snow_density)
                spin_ups.append(summary)
                spun = spin_up_row(summary)
            output = ebm_firn_model.run(
                forcing, *position, parameters, column=column, progress=not args.no_progress and f"stake {stake}"
            )
            output.attrs.update(
                glacier=site.name,
                balance_year=args.year,
                initial_firn_depth_m=args.initial_firn_depth,
                initial_firn_density_kg_m3=args.initial_firn_density,
                firn_aquifer=int(args.firn_aquifer),
                lapse_rate_K_per_km=args.lapse_rate,
                precipitation_factor=args.precipitation_factor,
                measured_albedo=int(args.measured_albedo),
            )
            outputs.append(output)
            forcings.append(forcing.pint.dequantify())
            described.append(
                {
                    "stake_id": measured["id"],
                    "latitude": measured["latitude"],
                    "longitude": measured["longitude"],
                    "initial_snow_depth": depth,
                    "initial_snow_density": density,
                    "notes": "; ".join(notes),
                    **{
                        f"source_{variable}": forcing[variable].attrs["source"]
                        for variable in ebm_firn_forcing.FORCING_UNITS
                    },
                }
            )

            print(f"stake {stake}, {elevation:.0f} m, {start} to {end}, {depth:.2f} m of snow at {density:.0f} kg m^-3")
            for variable in ebm_firn_forcing.FORCING_UNITS:
                attrs = forcing[variable].attrs
                print(f"  {variable:18s} {attrs['source']}, {attrs['filled']} of {forcing.sizes['time']} h filled")
            for note in notes:
                print(f"  note: {note}")
            summer = balance_at(output, fall.strftime("%Y-%m-%d"))
            shortwave = forcing["shortwave_down"].pint.dequantify().to_numpy()
            seen = station["shortwave_up"].reindex(forcing.indexes["time"]).to_numpy()
            bare = output["snow_depth"].to_series()
            bare = bare[bare <= 0.0]
            rows.append(
                {
                    "stake": stake,
                    "elevation": elevation,
                    "from": first.strftime("%Y-%m-%d"),
                    "to": fall.strftime("%Y-%m-%d"),
                    "bw stake": measured["winter"],
                    "bs model": summer,
                    "bs stake": measured["annual"] - measured["winter"],
                    "ba model": measured["winter"] + summer,
                    "ba stake": measured["annual"],
                    "snow gone": bare.index[0].strftime("%m-%d") if len(bare) else "never",
                    "albedo model": mean_albedo(shortwave, output["surface_albedo"].to_numpy() * shortwave),
                    "albedo station": mean_albedo(shortwave, seen),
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

    print("m w.e.; summer from the spring to the fall date; the annual model balance is the measured winter plus it")
    print("the station's albedo is that at the station, whatever the stake")
    table = pd.DataFrame(rows)
    extra = pd.DataFrame(described)
    stake_ids = extra.pop("stake_id")
    stem = f"ebm_firn_{name}_{args.year}" + ("_measured_albedo" if args.measured_albedo else "")
    position = table[["stake", "elevation"]].join(extra[["latitude", "longitude"]])
    ebm_firn_model.write_netcdf(combine_stakes(forcings, stake_ids, position), args.output_dir / f"{stem}_forcing.nc")
    combined = combine_stakes(outputs, stake_ids, table.join(extra))
    combined.attrs["stakes_skipped"] = "; ".join(skipped)
    ebm_firn_model.write_netcdf(ebm_firn_model.per_year(combined), args.output_dir / f"{stem}.nc")
    if spin_ups:
        ebm_firn_model.write_netcdf(
            ebm_firn_model.per_year(combine_stakes(spin_ups, stake_ids, position)),
            args.output_dir / f"{stem}_spin_up.nc",
        )
    print(table.set_index("stake").round(2).to_string())
    if skipped:
        print(f"skipped {len(skipped)} of {len(stakes)} stakes: " + ", ".join(entry.split(":")[0] for entry in skipped))
    files = f"{stem}.nc, {stem}_forcing.nc" + (f", {stem}_spin_up.nc" if spin_ups else "")
    print(f"{files} in {args.output_dir}/, the stakes along stake_id")
