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
Run WEB-GM at mass-balance stakes of Wolverine Glacier with the USGS station weather.

The weather comes from the two stations beside the glacier, moved to the
stake's elevation:

- air temperature: interpolated (or extrapolated) in elevation between the
  990 m and 1420 m stations, hour by hour; where the upper station has no
  record, the lower one with a fixed lapse rate;
- air pressure: the 990 m record, reduced with a scale height of 8 km;
- relative humidity, wind speed and precipitation: the 990 m record, the
  precipitation times ``--precipitation-factor``;
- shortwave down: the 1420 m record, unchanged;
- longwave down: estimated from temperature, humidity and cloud cover.

For each stake two NetCDF files are written to the output directory, the
forcing and the model's output, and the modelled balances at the stake's
spring and fall dates are printed beside the measured ones.

Example::

    python scripts/webgm_wolverine_stakes.py --stakes N C --year 2018 --output-dir webgm_wolverine
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from pism_terra.glacier import webgm_forcing, webgm_model
from pism_terra.glacier.webgm import ureg

#: Elevation, latitude and longitude of the two stations (weatherStationLocations.csv).
LOWER = (990.0, 60.38192, -148.93966)
UPPER = (1420.0, 60.39486, -148.94524)

#: Hours the 1420 m station's clock is behind UTC; its files have no UTC column.
UPPER_UTC_OFFSET = 9

#: Scale height of the pressure reduction, m.
SCALE_HEIGHT = 8000.0

WATER_DENSITY = 1000.0


def stake_record(glaciology: Path, stake: str, year: int) -> pd.Series:
    """
    Return a stake's row of the glaciological data.

    Parameters
    ----------
    glaciology : pathlib.Path
        ``Input_Wolverine_Glaciological_Data.csv``.
    stake : str
        Site name, e.g. ``"N"``.
    year : int
        Balance year.

    Returns
    -------
    pandas.Series
        The row, with ``elevation``, ``spring_date``, ``fall_date``, ``bw`` and ``ba``.
    """
    table = pd.read_csv(glaciology)
    rows = table[(table["Year"] == year) & (table["site_name"] == stake)]
    if len(rows) != 1:
        sites = sorted(table.loc[table["Year"] == year, "site_name"])
        raise SystemExit(f"stake {stake!r} has no single record in {year}; that year has {sites}")
    return rows.iloc[0]


def weather_at(lower: pd.DataFrame, upper: pd.DataFrame, elevation: float, args: argparse.Namespace) -> pd.DataFrame:
    """
    Move the 990 m station record to another elevation.

    Parameters
    ----------
    lower : pandas.DataFrame
        The 990 m record, as :func:`webgm_forcing.read_usgs_station` returns.
    upper : pandas.DataFrame
        The 1420 m record.
    elevation : float
        Elevation of the site, m.
    args : argparse.Namespace
        ``lapse_rate`` (K km^-1) and ``precipitation_factor``.

    Returns
    -------
    pandas.DataFrame
        The 990 m record with temperature, pressure and precipitation adjusted.
    """
    record = lower.copy()
    rise = elevation - LOWER[0]
    measured = (upper["air_temperature"].reindex(record.index) - record["air_temperature"]) / (UPPER[0] - LOWER[0])
    gradient = measured.fillna(-args.lapse_rate / 1000.0)
    record["air_temperature"] = record["air_temperature"] + gradient * rise
    if "air_pressure" in record:
        record["air_pressure"] = record["air_pressure"] * np.exp(-rise / SCALE_HEIGHT)
    record[args.gauge] = record[args.gauge] * args.precipitation_factor
    return record


def balance_at(output, date: str) -> float:
    """
    Return the modelled balance from the start of the run to a date.

    Parameters
    ----------
    output : xarray.Dataset
        The model's output.
    date : str
        The date; the whole day is included.

    Returns
    -------
    float
        Metres water equivalent.
    """
    rate = output["surface_mass_balance"].sel(time=slice(None, pd.Timestamp(date) + pd.Timedelta(hours=23)))
    return float(rate.sum()) * output.attrs["time_step_s"] / WATER_DENSITY


def main(argv: Sequence[str] | None = None) -> None:
    """
    Run the stakes.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stakes", nargs="+", default=["N", "C"], help="Site names of the glaciological data.")
    parser.add_argument("--year", type=int, default=2018, help="Balance year.")
    parser.add_argument("--start", help="First hour, UTC; 1 October of the year before by default.")
    parser.add_argument("--end", help="Hour after the last, UTC; 1 October of the year by default.")
    parser.add_argument("--precipitation-factor", type=float, default=1.0, help="Multiplier of the gauge record.")
    parser.add_argument("--gauge", default="precipitation_weighing", help="Precipitation column of the 990 m station.")
    parser.add_argument("--lapse-rate", type=float, default=6.5, help="K per km, where the 1420 m station is silent.")
    parser.add_argument("--weather", type=Path, default=Path("usgs_benchmark/weather/wolverine"))
    parser.add_argument(
        "--glaciology",
        type=Path,
        default=Path("usgs_benchmark/glacier_massBalance_data/Wolverine/Input_Wolverine_Glaciological_Data.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("webgm_wolverine"))
    args = parser.parse_args(argv)
    start = args.start or f"{args.year - 1}-10-01"
    end = args.end or f"{args.year}-10-01"

    lower = webgm_forcing.read_usgs_station(args.weather / "990" / "LVL2")
    upper = webgm_forcing.read_usgs_station(args.weather / "1420" / "LVL2", utc_offset=UPPER_UTC_OFFSET)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for stake in args.stakes:
        site = stake_record(args.glaciology, stake, args.year)
        elevation = float(site["elevation"])
        # The stakes' coordinates are not in the table; the position only
        # enters through the sun's path, so the lower station's will do.
        position = (ureg.Quantity(LOWER[1], "degree"), ureg.Quantity(LOWER[2], "degree"), ureg.Quantity(elevation, "m"))
        forcing = webgm_forcing.station_forcing(
            weather_at(lower, upper, elevation, args),
            *position,
            start,
            end,
            precipitation=args.gauge,
            shortwave=upper["shortwave_down"],
        )
        output = webgm_model.run(forcing, *position)
        output.attrs.update(
            stake=stake,
            balance_year=args.year,
            elevation_m=elevation,
            precipitation_factor=args.precipitation_factor,
            gauge=args.gauge,
        )
        stem = f"webgm_wolverine_{stake}_{args.year}"
        forcing.pint.dequantify().to_netcdf(args.output_dir / f"{stem}_forcing.nc")
        output.to_netcdf(args.output_dir / f"{stem}.nc")

        winter, annual = balance_at(output, site["spring_date"]), balance_at(output, site["fall_date"])
        rows.append(
            {
                "stake": stake,
                "elevation": elevation,
                "bw model": winter,
                "bw stake": site["bw"],
                "bs model": annual - winter,
                "bs stake": site["ba"] - site["bw"],
                "ba model": annual,
                "ba stake": site["ba"],
                "not converged": output.attrs["steps_not_converged"],
            }
        )
    print(f"{start} to {end}, m w.e.; winter to the spring date, annual to the fall date of each stake")
    print(pd.DataFrame(rows).set_index("stake").round(2).to_string())
    print(f"files in {args.output_dir}/")


if __name__ == "__main__":
    main()
