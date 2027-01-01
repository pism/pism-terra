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
Download what the EBM-Firn stake scripts need from the USGS Benchmark Glacier Project.

Two ScienceBase releases are fetched into one folder and unpacked where
``ebm_firn_wolverine_stakes.py`` and ``ebm_firn_gulkana_stakes.py`` look for them:

- the mass-balance data of every benchmark glacier, with the stake
  measurements, to ``<data-dir>/glacier_massBalance_data``;
- the weather stations of the glaciers asked for, of which only the hourly
  level-2 files are unpacked, to ``<data-dir>/weather/<glacier>``.

What is already there is not fetched again. Example::

    python scripts/ebm_firn_download_usgs.py --glaciers wolverine gulkana
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
from pathlib import Path

from pism_terra.download import download_usgs_benchmark, download_usgs_weather


def main(argv: Sequence[str] | None = None) -> None:
    """
    Download and unpack the data.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--glaciers", nargs="+", default=["wolverine", "gulkana"], help="Glaciers to get weather for.")
    parser.add_argument("--data-dir", type=Path, default=Path("usgs_benchmark"), help="Folder the data goes to.")
    parser.add_argument("--force-overwrite", action="store_true", help="Download and unpack again what is there.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    balance = download_usgs_benchmark(args.data_dir, force_overwrite=args.force_overwrite)
    print(f"mass balance: {balance['data']}")
    weather = download_usgs_weather(args.data_dir, args.glaciers, force_overwrite=args.force_overwrite)
    for glacier in args.glaciers:
        folder = weather[glacier.lower()]
        for station in sorted(folder.iterdir()):
            files = sorted(station.glob("LVL2/*_hourly_LVL2_*.csv"))
            if files:
                years = [re.search(r"_(\d{4})\.csv$", file.name).group(1) for file in files]  # type: ignore[union-attr]
                print(f"weather: {station}, hourly {years[0]} to {years[-1]} ({len(files)} files)")
    print(f"station positions: {weather['locations']}")


if __name__ == "__main__":
    main()
