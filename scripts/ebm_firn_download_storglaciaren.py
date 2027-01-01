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
Download what ``ebm_firn_storglaciaren_stakes.py`` needs.

- The records of the weather station on Storglaciaren, from the Bolin Centre
  Database (https://doi.org/10.17043/tarfala-storglaciaren-meteorological-3,
  7 MB), to ``tarfala/weather/storglaciaren``.
- The *Fluctuations of Glaciers* database of the World Glacier Monitoring
  Service (https://doi.org/10.5904/wgms-fog-2026-02-10, 39 MB), of which the
  mass-balance tables are unpacked to ``wgms/DOI-WGMS-FoG-<version>/data``.

What is already there is not fetched again. Both are open data that ask to
be cited; see the two addresses.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pism_terra.download import WGMS_VERSION, download_tarfala_weather, download_wgms


def main(argv: Sequence[str] | None = None) -> None:
    """
    Download and unpack the data.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weather-dir", type=Path, default=Path("tarfala"), help="Folder the weather goes to.")
    parser.add_argument("--wgms-dir", type=Path, default=Path("wgms"), help="Folder the WGMS database goes to.")
    parser.add_argument("--wgms-version", default=WGMS_VERSION, help="Version of the database, as in its DOI.")
    parser.add_argument("--force-overwrite", action="store_true", help="Download and unpack again what is there.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    weather = download_tarfala_weather(args.weather_dir, force_overwrite=args.force_overwrite)
    print(f"weather: {weather}, {len(list(weather.glob('*.csv')))} season files")
    tables = download_wgms(args.wgms_dir, version=args.wgms_version, force_overwrite=args.force_overwrite)
    print(f"WGMS tables: {tables}")


if __name__ == "__main__":
    main()
