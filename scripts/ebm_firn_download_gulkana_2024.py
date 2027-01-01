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
Download what ``ebm_firn_gulkana_2024.py`` needs.

The field data of the 2024 melt season on Gulkana Glacier of Wilson et al.
(2026): the on-ice weather station, surface height, snow temperature and
albedo (https://doi.org/10.5281/zenodo.17912539, CC BY 4.0, 11 MB), to
``gulkana_2024/data``. The stake balance comes from the USGS benchmark data,
which ``ebm_firn_download_usgs.py`` fetches.

What is already there is not fetched again.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pism_terra.download import download_gulkana_2024


def main(argv: Sequence[str] | None = None) -> None:
    """
    Download and unpack the data.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("gulkana_2024"), help="Folder the data go to.")
    parser.add_argument("--force-overwrite", action="store_true", help="Download and unpack again what is there.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"field data: {download_gulkana_2024(args.data_dir, force_overwrite=args.force_overwrite)}")


if __name__ == "__main__":
    main()
