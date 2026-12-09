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
Write a plain Zarr copy of an Icechunk repository, with the same chunks and codecs.

For comparing reads of the two from S3.

Example
-------
    python benchmarks/icechunk/make_zarr_twin.py carra2_monthly carra2_monthly.zarr
"""

import argparse
import shutil
import warnings
from pathlib import Path

import icechunk
import xarray as xr
from dask.diagnostics import ProgressBar

warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part", category=UserWarning)


def main() -> None:
    """
    Run the copy from the command line.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", type=Path, help="Icechunk repository on local disk.")
    parser.add_argument("store", type=Path, help="Zarr store to write; replaced if present.")
    args = parser.parse_args()

    repo = icechunk.Repository.open(icechunk.local_filesystem_storage(str(args.repo)))
    snapshot = repo.lookup_branch("main")
    # chunks={} keeps the stored chunks, so every chunk is copied as one piece.
    ds = xr.open_zarr(repo.readonly_session("main").store, consolidated=False, chunks={})
    ds.attrs["icechunk_snapshot"] = snapshot
    partial = args.store.with_name(args.store.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    with ProgressBar(dt=10):
        ds.to_zarr(partial, mode="w", consolidated=True)
    shutil.rmtree(args.store, ignore_errors=True)
    partial.rename(args.store)
    print(f"Wrote {args.store} from snapshot {snapshot}")


if __name__ == "__main__":
    main()
