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
Time the same reads from an Icechunk repository and its plain Zarr twin on S3.

Each read takes one year of one field over a box, as ``np.maximum(field -
offset, 0).mean()``, so every chunk the box touches is fetched and decoded
whole. The stores are opened anew for every read and the methods alternate, so
a change in the connection does not favour one of them:

- ``icechunk``: the repository, through Icechunk's own store;
- ``zarr+s3fs``: the Zarr store through s3fs, as pism-terra opens its stores;
- ``zarr+obstore``: the Zarr store through zarr's obstore-backed store.

Example
-------
    python benchmarks/icechunk/bench_read.py

Needs icechunk >= 2, obstore, s3fs, zarr >= 3 and xarray. The bucket is read
anonymously.
"""

import argparse
import time
import warnings
from collections.abc import Callable

import icechunk
import numpy as np
import xarray as xr

BUCKET = "pism-cloud-data"
PREFIX = "glacier/input/s4f/climate/carra2_monthly"
REGION = "us-west-2"
# Name: x and y bounds in CARRA2's projection, m.
BOXES = {
    "region, 801 x 1001 cells (20 chunks)": {"x": slice(-1.0e6, 1.0e6), "y": slice(-2.5e6, 0)},
    "glacier, 61 x 61 cells (4 chunks)": {"x": slice(-4.6e5, -3.1e5), "y": slice(-1.1e6, -9.5e5)},
}


def openers(bucket: str, prefix: str, region: str) -> dict[str, Callable[[], xr.Dataset]]:
    """
    Return the ways to open the two stores.

    Parameters
    ----------
    bucket : str
        S3 bucket holding ``<prefix>.icechunk`` and ``<prefix>.zarr``.
    prefix : str
        Key of the stores without their suffix.
    region : str
        AWS region of the bucket.

    Returns
    -------
    dict
        Method name to a function that opens the data set lazily.
    """

    def from_icechunk() -> xr.Dataset:
        storage = icechunk.s3_storage(bucket=bucket, prefix=f"{prefix}.icechunk", region=region, anonymous=True)
        return xr.open_zarr(icechunk.Repository.open(storage).readonly_session("main").store, consolidated=False)

    def from_s3fs() -> xr.Dataset:
        return xr.open_zarr(f"s3://{bucket}/{prefix}.zarr", consolidated=True, storage_options={"anon": True})

    def from_obstore() -> xr.Dataset:
        from obstore.store import S3Store  # pylint: disable=import-outside-toplevel
        from zarr.storage import ObjectStore  # pylint: disable=import-outside-toplevel

        store = S3Store(bucket, prefix=f"{prefix}.zarr", region=region, skip_signature=True)
        return xr.open_zarr(ObjectStore(store, read_only=True), consolidated=True)

    return {"icechunk": from_icechunk, "zarr+s3fs": from_s3fs, "zarr+obstore": from_obstore}


def main() -> None:
    """
    Run the comparison from the command line.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", default=BUCKET)
    parser.add_argument("--prefix", default=PREFIX, help="Key of the stores without .icechunk / .zarr.")
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--field", default="snow_depth")
    parser.add_argument("--year", default="1990")
    parser.add_argument("--offset", type=float, default=30.0)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part", category=UserWarning)
    methods = openers(args.bucket, args.prefix, args.region)
    for label, box in BOXES.items():
        print(label, flush=True)
        for _ in range(args.repeats):
            for name, opener in methods.items():
                start = time.time()
                ds = opener()
                opened = time.time() - start
                start = time.time()
                value = float(np.maximum(ds[args.field].sel(time=args.year, **box) - args.offset, 0).mean().compute())
                print(
                    f"  {name:13s} open {opened:5.2f} s  read {time.time() - start:6.2f} s  mean {value:.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
