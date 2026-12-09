# Icechunk for CARRA2 stores: a test

pism-terra writes its CARRA2 forcing as Zarr stores and reads them back from
S3 when it stages a glacier. [Icechunk](https://icechunk.io/) is a
transactional storage engine for Zarr: the same arrays and chunks, held in a
repository with commits, branches and its own Rust I/O layer. This page records
a test of whether it would serve these stores better than plain Zarr. Nothing in
pism-terra reads or writes Icechunk yet; the scripts are in
`benchmarks/icechunk/`.

## Summary

- A repository built on local disk and copied to S3 with `aws s3 sync` opens
  and reads correctly, anonymously, from the public bucket.
- Reads that span many chunks were about a third faster from Icechunk than from
  an identical plain Zarr store (about 10 s against 13--15 s for 20 chunks).
- Reads of a glacier-sized box (4 chunks) showed no consistent difference.
- The gain is not from opening the store: with consolidated metadata, plain
  Zarr opens in one request, as quickly as Icechunk.
- Icechunk adds commits (atomic updates, a history, readers pinned to a
  snapshot) at the price of every reader needing the `icechunk` library.

## What was built

`build_carra2_monthly.py` copies two monthly CARRA2 fields out of the yearly
NetCDF files that CDS delivers into one repository, a field per commit:

| | |
|---|---|
| Fields | `air_temp_2m` (K), `snow_depth` (m) |
| Record | October 1985 to December 2025, 483 months |
| Grid | full pan-Arctic domain, 2869 x 2869 cells of 2.5 km |
| Chunks | whole record x 256 x 256 cells, as in the monthly `carra2.zarr` |
| Compression | zarr's default (Zstandard, level 0) |
| Size | 9.6 GB in 429 objects |

Snow fields come from CDS on 2880 x 2880 cells with the same origin, so their
first 2869 rows and columns are kept. The source chunks hold 3 months x 957 x
957 cells; a time series of one glacier would decode over ten times more data
from them than from the repository's chunks, which is why the data are copied
rather than referenced in place (Icechunk's *virtual chunks*).

```bash
python benchmarks/icechunk/build_carra2_monthly.py \
    /mnt/pism-smb/terra/s4f-data/carra2/monthly carra2_monthly
aws s3 sync carra2_monthly \
    s3://pism-cloud-data/glacier/input/s4f/climate/carra2_monthly.icechunk/
```

The build took about five minutes, most of it reading the 82 year files, and
needs about 20 GB of memory, since a field is assembled in memory before it is
written. `--cells 600 --years 1985 1987` makes a small trial.

`make_zarr_twin.py` writes the plain Zarr twin from the repository, chunk for
chunk, with the same codecs and consolidated metadata (9.2 GB, 413 objects):

```bash
python benchmarks/icechunk/make_zarr_twin.py carra2_monthly carra2_monthly.zarr
aws s3 sync carra2_monthly.zarr \
    s3://pism-cloud-data/glacier/input/s4f/climate/carra2_monthly.zarr/
```

Both were checked against the source: December 1985, 2003 and 2025 of both
fields are bit-identical to the NetCDF files, and the twin equals the
repository on three full maps and a 300 x 300 cell box over the whole record.

## Reading the repository

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="pism-cloud-data",
    prefix="glacier/input/s4f/climate/carra2_monthly.icechunk",
    region="us-west-2",
    anonymous=True,
)
repo = icechunk.Repository.open(storage)
ds = xr.open_zarr(repo.readonly_session("main").store, consolidated=False, decode_coords="all")
```

`repo.ancestry(branch="main")` lists the commits, and
`repo.readonly_session(snapshot_id=...)` opens the data as they were at one of
them.

## Read benchmark

`bench_read.py` reads one year of `snow_depth` over a box from both stores and
reduces it to a number, so every chunk the box touches is downloaded and
decoded whole. Stores are reopened for every read and the methods alternate.

```bash
python benchmarks/icechunk/bench_read.py
```

Recorded 2026-12-09 from a 16-core workstation in Fairbanks, Alaska, to
`us-west-2`, a connection of about 25 MB/s, with icechunk 2.4.1, zarr 3.4.2,
xarray 2026.9.0, s3fs 2026.9.0 and obstore 0.12.1. Read times in seconds,
three runs:

| Box | Icechunk | Zarr, s3fs | Zarr, obstore |
|---|---|---|---|
| Region, 801 x 1001 cells, 20 chunks | 9.6, 10.0, 9.2 | 19.7, 14.8, 14.5 | 13.6, 13.7, 12.9 |
| Glacier, 61 x 61 cells, 4 chunks | 5.2, 5.8, 7.2 | 15.3, 11.3, 5.2 | 7.8, 4.4, 5.3 |
| Opening the store | 0.8--1.1 | 1.1--1.3 | 0.7--0.8 |

An earlier set of three runs gave the same picture for the region (9.6--10.4 s
against 13.4--15.5 s), and so did a single run from a laptop on another
connection (24 s against 36 s). Why Icechunk is faster over many chunks has not
been established. It is not simply the Rust I/O layer, since obstore is one
too; raising zarr's `async.concurrency` for the plain store is the first thing
to try.

For comparison, a read of a glacier-sized box from the daily store
`carra2_daily_S4F_target_07.zarr` (plain Zarr, 239 MB in 12 objects) took about
10 s through s3fs, through obstore, and as a raw parallel download with `curl`
alike: on this connection such a read is bounded by the download, whatever
reads it.

## What Icechunk would and would not change

It would help with:

- **Updates.** A store is written locally under a temporary name, renamed and
  uploaded; while the upload runs, readers see part of it. An Icechunk commit
  becomes visible at once or not at all.
- **Provenance.** A run can record the snapshot it read, so that a store that
  is rebuilt later does not silently change what an earlier run was based on.
- **Reads over many chunks**, such as regional climatologies, by the margin
  above.

It would cost:

- **A dependency for every reader.** `xr.open_zarr("s3://...")`, GDAL and
  `aws s3 cp` of single arrays no longer work on the data; `open_carra2_zarr`,
  `open_era5_store` and the bias correction's `open_carra2` would each need the
  Icechunk session.
- **Upkeep.** Superseded chunks stay until snapshots are expired and garbage is
  collected, which become periodic jobs.
- **Little for appends as the stores are chunked.** A chunk holds a cell's
  whole record, so adding a year rewrites every chunk, and the repository keeps
  both versions until garbage collection.

Two things the documentation does not promise but the test relied on: copying a
repository between a local folder and S3 with a file-level sync, and that local
storage, which Icechunk does not recommend for production data, is sound for a
single writer.

## Open

- Repeat with all monthly fields, including those on pressure levels, once
  their download is complete.
- Repeat from inside AWS, where the connection is no longer the bound.
- Find out where the many-chunk advantage comes from, and whether zarr's
  concurrency settings close it.
