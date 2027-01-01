# Copyright (C) 2025 Andy Aschwanden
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

# pylint: disable=consider-using-with,too-many-positional-arguments,broad-exception-caught
"""
Module for downloading data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse

import boto3
import earthaccess
import numpy as np
import pandas as pd
import requests
import xarray as xr
from ecmwf.datastores import Client as _DatastoresClient
from ecmwf.datastores import Remote as _DatastoresRemote
from tqdm.auto import tqdm

from pism_terra.aws import download_from_s3
from pism_terra.workflow import check_xr_lazy

logger = logging.getLogger(__name__)

# Silence noisy third-party INFO chatter that interleaves with tqdm bars.
for _name in ("cdsapi", "datapi", "multiurl", "ecmwf", "botocore", "s3transfer", "boto3"):
    logging.getLogger(_name).setLevel(logging.WARNING)


class FileInfo(NamedTuple):
    """
    FileInfo class.
    """

    variable: str
    units: str
    month: str
    year: str


def parse_filename(path: str) -> FileInfo:
    """
    Extract variable name, units, month, and year from a climate file path.

    The filename is expected to follow a structure like:
    ``archive/<var>/<var>_<descriptor>_<units>_<source>_<experiment>_<month>_<year>.tif``

    Parameters
    ----------
    path : str
        Full path or filename (e.g., ``"archive/pr/pr_total_mm_CRU_TS40_historical_01_1901.tif"``).

    Returns
    -------
    FileInfo
        Named tuple containing:
        - ``variable`` : str
          Variable short name (e.g., ``"pr"``)
        - ``units`` : str
          Units substring (e.g., ``"mm"``)
        - ``month`` : str
          Two-digit month string (e.g., ``"01"``)
        - ``year`` : str
          Four-digit year string (e.g., ``"1901"``)

    Raises
    ------
    ValueError
        If the filename does not match the expected pattern.

    Examples
    --------
    >>> parse_filename("archive/pr/pr_total_mm_CRU_TS40_historical_01_1901.tif")
    FileInfo(variable='pr', units='mm', month='01', year='1901')
    """
    pattern = (
        r".*/(?P<variable>[a-zA-Z0-9]+)/"
        r"(?P=variable)_[A-Za-z0-9_]*_(?P<units>[A-Za-z]+)_[A-Za-z0-9_]+_"
        r"(?P<month>\d{2})_(?P<year>\d{4})\.tif$"
    )

    m = re.match(pattern, path)
    if not m:
        raise ValueError(f"Filename pattern not recognized: {path}")
    return FileInfo(**m.groupdict())


def unzip_files(
    files=list[str | Path],
    output_dir: str | Path = ".",
    overwrite: bool = False,
    max_workers: int = 4,
) -> list[Path]:
    """
    Unzip files in parallel.

    Parameters
    ----------
    files : list[Union[str, Path]]
        List of file paths to unzip.
    output_dir : Union[str, Path], optional
        The directory where the unzipped files will be saved, by default ".".
    overwrite : bool, optional
        Whether to overwrite existing files, by default False.
    max_workers : int, optional
        The maximum number of threads to use for unzipping, by default 4.

    Returns
    -------
    list[Path]
        List of paths to the unzipped files.
    """
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(unzip_file, f, str(output_dir), overwrite=overwrite, verbose=False): f for f in files
        }
        pbar = tqdm(as_completed(futures), total=len(futures), desc="Extracting archives", unit="file")
        for future in pbar:
            try:
                future.result()
                pbar.set_postfix_str(f"{Path(futures[future]).stem} ✓")
            except (IOError, ValueError) as e:
                pbar.set_postfix_str(f"{Path(futures[future]).stem} ✗")
                print(f"An error occurred: {e}")

    responses = list(Path(output_dir).rglob("*.nc"))
    return responses


def unzip_file(zip_path: str, extract_to: str, overwrite: bool = False, verbose: bool = True) -> None:
    """
    Unzip a file to a specified directory with a progress bar and optional overwrite.

    Parameters
    ----------
    zip_path : str
        The path to the ZIP file.
    extract_to : str
        The directory where the contents will be extracted.
    overwrite : bool, optional
        Whether to overwrite existing files, by default False.
    verbose : bool, default True
        If True, show a per-file progress bar.
    """
    # Ensure the extract_to directory exists
    Path(extract_to).mkdir(parents=True, exist_ok=True)

    # Open the ZIP file
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        # Get the list of file names in the zip file
        file_list = zip_ref.namelist()

        # Iterate over the file names with a progress bar
        for file in tqdm(file_list, desc="Extracting files", unit="file", disable=not verbose):
            file_path = Path(extract_to) / file
            if not file_path.exists() or overwrite:
                zip_ref.extract(member=file, path=extract_to)


def extract_archive(
    archive: tarfile.TarFile | zipfile.ZipFile | str | Path,
    extract_to: str | Path = Path("archive"),
    force_overwrite: bool = False,
    verbose: bool = True,
) -> list[str]:
    """
    Extract a ZIP or TAR archive to a specified directory with a progress bar.

    Supports `.zip`, `.tar`, `.tar.gz`, `.tgz`, and other common formats. Files
    are extracted to the specified directory. Existing files are skipped unless
    `overwrite` is True.

    Parameters
    ----------
    archive : str, Path, tarfile.TarFile, or zipfile.ZipFile
        Path to the archive file or an already opened archive object.
    extract_to : str or Path, optional
        Directory to extract the archive contents into. Defaults to "archive".
    force_overwrite : bool, optional
        Whether to overwrite existing files. Defaults to False.
    verbose : bool, optional
        Show progress bar during extraction. Defaults to True.

    Returns
    -------
    list of str
        List of paths (as strings) to the extracted files.

    Raises
    ------
    ValueError
        If the archive format is not supported or the file is invalid.

    Notes
    -----
    - Uses `tqdm` for a progress bar when *verbose* is True.
    - Automatically creates the `extract_to` directory if needed.
    - Automatically closes the archive if opened internally.
    """
    extract_to = Path(extract_to)
    extract_to.mkdir(parents=True, exist_ok=True)

    opened_internally = False

    if isinstance(archive, (str, Path)):
        archive_path = Path(archive)
        if archive_path.suffix == ".zip":
            archive = zipfile.ZipFile(archive_path, "r")
            opened_internally = True
        elif archive_path.suffix in [".tar", ".gz", ".tgz", ".bz2", ".xz"]:
            archive = tarfile.open(archive_path, "r:*")
            opened_internally = True
        else:
            raise ValueError(f"Unsupported archive type: {archive_path}")

    extracted_files = []

    members: str | list[str] | list[zipfile.ZipInfo] | list[tarfile.TarInfo]
    if isinstance(archive, zipfile.ZipFile):
        members = archive.namelist()
        for member in tqdm(members, desc="Extracting files", unit="file", disable=not verbose):
            file_path = extract_to / member
            if (not file_path.exists()) or force_overwrite:
                archive.extract(member, path=extract_to)
            extracted_files.append(str(file_path))

    elif isinstance(archive, tarfile.TarFile):
        members = archive.getmembers()
        for member in tqdm(members, desc="Extracting files", unit="file", disable=not verbose):
            file_path = extract_to / member.name
            if (not file_path.exists()) or force_overwrite:
                archive.extract(member, path=extract_to)
            extracted_files.append(str(file_path))

    else:
        raise ValueError(f"Unsupported archive object: {type(archive)}")

    if opened_internally:
        archive.close()

    return extracted_files


def _unify_valid_time(ds: xr.Dataset, monthly: bool, source: Path | str = "") -> xr.Dataset:
    """
    Put all variables of a CDS download onto one common ``valid_time`` axis.

    CDS ships instantaneous (e.g. ``2m_temperature``) and accumulated
    (e.g. ``total_precipitation``) variables as separate files whose
    timestamps differ by a few hours or a day. Merging them with
    ``join="outer"`` yields twice as many timestamps as expected, each
    holding only one of the two variables. This normalises the timestamps
    (month start for monthly means, day start otherwise) and collapses the
    split rows by taking the first non-missing value per timestamp.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset as read from a CDS NetCDF file.
    monthly : bool
        If True, snap timestamps to the first of the month; otherwise to
        the start of the day.
    source : Path or str, default ""
        Origin of ``ds``; only used in the log message.

    Returns
    -------
    xarray.Dataset
        Dataset with a unique, sorted ``valid_time`` coordinate. Returned
        unchanged if it has no ``valid_time`` coordinate.
    """
    if "valid_time" not in ds.coords:
        return ds

    vt = ds["valid_time"]
    if monthly:
        vt_new = xr.DataArray(
            pd.to_datetime({"year": vt.dt.year.values, "month": vt.dt.month.values, "day": 1}).values,
            dims=vt.dims,
            attrs=vt.attrs,
        )
    else:
        vt_new = vt.dt.floor("D")
    ds = ds.assign_coords(valid_time=vt_new)

    if "valid_time" not in ds.dims:
        return ds

    n_dup = int(ds.indexes["valid_time"].duplicated().sum())
    if n_dup:
        logging.getLogger(__name__).info(
            "%s: collapsing %d split 'valid_time' entries onto a common time axis", source, n_dup
        )
        ds = ds.groupby("valid_time").first()
    return ds.sortby("valid_time")


def _request_key(request: dict) -> str:
    """
    Build a short, stable digest of a CDS request.

    The digest covers every request key except ``year`` (which is varied per
    cache file anyway). It is what makes cached downloads sensitive to the
    requested ``area``: without it, widening a bounding box silently re-uses
    the narrower download that is already on disk.

    Parameters
    ----------
    request : dict
        CDS request dict.

    Returns
    -------
    str
        Eight hex characters derived from the canonicalised request.
    """
    payload = {k: v for k, v in request.items() if k != "year"}
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(canonical.encode()).hexdigest()[:8]


def _cache_key_matches(file_path: Path, cache_key: str) -> bool:
    """
    Check whether a cached NetCDF was produced by the request we are about to make.

    Parameters
    ----------
    file_path : pathlib.Path
        Cached NetCDF written by :func:`download_request`.
    cache_key : str
        Digest of the current request, from :func:`_request_key`.

    Returns
    -------
    bool
        ``True`` if the file records the same request digest. Files written
        before request digests existed return ``False`` and are re-downloaded.
    """
    try:
        with xr.open_dataset(file_path, decode_times=False) as cached:
            return cached.attrs.get("cds_request_key") == cache_key
    except Exception:
        return False


def _has_variables(file_path: Path) -> bool:
    """
    Check whether a cached NetCDF actually holds any data.

    A CDS download in which every year failed leaves an empty dataset —
    ``xr.merge([])`` is valid and empty rather than an error — and such a file
    opens cleanly, passes the sampled health check, and carries whatever
    request key it was stamped with. Only the variable count tells it apart
    from a real download.

    Parameters
    ----------
    file_path : pathlib.Path
        Cached NetCDF written by :func:`download_request`.

    Returns
    -------
    bool
        ``True`` if the file has at least one data variable.
    """
    try:
        with xr.open_dataset(file_path, decode_times=False) as cached:
            return len(cached.data_vars) > 0
    except Exception:
        return False


def _cds_year_cache_path(dataset: str, request: dict, year: str, dest: Path, suffix: str = ".nc") -> Path:
    """
    Build a collision-resistant cache filename for a per-year CDS download.

    Parameters
    ----------
    dataset : str
        CDS dataset identifier (used in the filename).
    request : dict
        CDS request dict. ``request["variable"]`` goes into the filename
        verbatim and the remaining keys (notably ``area``) are folded into a
        short digest, so a changed bounding box gets its own cache entry
        instead of silently re-using the previous download.
    year : str
        Four-digit year string.
    dest : Path
        Directory the cache file lives in.
    suffix : str, default ``".nc"``
        File extension for the cached download (including the leading dot).
        Use ``".grib"`` when ``request["format"]`` (or ``"data_format"``) is
        ``"grib"`` so the on-disk extension matches the actual content.

    Returns
    -------
    Path
        Path of the form
        ``<dest>/_cds_<dataset>_<variables>_<request-digest>_<year><suffix>``.
    """
    var_key = "_".join(sorted(request.get("variable", [])))
    return dest / f"_cds_{dataset}_{var_key}_{_request_key(request)}_{year}{suffix}"


def _reconcile_float_noise(parts: Sequence[xr.Dataset], rtol: float = 1e-6, atol: float = 1e-3) -> list[xr.Dataset]:
    """
    Make variables that differ only by floating-point noise identical across parts.

    CDS splits a multi-variable request into one file per variable, each
    carrying its own copy of the 2-D ``latitude``/``longitude`` fields, and
    those copies can differ in the last float32 digit between products
    (analysis vs forecast, or levels). ``xr.merge`` then refuses the
    "conflicting values" even though the grids are the same. Every variable
    present in more than one part and equal to the first part's copy within
    ``rtol``/``atol`` is replaced by that copy; anything that really differs
    is left alone, so the merge still catches genuine conflicts.

    Parameters
    ----------
    parts : sequence of xarray.Dataset
        Datasets about to be merged.
    rtol : float, optional
        Relative tolerance passed to :func:`numpy.allclose`.
    atol : float, optional
        Absolute tolerance passed to :func:`numpy.allclose`.

    Returns
    -------
    list of xarray.Dataset
        The parts, with noisy duplicates of the first part's variables replaced.
    """
    if len(parts) < 2:
        return list(parts)
    first = parts[0]
    out = [first]
    for part in parts[1:]:
        replace = {}
        for name in set(part.variables) & set(first.variables):
            a, b = first[name], part[name]
            if a.dims != b.dims or a.shape != b.shape or a.dtype.kind not in "fc" or b.dtype.kind not in "fc":
                continue
            if not np.array_equal(a.values, b.values, equal_nan=True) and np.allclose(
                a.values, b.values, rtol=rtol, atol=atol, equal_nan=True
            ):
                replace[name] = a
        if replace:
            logger.info("reconciling float noise in %s", sorted(replace))
            part = part.assign(**{k: v for k, v in replace.items() if k not in part.coords})
            part = part.assign_coords(**{k: v for k, v in replace.items() if k in part.coords})
        out.append(part)
    return out


def _merge_year_parts(matching: Sequence[Path | str], nc_path: Path) -> Path:
    """
    Merge the per-variable files of one CDS year onto ``nc_path``.

    CDS splits multi-variable requests into one ``data_<i>.nc`` per variable
    inside the ZIP. Callers (e.g. CARRA2 radiation, which asks for both
    ``ssrd`` and ``ssr`` in one go) expect a single file per (dataset, year)
    so they can read every requested variable from the same handle.

    Parameters
    ----------
    matching : sequence of Path or str
        The extracted part files.
    nc_path : Path
        Canonical cache path to write.

    Returns
    -------
    Path
        ``nc_path``.
    """
    if len(matching) == 1:
        return Path(matching[0])
    parts = [xr.open_dataset(p) for p in matching]
    try:
        # join="outer" preserves every timestamp present in any part —
        # only relevant when CDS hands back per-variable files whose
        # time coordinates don't match exactly (CARRA2 ``forecast_based``
        # has done this for ssrd vs ssr). xarray's default is about to
        # flip to "exact", which would crash on the first such mismatch,
        # so pin it here. combine_attrs="override" silences the noise
        # from per-variable attribute differences (cell_methods etc.).
        merged = xr.merge(_reconcile_float_noise(parts), compat="no_conflicts", join="outer", combine_attrs="override")
        merged.to_netcdf(nc_path)
    finally:
        for ds in parts:
            ds.close()
    return nc_path


def _cds_year_zip_path(nc_path: Path) -> Path:
    """
    Name the archive CDS may deliver for one year of one request.

    The name is that of the year's cache file, so it carries the dataset, the
    variables and the request digest. An archive named for the year alone is
    picked up by every other request made in the same directory: the daily
    means of a year were once "finished" from the archive of that year's
    monthly means.

    Parameters
    ----------
    nc_path : Path
        Cache path of the year, from :func:`_cds_year_cache_path`.

    Returns
    -------
    Path
        ``nc_path`` with a ``.zip`` suffix.
    """
    return nc_path.with_suffix(".zip")


def _cds_extract_year(zip_path: Path, year: str, dest: Path, nc_path: Path) -> Path:
    """
    Extract a downloaded CDS ZIP for one year and merge its parts.

    Parameters
    ----------
    zip_path : Path
        The archive CDS delivered.
    year : str
        Four-digit year string (names the extraction folder).
    dest : Path
        Cache directory.
    nc_path : Path
        Canonical cache path; its suffix selects the archive members.

    Returns
    -------
    Path
        The single file for the year.

    Raises
    ------
    FileNotFoundError
        If the archive holds no file with the expected suffix.
    """
    # Unpacked next to the archive, under the same request-specific name.
    parts_dir = zip_path.with_suffix("")
    extracted = extract_archive(zip_path, extract_to=parts_dir, force_overwrite=True, verbose=False)
    want_suffix = nc_path.suffix.lower()
    matching = sorted(p for p in extracted if str(p).lower().endswith(want_suffix))
    if not matching:
        raise FileNotFoundError(f"No '{want_suffix}' files found in archive for year {year} ({dest})")
    merged = _merge_year_parts(matching, nc_path)
    # The archive is kept only to finish a merge that failed; once the year's
    # file exists it and its parts are just a second and third copy.
    shutil.rmtree(parts_dir, ignore_errors=True)
    zip_path.unlink(missing_ok=True)
    return merged


def _cds_finish_year(remote: _DatastoresRemote, year: str, dest: Path, nc_path: Path) -> Path:
    """
    Wait on a previously-submitted CDS job and download its result.

    Parameters
    ----------
    remote : ecmwf.datastores.Remote
        Job handle returned by :meth:`Client.submit`.
    year : str
        Four-digit year string (used for filenames and zip extraction folder).
    dest : Path
        Directory in which to write the downloaded file.
    nc_path : Path
        Final cache path used when the server returns the file directly. The
        suffix of this path (``.nc`` or ``.grib``) is also used to filter
        zip-archive contents.

    Returns
    -------
    Path
        Path to the resulting file (extracted from a ZIP if needed).
    """
    results = remote.get_results()  # blocks until the job is finished

    if results.content_type == "application/zip":
        dl_path = _cds_year_zip_path(nc_path)
    else:
        dl_path = nc_path

    results.download(str(dl_path))

    if str(dl_path).endswith(".zip"):
        return _cds_extract_year(dl_path, year, dest, nc_path)

    return nc_path


def _cds_download_years(
    client: _DatastoresClient,
    dataset: str,
    request: dict,
    years: Sequence[str],
    dest: Path,
    force_overwrite: bool = False,
    max_workers: int = 5,
    desc: str = "Downloading years",
    verbose: bool = True,
    suffix: str = ".nc",
) -> list[Path]:
    """
    Download many CDS years using a submit-all-then-download pattern.

    All requests are submitted up front (cheap HTTP POSTs) so the server
    queues them concurrently. Results are then waited on and downloaded in
    parallel via a thread pool of size ``max_workers``.

    Parameters
    ----------
    client : ecmwf.datastores.Client
        Authenticated ECMWF Data Stores client.
    dataset : str
        CDS dataset identifier.
    request : dict
        Base CDS request dict (without ``year``).
    years : sequence of str
        Years to retrieve.
    dest : Path
        Directory in which to write per-year NetCDF files.
    force_overwrite : bool, default False
        Re-download even if a cached file already exists.
    max_workers : int, default 5
        Maximum number of concurrent download/wait workers.
    desc : str, default "Downloading years"
        Progress-bar description.
    verbose : bool, default True
        If True, show submission/heartbeat progress and CDS request IDs.
        Set False for quieter logs.
    suffix : str, default ``".nc"``
        File extension applied to per-year cache files. Pass ``".grib"`` when
        the CDS request asks for GRIB so the on-disk extension is honest.

    Returns
    -------
    list of Path
        Per-year cache paths (in submission order), one for every year.

    Raises
    ------
    RuntimeError
        If the request of any year failed. It is raised once every other
        year has been downloaded and cached, so running again asks only for
        the years that failed. A partial result is never returned: callers
        merge or pair what they get, and a missing year would end up as a
        silent gap, or as every later year under the wrong dates.
    """
    # Phase 1: submit (or reuse cached) — sequential, no waiting
    pending: list[tuple[str, Path, _DatastoresRemote]] = []  # (year, nc_path, remote)
    cached: list[Path] = []
    submit_pbar = tqdm(years, desc="Submitting", unit="yr", disable=not verbose)
    for yr in submit_pbar:
        nc_path = _cds_year_cache_path(dataset, request, yr, dest, suffix=suffix)
        if nc_path.exists() and not force_overwrite:
            cached.append(nc_path)
            submit_pbar.set_postfix_str(f"{yr} cached")
            continue
        # A ZIP that CDS already delivered but whose parts failed to merge
        # (the request itself took the better part of an hour) is finished
        # here rather than requested again. Only this request's own archive:
        # see ``_cds_year_zip_path``.
        zip_path = _cds_year_zip_path(nc_path)
        if zip_path.exists() and not force_overwrite:
            try:
                cached.append(_cds_extract_year(zip_path, yr, dest, nc_path))
                submit_pbar.set_postfix_str(f"{yr} from cached zip")
                continue
            except Exception as exc:  # pylint: disable=broad-exception-caught
                tqdm.write(f"Cached archive for {yr} could not be finished ({exc}); requesting it again")
        remote = client.submit(dataset, {**request, "year": [yr]})
        pending.append((yr, nc_path, remote))
        submit_pbar.set_postfix_str(f"{yr} → {remote.request_id}")

    if verbose and pending:
        ids = ", ".join(f"{yr}={r.request_id}" for yr, _, r in pending)
        tqdm.write(f"Submitted {len(pending)} CDS jobs (cached={len(cached)}): {ids}")

    if not pending:
        return cached

    # Phase 2: wait + download in parallel. Periodically poll job status
    # so something prints even when CDS is slow.
    downloaded: list[Path] = list(cached)
    failed: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_cds_finish_year, remote, yr, dest, nc_path): yr for yr, nc_path, remote in pending}
        pbar = tqdm(total=len(futures), desc=desc, unit="yr")
        remaining = dict(futures)  # future -> year
        last_status_log = 0.0
        while remaining:
            done, _ = wait(list(remaining), timeout=60.0, return_when=FIRST_COMPLETED)
            for future in done:
                yr = remaining.pop(future)
                try:
                    downloaded.append(future.result())
                    pbar.set_postfix_str(f"{yr} done")
                except Exception as exc:
                    pbar.set_postfix_str(f"{yr} failed")
                    tqdm.write(f"Failed to download year {yr}: {exc}")
                    failed[str(yr)] = str(exc)
                pbar.update(1)
            # Heartbeat: every ~60 s with no completions, print job statuses
            if not done and verbose:
                now = time.time()
                if now - last_status_log > 60:
                    last_status_log = now
                    statuses = {}
                    for yr in remaining.values():
                        # The (yr, nc_path, remote) tuple in pending mirrors futures' order
                        try:
                            remote = next(r for y, _, r in pending if y == yr)
                            statuses[yr] = remote.status
                        except Exception:
                            statuses[yr] = "?"
                    summary = ", ".join(f"{yr}={s}" for yr, s in sorted(statuses.items()))
                    tqdm.write(f"[CDS heartbeat] {summary}")
        pbar.close()

    # Every year has been tried by now, and the ones that arrived are on disk.
    if failed:
        years_failed = sorted(failed)
        first_reason = failed[years_failed[0]].strip().splitlines()[0][:200]
        raise RuntimeError(
            f"{dataset}: {len(failed)} of {len(years)} years failed to download: {', '.join(years_failed)}. "
            f"First reason: {first_reason} "
            "See the 'Failed to download year' lines above for the rest. The other years are cached, so running "
            "this again requests only the ones that failed."
        )
    return downloaded


def carra_download_request(
    dataset: str,
    request: dict,
    file_path: Path | str = "tmp.nc",
    force_overwrite: bool = False,
    max_workers: int = 5,
) -> xr.Dataset:
    """
    Download CARRA-style reanalysis data from CDS and return the file paths.

    The ``request`` dict is used verbatim as the CDS request. Requests are
    split by year and submitted concurrently (up to ``max_workers`` in
    parallel) so the CDS queue processes them faster.

    Parameters
    ----------
    dataset : str
        CDS dataset identifier to retrieve.
    request : dict
        CDS request used verbatim. The ``year`` key will be split for
        parallel download. Useful for CARRA or other datasets with different
        request schemas.
    file_path : str or pathlib.Path, default ``"tmp.nc"``
        Cache file. If it exists and opens successfully, it is re-used unless
        ``force_overwrite`` is set.
    force_overwrite : bool, default ``False``
        If ``True``, ignore any existing cache at ``path`` and perform a fresh
        download.
    max_workers : int, default 5
        Maximum number of concurrent CDS requests.

    Returns
    -------
    list of pathlib.Path
        Paths to the downloaded NetCDF files (one per year).

    Raises
    ------
    Exception
        CDS request/authentication/parameter failures (raised by
        :mod:`ecmwf.datastores`).
    OSError
        Problems opening/writing downloaded files.
    ValueError
        Incompatible files for merge.

    Notes
    -----
    - Requires a valid CDS API key in ``~/.ecmwfdatastoresrc``
      (or ``ECMWF_DATASTORES_URL`` / ``ECMWF_DATASTORES_KEY`` env vars).
    - If CDS provides a ZIP, contents are extracted before loading/merging.
    """

    file_path = Path(file_path)
    suffix = file_path.suffix or ".nc"

    client = _DatastoresClient(
        progress=False
    )  # no inner tqdm bar: it runs in a pool thread beside the outer bar's, and a shared tqdm lock across threads is the one place a finished download has been seen to hang

    path = file_path.parent
    carra2_path = path / Path("_".join(v for v in request["variable"]))
    carra2_path.mkdir(exist_ok=True)

    file_path.unlink(missing_ok=True)

    years = [str(y) for y in request.pop("year")]
    # Remove "year" from the base request; each worker adds its own.

    return _cds_download_years(
        client,
        dataset,
        request,
        years,
        carra2_path,
        force_overwrite=force_overwrite,
        max_workers=max_workers,
        suffix=suffix,
    )


def download_request(
    dataset: str = "reanalysis-era5-single-levels-monthly-means",
    area: Sequence[float] | None = (90.0, -90.0, 45.0, 90.0),
    year: Iterable[int] = range(1980, 2025),
    variable: Sequence[str] = ("2m_temperature", "total_precipitation"),
    file_path: Path | str = "tmp.nc",
    force_overwrite: bool = False,
    request_override: dict | None = None,
    max_workers: int = 5,
    **kwargs,
) -> xr.Dataset:
    """
    Download reanalysis data from CDS and return it as an xarray Dataset.

    By default, sends a request to the Copernicus Climate Data Store (CDS)
    API for monthly ERA5 averages. For other datasets (e.g., CARRA), pass a
    fully formed ``request_override`` dict — it will be used as-is, ignoring
    ``area``, ``year``, and ``variable``.

    Requests are split by year and submitted concurrently (up to
    ``max_workers`` in parallel) so the CDS queue processes them faster.

    Parameters
    ----------
    dataset : str, default ``"reanalysis-era5-single-levels-monthly-means"``
        CDS dataset identifier to retrieve.
    area : sequence of float or None, default ``(90, -90, 45, 90)``
        Geographic bounding box **[North, West, South, East]** in degrees (WGS84).
        The two latitude entries are re-ordered if given the other way round,
        so a ``[South, West, North, East]`` box also works. Ignored when
        ``request_override`` is provided.

    year : iterable of int, default ``range(1980, 2025)``
        Years to request. Ignored when ``request_override`` is provided.
    variable : sequence of str, default ``("2m_temperature", "total_precipitation")``
        Variable names to download. Ignored when ``request_override`` is provided.
    file_path : str or pathlib.Path, default ``"tmp.nc"``
        Cache file. If it exists and opens successfully, it is re-used unless
        ``force_overwrite`` is set.
    force_overwrite : bool, default ``False``
        If ``True``, ignore any existing cache at ``path`` and perform a fresh
        download.
    request_override : dict or None, optional
        If provided, used as the CDS request verbatim, replacing the default
        ERA5 request. The ``year`` key will be split for parallel download.
        Useful for CARRA or other datasets with different request schemas.
    max_workers : int, default 5
        Maximum number of concurrent CDS requests.
    **kwargs
        Additional keyword arguments for compatibility. Currently not used.

    Returns
    -------
    xarray.Dataset
        Dataset containing the requested data.

    Raises
    ------
    Exception
        CDS request/authentication/parameter failures (raised by
        :mod:`ecmwf.datastores`).
    OSError
        Problems opening/writing downloaded files.
    ValueError
        Incompatible files for merge.

    Notes
    -----
    - Requires a valid CDS API key in ``~/.ecmwfdatastoresrc``
      (or ``ECMWF_DATASTORES_URL`` / ``ECMWF_DATASTORES_KEY`` env vars).
    - If CDS provides a ZIP, contents are extracted before loading/merging.
    """

    _ = kwargs

    file_path = Path(file_path)

    if request_override is not None:
        request = request_override
    else:
        request = {
            "product_type": ["monthly_averaged_reanalysis"],
            "variable": list(variable),
            "year": [str(y) for y in year],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": ["00:00"],
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        if area is not None:
            # CDS wants [North, West, South, East]. Callers that build the box
            # with ``Transformer.transform_bounds`` hand us [South, West,
            # North, East] because EPSG:4326 is latitude-first, so order the
            # two latitude slots here. Longitudes are left alone: a box that
            # crosses the antimeridian legitimately has West > East.
            north, west, south, east = area
            request["area"] = [max(north, south), west, min(north, south), east]

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=False)

    # Digest the whole request (bounding box included) so that changing e.g.
    # ``area`` invalidates the cache instead of silently re-using a subset
    # that no longer covers the domain.
    cache_key = _request_key({**request, "_years": sorted(str(y) for y in request["year"])})

    # An empty cache file is worse than none: it opens cleanly, carries a
    # matching request key, and so would be reused forever (see
    # ``_has_variables``).
    reuse_cache = (
        (not force_overwrite)
        and check_xr_lazy(file_path)
        and _cache_key_matches(file_path, cache_key)
        and _has_variables(file_path)
    )

    if not reuse_cache:
        client = _DatastoresClient(
            progress=False
        )  # no inner tqdm bar: it runs in a pool thread beside the outer bar's, and a shared tqdm lock across threads is the one place a finished download has been seen to hang

        path = file_path.parent
        file_path.unlink(missing_ok=True)

        years = [str(y) for y in request.pop("year")]
        # Remove "year" from the base request; each call adds its own.

        downloaded = _cds_download_years(
            client,
            dataset,
            request,
            years,
            path,
            force_overwrite=force_overwrite,
            max_workers=max_workers,
        )

        dss = []
        for nc in sorted(downloaded):
            ds_part = xr.open_dataset(nc, decode_times=time_coder, decode_timedelta=True)
            ds_part = _unify_valid_time(ds_part, monthly="monthly" in dataset, source=nc)
            dss.append(ds_part)

        ds = xr.merge(dss, join="outer", compat="no_conflicts").drop_vars(["number", "expver"], errors="ignore")

        # ``_cds_download_years`` raises when a year fails; this guards the
        # case that is left, a download that returns nothing at all. An empty
        # ``dss`` does not fail on its own — ``xr.merge([])`` is a valid,
        # empty Dataset. Writing that out would cache a file
        # that opens cleanly and passes the request-key check, poisoning every
        # later run with a dataset that has no coordinates at all.
        if not ds.data_vars:
            failed = len(years) - len(downloaded)
            raise RuntimeError(
                f"{dataset}: no data downloaded for {file_path.name} "
                f"({failed} of {len(years)} years failed, {len(downloaded)} file(s) retrieved). "
                "See the 'Failed to download year' lines above for the reason; "
                "nothing was cached, so re-running will retry."
            )

        if "latitude" in ds.coords:
            ds = ds.sortby("latitude")
            ds["latitude"].attrs["stored_direction"] = "increasing"
            ds = ds.rio.set_spatial_dims(x_dim="longitude", y_dim="latitude")
            ds.rio.write_crs("EPSG:4326", inplace=True)

        ds.attrs["cds_request_key"] = cache_key
        ds.to_netcdf(file_path)
    else:
        ds = xr.open_dataset(file_path, decode_times=time_coder, decode_timedelta=True)
        if "latitude" in ds.coords:
            ds = ds.rio.set_spatial_dims(x_dim="longitude", y_dim="latitude")
            ds.rio.write_crs("EPSG:4326", inplace=True)

    return ds


def save_netcdf(
    ds: xr.Dataset,
    output_filename: str | Path = "output.nc",
    comp: dict = {"zlib": True, "complevel": 2},
    **kwargs,
):
    """
    Save the xarray dataset to a NetCDF file with specified compression.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to be saved.
    output_filename : str or Path, optional
        The output filename for the NetCDF file.
    comp : dict, optional
        Compression settings for numerical variables.
    **kwargs
        Additional keyword arguments passed to xarray.Dataset.to_netcdf.
    """
    valid_encoding_keys = {
        "zlib",
        "complevel",
        "shuffle",
        "fletcher32",
        "contiguous",
        "chunksizes",
        "dtype",
        "endian",
        "least_significant_digit",
        "_FillValue",
    }

    encoding = {}

    for var in ds.data_vars:
        if np.issubdtype(ds[var].dtype, np.number):
            enc = ds[var].encoding.copy() if hasattr(ds[var], "encoding") else {}
            # Clean and apply compression
            enc = {k: v for k, v in enc.items() if k in valid_encoding_keys}
            enc.update(comp)
            encoding[var] = enc

    ds.to_netcdf(output_filename, encoding=encoding, engine="h5netcdf", **kwargs)


def download_archive(
    url: str, dest: Path | str | None = None, force_overwrite: bool = False, verbose: bool = True
) -> Path:
    """
    Download an archive file from a URL and save it to disk.

    If *dest* already exists and *force_overwrite* is ``False`` the download
    is skipped and the existing path is returned immediately.

    Parameters
    ----------
    url : str
        The URL of the archive file to download.
    dest : Path or str or None, optional
        Local file path for the downloaded archive.  When ``None`` the
        filename is derived from the URL and placed in the current directory.
    force_overwrite : bool, optional
        Re-download even when *dest* already exists.  Defaults to ``False``.
    verbose : bool, optional
        Show progress bar and status messages. Defaults to ``True``.

    Returns
    -------
    Path
        Path to the downloaded archive file on disk.
    """
    if dest is None:
        dest = Path(Path(urlparse(url).path).name)
    else:
        dest = Path(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force_overwrite:
        if verbose:
            print(f"Archive already exists, skipping download: {dest}")
        return dest

    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    # ``raise_for_status`` only flags 4xx/5xx. AWS WAF anti-bot challenges
    # return 200/202 with an empty body and no actual archive — guard against
    # writing a zero-byte file that downstream zip/tar tools fail to open
    # with a misleading "not a zip file" error.
    if response.status_code != 200:
        raise RuntimeError(
            f"Unexpected HTTP {response.status_code} downloading {url}; "
            f"WAF action: {response.headers.get('x-amzn-waf-action', 'none')}. "
            "Try a manual browser download."
        )

    total_size = int(response.headers.get("Content-Length", 0))

    written = 0
    with (
        open(dest, "wb") as f,
        tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading {dest.name}",
            disable=not verbose,
        ) as pbar,
    ):
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            written += len(chunk)
            pbar.update(len(chunk))

    if written == 0:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded zero bytes from {url}; aborting so downstream tools " "don't fail on a corrupt cache."
        )

    return dest


def file_localizer(file_path: str, dest: str | Path = Path.cwd()) -> Path:
    """
    Localize files to the ``dest`` directory if the don't already exist on the local filesystem.

    This function will ensure files are available in a local directory, either by downloading the HTTP/S3 file, or
    finding an appropriate file bundled with the pism-terra package.

    Parameters
    ----------
    file_path : str
        URI, local path, or path within pism-terra to a file.
    dest : str or Path, optional
        If a file is localized, place it in this directory. Defaults to the current working directory.

    Returns
    -------
    Path
        Localized file path.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    if Path(file_path).exists():
        return Path(file_path).resolve()
    elif (package_path := Path(__file__).parent / Path(file_path)).exists():
        return package_path.resolve()
    elif file_path.startswith("s3://"):
        return download_from_s3(file_path, dest / Path(file_path).name)
    elif file_path.startswith("https://") or file_path.startswith("http://"):
        return Path(download_file(file_path, dest / Path(file_path).name))

    raise ValueError(f"Unable to find local path to {file_path}")


def download_file(url: str, output_path: Path | str, force_overwrite: bool = False) -> str:
    """
    Download a file from a URL and write it to ``output_path``.

    The function streams the response, displays a progress bar when the
    content length is known, and writes atomically by first saving to a
    temporary file and then renaming it into place.

    Parameters
    ----------
    url : str
        HTTP(S) URL to download.
    output_path : str or pathlib.Path
        Destination file path. Parent directories are created if missing.
    force_overwrite : bool, default False
        If ``True``, download and overwrite even when ``output_path`` exists.
        If ``False``, an existing file short-circuits and is returned as-is.

    Returns
    -------
    str
        Absolute path to the downloaded file.

    Raises
    ------
    requests.HTTPError
        If the server responds with an error status.
    requests.RequestException
        On connection/timeouts or other request-related failures.
    OSError
        If writing the file to disk fails.

    Notes
    -----
    - Uses streamed download with chunked writes (8 KiB).
    - If the server does not provide ``Content-Length``, the progress bar
      still updates by bytes received, but without a total.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force_overwrite:
        return str(dest.resolve())

    # Stream the response to avoid loading the whole file in memory.
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))

        # Write atomically: temp file in same directory, then rename.
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(dest.parent), delete=False, prefix=dest.name + ".", suffix=".part"
        ) as tmp:
            tmp_name = tmp.name
            with tqdm(
                total=total if total > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {dest.name}",
            ) as pbar:
                for chunk in r.iter_content(chunk_size=8192):
                    if not chunk:
                        continue
                    tmp.write(chunk)
                    pbar.update(len(chunk))
            tmp.flush()
            os.fsync(tmp.fileno())

    # Move temp file into place
    Path(tmp_name).replace(dest)

    return str(dest.resolve())


def download_earthaccess(filter_str: str | None = None, result_dir: Path | str = ".", **kwargs) -> list:
    """
    Download datasets via Earthaccess.

    Parameters
    ----------
    filter_str : str, optional
        A string to filter the search results. Default is None.
    result_dir : Union[Path, str], optional
        The directory where the downloaded files will be saved. Default is ".".
    **kwargs : dict
        Additional keyword arguments to pass to the Earthaccess search function.

    Returns
    -------
    list
        A list of paths to the downloaded files.
    """
    p = Path(result_dir)
    p.mkdir(parents=True, exist_ok=True)

    earthaccess.login()
    results = earthaccess.search_data(**kwargs)
    if filter_str is not None:
        results = [
            granule
            for granule in results
            if filter_str in granule["umm"]["DataGranule"]["Identifiers"][0]["Identifier"]
        ]
    earthaccess.get_s3_credentials(results=results)
    result = earthaccess.download(results, p)
    return [Path(f) for f in result]


def download_netcdf(
    url: str = "https://dataverse.geus.dk/api/access/datafile/:persistentId?persistentId=doi:10.22008/FK2/OHI23Z/MRSBQR",
    chunk_size: int = 1024,
) -> xr.Dataset:
    """
    Download a dataset from the specified URL and return it as an xarray Dataset.

    Supports both HTTP(S) and S3 URLs (``s3://bucket/key``).

    Parameters
    ----------
    url : str, optional
        The URL of the dataset to download. Default is the mass balance dataset URL.
    chunk_size : int, optional
        The size of the chunks to download at a time, in bytes. Default is 1024 bytes.

    Returns
    -------
    xr.Dataset
        The downloaded dataset as an xarray Dataset.

    Examples
    --------
    >>> dataset = download_dataset()
    >>> print(dataset)
    """
    tmp = Path(tempfile.mktemp(suffix=".nc"))
    try:
        if url.startswith("s3://"):
            parts = url.replace("s3://", "").split("/", 1)
            bucket, key = parts[0], parts[1]
            s3 = boto3.client("s3")
            meta = s3.head_object(Bucket=bucket, Key=key)
            file_size = meta["ContentLength"]
            progress = tqdm(total=file_size, unit="iB", unit_scale=True)
            print(f"Downloading {url}")
            s3.download_file(bucket, key, str(tmp), Callback=progress.update)
            progress.close()
        else:
            response = requests.head(url, timeout=10)
            file_size = int(response.headers.get("content-length", 0))
            progress = tqdm(total=file_size, unit="iB", unit_scale=True)
            print(f"Downloading {url}")
            with requests.get(url, stream=True, timeout=10) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        f.write(chunk)
                        progress.update(len(chunk))
            progress.close()

        return xr.open_dataset(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def download_gebco(
    url: str = "https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2026/ice_surface_elevation/netcdf/GEBCO_2026.zip?download=1",
    target_dir: os.PathLike | str = ".",
) -> Path:
    """
    Download and extract GEBCO 2026 ice surface elevation NetCDF if needed.

    Parameters
    ----------
    url : str, optional
        URL to the GEBCO 2026 ZIP archive.
    target_dir : str or PathLike, optional
        Directory where the ZIP and NetCDF file should be stored.

    Returns
    -------
    pathlib.Path
        Path to the extracted NetCDF file.

    Notes
    -----
    - If a valid NetCDF file already exists in `target_dir`, it is returned
      without re-downloading.
    - The function searches for any ``*.nc`` file in `target_dir` and uses
      the first valid one.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    # 1. Check for existing valid NetCDF in target_dir
    existing_nc_files = sorted(target_dir.glob("GEBCO*.nc"))
    for nc_path in existing_nc_files:
        if check_xr_lazy(nc_path):
            return nc_path
    # 2. No valid NetCDF found. Reuse a previously-downloaded zip if present;
    #    otherwise stream the archive from the upstream URL.
    zip_path = target_dir / "gebco.zip"
    if not zip_path.exists():
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            chunk_size = 1024 * 1024  # 1 MB
            tmp = zip_path.with_suffix(zip_path.suffix + ".part")
            with (
                open(tmp, "wb") as f,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc="Downloading gebco.zip",
                ) as pbar,
            ):
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:  # filter out keep-alive chunks
                        f.write(chunk)
                        pbar.update(len(chunk))
            tmp.rename(zip_path)
    # 3. Extract ZIP
    print(f"Extracting {zip_path} to {target_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    # 4. Find NetCDF file in target_dir
    nc_files = sorted(target_dir.glob("*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No NetCDF (*.nc) files found in {target_dir} after extracting {zip_path}")
    # Prefer the first valid one
    for nc_path in nc_files:
        if check_xr_lazy(nc_path):
            return nc_path
    raise RuntimeError(f"Found NetCDF files in {target_dir}, but none could be opened successfully.")


def download_hirham(
    base_url: str,
    start_year: int,
    end_year: int,
    output_dir: str | Path = ".",
    max_workers: int = 4,
) -> list[Path]:
    """
    Download HIRHAM files in parallel.

    Parameters
    ----------
    base_url : str
        The base URL for downloading HIRHAM data.
    start_year : int
        The starting year of the files to download.
    end_year : int
        The ending year of the files to download.
    output_dir : Union[str, Path], optional
        The directory where the downloaded files will be saved, by default ".".
    max_workers : int, optional
        The maximum number of threads to use for downloading, by default 4.

    Returns
    -------
    list[Path]
        List of paths to the downloaded files.
    """
    print(f"Downloading HIRHAM5 from {base_url}")
    responses = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for year in range(start_year, end_year + 1):
            year_file = f"{year}.zip"
            url = base_url + year_file
            output_path = output_dir / Path(year_file)
            futures.append(executor.submit(download_file, url, output_path))
            responses.append(output_path)
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"An error occurred: {e}")

    return responses


# --- USGS benchmark glaciers (ScienceBase) -----------------------------------

SCIENCEBASE_API = "https://www.sciencebase.gov/catalog"
#: ScienceBase item of *Compiled Input Data and Glacier-Wide Mass Balances*
#: (https://doi.org/10.5066/F7HD7SRF).
SCIENCEBASE_ITEM = "6441de03d34ee8d4ade7d2a5"
USGS_DATA_ARCHIVE = "glacier_massBalance_data.zip"
USGS_SITES_ARCHIVE = "Glacier_Mass_Balance_Sites.zip"

_usgs_logger = logging.getLogger("pism_terra.download.usgs")


def sciencebase_file_urls(item_id: str = SCIENCEBASE_ITEM) -> dict[str, str]:
    """
    Resolve the download URL of every file attached to a ScienceBase item.

    The file URLs embed a content hash that changes whenever USGS posts a
    new version, so they are looked up by file name at run time rather than
    hard-coded.

    Parameters
    ----------
    item_id : str, optional
        ScienceBase item identifier.

    Returns
    -------
    dict of str to str
        Mapping from attached file name to its download URL.
    """
    response = requests.get(f"{SCIENCEBASE_API}/item/{item_id}", params={"format": "json"}, timeout=30)
    response.raise_for_status()
    return {entry["name"]: entry["url"] for entry in response.json().get("files", [])}


def download_usgs_benchmark(data_dir: Path | str, force_overwrite: bool = False) -> dict[str, Path]:
    """
    Fetch and extract the mass-balance and site archives of the USGS benchmark-glacier release.

    Parameters
    ----------
    data_dir : Path or str
        Directory the archives are downloaded to and extracted under.
    force_overwrite : bool, default False
        Re-download and re-extract even when the files already exist.

    Returns
    -------
    dict of str to Path
        ``"data"`` — directory with one sub-directory per glacier;
        ``"sites"`` — directory with the measurement-site CSV.
    """
    data_dir = Path(data_dir).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)

    urls: dict[str, str] | None = None
    result: dict[str, Path] = {}
    for key, name in (("data", USGS_DATA_ARCHIVE), ("sites", USGS_SITES_ARCHIVE)):
        archive = data_dir / name
        extract_to = data_dir / Path(name).stem
        if archive.exists() and extract_to.exists() and not force_overwrite:
            _usgs_logger.info("Using cached %s", extract_to)
            result[key] = extract_to
            continue
        if not archive.exists() or force_overwrite:
            if urls is None:
                urls = sciencebase_file_urls()
            if name not in urls:
                raise KeyError(f"{name} is not attached to ScienceBase item {SCIENCEBASE_ITEM}")
            _usgs_logger.info("Downloading %s", name)
            download_archive(urls[name], dest=archive, force_overwrite=force_overwrite, verbose=False)
        _usgs_logger.info("Extracting %s to %s", name, extract_to)
        extract_archive(archive, extract_to, force_overwrite=force_overwrite, verbose=False)
        result[key] = extract_to
    return result


#: ScienceBase item of *Glacier-Adjacent Weather Station Data at USGS Benchmark
#: Glaciers* (https://www.sciencebase.gov/catalog/item/5d7ad79fe4b0c4f70d02a4d0):
#: one archive per glacier.
SCIENCEBASE_WEATHER_ITEM = "5d7ad79fe4b0c4f70d02a4d0"
USGS_WEATHER_LOCATIONS = "weatherStationLocations.csv"


def download_usgs_weather(
    data_dir: Path | str, glaciers: Sequence[str], force_overwrite: bool = False
) -> dict[str, Path]:
    """
    Fetch the weather-station archives of USGS benchmark glaciers and unpack their hourly records.

    Each glacier's archive holds every station at three processing levels
    and three time steps. Only the hourly level-2 files are unpacked, to
    ``<data_dir>/weather/<glacier>/<station elevation>/LVL2``, where
    :func:`pism_terra.glacier.ebm_firn_forcing.read_usgs_station` reads them.
    The archives stay beside them, and a glacier whose hourly files are
    already unpacked is left alone, so nothing is fetched twice.

    Parameters
    ----------
    data_dir : Path or str
        Directory of the benchmark data; the weather goes to ``weather`` in it.
    glaciers : sequence of str
        Glacier names, e.g. ``"wolverine"``; case does not matter.
    force_overwrite : bool, default False
        Re-download and re-extract even when the files already exist.

    Returns
    -------
    dict of str to Path
        Lower-case glacier name to the folder with its station folders, and
        ``"locations"`` to the table of station positions.

    Raises
    ------
    KeyError
        If a glacier has no archive attached to the ScienceBase item.
    ValueError
        If an archive holds no hourly level-2 files.
    """
    weather = Path(data_dir).expanduser() / "weather"
    weather.mkdir(parents=True, exist_ok=True)

    urls: dict[str, str] | None = None

    def fetch(name: str, dest: Path) -> None:
        """
        Download a file of the item unless it is there.

        Parameters
        ----------
        name : str
            File name, matched without regard to case.
        dest : Path
            Where it goes.
        """
        nonlocal urls
        if dest.exists() and not force_overwrite:
            _usgs_logger.info("Using cached %s", dest)
            return
        if urls is None:
            urls = {key.lower(): url for key, url in sciencebase_file_urls(SCIENCEBASE_WEATHER_ITEM).items()}
        if name.lower() not in urls:
            raise KeyError(
                f"{name} is not attached to ScienceBase item {SCIENCEBASE_WEATHER_ITEM}; it has {sorted(urls)}"
            )
        _usgs_logger.info("Downloading %s", name)
        download_archive(urls[name.lower()], dest=dest, force_overwrite=force_overwrite, verbose=False)

    result: dict[str, Path] = {}
    for glacier in glaciers:
        name = glacier.lower()
        archive = weather / f"{name}.zip"
        target = weather / name
        if not force_overwrite and any(target.glob("*/LVL2/*_hourly_LVL2_*.csv")):
            _usgs_logger.info("Using cached %s", target)
            result[name] = target
            continue
        fetch(archive.name, archive)
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.infolist() if re.fullmatch(r"\d+/LVL2/[^/]*_hourly_LVL2_\d{4}\.csv", m.filename)]
            if not members:
                raise ValueError(f"{archive} holds no <station>/LVL2/*_hourly_LVL2_<year>.csv files")
            for member in members:
                if force_overwrite or not (target / member.filename).exists():
                    zf.extract(member, target)
        _usgs_logger.info("%s: %d hourly files in %s", name, len(members), target)
        result[name] = target
    locations = weather / USGS_WEATHER_LOCATIONS
    fetch(locations.name, locations)
    result["locations"] = locations
    return result


# --- Storglaciaren: Tarfala weather station and the WGMS database -------------

#: *Meteorological data from Storglaciaren, Kebnekaise mountains, northern
#: Sweden*, version 3 (https://doi.org/10.17043/tarfala-storglaciaren-meteorological-3).
#: The address holds an upload identifier, so a later version needs a new one.
TARFALA_WEATHER_URL = (
    "https://bolin.su.se/data/s3/upload-next/next-s3-uploads/15d6d471-7673-4075-84d1-08b99879463b/"
    "tarfala-storglaciaren-meteorology_update2026.zip"
)
#: Latest *Fluctuations of Glaciers* database (https://doi.org/10.5904/wgms-fog-2026-02-10).
WGMS_VERSION = "2026-02-10"
WGMS_URL = "https://wgms.ch/downloads/DOI-WGMS-FoG-{version}.zip"
#: Tables unpacked by default; ``change`` alone is 800 MB and is left in the archive.
WGMS_TABLES = ("glacier", "mass_balance", "mass_balance_point", "mass_balance_band")


def download_resumable(url: str, dest: Path | str, force_overwrite: bool = False, attempts: int = 500) -> Path:
    """
    Download a file from a server that drops the connection, picking up where it broke off.

    The Bolin Centre's server closes each connection after about 130 kB. The
    file is collected in ``<dest>.part`` with HTTP range requests and renamed
    once it is whole, so an interrupted download is never mistaken for the
    file.

    Parameters
    ----------
    url : str
        The file's address.
    dest : Path or str
        Where it goes.
    force_overwrite : bool, default False
        Download even when ``dest`` exists.
    attempts : int, optional
        Connections to try at most.

    Returns
    -------
    Path
        ``dest``.

    Raises
    ------
    RuntimeError
        If the file is not whole after ``attempts`` connections, or the
        server neither honours a range request nor sends the file in one go.
    """
    dest = Path(dest)
    if dest.exists() and not force_overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    total: int | None = None
    for _ in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have >= total:
            break
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"}, stream=True, timeout=60) as response:
                response.raise_for_status()
                if have and response.status_code != 206:
                    raise RuntimeError(f"{url} broke off after {have} bytes and the server does not resume downloads")
                if response.status_code == 206:
                    total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
                elif "Content-Length" in response.headers:
                    total = int(response.headers["Content-Length"])
                with open(part, "ab") as file:
                    for chunk in response.iter_content(chunk_size=65536):
                        file.write(chunk)
            if total is None:
                break
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError, requests.Timeout):
            continue
    have = part.stat().st_size if part.exists() else 0
    if have == 0 or (total is not None and have != total):
        raise RuntimeError(f"{url}: got {have} of {total} bytes in {attempts} connections")
    part.replace(dest)
    return dest


def download_tarfala_weather(data_dir: Path | str = "tarfala", force_overwrite: bool = False) -> Path:
    """
    Fetch and unpack the records of the weather station on Storglaciaren.

    Parameters
    ----------
    data_dir : Path or str, optional
        The archive goes to ``<data_dir>/weather`` and its files, one CSV
        per field season, to ``<data_dir>/weather/storglaciaren``, where
        :func:`pism_terra.glacier.ebm_firn_forcing.read_tarfala_station` reads
        them.
    force_overwrite : bool, default False
        Re-download and re-extract even when the files already exist.

    Returns
    -------
    Path
        The folder with the season files.
    """
    weather = Path(data_dir).expanduser() / "weather"
    target = weather / "storglaciaren"
    if not force_overwrite and any(target.glob("*.csv")):
        _usgs_logger.info("Using cached %s", target)
        return target
    archive = weather / Path(urlparse(TARFALA_WEATHER_URL).path).name
    _usgs_logger.info("Downloading %s", archive.name)
    download_resumable(TARFALA_WEATHER_URL, archive, force_overwrite=force_overwrite)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if re.fullmatch(r"[^/]+\.csv", m.filename)]
        for member in members:
            zf.extract(member, target)
    _usgs_logger.info("%d season files in %s", len(members), target)
    return target


#: The field data of the 2024 melt season on Gulkana Glacier that go with Wilson et al. (2026).
GULKANA_2024_URL = "https://zenodo.org/api/records/17912539/files/gulkana_2024_data.zip/content"


def download_gulkana_2024(data_dir: Path | str = "gulkana_2024", force_overwrite: bool = False) -> Path:
    """
    Fetch the field data of the 2024 melt season on Gulkana Glacier.

    The on-ice weather station, surface height, snow temperature and albedo
    that Wilson et al. (2026, doi:10.1017/jog.2026.10154) validate PEBSI
    with (doi:10.5281/zenodo.17912539, CC BY 4.0, 11 MB).

    Parameters
    ----------
    data_dir : Path or str, optional
        Folder for the archive, which is unpacked to ``<data_dir>/data``.
    force_overwrite : bool, optional
        Download and unpack again what is already there.

    Returns
    -------
    Path
        The folder ``gulkana_2024_data`` of the archive, with ``1_meteo`` and the others.
    """
    root = Path(data_dir).expanduser()
    target = root / "data" / "gulkana_2024_data"
    if not force_overwrite and (target / "1_meteo").is_dir():
        _usgs_logger.info("Using cached %s", target)
        return target
    archive = root / "gulkana_2024_data.zip"
    _usgs_logger.info("Downloading %s", archive.name)
    download_resumable(GULKANA_2024_URL, archive, force_overwrite=force_overwrite)
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if m.filename.startswith("gulkana_2024_data/")]
        for member in members:
            zf.extract(member, root / "data")
    _usgs_logger.info("%d files in %s", len(members), target)
    return target


def download_wgms(
    data_dir: Path | str = "wgms",
    version: str = WGMS_VERSION,
    tables: Sequence[str] = WGMS_TABLES,
    force_overwrite: bool = False,
) -> Path:
    """
    Fetch the Fluctuations of Glaciers database of the WGMS and unpack some of its tables.

    Parameters
    ----------
    data_dir : Path or str, optional
        The archive goes here and its tables to ``DOI-WGMS-FoG-<version>/data`` in it.
    version : str, optional
        Database version, as in its DOI.
    tables : sequence of str, optional
        Tables to unpack, without ``.csv``. The description of the columns,
        ``datapackage.json``, and ``readme.pdf`` are unpacked with them.
    force_overwrite : bool, default False
        Re-download and re-extract even when the files already exist.

    Returns
    -------
    Path
        The folder with the tables.
    """
    data_dir = Path(data_dir).expanduser()
    url = WGMS_URL.format(version=version)
    archive = data_dir / Path(urlparse(url).path).name
    root = data_dir / archive.stem
    wanted = [f"data/{table}.csv" for table in tables]
    if not force_overwrite and all((root / name).exists() for name in wanted):
        _usgs_logger.info("Using cached %s", root / "data")
        return root / "data"
    _usgs_logger.info("Downloading %s", archive.name)
    download_resumable(url, archive, force_overwrite=force_overwrite)
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        missing = [name for name in wanted if name not in names]
        if missing:
            raise KeyError(f"{archive} has no {missing}; it has {sorted(names)}")
        for name in wanted + [extra for extra in ("datapackage.json", "readme.pdf") if extra in names]:
            zf.extract(name, root)
    _usgs_logger.info("%d tables in %s", len(wanted), root / "data")
    return root / "data"
